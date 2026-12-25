"""NEO+ANT v12: configurable research EEG/LFP pipeline.
Derived from the user's neoantv11.py. Internal voltage unit: V (EDF/MNE).
Defaults are starting parameters, not a validated scalp-IED classifier.
See neoantv12_README_RU.md for algorithm, units, configuration and limitations.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import warnings
from pathlib import Path
from dataclasses import dataclass, asdict, fields
from fractions import Fraction
from typing import Tuple, Optional, Dict, List
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import signal, ndimage
import mne

@dataclass
class EventTypeCriteria:
    baseline_amplitude_factor: float = 3.0
    spike_frequency_hz: float = 2.0
    min_duration_sec: float = 2.0
    max_duration_sec: Optional[float] = 5.0
    interevent_interval_sec: float = 3.0
    enabled: bool = True
    max_interspike_gap_sec: float = 3.0
    min_spikes: int = 3
    require_hpd_window: bool = False
    hpd_window_sec: float = 5.0
    hpd_min_spikes: int = 25
    amplitude_statistic: str = 'mean'

def _true_regions(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Half-open contiguous True intervals, including recording boundaries."""
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))

def build_artifact_mask(n_samples: int, artifacts: List[Dict]) -> np.ndarray:
    """Union of detected intervals; overlapping artifacts count only once."""
    mask = np.zeros(n_samples, dtype=bool)
    for artifact in artifacts:
        start = max(0, min(n_samples, int(artifact['start_sample'])))
        end = max(start, min(n_samples, int(artifact['end_sample'])))
        mask[start:end] = True
    return mask

def build_time_normalization(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Same counts divided by total hours and artifact-free hours.

    NaN means the denominator is zero (not an observed zero event rate).
    This is normalization per recording, not a table of consecutive hourly bins.
    """
    rows = []
    for _, metrics in metrics_df.iterrows():
        total = float(metrics['duration_sec'])
        adjusted = float(metrics['adj_time'])
        row = {
            'filename': metrics.get('filename', metrics.get('file_name', '')),
            'duration_sec': total,
            'adj_time': adjusted,
            'artifacts_duration_sec': float(metrics['artifacts_duration_sec']),
            'duration_h': total / 3600.0,
            'adj_time_h': adjusted / 3600.0,
            'normalization_status': 'ok' if adjusted > 0 else 'no_valid_time',
        }
        counts = {key: int(metrics.get(key, 0)) for key in (
            'n_spikes', 'int_spikes', 'nohpd_spikes', 'n_spike_train',
            'n_hvsw', 'n_shpd', 'n_ihpd', 'n_discharges'
        )}
        counts['ictal_spikes'] = counts['n_spikes'] - counts['int_spikes']
        counts['n_hpd'] = counts['n_shpd'] + counts['n_ihpd']
        counts['n_events'] = sum(counts[k] for k in (
            'n_spike_train', 'n_hvsw', 'n_shpd', 'n_ihpd'
        ))
        for name, count in counts.items():
            row[name] = count
            row[name + '_per_h_total'] = count * 3600.0 / total if total > 0 else np.nan
            row[name + '_per_h_adj'] = count * 3600.0 / adjusted if adjusted > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)

class LegacyScientificConfig:
    """Scientific configuration based on Vermeulen et al. (2025)"""

    # === BASIC ===
    fs: int = 1000
    C: float = 26.0  # ANT threshold multiplier (try 6-10)
    C_range: Tuple[float, float] = (6.0, 28.0)
    auto_tune_target_rate_hz: float = 2.0
    channel_index: int = 0
    target_fs: int = 1000

    # === IIR FILTERS (from Vermeulen et al. Table 4) ===
    alpha_filter1_G1: int = 2
    alpha_filter1_G2: int = 510
    alpha_filter1_S: int = 9

    alpha_filter2_G1: int = 3
    alpha_filter2_G2: int = 1
    alpha_filter2_S: int = 2

    alpha_filter3_G1: int = 3
    alpha_filter3_G2: int = 29
    alpha_filter3_S: int = 5

    # === SPIKE PARAMETERS ===
    # CRITICAL: NEO crossings are SHORT (3-10ms), not long like original spikes!
    min_spike_duration_ms: float = 20.0  # VERY SHORT for NEO
    max_spike_duration_ms: float = 200.0
    min_spike_amplitude_baseline: float = 1.5  # From paper: >1.5× baseline (was 1.3)
    refractory_period_ms: float = 20.0  # NEW! Prevent multiple detections on same spike

    # === BASELINE ===
    baseline_window_sec: float = 30.0
    baseline_analysis_sec: float = 20.0
    baseline_percentile: float = 90.0

    # === ANT ===
    mad_constant: float = 0.6745

    # ANT threshold behaviour (see calculate_ant_threshold docstring).
    # ant_sigma_from_lfp=True estimates sigma_n in LFP units (V) so that the
    # formula Th = C*sigma^2*Omega^2 is dimensionally consistent with NEO (V^2).
    # With False, sigma_n is taken from the NEO-domain signal (legacy): the
    # formula then underflows, the percentile floor always wins, and C is inert.
    ant_sigma_from_lfp: bool = True
    # The percentile floor is OFF by default: an 85th-percentile floor forces
    # >=15% of NEO samples above threshold regardless of the data, which
    # overrides the ANT formula and makes C completely inert over most of its
    # useful range. Degenerate thresholds (<=0 / non-finite) are already handled
    # separately, so this floor is not needed as a safety net.
    # Set True only to reproduce older runs.
    ant_use_threshold_floor: bool = False
    ant_threshold_floor_percentile: float = 85.0

    # === ADAPTIVE THRESHOLD ===
    # CRITICAL: Use ANT formula (C × σ²_n × Ω²_rms), not percentile!
    use_adaptive_threshold: bool = False  # False = use ANT formula
    adaptive_window_sec: float = 10.0
    percentile_for_threshold: float = 95.0  # Only if adaptive=True

    # === PREPROCESSING ===
    apply_bandpass_filter: bool = True
    bandpass_low_hz: float = 2.0
    bandpass_high_hz: float = 200.0
    remove_outliers: bool = True
    outlier_sigma_threshold: float = 10.0

    # === SPIKE REFINEMENT ===
    merge_close_spikes: bool = True
    merge_window_ms: float = 20.0

    # === ARTIFACT DETECTION (Smart 3-type) ===
    enable_artifact_detection: bool = True

    # Saturation artifacts (ADC limits)
    saturation_detection: bool = True
    saturation_threshold_percentile: float = 99.9
    saturation_min_duration_ms: float = 5.0

    # Movement artifacts (large slow changes)
    movement_detection: bool = True
    movement_threshold_factor: float = 10.0  # 15× baseline
    movement_min_duration_ms: float = 50.0

    # High-frequency noise
    noise_detection: bool = False
    noise_derivative_factor: float = 20.0

    # Remove artifacts from signal? (False = just mark)
    artifact_remove_from_signal: bool = True
    artifact_buffer_sec: float = 0.5

    # === IMPROVED (ROBUST) ARTIFACT DETECTION ===
    # Detachment cleaning: end of an artifact is defined by RETURN TO BASELINE,
    # not by amplitude. Uses robust baseline (median) + robust spread (MAD).
    use_improved_artifacts: bool = True     # use RobustArtifactDetector
    saturation_rail_frac: float = 0.98      # clip core: |v| >= frac * max|v| (rail-independent)
    movement_mad_factor: float = 8.0        # detachment core: |v - median| > k * MAD
    return_k_mad: float = 2.0               # return-to-baseline band: |v - median| < k * MAD
    return_hold_ms: float = 100.0           # must stay inside band this long to close artifact
    return_max_extend_sec: float = 5.0      # safety cap on how far we extend the tail
    artifact_merge_gap_ms: float = 200.0    # merge artifacts closer than this
    remove_artifact_spikes: bool = True     # drop spikes falling inside artifact windows

    # === ADDITIONAL ARTIFACT DETECTORS (independent of Smart/Robust choice) ===
    local_artifact_detection: bool = True
    local_mad_detection: bool = True
    local_rms_detection: bool = True
    local_derivative_detection: bool = True
    local_window_sec: float = 0.25       # feature bins on original LFP
    local_reference_sec: float = 30.0   # centered sliding reference for bins
    local_mad_z: float = 8.0
    local_rms_z: float = 8.0
    local_derivative_z: float = 12.0
    local_min_ratio: float = 3.0        # also exceed local median by this ratio
    local_min_duration_ms: float = 500.0 # sustained MAD/RMS elevation
    derivative_min_duration_ms: float = 5.0
    flatline_detection: bool = True
    flatline_min_duration_ms: float = 100.0
    flatline_relative_tolerance: float = 0.001 # fraction of raw robust SD
    flatline_abs_tolerance: float = 0.0  # V (MNE EDF data are in volts)
    repeated_samples_detection: bool = True
    repeated_samples_min_duration_ms: float = 100.0

    # Per-file event/artifact image folders
    save_event_images: bool = True          # save HVSW / HPD / artifact snapshots per file
    event_image_pad_sec: float = 2.0        # padding around each event/artifact in snapshots

    # === QUANTITATIVE (SPIKE-INDEPENDENT) METRICS ===
    # Coastline / line-length and band power — standard descriptive read-outs in
    # the rodent EEG literature, computed straight from the signal. They give an
    # independent check on the spike/event counts.
    enable_qeeg_metrics: bool = True
    qeeg_epoch_sec: float = 3600.0          # epoch length for time-resolved metrics (1 h)

    # === EVENT TYPE CRITERIA (Table 1 from paper) ===
    # Each event type has its own criteria

    # Spike Train: 2-5s, ≥2Hz, ≥3× baseline (Table 1!)
    spike_train_criteria = EventTypeCriteria(
        baseline_amplitude_factor=3.0,  # FIXED: was 2.0, should be 3.0!
        spike_frequency_hz=2.0,
        min_duration_sec=2.0,
        max_duration_sec=5.0,
        interevent_interval_sec=3.0
    )

    # HVSW: 5-20s, ≥2Hz, ≥3× baseline
    hvsw_criteria = EventTypeCriteria(
        baseline_amplitude_factor=3.0,
        spike_frequency_hz=2.0,
        min_duration_sec=5.0,
        max_duration_sec=20.0,
        interevent_interval_sec=3.0
    )

    # sHPD: 5-10s, ≥5Hz, ≥2× baseline
    shpd_criteria = EventTypeCriteria(
        baseline_amplitude_factor=2.0,
        spike_frequency_hz=5.0,
        min_duration_sec=5.0,
        max_duration_sec=10.0,
        interevent_interval_sec=3.0
    )

    # iHPD: ≥10s, ≥5Hz, ≥2× baseline
    ihpd_criteria = EventTypeCriteria(
        baseline_amplitude_factor=2.0,
        spike_frequency_hz=5.0,
        min_duration_sec=10.0,
        max_duration_sec=None,  # No upper limit
        interevent_interval_sec=3.0
    )

    # === HPD DETECTION (Section 3.3 from paper) ===
    # "5 continuous seconds with at least 25 spikes" = 5Hz sustained
    hpd_continuous_window_sec: float = 5.0
    hpd_min_spikes_in_window: int = 25  # CRITICAL: 25, not 20!

    # === EVENT MERGING ===
    # Merge events separated by short gaps (avoid fragmentation)
    enable_event_merging: bool = True
    event_merge_max_gap_sec: float = 1  # Merge if gap < 3s

    # === BURST DETECTION ===
    max_isi_for_burst_ms: float = 100.0
    min_spikes_in_burst: int = 3

    # === DISCHARGE DETECTION (optional, for metrics) ===
    enable_discharge_detection: bool = False
    discharge_min_spike_rate_hz: float = 5.0
    discharge_rate_window_sec: float = 2.0
    discharge_min_amplitude_factor: float = 2.0
    discharge_min_duration_sec: float = 3.0
    discharge_max_gap_sec: float = 2.0
    discharge_neo_threshold_factor: float = 2.5
    discharge_check_spectral: bool = False
    discharge_min_freq_hz: float = 4.0
    discharge_max_freq_hz: float = 20.0
    discharge_min_spectral_power: float = 0.15

    # === OPTIMIZATION FLAGS (NEW - for faster processing!) ===
    use_fast_iir: bool = True         # Use scipy.signal.lfilter (5-10x faster IIR!)
    skip_plots: bool = False          # Skip plot generation (1.2-1.5x faster)
    fast_artifact_detection: bool = False

class SmartArtifactDetector:
    """Smart artifact detector based on scientific literature"""

    def __init__(self, config: ScientificConfig):
        self.config = config
        self.fs = config.fs

    def detect_artifacts(
        self,
        lfp_signal: np.ndarray,
        baseline_amplitude: float
    ) -> Tuple[np.ndarray, List[Dict]]:
        """
        Detect multiple types of artifacts:
        1. Saturation (ADC limits)
        2. Movement (large slow changes)
        3. High-frequency noise (very sharp spikes)
        """

        if not self.config.enable_artifact_detection:
            return lfp_signal, []

        if baseline_amplitude <= 0:
            baseline_amplitude = np.percentile(np.abs(lfp_signal), 90)

        artifacts = []
        artifact_mask = np.zeros(len(lfp_signal), dtype=bool)

        # 1. Saturation artifacts
        if self.config.saturation_detection:
            sat_artifacts, sat_mask = self._detect_saturation(lfp_signal)
            artifacts.extend(sat_artifacts)
            artifact_mask |= sat_mask

        # 2. Movement artifacts
        if self.config.movement_detection:
            mov_artifacts, mov_mask = self._detect_movement(lfp_signal, baseline_amplitude)
            artifacts.extend(mov_artifacts)
            artifact_mask |= mov_mask

        # 3. High-frequency noise
        if self.config.noise_detection:
            noise_artifacts, noise_mask = self._detect_noise(lfp_signal)
            artifacts.extend(noise_artifacts)
            artifact_mask |= noise_mask

        # Apply buffer and optionally remove
        clean_signal = lfp_signal.copy()

        if len(artifacts) > 0:
            buffer_samples = int(self.config.artifact_buffer_sec * self.fs)

            for artifact in artifacts:
                start = max(0, artifact['start_sample'] - buffer_samples)
                end = min(len(lfp_signal), artifact['end_sample'] + buffer_samples)

                artifact['start_sample'] = start
                artifact['end_sample'] = end
                artifact['start_sec'] = start / self.fs
                artifact['end_sec'] = end / self.fs
                artifact['duration_sec'] = (end - start) / self.fs

                if self.config.artifact_remove_from_signal:
                    clean_signal[start:end] = np.nan

        return clean_signal, artifacts

    def _detect_saturation(self, signal: np.ndarray) -> Tuple[List[Dict], np.ndarray]:
        """Detect saturation artifacts (flat at ADC limits)"""

        # Find extreme values (near ADC limits)
        threshold_high = np.percentile(signal, self.config.saturation_threshold_percentile)
        threshold_low = np.percentile(signal, 100 - self.config.saturation_threshold_percentile)

        saturation_mask = (signal >= threshold_high) | (signal <= threshold_low)

        # Find flat regions (derivative ≈ 0)
        derivative = np.abs(np.diff(signal, prepend=signal[0]))
        flat_mask = derivative < (0.01 * np.std(derivative))

        # Combine
        artifact_mask = saturation_mask & flat_mask

        # Find regions
        regions = self._find_regions(artifact_mask)

        min_samples = int(self.config.saturation_min_duration_ms * self.fs / 1000)

        artifacts = []
        filtered_mask = np.zeros_like(artifact_mask)

        for start, end in regions:
            if end - start >= min_samples:
                artifacts.append({
                    'start_sample': start,
                    'end_sample': end,
                    'type': 'saturation',
                    'amplitude': signal[start]
                })
                filtered_mask[start:end] = True

        return artifacts, filtered_mask

    def _detect_movement(self, signal: np.ndarray, baseline: float) -> Tuple[List[Dict], np.ndarray]:
        """Detect movement artifacts (large slow changes)"""

        threshold = self.config.movement_threshold_factor * baseline

        # Amplitude-based
        amplitude_mask = np.abs(signal) > threshold

        # Find regions
        regions = self._find_regions(amplitude_mask)

        min_samples = int(self.config.movement_min_duration_ms * self.fs / 1000)

        artifacts = []
        filtered_mask = np.zeros_like(amplitude_mask)

        for start, end in regions:
            if end - start >= min_samples:
                artifacts.append({
                    'start_sample': start,
                    'end_sample': end,
                    'type': 'movement',
                    'amplitude': np.max(np.abs(signal[start:end]))
                })
                filtered_mask[start:end] = True

        return artifacts, filtered_mask

    def _detect_noise(self, signal: np.ndarray) -> Tuple[List[Dict], np.ndarray]:
        """Detect high-frequency noise (very sharp changes)"""

        # Derivative
        derivative = np.abs(np.diff(signal, prepend=signal[0]))

        threshold = self.config.noise_derivative_factor * np.median(derivative)

        noise_mask = derivative > threshold

        # Find short bursts
        regions = self._find_regions(noise_mask)

        artifacts = []
        filtered_mask = np.zeros_like(noise_mask)

        for start, end in regions:
            # Noise is typically very short (<10 samples)
            if end - start < 10:
                artifacts.append({
                    'start_sample': start,
                    'end_sample': end,
                    'type': 'noise',
                    'amplitude': np.max(np.abs(signal[start:end]))
                })
                filtered_mask[start:end] = True

        return artifacts, filtered_mask

    def _find_regions(self, mask: np.ndarray) -> List[Tuple[int, int]]:
        """Find continuous True regions"""

        regions = []
        in_region = False
        start = 0

        for i in range(len(mask)):
            if mask[i] and not in_region:
                start = i
                in_region = True
            elif not mask[i] and in_region:
                regions.append((start, i))
                in_region = False

        if in_region:
            regions.append((start, len(mask)))

        return regions

class RobustArtifactDetector:
    """Robust artifact detector for electrode detachment / clipping / movement.

    Key idea (vs SmartArtifactDetector): the END of an artifact is defined by
    RETURN TO BASELINE, not by amplitude. Uses a robust baseline (median) and a
    robust spread (MAD) so thresholds don't drift with the artifact fraction.

    Pipeline per file:
      1. Robust baseline = median(signal), spread = MAD/0.6745.
      2. Clip core: |v| >= saturation_rail_frac * max|v| (rail-independent),
         kept only if it lasts >= saturation_min_duration_ms.
      3. Detachment/movement core: |v - median| > movement_mad_factor * MAD,
         kept only if it lasts >= movement_min_duration_ms.
      4. Each core region is EXTENDED backward and forward until the signal
         returns to the baseline band (|v - median| < return_k_mad * MAD) and
         stays there for return_hold_ms (capped by return_max_extend_sec).
      5. Close artifacts (gap < artifact_merge_gap_ms) are merged.
      6. Optionally NaN-out the artifact windows (artifact_remove_from_signal).
    """

    def __init__(self, config: 'ScientificConfig'):
        self.config = config
        self.fs = config.fs

    def detect_artifacts(
        self,
        lfp_signal: np.ndarray,
        baseline_amplitude: float
    ) -> Tuple[np.ndarray, List[Dict]]:

        if not self.config.enable_artifact_detection:
            return lfp_signal, []

        v = lfp_signal
        finite = v[np.isfinite(v)]
        if len(finite) == 0:
            return lfp_signal.copy(), []

        # Robust baseline + spread
        base = float(np.median(finite))
        mad = float(np.median(np.abs(finite - base))) / self.config.mad_constant
        if mad <= 0:
            mad = float(np.std(finite)) if np.std(finite) > 0 else 1.0

        n = len(v)

        # --- 2. Clip core (rail-independent) ---
        clip_core = np.zeros(n, dtype=bool)
        if self.config.saturation_detection:
            amax = float(np.max(np.abs(finite)))
            if amax > 0:
                near_rail = np.abs(np.nan_to_num(v, nan=0.0)) >= self.config.saturation_rail_frac * amax
                d = np.abs(np.diff(v, prepend=v[0]))
                flat = np.nan_to_num(d, nan=np.inf) <= (0.05 * mad)
                clip_core = near_rail & flat
                clip_core = self._enforce_min_duration(
                    clip_core, self.config.saturation_min_duration_ms
                )

        # --- 3. Detachment / movement core (robust MAD threshold) ---
        move_core = np.zeros(n, dtype=bool)
        if self.config.movement_detection:
            dev = np.abs(np.nan_to_num(v, nan=base) - base)
            move_core = dev > (self.config.movement_mad_factor * mad)
            move_core = self._enforce_min_duration(
                move_core, self.config.movement_min_duration_ms
            )

        core = clip_core | move_core
        if not core.any():
            return v.copy(), []

        # --- 4. Extend each core to return-to-baseline ---
        core_regions = self._find_regions(core)
        extended = []
        for (s, e) in core_regions:
            s2 = self._extend_back(v, s, base, mad)
            e2 = self._extend_forward(v, e, base, mad)
            # remember whether this region contained a clip (for typing)
            has_clip = bool(clip_core[s:e].any())
            extended.append([s2, e2, has_clip])

        # --- 5. Merge close regions ---
        merged = self._merge_regions(extended)

        # --- 6. Build artifacts + optionally NaN-out ---
        clean = v.copy()
        artifacts = []
        for (s, e, has_clip) in merged:
            s = max(0, int(s))
            e = min(n, int(e))
            if e <= s:
                continue
            seg = v[s:e]
            seg_valid = seg[np.isfinite(seg)]
            peak_amp = float(np.max(np.abs(seg_valid))) if len(seg_valid) else 0.0
            artifacts.append({
                'start_sample': s,
                'end_sample': e,
                'start_sec': s / self.fs,
                'end_sec': e / self.fs,
                'duration_sec': (e - s) / self.fs,
                'type': 'saturation' if has_clip else 'movement',
                'amplitude': peak_amp
            })
            if self.config.artifact_remove_from_signal:
                clean[s:e] = np.nan

        return clean, artifacts

    def _enforce_min_duration(self, mask: np.ndarray, min_duration_ms: float) -> np.ndarray:
        """Keep only regions lasting >= min_duration_ms."""
        min_samples = int(min_duration_ms * self.fs / 1000)
        if min_samples <= 1:
            return mask
        out = np.zeros_like(mask)
        for (s, e) in self._find_regions(mask):
            if (e - s) >= min_samples:
                out[s:e] = True
        return out

    def _extend_forward(self, v: np.ndarray, e: int, base: float, mad: float) -> int:
        """Extend end forward until signal stays inside baseline band for hold_ms."""
        hold = int(self.config.return_hold_ms * self.fs / 1000)
        cap = int(self.config.return_max_extend_sec * self.fs)
        k = self.config.return_k_mad
        band = k * mad
        i = e
        held = 0
        limit = min(len(v), e + cap + hold)
        while i < limit:
            val = v[i]
            if np.isfinite(val) and abs(val - base) < band:
                held += 1
                if held >= hold:
                    return i  # closed once baseline is held long enough
            else:
                held = 0
            i += 1
        return min(i, len(v))

    def _extend_back(self, v: np.ndarray, s: int, base: float, mad: float) -> int:
        """Extend start backward until signal stays inside baseline band for hold_ms."""
        hold = int(self.config.return_hold_ms * self.fs / 1000)
        cap = int(self.config.return_max_extend_sec * self.fs)
        k = self.config.return_k_mad
        band = k * mad
        i = s
        held = 0
        limit = max(0, s - cap - hold)
        while i > limit:
            val = v[i]
            if np.isfinite(val) and abs(val - base) < band:
                held += 1
                if held >= hold:
                    return i
            else:
                held = 0
            i -= 1
        return max(i, 0)

    def _merge_regions(self, regions: List[list]) -> List[list]:
        """Merge regions closer than artifact_merge_gap_ms. regions: [start,end,has_clip]."""
        if len(regions) == 0:
            return []
        gap = int(self.config.artifact_merge_gap_ms * self.fs / 1000)
        regions = sorted(regions, key=lambda r: r[0])
        merged = [list(regions[0])]
        for s, e, clip in regions[1:]:
            if s - merged[-1][1] <= gap:
                merged[-1][1] = max(merged[-1][1], e)
                merged[-1][2] = merged[-1][2] or clip
            else:
                merged.append([s, e, clip])
        return merged

    def _find_regions(self, mask: np.ndarray) -> List[Tuple[int, int]]:
        """Find continuous True regions."""
        regions = []
        in_region = False
        start = 0
        for i in range(len(mask)):
            if mask[i] and not in_region:
                start = i
                in_region = True
            elif not mask[i] and in_region:
                regions.append((start, i))
                in_region = False
        if in_region:
            regions.append((start, len(mask)))
        return regions

class AdditionalArtifactDetector:
    """Local feature outliers and flat/repeated samples on ORIGINAL LFP.

    Feature bins are non-overlapping; their references slide over neighboring
    bins. Reference spread uses median-filtered absolute residuals (a robust
    two-stage approximation, not an exact pointwise rolling MAD).
    Existing Smart/Robust algorithms and thresholds are untouched.
    """

    def __init__(self, config: ScientificConfig):
        self.config = config
        self.fs = config.fs

    def detect_artifacts(self, lfp_signal: np.ndarray) -> List[Dict]:
        if not self.config.enable_artifact_detection:
            return []
        x = np.asarray(lfp_signal, dtype=float)
        if len(x) < 2:
            return []
        if not np.isfinite(x).all():
            raise ValueError("Additional artifact detection requires finite raw LFP")
        cfg = self.config
        artifacts = []
        robust_sd = float(np.median(np.abs(x - np.median(x))) / cfg.mad_constant)
        tiny = max(robust_sd * 1e-9, np.finfo(float).tiny)

        def append_regions(mask, kind, minimum_ms, edges=False):
            # An edge mask refers to diff(x): q True edges cover q+1 samples.
            minimum = max(1, int(np.ceil(minimum_ms * self.fs / 1000.0)))
            buffer_samples = max(0, int(cfg.artifact_buffer_sec * self.fs))
            merge_gap = max(0, int(cfg.artifact_merge_gap_ms * self.fs / 1000.0))
            detected = []
            for start, end in _true_regions(mask):
                core_start, core_end = int(start), int(end) + int(edges)
                if core_end - core_start < minimum:
                    continue
                start = max(0, core_start - buffer_samples)
                end = min(len(x), core_end + buffer_samples)
                item = {
                    'start_sample': start, 'end_sample': end,
                    'start_sec': start / self.fs, 'end_sec': end / self.fs,
                    'duration_sec': (end - start) / self.fs, 'type': kind,
                    'amplitude': float(np.max(np.abs(x[start:end]))),
                    'core_start_sample': core_start, 'core_end_sample': core_end,
                    'detector': 'additional',
                }
                # Adjacent derivative excursions can yield dozens of
                # overlapping padded intervals. Keep one interval/image per
                # merged episode of each type, without merging different types.
                if detected and start - detected[-1]['end_sample'] <= merge_gap:
                    previous = detected[-1]
                    previous['end_sample'] = max(previous['end_sample'], end)
                    previous['core_end_sample'] = max(previous['core_end_sample'], core_end)
                    previous['end_sec'] = previous['end_sample'] / self.fs
                    previous['duration_sec'] = (previous['end_sample'] - previous['start_sample']) / self.fs
                    previous['amplitude'] = max(previous['amplitude'], item['amplitude'])
                else:
                    detected.append(item)
            for item in detected:
                item['peak_amplitude'] = item['amplitude']
            artifacts.extend(detected)

        # Exact repeats and near-flat runs also detect low-amplitude dropout.
        delta = np.diff(x)
        if cfg.flatline_detection:
            tolerance = max(float(cfg.flatline_abs_tolerance),
                            float(cfg.flatline_relative_tolerance) * robust_sd)
            if tolerance < 0 or cfg.flatline_min_duration_ms <= 0:
                raise ValueError("Flatline tolerance must be nonnegative; duration positive")
            flat = np.abs(delta) <= tolerance
            # Bound the FULL range of each candidate. A slow monotonic ramp
            # with tiny adjacent differences is not a flatline.
            bounded = np.zeros(len(delta), dtype=bool)
            for start, end in _true_regions(flat):
                if np.ptp(x[start:end + 1]) <= 2 * tolerance:
                    bounded[start:end] = True
            if cfg.repeated_samples_detection:
                # Exact-repeat runs get their own type; do not duplicate
                # entirely exact flat runs under both labels.
                for start, end in _true_regions(bounded):
                    if np.all(delta[start:end] == 0):
                        bounded[start:end] = False
            append_regions(bounded, 'flatline', cfg.flatline_min_duration_ms, edges=True)
        if cfg.repeated_samples_detection:
            if cfg.repeated_samples_min_duration_ms <= 0:
                raise ValueError("Repeated-sample duration must be positive")
            append_regions(delta == 0, 'repeated_samples',
                           cfg.repeated_samples_min_duration_ms, edges=True)

        if not cfg.local_artifact_detection:
            return artifacts
        if (cfg.local_window_sec <= 0 or cfg.local_reference_sec <= 0 or
                cfg.local_min_duration_ms <= 0 or cfg.derivative_min_duration_ms <= 0 or
                cfg.local_min_ratio < 1 or
                min(cfg.local_mad_z, cfg.local_rms_z, cfg.local_derivative_z) <= 0):
            raise ValueError("Local detector windows, durations and z thresholds must be positive; ratio >= 1")
        from scipy.ndimage import median_filter
        width = max(2, int(round(cfg.local_window_sec * self.fs)))
        n_full = len(x) // width
        n_bins = int(np.ceil(len(x) / width))
        # Vectorize full bins, without making an entire padded signal copy.
        mad = np.empty(n_bins)
        rms = np.empty(n_bins)
        derivative_median = np.empty(n_bins)
        derivative_mad = np.empty(n_bins)
        if n_full:
            blocks = x[:n_full * width].reshape(n_full, width)
            centers = np.median(blocks, axis=1)
            mad[:n_full] = np.median(np.abs(blocks - centers[:, None]), axis=1) / cfg.mad_constant
            rms[:n_full] = np.sqrt(np.mean(blocks**2, axis=1))
            # prepend includes jumps at bin boundaries, avoiding blind spots.
            previous = np.r_[x[0], x[:n_full * width - 1]]
            differences = (x[:n_full * width] - previous).reshape(n_full, width)
            derivative_median[:n_full] = np.median(differences, axis=1)
            derivative_mad[:n_full] = np.median(
                np.abs(differences - derivative_median[:n_full, None]), axis=1
            ) / cfg.mad_constant
        if n_bins > n_full:
            segment = x[n_full * width:]
            mad[-1] = np.median(np.abs(segment - np.median(segment))) / cfg.mad_constant
            rms[-1] = np.sqrt(np.mean(segment**2))
            differences = np.diff(x[max(0, n_full * width - 1):])
            derivative_median[-1] = np.median(differences)
            derivative_mad[-1] = np.median(np.abs(differences - derivative_median[-1])) / cfg.mad_constant

        reference_bins = max(3, int(round(cfg.local_reference_sec * self.fs / width)))
        reference_bins = min(reference_bins, n_bins if n_bins % 2 else max(1, n_bins - 1))
        reference_bins += 1 - reference_bins % 2

        def expand(values):
            return np.repeat(values, width)[:len(x)]

        def feature_mask(values, z):
            center = median_filter(values, size=reference_bins, mode='reflect')
            spread = median_filter(np.abs(values - center), size=reference_bins,
                                   mode='reflect') / cfg.mad_constant
            threshold = np.maximum(center + z * np.maximum(spread, tiny),
                                   cfg.local_min_ratio * center)
            return expand(values > threshold)

        if cfg.local_mad_detection:
            append_regions(feature_mask(mad, cfg.local_mad_z), 'local_mad', cfg.local_min_duration_ms)
        if cfg.local_rms_detection:
            append_regions(feature_mask(rms, cfg.local_rms_z), 'local_rms', cfg.local_min_duration_ms)
        if cfg.local_derivative_detection:
            centers = median_filter(derivative_median, size=reference_bins, mode='reflect')
            scales = median_filter(derivative_mad, size=reference_bins, mode='reflect')
            derivative = np.r_[0.0, delta]
            core = np.abs(derivative - expand(centers)) > cfg.local_derivative_z * np.maximum(expand(scales), tiny)
            append_regions(core, 'derivative', cfg.derivative_min_duration_ms)
        return artifacts

class DischargeDetector:
    """Discharge detector - high rate + high amplitude"""

    def __init__(self, config: ScientificConfig):
        self.config = config
        self.fs = config.fs

    def detect_discharges(
        self,
        lfp_signal: np.ndarray,
        neo_signal: np.ndarray,
        spike_times: np.ndarray,
        spike_amplitudes: np.ndarray,
        baseline_amplitude: float
    ) -> List[Dict]:
        """
        Detect discharge periods based on:
        1. High sustained spike rate (>5 Hz)
        2. High amplitude spikes (>2× baseline)
        3. Elevated NEO
        4. Optional: spectral power in 4-20 Hz
        """

        if not self.config.enable_discharge_detection:
            return []

        if len(spike_times) < 10:
            return []

        if baseline_amplitude <= 0:
            baseline_amplitude = np.percentile(np.abs(spike_amplitudes), 50)

        # Step 1: Find high-rate periods
        rate_window = int(self.config.discharge_rate_window_sec * self.fs)

        high_rate_periods = []

        for i in range(0, len(lfp_signal), rate_window // 2):
            window_start = i
            window_end = min(i + rate_window, len(lfp_signal))

            # Count spikes in window
            spikes_in_window = np.sum(
                (spike_times >= window_start) & (spike_times < window_end)
            )

            spike_rate = spikes_in_window / (rate_window / self.fs)

            if spike_rate >= self.config.discharge_min_spike_rate_hz:
                # Check amplitude
                spike_mask = (spike_times >= window_start) & (spike_times < window_end)
                amplitudes_in_window = spike_amplitudes[spike_mask]

                if len(amplitudes_in_window) > 0:
                    mean_amp = np.mean(np.abs(amplitudes_in_window))

                    if mean_amp >= self.config.discharge_min_amplitude_factor * baseline_amplitude:
                        high_rate_periods.append((window_start, window_end, spike_rate, mean_amp))

        if len(high_rate_periods) == 0:
            return []

        # Step 2: Merge close periods
        merged_periods = self._merge_periods(high_rate_periods)

        # Step 3: Filter by duration and validate
        discharges = []
        min_samples = int(self.config.discharge_min_duration_sec * self.fs)

        for start, end, avg_rate, avg_amp in merged_periods:
            duration = end - start

            if duration < min_samples:
                continue

            # Validate with NEO
            neo_segment = neo_signal[start:end]
            valid_neo = neo_segment[~np.isnan(neo_segment)]

            if len(valid_neo) == 0:
                continue

            neo_threshold = self.config.discharge_neo_threshold_factor * np.median(neo_signal)
            elevated_neo_ratio = np.sum(valid_neo > neo_threshold) / len(valid_neo)

            if elevated_neo_ratio < 0.3:  # At least 30% elevated
                continue

            # Optional: spectral check
            spectral_valid = True
            dominant_freq = 0
            spectral_power = 0

            if self.config.discharge_check_spectral:
                segment = lfp_signal[start:end]
                valid_segment = segment[~np.isnan(segment)]

                if len(valid_segment) >= 512:
                    try:
                        freqs, psd = signal.welch(
                            valid_segment,
                            fs=self.fs,
                            nperseg=min(1024, len(valid_segment))
                        )

                        band_mask = (freqs >= self.config.discharge_min_freq_hz) & \
                                   (freqs <= self.config.discharge_max_freq_hz)

                        if band_mask.any():
                            band_power = np.sum(psd[band_mask])
                            total_power = np.sum(psd)

                            spectral_power = band_power / total_power if total_power > 0 else 0
                            spectral_valid = spectral_power >= self.config.discharge_min_spectral_power

                            if band_mask.any():
                                dominant_freq = freqs[band_mask][np.argmax(psd[band_mask])]
                    except:
                        pass

            if not spectral_valid:
                continue

            # Count spikes
            spikes_in_discharge = np.sum((spike_times >= start) & (spike_times < end))

            discharges.append({
                'start_sample': start,
                'end_sample': end,
                'start_sec': start / self.fs,
                'end_sec': end / self.fs,
                'duration_sec': duration / self.fs,
                'n_spikes': spikes_in_discharge,
                'spike_rate_hz': avg_rate,
                'mean_amplitude': avg_amp,
                'max_amplitude': np.max(np.abs(lfp_signal[start:end][~np.isnan(lfp_signal[start:end])])),
                'dominant_freq_hz': dominant_freq,
                'spectral_power_ratio': spectral_power,
                'elevated_neo_ratio': elevated_neo_ratio
            })

        return discharges

    def _merge_periods(self, periods: List[Tuple]) -> List[Tuple]:
        """Merge close periods"""

        if len(periods) == 0:
            return []

        # Sort by start time
        periods = sorted(periods, key=lambda x: x[0])

        max_gap = int(self.config.discharge_max_gap_sec * self.fs)

        merged = []
        current_start, current_end, rates, amps = periods[0][0], periods[0][1], [periods[0][2]], [periods[0][3]]

        for i in range(1, len(periods)):
            next_start, next_end, next_rate, next_amp = periods[i]

            if next_start - current_end <= max_gap:
                # Merge
                current_end = next_end
                rates.append(next_rate)
                amps.append(next_amp)
            else:
                # Save current
                merged.append((current_start, current_end, np.mean(rates), np.mean(amps)))
                current_start, current_end, rates, amps = next_start, next_end, [next_rate], [next_amp]

        # Save last
        merged.append((current_start, current_end, np.mean(rates), np.mean(amps)))

        return merged

class LegacyNEODetector:
    """Scientific NEO detector with correct thresholds"""

    def __init__(self, config: ScientificConfig):
        self.config = config
        self.fs = config.fs
        self.C = config.C

        self.min_spike_samples = int(config.min_spike_duration_ms * self.fs / 1000)
        self.max_spike_samples = int(config.max_spike_duration_ms * self.fs / 1000)

    def preprocess_signal(self, lfp_signal: np.ndarray) -> np.ndarray:
        """Preprocessing"""

        # Filter separate valid stretches; never feed NaNs into filtfilt or
        # join opposite sides of an excluded interval. The finite-only path
        # below is identical to v9. Very short stretches retain v9's fallback.
        if not np.all(np.isfinite(lfp_signal)):
            processed = np.full(lfp_signal.shape, np.nan, dtype=np.float64)
            for start, end in _true_regions(np.isfinite(lfp_signal)):
                processed[start:end] = self.preprocess_signal(lfp_signal[start:end])
            return processed

        processed = lfp_signal.copy()

        # Remove outliers
        if self.config.remove_outliers:
            sigma = np.std(processed)
            median = np.median(processed)
            outliers = np.abs(processed - median) > self.config.outlier_sigma_threshold * sigma

            if np.any(outliers):
                processed[outliers] = median

        # Bandpass
        if self.config.apply_bandpass_filter:
            nyquist = self.fs / 2
            low = self.config.bandpass_low_hz / nyquist
            high = self.config.bandpass_high_hz / nyquist

            if 0 < low < high < 1:
                try:
                    b, a = signal.butter(4, [low, high], btype='band')
                    processed = signal.filtfilt(b, a, processed)
                except:
                    pass

        return processed

    def calculate_neo(self, signal_array: np.ndarray) -> np.ndarray:
        """NEO calculation"""

        if not np.all(np.isfinite(signal_array)):
            neo_signal = np.full(signal_array.shape, np.nan, dtype=np.float64)
            for start, end in _true_regions(np.isfinite(signal_array)):
                neo_signal[start:end] = self.calculate_neo(signal_array[start:end])
            return neo_signal
        if len(signal_array) < 2:
            return np.zeros_like(signal_array, dtype=np.float64)

        neo_signal = np.zeros_like(signal_array, dtype=np.float64)
        neo_signal[1:-1] = (
            signal_array[1:-1]**2 -
            signal_array[2:] * signal_array[:-2]
        )
        neo_signal[0] = neo_signal[1]
        neo_signal[-1] = neo_signal[-2]

        neo_signal = np.maximum(neo_signal, 0)

        return neo_signal

    def apply_iir_filter_binary(
        self,
        signal_array: np.ndarray,
        G1: int,
        G2: int,
        S: int
    ) -> np.ndarray:
        """IIR filter"""

        filtered = np.zeros_like(signal_array, dtype=np.float64)
        filtered[0] = signal_array[0]

        for i in range(1, len(signal_array)):
            filtered[i] = (
                (G1 * signal_array[i-1]) / (2**S) +
                (G2 * filtered[i-1]) / (2**S)
            )

        return filtered

    def apply_iir_filter_fast(
        self,
        signal_array: np.ndarray,
        G1: int,
        G2: int,
        S: int
    ) -> np.ndarray:
        """FAST IIR filter using scipy.signal.lfilter (5-10x faster!)

        Converts custom IIR to standard form and uses scipy implementation.
        Formula: y[n] = (G1*x[n-1] + G2*y[n-1]) / 2^S
        """
        from scipy import signal as sp_signal

        divisor = 2 ** S

        # Convert to standard IIR coefficients
        # b = numerator coefficients (feed-forward)
        # a = denominator coefficients (feedback)
        b = np.array([0.0, G1 / divisor])
        a = np.array([1.0, -G2 / divisor])

        # Apply filter
        filtered = sp_signal.lfilter(b, a, signal_array)

        return filtered

    def apply_iir_filter(
        self,
        signal_array: np.ndarray,
        G1: int,
        G2: int,
        S: int
    ) -> np.ndarray:
        """Smart IIR filter selector - chooses fast or safe version"""
        if not np.all(np.isfinite(signal_array)):
            filtered = np.full(signal_array.shape, np.nan, dtype=np.float64)
            for start, end in _true_regions(np.isfinite(signal_array)):
                filtered[start:end] = self.apply_iir_filter(
                    signal_array[start:end], G1, G2, S
                )
            return filtered
        if self.config.use_fast_iir:
            try:
                return self.apply_iir_filter_fast(signal_array, G1, G2, S)
            except Exception as e:
                # Fallback to safe version if scipy fails
                print(f"   ⚠️  Fast IIR failed ({e}), using safe version")
                return self.apply_iir_filter_binary(signal_array, G1, G2, S)
        else:
            return self.apply_iir_filter_binary(signal_array, G1, G2, S)

    def estimate_sigma_n_mad(self, signal_array: np.ndarray) -> float:
        """MAD-based sigma"""

        valid = signal_array[~np.isnan(signal_array)]

        if len(valid) == 0:
            return 0.0

        mad = np.median(np.abs(valid - np.median(valid)))
        sigma_n = mad / self.config.mad_constant

        if sigma_n <= 0:
            sigma_n = np.std(valid)

        return sigma_n

    def estimate_omega_rms(self, signal_array: np.ndarray) -> float:
        """Omega RMS"""

        valid = signal_array[~np.isnan(signal_array)]

        if len(valid) == 0:
            return 1e-6

        # Count only adjacent valid samples: compressing NaNs would invent
        # a zero crossing between opposite sides of an artifact.
        pair_valid = np.isfinite(signal_array[:-1]) & np.isfinite(signal_array[1:])
        sign_changes = np.diff(np.sign(signal_array))
        zero_crossings = np.where(pair_valid & (sign_changes != 0))[0]

        n_z = len(zero_crossings)
        N_z = len(valid)

        if n_z == 0:
            return 1e-6

        omega_rms = (n_z / (2 * N_z)) * np.pi
        return omega_rms

    def calculate_ant_threshold(
        self,
        neo_signal: np.ndarray,
        filtered_signal: np.ndarray,
        original_signal: np.ndarray,
        lfp_domain_signal: Optional[np.ndarray] = None,
        verbose: bool = False
    ) -> float:
        """ANT threshold: Th = C * sigma_n^2 * Omega_rms^2

        UNITS (important):
          NEO is in V^2. For the formula to be dimensionally consistent,
          sigma_n must be the noise SD of the LFP-domain signal (V), so that
          sigma_n^2 is V^2. Estimating sigma_n from the NEO-domain signal
          (output of IIR filter 2) yields V^2, hence sigma_n^2 = V^4 — about
          12 orders of magnitude too small — which drives the formula below
          the percentile floor and makes C completely inert.

          config.ant_sigma_from_lfp = True  -> correct, C is effective
          config.ant_sigma_from_lfp = False -> legacy behaviour (reproduces
                                               earlier runs, where C had no effect)
        """

        valid_neo = neo_signal[~np.isnan(neo_signal)]
        valid_filtered = filtered_signal[~np.isnan(filtered_signal)]
        valid_original = original_signal[~np.isnan(original_signal)]

        if len(valid_neo) == 0 or len(valid_filtered) == 0:
            return 0.0

        # --- sigma_n ---
        if getattr(self.config, 'ant_sigma_from_lfp', True):
            src = lfp_domain_signal if lfp_domain_signal is not None else original_signal
            src = src[~np.isnan(src)]
            if len(src) == 0:
                src = valid_original
            sigma_n = self.estimate_sigma_n_mad(src)
        else:
            sigma_n = self.estimate_sigma_n_mad(valid_filtered)  # legacy (unit-inconsistent)

        omega_rms = self.estimate_omega_rms(valid_original)

        threshold = self.C * (sigma_n ** 2) * (omega_rms ** 2)
        formula_value = threshold

        # Safety checks
        if threshold <= 0 or not np.isfinite(threshold):
            threshold = np.percentile(valid_neo, 95)

        # Optional percentile floor.
        # WARNING: when the floor binds, the threshold no longer depends on C,
        # so any C tuning becomes meaningless. We report this explicitly.
        self.last_threshold_floor_active = False
        if getattr(self.config, 'ant_use_threshold_floor', True):
            floor_pct = getattr(self.config, 'ant_threshold_floor_percentile', 85.0)
            min_threshold = np.percentile(valid_neo, floor_pct)
            if threshold < min_threshold:
                self.last_threshold_floor_active = True
                # Printed unconditionally: while the floor binds, the threshold
                # does not depend on C at all, so any C tuning is meaningless.
                print(f"      ⚠️  ANT floor ACTIVE: formula={formula_value:.3e} < "
                      f"{floor_pct:.0f}th pct={min_threshold:.3e}")
                print(f"          -> threshold is pinned to the floor, C has NO effect. "
                      f"Set config.ant_use_threshold_floor = False")
                threshold = min_threshold

        self.last_formula_threshold = formula_value
        return threshold

    def calculate_baseline_amplitude(
        self,
        lfp_signal: np.ndarray,
        spike_times: Optional[np.ndarray] = None
    ) -> float:
        """Baseline calculation"""

        valid_signal = lfp_signal[~np.isnan(lfp_signal)]

        if len(valid_signal) == 0:
            return 0.0

        window_samples = int(self.config.baseline_window_sec * self.fs)
        analysis_samples = int(self.config.baseline_analysis_sec * self.fs)

        if len(valid_signal) < analysis_samples:
            baseline_amp = np.percentile(np.abs(valid_signal), self.config.baseline_percentile)
        elif spike_times is None or len(spike_times) == 0:
            baseline_amp = np.percentile(np.abs(valid_signal[:analysis_samples]), self.config.baseline_percentile)
        else:
            baseline_segment = self._find_spike_free_window(
                lfp_signal, spike_times, window_samples, analysis_samples
            )

            if len(baseline_segment) == 0:
                baseline_amp = np.percentile(np.abs(valid_signal), self.config.baseline_percentile)
            else:
                baseline_amp = np.percentile(np.abs(baseline_segment), self.config.baseline_percentile)

        if baseline_amp <= 0:
            baseline_amp = np.std(valid_signal) if len(valid_signal) > 0 else 1.0

        return baseline_amp

    def _find_spike_free_window(
        self,
        lfp_signal: np.ndarray,
        spike_times: np.ndarray,
        window_samples: int,
        analysis_samples: int
    ) -> np.ndarray:
        """Find spike-free window"""

        best_start = 0
        min_spikes = np.inf

        step = max(window_samples // 4, 1)

        for start in range(0, len(lfp_signal) - window_samples, step):
            end = start + window_samples
            spikes_count = np.sum((spike_times >= start) & (spike_times < end))

            if spikes_count == 0:
                margin = (window_samples - analysis_samples) // 2
                segment = lfp_signal[start + margin : end - margin]
                return segment[~np.isnan(segment)]

            if spikes_count < min_spikes:
                min_spikes = spikes_count
                best_start = start

        margin = (window_samples - analysis_samples) // 2
        segment = lfp_signal[best_start + margin : best_start + window_samples - margin]
        return segment[~np.isnan(segment)]

    def detect_spikes(
        self,
        lfp_signal: np.ndarray,
        auto_tune_C: bool = False,
        verbose: bool = True
    ) -> Dict:
        """Scientific spike detection"""

        if verbose:
            print(f"   🔍 Detecting spikes: {len(lfp_signal)/self.fs:.1f} sec")
            print(f"      Using C={self.C}, min_duration={self.config.min_spike_duration_ms}ms")

        # Preprocessing
        lfp_processed = self.preprocess_signal(lfp_signal)

        # NEO
        neo_signal = self.calculate_neo(lfp_processed)

        # IIR filters (uses fast version if config.use_fast_iir=True)
        filtered_1 = self.apply_iir_filter(
            lfp_processed,
            self.config.alpha_filter1_G1,
            self.config.alpha_filter1_G2,
            self.config.alpha_filter1_S
        )

        signal_detrended = lfp_processed - filtered_1

        neo_filtered_2 = self.apply_iir_filter(
            neo_signal,
            self.config.alpha_filter2_G1,
            self.config.alpha_filter2_G2,
            self.config.alpha_filter2_S
        )

        neo_smoothed = self.apply_iir_filter(
            neo_signal,
            self.config.alpha_filter3_G1,
            self.config.alpha_filter3_G2,
            self.config.alpha_filter3_S
        )

        # Threshold - use ANT formula!
        threshold_scalar = self.calculate_ant_threshold(
            neo_signal, neo_filtered_2, lfp_processed,
            lfp_domain_signal=signal_detrended, verbose=verbose
        )

        if verbose:
            print(f"      ANT threshold: {threshold_scalar:.2e}")

        # Detect
        spike_candidates = self._detect_threshold_crossings(
            neo_smoothed, threshold_scalar, lfp_processed
        )

        if verbose:
            print(f"      Found {len(spike_candidates)} candidates")

        # Merge
        if self.config.merge_close_spikes and len(spike_candidates) > 1:
            spike_candidates = self._merge_close_spikes(spike_candidates)
            if verbose:
                print(f"      After merging: {len(spike_candidates)}")

        # Baseline filtering
        if len(spike_candidates) > 0:
            spike_times_initial = np.array([s['time'] for s in spike_candidates])
            baseline_amp = self.calculate_baseline_amplitude(lfp_processed, spike_times_initial)

            if verbose:
                print(f"      Baseline: {baseline_amp:.4f} mV")

            spike_candidates_filtered = [
                s for s in spike_candidates
                if np.abs(s['amplitude']) >= self.config.min_spike_amplitude_baseline * baseline_amp
            ]

            if verbose:
                print(f"      After amplitude filter: {len(spike_candidates_filtered)}")

            # Apply refractory period (NEW! Prevents double detection)
            if self.config.refractory_period_ms > 0 and len(spike_candidates_filtered) > 0:
                spike_candidates_filtered = self._apply_refractory_period(spike_candidates_filtered)
                if verbose:
                    print(f"      After refractory period ({self.config.refractory_period_ms}ms): {len(spike_candidates_filtered)}")
        else:
            baseline_amp = self.calculate_baseline_amplitude(lfp_processed, None)
            spike_candidates_filtered = []

        # Results
        spike_times = np.array([s['time'] for s in spike_candidates_filtered])
        spike_amplitudes = np.array([s['amplitude'] for s in spike_candidates_filtered])
        spike_durations = np.array([s['duration'] for s in spike_candidates_filtered])

        if verbose and len(spike_times) > 0:
            spike_rate = len(spike_times) / (len(lfp_signal) / self.fs)
            print(f"      ✓ FINAL: {len(spike_times)} spikes ({spike_rate:.2f} Hz)")

        return {
            'spike_times': spike_times,
            'spike_amplitudes': spike_amplitudes,
            'spike_durations': spike_durations,
            'threshold': threshold_scalar,
            'baseline_amplitude': baseline_amp,
            'C': self.C,
            'neo_signal': neo_signal,
            'neo_smoothed': neo_smoothed,
            'detrended_signal': signal_detrended,
            'preprocessed_signal': lfp_processed
        }

    def _detect_threshold_crossings(
        self,
        neo_smoothed: np.ndarray,
        threshold: float,
        lfp_signal: np.ndarray
    ) -> list:
        """Detect crossings"""

        above_threshold = neo_smoothed > threshold
        spike_candidates = []

        i = 0
        while i < len(above_threshold):
            if above_threshold[i]:
                start = i

                while i < len(above_threshold) and above_threshold[i]:
                    i += 1
                end = i

                duration = end - start

                # CRITICAL: NEO crossings are SHORT!
                if self.min_spike_samples <= duration <= self.max_spike_samples:
                    # Skip if NaN
                    if np.any(np.isnan(lfp_signal[start:end])):
                        continue

                    peak_idx = start + np.argmax(np.abs(lfp_signal[start:end]))
                    peak_amp = lfp_signal[peak_idx]

                    spike_candidates.append({
                        'time': peak_idx,
                        'amplitude': peak_amp,
                        'duration': duration,
                        'start': start,
                        'end': end
                    })

            i += 1

        return spike_candidates

    def _merge_close_spikes(self, spike_candidates: List[Dict]) -> List[Dict]:
        """Merge close spikes"""

        if len(spike_candidates) < 2:
            return spike_candidates

        merge_window = int(self.config.merge_window_ms * self.fs / 1000)

        merged = []
        skip_next = set()

        for i, spike in enumerate(spike_candidates):
            if i in skip_next:
                continue

            if i + 1 < len(spike_candidates):
                next_spike = spike_candidates[i + 1]
                distance = next_spike['time'] - spike['time']

                if distance < merge_window:
                    if np.abs(next_spike['amplitude']) > np.abs(spike['amplitude']):
                        merged.append(next_spike)
                    else:
                        merged.append(spike)

                    skip_next.add(i + 1)
                    continue

            merged.append(spike)

        return merged

    def _apply_refractory_period(self, spike_candidates: List[Dict]) -> List[Dict]:
        """Apply refractory period to prevent multiple detections on same spike

        After each spike, ignore all detections within refractory_period_ms.
        This prevents detecting multiple peaks within one wide spike.
        """
        if len(spike_candidates) == 0:
            return spike_candidates

        if self.config.refractory_period_ms <= 0:
            return spike_candidates  # Disabled

        refractory_samples = int(self.config.refractory_period_ms * self.fs / 1000)

        # Sort by time
        sorted_spikes = sorted(spike_candidates, key=lambda s: s['time'])

        filtered = []
        last_spike_time = -refractory_samples  # Allow first spike

        for spike in sorted_spikes:
            # Check if enough time passed since last spike
            if spike['time'] - last_spike_time >= refractory_samples:
                filtered.append(spike)
                last_spike_time = spike['time']
            # else: skip this spike (within refractory period)

        return filtered

class SpikeMetricsCalculator:
    """Metrics calculator"""

    @staticmethod
    def calculate_all_metrics(
        spike_times: np.ndarray,
        spike_amplitudes: np.ndarray,
        lfp_signal: np.ndarray,
        fs: int,
        baseline_amplitude: float,
        config: ScientificConfig
    ) -> Dict:
        """Calculate metrics"""

        duration_sec = len(lfp_signal) / fs

        metrics = {
            'n_spikes': len(spike_times),
            'spike_rate_hz': len(spike_times) / duration_sec if duration_sec > 0 else 0,
            'duration_sec': duration_sec,
            'baseline_amplitude': baseline_amplitude
        }

        if len(spike_times) < 2:
            return metrics

        # ISI
        isi = np.diff(spike_times) / fs * 1000
        metrics.update({
            'isi_mean_ms': np.mean(isi),
            'isi_median_ms': np.median(isi),
            'isi_std_ms': np.std(isi),
            'isi_cv': np.std(isi) / np.mean(isi) if np.mean(isi) > 0 else 0,
            'isi_min_ms': np.min(isi),
            'isi_max_ms': np.max(isi)
        })

        # Amplitude
        metrics.update({
            'amplitude_mean': np.mean(np.abs(spike_amplitudes)),
            'amplitude_std': np.std(spike_amplitudes),
            'amplitude_min': np.min(np.abs(spike_amplitudes)),
            'amplitude_max': np.max(np.abs(spike_amplitudes)),
            'amplitude_snr': np.mean(np.abs(spike_amplitudes)) / baseline_amplitude if baseline_amplitude > 0 else 0
        })

        # Bursts
        burst_metrics = SpikeMetricsCalculator._calculate_burst_metrics(
            spike_times, fs, config
        )
        metrics.update(burst_metrics)

        return metrics

    @staticmethod
    def _calculate_burst_metrics(
        spike_times: np.ndarray,
        fs: int,
        config: ScientificConfig
    ) -> Dict:
        """Burst metrics"""

        if len(spike_times) < 3:
            return {
                'n_bursts': 0,
                'burst_rate_hz': 0,
                'mean_burst_size': 0,
                'mean_interburst_interval_ms': 0
            }

        isi = np.diff(spike_times) / fs * 1000
        max_isi = config.max_isi_for_burst_ms
        min_spikes = config.min_spikes_in_burst

        in_burst = isi <= max_isi

        bursts = []
        current_burst = [0]

        for i in range(len(in_burst)):
            if in_burst[i]:
                current_burst.append(i + 1)
            else:
                if len(current_burst) >= min_spikes:
                    bursts.append(current_burst)
                current_burst = [i + 1]

        if len(current_burst) >= min_spikes:
            bursts.append(current_burst)

        if len(bursts) == 0:
            return {
                'n_bursts': 0,
                'burst_rate_hz': 0,
                'mean_burst_size': 0,
                'mean_interburst_interval_ms': 0
            }

        duration_sec = spike_times[-1] / fs
        burst_sizes = [len(b) for b in bursts]

        if len(bursts) > 1:
            interburst_intervals = []
            for i in range(len(bursts) - 1):
                end_current = spike_times[bursts[i][-1]]
                start_next = spike_times[bursts[i+1][0]]
                interburst_intervals.append((start_next - end_current) / fs * 1000)

            mean_ibi = np.mean(interburst_intervals)
        else:
            mean_ibi = 0

        return {
            'n_bursts': len(bursts),
            'burst_rate_hz': len(bursts) / duration_sec if duration_sec > 0 else 0,
            'mean_burst_size': np.mean(burst_sizes),
            'mean_interburst_interval_ms': mean_ibi
        }

    @staticmethod
    def calculate_drift_metrics(detrended_signal: np.ndarray, fs: int) -> Dict:
        """Drift metrics"""

        valid_signal = detrended_signal[~np.isnan(detrended_signal)]

        if len(valid_signal) == 0:
            return {
                'lf_power_ratio': 0,
                'signal_std': 0,
                'signal_mean': 0
            }

        try:
            freqs, psd = signal.welch(valid_signal, fs=fs, nperseg=min(len(valid_signal), 2048))

            lf_power = np.sum(psd[freqs < 1])
            total_power = np.sum(psd)

            lf_ratio = lf_power / total_power if total_power > 0 else 0
        except:
            lf_ratio = 0

        return {
            'lf_power_ratio': lf_ratio,
            'signal_std': np.std(valid_signal),
            'signal_mean': np.mean(valid_signal)
        }

class QuantitativeEEGMetrics:
    """Spike-independent quantitative EEG/LFP read-outs (for publication).

    These are the standard descriptive measures used in the IHKA / rodent-EEG
    literature and are computed directly from the signal, WITHOUT relying on
    spike detection. They therefore provide an independent line of evidence
    next to the NEO+ANT spike/event counts:

      * coastline (line-length): sum(|x[n] - x[n-1]|), an aggregate of
        amplitude and frequency. Reported normalised per second so files of
        different length are comparable.
      * band power: absolute and relative power in the conventional rodent
        bands (delta 1-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-80 Hz),
        via Welch PSD.
      * RMS amplitude.

    Both can be computed for the whole file and in fixed epochs (e.g. hourly),
    which is what you want for correlating with HPD/h.
    """

    # Conventional rodent EEG bands
    BANDS = {
        'delta': (1.0, 4.0),
        'theta': (4.0, 8.0),
        'alpha': (8.0, 13.0),
        'beta': (13.0, 30.0),
        'gamma': (30.0, 80.0),
    }

    @staticmethod
    def coastline(signal_array: np.ndarray, fs: int) -> Dict:
        """Coastline / line-length, normalised per second.

        NaN samples (e.g. removed artifacts) are excluded, and the value is
        normalised by the amount of VALID signal so artifact removal does not
        artificially deflate the measure.
        """
        x = np.asarray(signal_array, dtype=np.float64)
        finite = np.isfinite(x)
        n_valid = int(np.sum(finite))

        if n_valid < 2:
            return {'coastline_total': 0.0, 'coastline_per_sec': 0.0,
                    'valid_duration_sec': 0.0}

        d = np.abs(np.diff(x))
        # only count steps where BOTH samples are valid
        pair_valid = finite[:-1] & finite[1:]
        total = float(np.sum(d[pair_valid]))
        valid_sec = n_valid / fs

        return {
            'coastline_total': total,
            'coastline_per_sec': total / valid_sec if valid_sec > 0 else 0.0,
            'valid_duration_sec': valid_sec
        }

    @staticmethod
    def band_power(signal_array: np.ndarray, fs: int) -> Dict:
        """Absolute and relative band power via Welch PSD (NaN-safe)."""
        x = np.asarray(signal_array, dtype=np.float64)
        x = x[np.isfinite(x)]

        out = {}
        if len(x) < fs:  # need at least ~1 s
            for b in QuantitativeEEGMetrics.BANDS:
                out[f'power_{b}'] = 0.0
                out[f'relpower_{b}'] = 0.0
            out['rms_amplitude'] = 0.0
            return out

        try:
            nperseg = int(min(len(x), 4 * fs))
            freqs, psd = signal.welch(x, fs=fs, nperseg=nperseg)
            total = float(np.sum(psd))

            for b, (lo, hi) in QuantitativeEEGMetrics.BANDS.items():
                m = (freqs >= lo) & (freqs < hi)
                p = float(np.sum(psd[m])) if m.any() else 0.0
                out[f'power_{b}'] = p
                out[f'relpower_{b}'] = (p / total) if total > 0 else 0.0
        except Exception:
            for b in QuantitativeEEGMetrics.BANDS:
                out[f'power_{b}'] = 0.0
                out[f'relpower_{b}'] = 0.0

        out['rms_amplitude'] = float(np.sqrt(np.mean(x ** 2)))
        return out

    @staticmethod
    def calculate_all(signal_array: np.ndarray, fs: int) -> Dict:
        """Whole-file coastline + band power."""
        m = {}
        m.update(QuantitativeEEGMetrics.coastline(signal_array, fs))
        m.update(QuantitativeEEGMetrics.band_power(signal_array, fs))
        return m

    @staticmethod
    def calculate_by_epoch(
        signal_array: np.ndarray,
        fs: int,
        epoch_sec: float = 3600.0
    ) -> pd.DataFrame:
        """Coastline + band power in fixed epochs (default: hourly).

        Returns one row per epoch. Use this to correlate quantitative
        read-outs with event rates (e.g. HPD/h) over time.
        """
        n = len(signal_array)
        step = int(epoch_sec * fs)
        if step <= 0 or n == 0:
            return pd.DataFrame()

        rows = []
        for i, start in enumerate(range(0, n, step)):
            end = min(start + step, n)
            seg = signal_array[start:end]
            row = {
                'epoch_index': i,
                'start_sec': start / fs,
                'end_sec': end / fs,
                'epoch_duration_sec': (end - start) / fs,
            }
            row.update(QuantitativeEEGMetrics.coastline(seg, fs))
            row.update(QuantitativeEEGMetrics.band_power(seg, fs))
            rows.append(row)

        return pd.DataFrame(rows)


# ------------------------- v12 configuration -------------------------
RETIRED_SETTINGS = {'C_range','auto_tune_target_rate_hz','channel_index',
    'min_spike_duration_ms','max_spike_duration_ms','baseline_analysis_sec',
    'adaptive_window_sec','percentile_for_threshold','use_fast_iir','fast_artifact_detection',
    'alpha_filter2_G1','alpha_filter2_G2','alpha_filter2_S','ant_threshold_floor_percentile',
    'hpd_continuous_window_sec','hpd_min_spikes_in_window','remove_outliers','outlier_sigma_threshold'}

EVENT_ATTRIBUTES = {'Spike Train': 'spike_train_criteria', 'HVSW': 'hvsw_criteria',
                    'sHPD': 'shpd_criteria', 'iHPD': 'ihpd_criteria'}

class ScientificConfig(LegacyScientificConfig):
    """Independent settings per instance; construct with a profile, then override.

    All *_sec values are seconds; *_ms are milliseconds; *_uv are microvolts.
    Interevent interval is the maximum gap for merging same-type candidate groups.
    max_interspike_gap_sec independently defines a within-group gap.
    """
    def __init__(self, profile='hippocampal_lfp', **overrides):
        for name in dir(LegacyScientificConfig):
            if not name.startswith('_') and not callable(getattr(LegacyScientificConfig, name)):
                setattr(self, name, copy.deepcopy(getattr(LegacyScientificConfig, name)))
        if profile not in ('hippocampal_lfp', 'scalp_eeg_human', 'surface_eeg_rodent'):
            raise ValueError(f'Unknown profile: {profile}')
        self.profile = profile
        self.target_fs = None  # preserve native sampling; optional explicit resampling
        self.channels = None   # None: EEG channels; legacy channel_index still supported
        self.reference = 'as_recorded'  # as_recorded / average / named / bipolar
        self.reference_channels = []
        self.bipolar_pairs = []  # [{'anode':'Fp1','cathode':'F3','name':'Fp1-F3'}]
        self.bad_channels = []
        self.auto_bad_channels = True
        self.bad_channel_max_artifact_fraction = 0.8
        self.bad_channel_max_flat_fraction = 0.5
        self.minimum_average_reference_channels = 3
        self.mains_frequency_hz = 50.0  # set None to disable; use 60 where appropriate
        self.notch_harmonics = 1
        self.notch_q = 30.0
        self.iir_reference_fs = 1000.0
        self.remove_outliers = False  # preserve true transients; artifacts are masked explicitly
        self.baseline_window_sec = 60.0
        self.baseline_update_sec = 5.0
        self.baseline_initial_search_sec = 300.0
        self.baseline_initial_target_sec = 60.0
        self.baseline_min_clean_sec = 30.0
        self.baseline_quality_epoch_sec = 2.0
        self.baseline_quality_z = 6.0
        self.baseline_percentile = 90.0
        self.baseline_exclude_candidate_sec = 0.25
        self.baseline_smoothing_alpha = 0.25
        self.baseline_max_update_ratio = 2.0
        self.baseline_max_hold_sec = 300.0
        self.filter_guard_sec = 0.5
        self.state_change_ratio = 2.0
        self.ant_sigma_from_lfp = True
        self.ant_use_threshold_floor = False
        self.use_adaptive_threshold = False
        self.C = 26.0  # kept from v11; tune on annotated data, independently per profile
        self.neo_min_crossing_ms = 3.0
        self.neo_max_crossing_ms = 200.0
        self.morphology_enabled = True
        self.morphology_context_sec = 0.5
        self.morphology_peak_search_ms = 40.0
        self.morphology_slowwave_start_ms = 50.0
        self.morphology_slowwave_end_ms = 300.0
        self.morphology_filter_enabled = False
        self.waveform_min_width_ms = 20.0
        self.waveform_max_width_ms = 200.0
        self.event_classification_enabled = True
        self.event_priority = ['iHPD', 'sHPD', 'HVSW', 'Spike Train']
        self.event_overlap_policy = 'priority'  # priority / all
        self.spatial_merge_window_ms = 50.0
        self.qc_epoch_sec = 2.0
        self.electrode_jump_uv = 150.0
        self.electrode_step_uv = 200.0
        self.electrode_step_window_sec = 0.1
        self.emg_detection = True
        self.emg_band_hz = [70.0, 120.0]
        self.emg_power_ratio = 0.6
        self.emg_rms_z = 6.0
        self.eog_channels = []
        self.ecg_channels = []
        self.eog_veto = True
        self.ecg_veto = True
        self.eog_peak_z = 8.0
        self.ecg_peak_z = 8.0
        self.ecg_min_peaks = 5
        self.ecg_min_correlated_fraction = 0.5
        self.eog_buffer_sec = 0.3
        self.ecg_buffer_sec = 0.08
        self.aux_correlation_min = 0.65
        self.aux_min_peak_distance_sec = 0.25
        self.max_event_images_per_type = 50
        self.review_random_seed = 42
        self.review_sample_count = 20
        self.review_window_sec = 10.0
        self.qeeg_bands = copy.deepcopy(QuantitativeEEGMetrics.BANDS)
        self.hpd_continuous_window_sec = 5.0
        self.hpd_min_spikes_in_window = 25
        for name in ('shpd_criteria', 'ihpd_criteria'):
            getattr(self, name).require_hpd_window = True
        if profile == 'hippocampal_lfp':
            self.channels = [self.channel_index]
            self.bandpass_low_hz, self.bandpass_high_hz = 2.0, 200.0
        else:
            self.bandpass_low_hz = 0.5
            self.bandpass_high_hz = 70.0 if profile == 'scalp_eeg_human' else 100.0
            # Rodent Table-1 labels remain available but are not applied to human EEG by default.
            self.event_classification_enabled = profile != 'scalp_eeg_human'
            self.refractory_period_ms = 100.0 if profile == 'scalp_eeg_human' else 50.0
            self.merge_window_ms = 50.0
            self.movement_detection = False  # large physiological slow waves are not automatically motion
            self.electrode_jump_uv = 100.0 if profile == 'scalp_eeg_human' else 150.0
        self.update(overrides)

    def update(self, values):
        for name, value in values.items():
            if name in RETIRED_SETTINGS:
                raise ValueError(f'{name} is a legacy setting; use v12 NEO/event/background settings (see README)')
            if not hasattr(self, name):
                raise ValueError(f'Unknown setting: {name}')
            if isinstance(getattr(self, name), EventTypeCriteria) and isinstance(value, dict):
                allowed = {f.name for f in fields(EventTypeCriteria)}
                if set(value) - allowed:
                    raise ValueError(f'Unknown {name} fields: {set(value)-allowed}')
                for key, val in value.items():
                    setattr(getattr(self, name), key, val)
            else:
                setattr(self, name, copy.deepcopy(value))
        return self

    def to_dict(self):
        return {name: asdict(val) if isinstance(val, EventTypeCriteria) else val
                for name, val in vars(self).items() if not name.startswith('_') and name not in RETIRED_SETTINGS}

    def validate(self):
        positive = ['C','baseline_window_sec','baseline_update_sec',
                    'baseline_initial_search_sec','baseline_initial_target_sec',
                    'baseline_min_clean_sec','baseline_quality_epoch_sec','qc_epoch_sec',
                    'neo_min_crossing_ms','neo_max_crossing_ms','iir_reference_fs',
                    'baseline_max_hold_sec','review_window_sec','emg_rms_z']
        for key in positive:
            if not np.isfinite(getattr(self,key)) or getattr(self,key) <= 0:
                raise ValueError(f'{key} must be finite and > 0')
        if self.target_fs is not None and self.target_fs <= 0:
            raise ValueError('target_fs must be None or > 0')
        if not 0 < self.baseline_percentile < 100:
            raise ValueError('baseline_percentile must be between 0 and 100')
        if self.baseline_min_clean_sec > min(self.baseline_window_sec,self.baseline_initial_target_sec):
            raise ValueError('baseline_min_clean_sec exceeds baseline window or initial target')
        if self.neo_min_crossing_ms > self.neo_max_crossing_ms:
            raise ValueError('NEO duration limits are reversed')
        if not 0 < self.baseline_smoothing_alpha <= 1:
            raise ValueError('baseline_smoothing_alpha must be in (0,1]')
        if self.baseline_max_update_ratio < 1 or self.state_change_ratio <= 1:
            raise ValueError('Update ratio must be >=1 and state-change ratio >1')
        if self.morphology_filter_enabled and not self.morphology_enabled:
            raise ValueError('Morphology filtering requires morphology_enabled')
        if self.use_adaptive_threshold or self.ant_use_threshold_floor or not self.ant_sigma_from_lfp:
            raise ValueError('v12 uses local ANT; legacy percentile/floor/unit-inconsistent modes are unsupported')
        if self.reference not in ('as_recorded','average','named','bipolar'):
            raise ValueError('Unknown reference')
        if self.event_overlap_policy not in ('priority','all'):
            raise ValueError('Unknown overlap policy')
        if set(self.event_priority) != set(EVENT_ATTRIBUTES) or len(self.event_priority)!=4:
            raise ValueError('event_priority must contain each event type exactly once')
        if not 0 <= self.aux_correlation_min <= 1:
            raise ValueError('aux_correlation_min must be in [0,1]')
        if self.waveform_min_width_ms > self.waveform_max_width_ms:
            raise ValueError('Waveform width limits are reversed')
        for key in ('filter_guard_sec','artifact_buffer_sec','baseline_exclude_candidate_sec',
                    'refractory_period_ms','merge_window_ms','spatial_merge_window_ms'):
            if getattr(self,key)<0:
                raise ValueError(f'{key} must be non-negative')
        for key in ('review_sample_count','max_event_images_per_type','notch_harmonics'):
            value=getattr(self,key)
            if not isinstance(value,int) or value<0: raise ValueError(f'{key} must be a non-negative integer')
        for key in ('bad_channel_max_artifact_fraction','bad_channel_max_flat_fraction',
                    'ecg_min_correlated_fraction','emg_power_ratio'):
            if not 0<=getattr(self,key)<=1: raise ValueError(f'{key} must be in [0,1]')
        if self.ecg_min_peaks<1 or self.minimum_average_reference_channels<2:
            raise ValueError('Invalid ECG minimum peaks or average-reference channel count')
        if self.notch_q<=0 or (self.mains_frequency_hz is not None and self.mains_frequency_hz<=0):
            raise ValueError('Notch Q and enabled mains frequency must be positive')
        if self.qeeg_epoch_sec<=0 or self.min_spike_amplitude_baseline<=0:
            raise ValueError('QEEG epoch and amplitude factor must be positive')
        if not 0<self.morphology_slowwave_start_ms<self.morphology_slowwave_end_ms or self.morphology_context_sec<=0:
            raise ValueError('Invalid morphology context or afterwave window')
        for name in EVENT_ATTRIBUTES.values():
            c = getattr(self,name)
            required=(c.baseline_amplitude_factor,c.spike_frequency_hz,c.min_duration_sec,
                      c.interevent_interval_sec,c.max_interspike_gap_sec,c.hpd_window_sec)
            if not np.isfinite(required).all() or (c.max_duration_sec is not None and not np.isfinite(c.max_duration_sec)):
                raise ValueError(f'Event criteria must be finite: {name}')
            if not isinstance(c.min_spikes,int) or not isinstance(c.hpd_min_spikes,int):
                raise ValueError(f'Spike counts must be integers: {name}')
            if (c.baseline_amplitude_factor <= 0 or c.spike_frequency_hz <= 0 or
                c.min_duration_sec < 0 or c.min_spikes < 2 or
                c.max_interspike_gap_sec <= 0 or c.interevent_interval_sec < 0 or
                (c.max_duration_sec is not None and c.max_duration_sec < c.min_duration_sec) or
                c.hpd_window_sec <= 0 or c.hpd_min_spikes < 1 or
                c.amplitude_statistic not in ('mean','median','all')):
                raise ValueError(f'Invalid event criteria: {name}')
        return self


def robust_sigma(x):
    x = np.asarray(x); x = x[np.isfinite(x)]
    if not len(x): return np.nan
    return float(np.median(np.abs(x-np.median(x)))/0.67448975)


def finite_filter(x, fs, low=None, high=None, notch=None, q=30.0, guard_sec=0):
    """Filter independent contiguous stretches. Short stretches are unknown, never silently unfiltered."""
    y = np.full(len(x), np.nan)
    sos = signal.butter(4,[low,high],btype='bandpass',fs=fs,output='sos') if low is not None else None
    ba = signal.iirnotch(notch,q,fs=fs) if notch is not None else None
    guard = int(round(guard_sec*fs))
    for s,e in _true_regions(np.isfinite(x)):
        if e-s <= max(32,2*guard+1): continue
        try:
            seg = x[s:e].copy()
            if sos is not None: seg = signal.sosfiltfilt(sos,seg)
            if ba is not None: seg = signal.filtfilt(*ba,seg)
        except ValueError:
            continue
        y[s:e] = seg
        if guard:
            y[s:s+guard] = np.nan; y[e-guard:e] = np.nan
    return y


def interval_artifact(start,end,fs,kind,x=None,source_channel=''):
    start,end=int(start),int(end)
    z = np.asarray([]) if x is None else np.asarray(x[start:end])
    z=z[np.isfinite(z)]
    return dict(start_sample=start,end_sample=end,start_sec=start/fs,end_sec=end/fs,
                duration_sec=(end-start)/fs,type=kind,
                peak_amplitude=float(np.max(np.abs(z))) if len(z) else np.nan,
                source_channel=source_channel)


def detect_channel_artifacts(x, config):
    fs=config.fs
    if not config.enable_artifact_detection:
        return [interval_artifact(s,e,fs,'nonfinite',x) for s,e in _true_regions(~np.isfinite(x))]
    # Retain v11 artifact detectors and independent switches.
    detector = RobustArtifactDetector(config) if config.use_improved_artifacts else SmartArtifactDetector(config)
    finite=x[np.isfinite(x)]
    baseline=np.percentile(np.abs(finite-np.median(finite)),90) if len(finite) else 0.0
    safe=np.nan_to_num(x,nan=float(np.median(finite)) if len(finite) else 0.0,posinf=0,neginf=0)
    _,arts=detector.detect_artifacts(safe,baseline)
    arts.extend(AdditionalArtifactDetector(config).detect_artifacts(safe))
    # Explicit electrode single-sample jumps and persistent median steps.
    if config.electrode_jump_uv is not None:
        jumps=np.flatnonzero(np.abs(np.diff(safe))>config.electrode_jump_uv*1e-6)+1
        pad=max(1,int(config.artifact_buffer_sec*fs))
        mask=np.zeros(len(x),bool)
        for j in jumps: mask[max(0,j-pad):min(len(x),j+pad+1)]=True
        arts += [interval_artifact(s,e,fs,'electrode_jump',x) for s,e in _true_regions(mask)]
    w=max(2,int(config.electrode_step_window_sec*fs))
    if config.electrode_step_uv is not None and len(x)>2*w:
        stepmask=np.zeros(len(x),bool)
        for j in range(w,len(x)-w,w):
            if abs(np.median(safe[j:j+w])-np.median(safe[j-w:j]))>config.electrode_step_uv*1e-6:
                p=int(config.artifact_buffer_sec*fs)
                stepmask[max(0,j-w-p):min(len(x),j+w+p)]=True
        arts += [interval_artifact(s,e,fs,'electrode_step',x) for s,e in _true_regions(stepmask)]
    # EMG flag needs BOTH sustained high-frequency fraction and unusually high HF RMS.
    epoch=max(2,int(config.qc_epoch_sec*fs)); records=[]
    hi=min(config.emg_band_hz[1],fs*0.45)
    lo=config.emg_band_hz[0]
    if config.emg_detection and hi>lo and fs>2*lo:
        for s in range(0,len(x),epoch):
            seg=x[s:s+epoch]
            if len(seg)<fs or not np.isfinite(seg).all(): continue
            f,p=signal.welch(seg-np.median(seg),fs=fs,nperseg=min(len(seg),int(fs)))
            total=np.sum(p[(f>=1)&(f<=hi)])
            hf=np.sum(p[(f>=lo)&(f<=hi)])
            records.append((s,min(s+epoch,len(x)),float(hf/total) if total>0 else 0,float(np.sqrt(hf))))
        if records:
            vals=np.array([r[3] for r in records]); med=np.median(vals); spread=robust_sigma(vals)
            cutoff=med+config.emg_rms_z*max(spread,med*0.05,np.finfo(float).eps)
            for s,e,ratio,rms in records:
                if ratio>config.emg_power_ratio and rms>cutoff:
                    arts.append(interval_artifact(s,e,fs,'emg_suspected',x))
    arts += [interval_artifact(s,e,fs,'nonfinite',x) for s,e in _true_regions(~np.isfinite(x))]
    return arts


class LocalBackground:
    """Offline centered-window estimator; artifacts and candidate neighborhoods never estimate background.

    Knots, not full-record traces, are retained. Zero crossings count only original
    adjacent valid pairs. Held estimates expire; they cannot hide missing background.
    """
    def __init__(self,config): self.config=config

    def estimate(self,x,valid,candidates=None):
        c=self.config; fs=c.fs; n=len(x)
        good=np.asarray(valid,bool).copy() & np.isfinite(x)
        for p in [] if candidates is None else candidates:
            r=int(round(c.baseline_exclude_candidate_sec*fs))
            good[max(0,int(p)-r):min(n,int(p)+r+1)]=False
        # Reject unusually high/low amplitude 2-s epochs relative to a LOCAL 60-s reference.
        size=max(2,int(c.baseline_quality_epoch_sec*fs)); epochs=[]
        for s in range(0,n,size):
            e=min(n,s+size); z=x[s:e][good[s:e]]
            value=robust_sigma(z) if len(z)>=max(2,(e-s)//2) else np.nan
            epochs.append((s,e,value))
        v=np.array([r[2] for r in epochs]); local_bins=max(3,int(c.baseline_window_sec/c.baseline_quality_epoch_sec))
        for i,(s,e,val) in enumerate(epochs):
            a=max(0,i-local_bins//2); b=min(len(v),i+local_bins//2+1)
            ref=v[a:b]; ref=ref[np.isfinite(ref)&(ref>0)]
            if not len(ref) or not np.isfinite(val) or val<=0:
                good[s:e]=False; continue
            med=np.median(ref); spread=max(robust_sigma(ref),med*0.1)
            if val>med+c.baseline_quality_z*spread or val<med*0.1:
                good[s:e]=False
        minimum=max(2,int(math.ceil(c.baseline_min_clean_sec*fs)))
        target=int(c.baseline_initial_target_sec*fs)
        limit=min(n,int(c.baseline_initial_search_sec*fs))
        selected=np.flatnonzero(good[:limit])[:target]
        extended=False
        if len(selected)<minimum:
            selected=np.flatnonzero(good)[:target]; extended=True
        seedmask=np.zeros(n,bool); seedmask[selected]=True
        seed=self._stats(x,seedmask,0,n) if len(selected)>=minimum else None
        self.initial_info=dict(clean_sec=len(selected)/fs,search_extended=extended,
                               first_sec=float(selected[0]/fs) if len(selected) else None,
                               last_sec=float(selected[-1]/fs) if len(selected) else None,
                               status='ok' if seed is not None else 'insufficient_background')
        hop=max(1,int(c.baseline_update_sec*fs)); half=int(c.baseline_window_sec*fs/2)
        anchors=list(range(0,n,hop))
        if n and anchors[-1]!=n-1: anchors.append(n-1)
        rows=[]; previous=seed; last_fresh=0 if seed is not None else None
        for p in anchors:
            s=max(0,p-half); e=min(n,p+half)
            count=int(good[s:e].sum()); fresh=self._stats(x,good,s,e) if count>=minimum else None
            state=False; ratio=np.nan
            if fresh is not None:
                if previous is not None:
                    ratio=fresh['sigma']/previous['sigma']
                    state=ratio>c.state_change_ratio or ratio<1/c.state_change_ratio
                    if not state:
                        alpha=c.baseline_smoothing_alpha
                        for key in ('sigma','omega','amplitude'):
                            bounded=np.clip(fresh[key],previous[key]/c.baseline_max_update_ratio,
                                            previous[key]*c.baseline_max_update_ratio)
                            fresh[key]=(1-alpha)*previous[key]+alpha*bounded
                previous=fresh; last_fresh=p; status='state_change' if state else 'updated'
            elif previous is not None and (last_fresh is not None and (p-last_fresh)/fs<=c.baseline_max_hold_sec):
                status='held'
            else:
                status='unavailable'
            available=previous is not None and status!='unavailable'
            vals=previous if available else dict(sigma=np.nan,omega=np.nan,amplitude=np.nan)
            threshold=c.C*vals['sigma']**2*vals['omega']**2 if available else np.inf
            rows.append(dict(time_sample=p,time_sec=p/fs,window_start_sec=s/fs,window_end_sec=e/fs,
                             clean_sec=count/fs,clean_fraction=count/max(1,e-s),status=status,
                             state_change=state,state_amplitude_ratio=ratio,
                             sigma_v=vals['sigma'],omega_rad_sample=vals['omega'],
                             amplitude_v=vals['amplitude'],threshold_v2=threshold,
                             held_age_sec=(p-last_fresh)/fs if last_fresh is not None else np.nan))
        self.table=pd.DataFrame(rows)
        self.good_mask=good
        return self.table

    def _stats(self,x,good,s,e):
        mask=good[s:e]; z=x[s:e][mask]
        sigma=robust_sigma(z)
        if not np.isfinite(sigma) or sigma<=np.finfo(float).tiny: return None
        center=np.median(z); centered=z-center
        amp=float(np.percentile(np.abs(centered),self.config.baseline_percentile))
        pair=mask[:-1]&mask[1:]
        a=x[s:e]-center
        crossings=np.count_nonzero(pair & (np.signbit(a[:-1])!=np.signbit(a[1:])))
        if not pair.any(): return None
        omega=float(np.pi*crossings/(2*np.count_nonzero(pair)))
        if omega<=0 or amp<=0: return None
        return dict(sigma=float(sigma),omega=omega,amplitude=amp)

    def values_at(self,indices,column):
        # Piecewise-constant estimates: no interpolation through an unavailable interval.
        t=self.table
        if t.empty: return np.full(np.asarray(indices).shape,np.inf if column=='threshold_v2' else np.nan)
        pos=np.searchsorted(t.time_sample.to_numpy(),indices,side='right')-1
        return t[column].to_numpy()[np.clip(pos,0,len(t)-1)]


def measure_morphology(x,p,config):
    """Descriptive FWHM, half-height slopes and opposite-polarity afterwave.
    FWHM is not the clinical total spike duration. No shape score is a diagnosis.
    """
    fs=config.fs; radius=max(2,int(config.morphology_context_sec*fs))
    left,right=max(0,p-radius),min(len(x),p+radius+1)
    seg=x[left:right]
    empty=dict(waveform_fwhm_ms=np.nan,rise_half_ms=np.nan,fall_half_ms=np.nan,
               asymmetry_ratio=np.nan,rise_slope_uv_ms=np.nan,fall_slope_uv_ms=np.nan,
               afterwave_opposite_uv=np.nan,morphology_status='incomplete')
    if p<=0 or p>=len(x)-1 or len(seg)<5 or not np.isfinite(x[p]): return empty
    side=np.r_[x[left:max(left,p-int(0.08*fs))],x[min(right,p+int(0.08*fs)):right]]
    side=side[np.isfinite(side)]
    if not len(side): return empty
    base=float(np.median(side)); a=float(x[p]-base)
    if a==0: return empty
    z=(seg-base)*np.sign(a)
    j=p-left; half=abs(a)/2; l=j; r=j
    while l>0 and np.isfinite(z[l-1]) and z[l-1]>half: l-=1
    while r<len(z)-1 and np.isfinite(z[r+1]) and z[r+1]>half: r+=1
    if l==0 or r==len(z)-1 or not np.isfinite(z[l-1]) or not np.isfinite(z[r+1]): return empty
    # Linear interpolation of the half-height crossings.
    lc=(l-1)+(half-z[l-1])/(z[l]-z[l-1])
    rc=r+(z[r]-half)/(z[r]-z[r+1])
    rise=(j-lc)*1000/fs; fall=(rc-j)*1000/fs
    s=p+int(config.morphology_slowwave_start_ms*fs/1000)
    e=min(len(x),p+int(config.morphology_slowwave_end_ms*fs/1000))
    tail=x[s:e]; tail=tail[np.isfinite(tail)]
    after=max(0,float(np.max(-(tail-base)*np.sign(a)))*1e6) if len(tail) else np.nan
    return dict(waveform_fwhm_ms=rise+fall,rise_half_ms=rise,fall_half_ms=fall,
                asymmetry_ratio=rise/fall if fall>0 else np.nan,
                rise_slope_uv_ms=abs(a)*1e6/(2*rise) if rise>0 else np.nan,
                fall_slope_uv_ms=abs(a)*1e6/(2*fall) if fall>0 else np.nan,
                afterwave_opposite_uv=after,morphology_status='ok')


class ScientificNEODetector(LegacyNEODetector):
    def __init__(self,config):
        config.validate(); super().__init__(config)
        self.min_spike_samples=max(1,int(math.ceil(config.neo_min_crossing_ms*self.fs/1000)))
        self.max_spike_samples=max(1,int(math.floor(config.neo_max_crossing_ms*self.fs/1000)))

    def preprocess_signal(self,x):
        c=self.config; fs=self.fs
        if c.apply_bandpass_filter and not 0<c.bandpass_low_hz<c.bandpass_high_hz<fs/2:
            raise ValueError(f'Bandpass {c.bandpass_low_hz}-{c.bandpass_high_hz} Hz invalid for fs={fs}; explicitly lower high cutoff or resample')
        y=np.asarray(x,float).copy()
        if c.apply_bandpass_filter:
            y=finite_filter(y,fs,c.bandpass_low_hz,c.bandpass_high_hz,guard_sec=0)
        if c.mains_frequency_hz is not None:
            for h in range(1,c.notch_harmonics+1):
                freq=c.mains_frequency_hz*h
                if 0<freq<fs/2: y=finite_filter(y,fs,notch=freq,q=c.notch_q)
        guard=int(c.filter_guard_sec*fs)
        for s,e in _true_regions(np.isfinite(y)):
            if guard:
                y[s:min(e,s+guard)]=np.nan; y[max(s,e-guard):e]=np.nan
        return y

    def apply_iir_filter(self,x,G1,G2,S):
        pole=G2/(2.0**S)
        if not 0<=pole<1: raise ValueError('IIR pole must be in [0,1)')
        new_pole=pole**(self.config.iir_reference_fs/self.fs)
        gain=G1/(2.0**S-G2); b=gain*(1-new_pole)
        y=np.full(len(x),np.nan)
        for s,e in _true_regions(np.isfinite(x)):
            initial=signal.lfilter_zi([b],[1,-new_pole])*x[s] if new_pole>0 else np.array([0.0])
            if new_pole>0: y[s:e]=signal.lfilter([b],[1,-new_pole],x[s:e],zi=initial)[0]
            else: y[s:e]=b*x[s:e]
        return y

    def detect_spikes(self,lfp_signal,auto_tune_C=False,verbose=True,artifact_mask=None):
        if auto_tune_C:
            raise ValueError('Rate-targeted C tuning is disabled. Choose C on independently annotated recordings.')
        c=self.config; x=np.asarray(lfp_signal,float)
        artifact_mask=np.zeros(len(x),bool) if artifact_mask is None else np.asarray(artifact_mask,bool)
        analysis=x.copy()
        if c.remove_artifact_spikes: analysis[artifact_mask]=np.nan
        processed=self.preprocess_signal(analysis)
        drift=self.apply_iir_filter(processed,c.alpha_filter1_G1,c.alpha_filter1_G2,c.alpha_filter1_S)
        detrended=processed-drift
        neo=self.calculate_neo(detrended)
        smoothed=self.apply_iir_filter(neo,c.alpha_filter3_G1,c.alpha_filter3_G2,c.alpha_filter3_S)
        valid=~artifact_mask & np.isfinite(detrended)
        background=LocalBackground(c); background.estimate(detrended,valid)
        initial=self._find_candidates(smoothed,detrended,background)
        # Only amplitude-qualified preliminary candidates exclude their surroundings.
        # Raw NEO crossings alone can be numerous in normal rhythmic EEG.
        initial=[r for r in initial if abs(r['amplitude']) >= c.min_spike_amplitude_baseline *
                 background.values_at(np.array([r['time']]),'amplitude_v')[0]]
        if c.merge_close_spikes: initial=self._merge_close_spikes(initial)
        initial=self._apply_refractory_period(initial)
        background.estimate(detrended,valid,[r['time'] for r in initial])
        candidates=self._find_candidates(smoothed,detrended,background)
        for item in candidates:
            p=item['time']; amp_bg=background.values_at(np.array([p]),'amplitude_v')[0]
            item['baseline_v']=amp_bg
            item['threshold_v2']=background.values_at(np.array([p]),'threshold_v2')[0]
            item['amplitude_ratio']=abs(item['amplitude'])/amp_bg if amp_bg>0 else np.nan
        candidates=[s for s in candidates if s['amplitude_ratio']>=c.min_spike_amplitude_baseline]
        if c.merge_close_spikes: candidates=self._merge_close_spikes(candidates)
        candidates=self._apply_refractory_period(candidates)
        rows=[]
        for s in candidates:
            p=int(s['time'])
            if c.remove_artifact_spikes and artifact_mask[p]: continue
            morphology=measure_morphology(processed,p,c) if c.morphology_enabled else {'morphology_status':'disabled'}
            if c.morphology_filter_enabled:
                width=morphology.get('waveform_fwhm_ms',np.nan)
                if not c.waveform_min_width_ms<=width<=c.waveform_max_width_ms: continue
            rows.append(dict(time_samples=p,time_sec=p/self.fs,amplitude=s['amplitude'],
                             amplitude_uv=s['amplitude']*1e6,baseline_uv=s['baseline_v']*1e6,
                             amplitude_ratio=s['amplitude_ratio'],threshold_v2=s['threshold_v2'],
                             duration_samples=s['duration'],neo_crossing_ms=s['duration']*1000/self.fs,
                             crossing_start_sample=s['start'],crossing_end_sample=s['end'],
                             artifact_associated=bool(artifact_mask[p]),**morphology))
        columns=['time_samples','time_sec','amplitude','amplitude_uv','baseline_uv','amplitude_ratio',
                 'threshold_v2','duration_samples','neo_crossing_ms','crossing_start_sample',
                 'crossing_end_sample','artifact_associated','waveform_fwhm_ms','rise_half_ms',
                 'fall_half_ms','asymmetry_ratio','rise_slope_uv_ms','fall_slope_uv_ms',
                 'afterwave_opposite_uv','morphology_status']
        spikes=pd.DataFrame(rows).reindex(columns=columns)
        for key in ('time_samples','duration_samples','crossing_start_sample','crossing_end_sample'):
            spikes[key]=spikes[key].astype('int64')
        table=background.table
        amps_valid=table.amplitude_v.dropna()
        medamp=float(amps_valid.median()) if len(amps_valid) else np.nan
        goodthr=table.threshold_v2.to_numpy(); goodthr=goodthr[np.isfinite(goodthr)]
        scalar=float(np.median(goodthr)) if len(goodthr) else np.inf
        if verbose:
            print(f'  {len(spikes)} candidates retained; baseline={medamp*1e6:.3g} uV; background: {table.status.value_counts().to_dict()}')
        return dict(spike_times=spikes.time_samples.to_numpy(),spike_amplitudes=spikes.amplitude.to_numpy(),
                    spike_durations=spikes.duration_samples.to_numpy(),threshold=scalar,
                    baseline_amplitude=medamp,C=self.C,neo_signal=neo,neo_smoothed=smoothed,
                    detrended_signal=detrended,preprocessed_signal=processed,spikes_df=spikes,
                    background=background,baseline_df=table,initial_background=background.initial_info,
                    valid_detection_mask=np.isfinite(detrended)&np.isfinite(smoothed)&
                        (np.isfinite(background.values_at(np.arange(len(x)),'threshold_v2')))&
                        (~artifact_mask if c.remove_artifact_spikes else True))

    def _find_candidates(self,neo,x,background):
        above=np.zeros(len(x),bool)
        table=background.table
        for i,row in table.iterrows():
            s=int(row.time_sample)
            e=int(table.iloc[i+1].time_sample) if i+1<len(table) else len(x)
            above[s:e]=neo[s:e]>row.threshold_v2
        result=[]; search=int(self.config.morphology_peak_search_ms*self.fs/1000)
        for s,e in _true_regions(above):
            if not self.min_spike_samples<=e-s<=self.max_spike_samples: continue
            if not np.isfinite(x[s:e]).all(): continue
            p=s+int(np.argmax(np.abs(x[s:e])))
            # Refine only within the SAME finite stretch, so no peak can jump across a gap.
            a=max(0,p-search); b=min(len(x),p+search+1)
            if np.isfinite(x[a:b]).all(): p=a+int(np.argmax(np.abs(x[a:b])))
            result.append(dict(time=p,amplitude=float(x[p]),duration=e-s,start=s,end=e))
        return result


class EventClassifier:
    """Per-type grouping, local amplitude ratios, HPD checks, deterministic overlap policy."""
    def __init__(self,config): self.config=config; self.fs=config.fs

    def detect_events(self,spike_times,spike_amplitudes,baseline_amplitude,signal_duration_sec,
                      amplitude_ratios=None,barrier_mask=None):
        c=self.config
        columns=['event_type','start_time_sec','end_time_sec','duration_sec','n_spikes',
                 'avg_frequency_hz','mean_amplitude','max_amplitude','mean_amplitude_ratio',
                 'start_sample','end_sample','is_hpd','spike_times','spike_amplitudes']
        if not c.event_classification_enabled or len(spike_times)<2: return pd.DataFrame(columns=columns)
        times=np.asarray(spike_times,dtype=int); amps=np.asarray(spike_amplitudes,float)
        ratios=np.abs(amps)/baseline_amplitude if amplitude_ratios is None else np.asarray(amplitude_ratios,float)
        order=np.argsort(times); times=times[order]; amps=amps[order]; ratios=ratios[order]
        barrier=np.zeros(int(math.ceil(signal_duration_sec*self.fs)),bool) if barrier_mask is None else np.asarray(barrier_mask,bool)
        prefix=np.r_[0,np.cumsum(barrier,dtype=np.int64)]
        def blocked(a,b):
            a=max(0,min(int(a),len(barrier))); b=max(a,min(int(b)+1,len(barrier)))
            return prefix[b]>prefix[a]
        proposals=[]
        for label in c.event_priority:
            rule=getattr(c,EVENT_ATTRIBUTES[label])
            if not rule.enabled: continue
            # Keep all detected spikes for mean/median criteria; 'all' preselects qualifying spikes.
            eligible=np.flatnonzero(np.isfinite(ratios)&(ratios>=rule.baseline_amplitude_factor if rule.amplitude_statistic=='all' else True))
            groups=[]; group=[]
            for idx in eligible:
                if len(barrier) and barrier[min(len(barrier)-1,times[idx])]: continue
                if group and ((times[idx]-times[group[-1]])/self.fs>=rule.max_interspike_gap_sec or blocked(times[group[-1]],times[idx])):
                    groups.append(group); group=[]
                group.append(int(idx))
            if group: groups.append(group)
            # Merge groups BEFORE duration validation. Never merge across artifacts/unavailable intervals.
            if c.enable_event_merging:
                merged=[]
                for group in groups:
                    gap=(times[group[0]]-times[merged[-1][-1]])/self.fs if merged else np.inf
                    allowed=min(c.event_merge_max_gap_sec,rule.interevent_interval_sec)
                    if merged and gap<allowed and not blocked(times[merged[-1][-1]],times[group[0]]): merged[-1]+=group
                    else: merged.append(group)
                groups=merged
            for ids in groups:
                if len(ids)<rule.min_spikes: continue
                t=times[ids]; a=amps[ids]; r=ratios[ids]
                dur=(t[-1]-t[0])/self.fs
                if dur<=0 or dur<rule.min_duration_sec or (rule.max_duration_sec is not None and dur>rule.max_duration_sec): continue
                freq=len(ids)/dur
                statistic=np.mean(r) if rule.amplitude_statistic=='mean' else np.median(r) if rule.amplitude_statistic=='median' else np.min(r)
                if freq<rule.spike_frequency_hz or statistic<rule.baseline_amplitude_factor: continue
                is_hpd=self._hpd(t,r,rule) if rule.require_hpd_window else False
                if rule.require_hpd_window and not is_hpd: continue
                proposals.append(dict(event_type=label,start_time_sec=t[0]/self.fs,end_time_sec=t[-1]/self.fs,
                    duration_sec=dur,n_spikes=len(ids),avg_frequency_hz=freq,mean_amplitude=float(np.mean(np.abs(a))),
                    max_amplitude=float(np.max(np.abs(a))),mean_amplitude_ratio=float(np.mean(r)),
                    start_sample=int(t[0]),end_sample=int(t[-1]),is_hpd=is_hpd,spike_times=t,spike_amplitudes=a))
        chosen=[]
        for event in proposals:
            if c.event_overlap_policy=='priority' and any(event['start_sample']<=old['end_sample'] and event['end_sample']>=old['start_sample'] for old in chosen): continue
            chosen.append(event)
        return pd.DataFrame(chosen,columns=columns).sort_values('start_time_sec').reset_index(drop=True)

    def _hpd(self,times,ratios,rule):
        window=int(round(rule.hpd_window_sec*self.fs))
        if len(times)<rule.hpd_min_spikes or times[-1]-times[0]<window: return False
        eligible=(ratios>=rule.baseline_amplitude_factor).astype(int); cumulative=np.r_[0,np.cumsum(eligible)]
        # Require a complete window within the event; final partial windows cannot qualify.
        starts=np.unique(np.r_[times[times<=times[-1]-window],times[-1]-window])
        for start in starts:
            a=np.searchsorted(times,start,side='left'); b=np.searchsorted(times,start+window,side='left')
            if cumulative[b]-cumulative[a]>=rule.hpd_min_spikes: return True
        return False


def resolve_channel_names(selection,names):
    result=[]
    for item in selection:
        if isinstance(item,int):
            if not 0<=item<len(names): raise ValueError(f'Channel index {item} out of bounds')
            name=names[item]
        else:
            name=str(item)
            if name not in names: raise ValueError(f'Channel not found: {name}; available: {names}')
        if name not in result: result.append(name)
    return result


def load_recording(edf_path,config):
    raw=mne.io.read_raw_edf(str(edf_path),preload=True,verbose='ERROR')
    native_fs=float(raw.info['sfreq'])
    if config.target_fs is not None and not np.isclose(native_fs,config.target_fs):
        raw.resample(config.target_fs,verbose='ERROR')  # antialiasing; preserve time axis
    fs=float(raw.info['sfreq']); names=list(raw.ch_names); kinds=raw.get_channel_types()
    eog=resolve_channel_names(config.eog_channels,names) if config.eog_channels else [n for n,k in zip(names,kinds) if k=='eog' or 'EOG' in n.upper()]
    ecg=resolve_channel_names(config.ecg_channels,names) if config.ecg_channels else [n for n,k in zip(names,kinds) if k=='ecg' or any(s in n.upper() for s in ('ECG','EKG'))]
    auxiliary=set(eog+ecg)
    selected=resolve_channel_names(config.channels,names) if config.channels is not None else [n for n,k in zip(names,kinds) if k=='eeg' and n not in auxiliary and not any(s in n.upper() for s in ('EMG','STATUS','TRIGGER'))]
    if not selected: raise ValueError('No EEG channels selected; specify config.channels explicitly')
    # MNE EDF get_data returns calibrated physical volts. No guessed gain or amplitude rescaling.
    data={n:raw.get_data(picks=[n])[0] for n in names}
    info=dict(source_fs_hz=native_fs,analysis_fs_hz=fs,channel_names=names,
              selected_channels=selected,eog_channels=eog,ecg_channels=ecg,
              reference=config.reference,voltage_unit='V',annotations=raw.annotations.to_data_frame().astype(str).to_dict('records'))
    raw.close()
    return data,fs,selected,info


def prepare_channels(data,selected,config,info):
    c=config; fs=c.fs; names=list(data); n=len(next(iter(data.values())))
    manual=set(resolve_channel_names(c.bad_channels,names))
    required=set(selected)
    if c.reference=='named':
        if not c.reference_channels: raise ValueError('Named reference requires reference_channels')
        required.update(resolve_channel_names(c.reference_channels,names))
    if c.reference=='bipolar':
        if not c.bipolar_pairs: raise ValueError('Bipolar reference requires bipolar_pairs')
        for pair in c.bipolar_pairs:
            resolve_channel_names([pair['anode'],pair['cathode']],names)
            required.update([pair['anode'],pair['cathode']])
    artifacts={}; masks={}; rows=[]; bad=set(manual)
    for name in sorted(required):
        arts=detect_channel_artifacts(data[name],c)
        for a in arts: a['source_channel']=name
        mask=build_artifact_mask(n,arts)
        flat=build_artifact_mask(n,[a for a in arts if a['type'] in ('flatline','repeated_samples')])
        fraction=float(mask.mean()) if n else 1.0
        flat_fraction=float(flat.mean()) if n else 1.0
        automatic=c.auto_bad_channels and (fraction>c.bad_channel_max_artifact_fraction or flat_fraction>c.bad_channel_max_flat_fraction or not np.isfinite(data[name]).any())
        if automatic: bad.add(name)
        artifacts[name]=arts; masks[name]=mask
        rows.append(dict(channel=name,status='excluded_manual' if name in manual else 'excluded_auto' if automatic else 'included',
                         artifact_fraction=fraction,flat_fraction=flat_fraction,reference=c.reference,
                         eog_status='available' if info['eog_channels'] else 'unavailable',
                         ecg_status='available' if info['ecg_channels'] else 'unavailable'))
    outputs={}; out_artifacts={}; reference_info={}
    if c.reference=='bipolar':
        used_names=set()
        for pair in c.bipolar_pairs:
            a,b=pair['anode'],pair['cathode']; name=pair.get('name',f'{a}-{b}')
            if name in used_names: raise ValueError(f'Duplicate bipolar name: {name}')
            used_names.add(name)
            if a in bad or b in bad:
                rows.append(dict(channel=name,status='excluded_bad_bipolar_source',reference='bipolar')); continue
            outputs[name]=data[a]-data[b]
            out_artifacts[name]=copy.deepcopy(artifacts[a]+artifacts[b])
            reference_info[name]=[a,b]
    else:
        usable=[name for name in selected if name not in bad]
        if c.reference=='average':
            refnames=usable
            if len(refnames)<c.minimum_average_reference_channels:
                raise ValueError(f'Average reference requires >= {c.minimum_average_reference_channels} good EEG channels; got {len(refnames)}')
            stack=np.stack([np.where(masks[name],np.nan,data[name]) for name in refnames])
            count=np.isfinite(stack).sum(axis=0)
            reference=np.divide(np.nansum(stack,axis=0),count,out=np.full(n,np.nan),where=count>=c.minimum_average_reference_channels)
        elif c.reference=='named':
            refnames=resolve_channel_names(c.reference_channels,names)
            if any(name in bad for name in refnames): raise ValueError('A named reference channel is excluded as bad')
            stack=np.stack([np.where(masks[name],np.nan,data[name]) for name in refnames])
            # All explicitly requested references must be valid at this sample.
            reference=np.mean(stack,axis=0)
        else:
            refnames=[]; reference=np.zeros(n)
        for name in usable:
            outputs[name]=data[name]-reference
            arts=copy.deepcopy(artifacts[name])
            arts += [interval_artifact(s,e,fs,'reference_unavailable',outputs[name]) for s,e in _true_regions(~np.isfinite(reference))]
            out_artifacts[name]=arts; reference_info[name]=refnames
    info['excluded_channels']=sorted(bad); info['reference_sources']=reference_info
    return outputs,out_artifacts,pd.DataFrame(rows)


def detect_auxiliary_artifacts(x,data,info,config):
    """Conservative coincidence + waveform-correlation heuristic, independently switchable."""
    c=config; fs=c.fs; arts=[]; availability={}
    if not c.enable_artifact_detection: return arts,dict(aux_checks='disabled')
    for kind,names,enabled,band,zlimit,padsec in [
        ('eog',info['eog_channels'],c.eog_veto,(0.3,8.0),c.eog_peak_z,c.eog_buffer_sec),
        ('ecg',info['ecg_channels'],c.ecg_veto,(5.0,35.0),c.ecg_peak_z,c.ecg_buffer_sec)]:
        availability[kind]='disabled' if not enabled else 'available' if names else 'unavailable'
        if not enabled: continue
        hi=min(band[1],fs*0.45)
        if hi<=band[0]:
            availability[kind]='unsupported_sampling_rate'; continue
        filtered_x=finite_filter(x,fs,band[0],hi)
        for name in names:
            aux=finite_filter(data[name],fs,band[0],hi)
            sig=robust_sigma(aux)
            if not np.isfinite(sig) or sig<=0: continue
            center=np.nanmedian(aux); energy=np.abs(aux-center)
            peaks,_=signal.find_peaks(np.nan_to_num(energy),height=zlimit*sig,
                distance=max(1,int(c.aux_min_peak_distance_sec*fs)))
            pad=max(2,int(padsec*fs)); corrpad=max(pad,int(0.15*fs))
            correlated=[]
            for p in peaks:
                s=max(0,p-corrpad); e=min(len(x),p+corrpad+1)
                a=filtered_x[s:e]; b=aux[s:e]; valid=np.isfinite(a)&np.isfinite(b)
                if valid.sum()<max(5,int(0.1*fs)) or np.std(a[valid])==0 or np.std(b[valid])==0: continue
                corr=float(np.corrcoef(a[valid],b[valid])[0,1])
                if abs(corr)>=c.aux_correlation_min:
                    art=interval_artifact(max(0,p-pad),min(len(x),p+pad+1),fs,kind+'_correlated_suspected',x,name)
                    art['aux_correlation']=corr; correlated.append(art)
            # A chance match at one QRS must not veto a genuine spike. ECG
            # contamination must recur across a substantial fraction of QRS peaks.
            if kind!='ecg' or (len(peaks)>=c.ecg_min_peaks and
                    len(correlated)/len(peaks)>=c.ecg_min_correlated_fraction):
                arts.extend(correlated)
    return arts,availability


def union_channel_detections(spikes,events,config):
    """Time coincidence only: one representative peak per bounded group, no spatial diagnosis."""
    if spikes.empty:
        return pd.DataFrame(columns=['global_spike_id','time_sec','channels','n_channels','max_amplitude_uv','spatial_support'])
    candidates=spikes.sort_values('time_sec'); groups=[]; group=[]; anchor=None
    tol=config.spatial_merge_window_ms/1000
    for row in candidates.to_dict('records'):
        if group and (row['time_sec']-anchor>tol or row['channel'] in {r['channel'] for r in group}):
            groups.append(group); group=[]
        if not group: anchor=row['time_sec']
        group.append(row)
    if group: groups.append(group)
    rows=[]
    for i,group in enumerate(groups,1):
        peak=max(group,key=lambda r:abs(r['amplitude_uv'])); names=sorted({r['channel'] for r in group})
        rows.append(dict(global_spike_id=i,time_sec=peak['time_sec'],channels=';'.join(names),n_channels=len(names),
                         max_amplitude_uv=abs(peak['amplitude_uv']),
                         clean_evaluable=any(r.get('clean_evaluable',not r.get('artifact_associated',False)) for r in group),
                         spatial_support='multichannel' if len(names)>1 else 'single_channel'))
    return pd.DataFrame(rows)


def union_channel_events(events):
    """Merge overlapping intervals per label. Count once per file, keep channel-level events separately."""
    rows=[]
    if events.empty: return pd.DataFrame(columns=['event_type','start_time_sec','end_time_sec','duration_sec','channels','n_channels'])
    for label,frame in events.groupby('event_type',sort=False):
        current=None
        for row in frame.sort_values('start_time_sec').to_dict('records'):
            if current is not None and row['start_time_sec']<=current['end_time_sec']:
                current['end_time_sec']=max(current['end_time_sec'],row['end_time_sec']); current['_channels'].add(row['channel'])
            else:
                if current is not None: rows.append(current)
                current=dict(event_type=label,start_time_sec=row['start_time_sec'],end_time_sec=row['end_time_sec'],_channels={row['channel']})
        if current is not None: rows.append(current)
    for row in rows:
        names=sorted(row.pop('_channels')); row.update(channels=';'.join(names),n_channels=len(names),duration_sec=row['end_time_sec']-row['start_time_sec'])
    return pd.DataFrame(rows).sort_values('start_time_sec').reset_index(drop=True)


def qeeg_metrics(x,fs,bands):
    """Aggregate Welch power across contiguous finite stretches, never join across gaps."""
    x=np.asarray(x); valid=np.isfinite(x); nvalid=valid.sum(); secs=nvalid/fs
    pairs=valid[:-1]&valid[1:]; coastline=float(np.abs(np.diff(x))[pairs].sum())
    out=dict(valid_duration_sec=secs,coastline_total=coastline,
             coastline_per_sec=coastline/secs if secs>0 else np.nan,
             rms_amplitude=float(np.sqrt(np.mean(x[valid]**2))) if nvalid else np.nan)
    weighted={name:0.0 for name in bands}; total=0.; weight=0.
    for s,e in _true_regions(valid):
        if e-s<fs: continue
        nperseg=min(e-s,int(4*fs)); f,p=signal.welch(x[s:e],fs=fs,nperseg=nperseg)
        df=f[1]-f[0]; w=(e-s)/fs
        total+=float(p.sum()*df)*w; weight+=w
        for name,(lo,hi) in bands.items():
            weighted[name]+=float(p[(f>=lo)&(f<min(hi,fs/2))].sum()*df)*w
    for name in bands:
        out['power_'+name]=weighted[name]/weight if weight else np.nan
        out['relpower_'+name]=weighted[name]/total if total>0 else np.nan
    out['power_unit']='V^2'; return out


def hourly_metrics(spikes,events,valid_mask,fs,channel):
    rows=[]; n=len(valid_mask); hour=max(1,int(3600*fs))
    for idx,s in enumerate(range(0,n,hour)):
        e=min(n,s+hour); sec=(e-s)/fs; valid=float(valid_mask[s:e].sum()/fs)
        count=int(((spikes.time_samples>=s)&(spikes.time_samples<e)).sum())
        row=dict(channel=channel,hour_index=idx,start_sec=s/fs,end_sec=e/fs,duration_sec=sec,
                 valid_sec=valid,n_spikes=count,spikes_per_h_total=count*3600/sec,
                 spikes_per_h_valid=count*3600/valid if valid else np.nan)
        for label in EVENT_ATTRIBUTES:
            row[label]=int(((events.event_type==label)&(events.start_time_sec>=s/fs)&(events.start_time_sec<e/fs)).sum()) if not events.empty else 0
        rows.append(row)
    return pd.DataFrame(rows)


def review_samples(spikes,n,fs,config):
    rng=np.random.default_rng(config.review_random_seed); rows=[]
    if not spikes.empty:
        ids=rng.choice(len(spikes),size=min(config.review_sample_count,len(spikes)),replace=False)
        for i in sorted(ids):
            p=float(spikes.iloc[i].time_sec)
            rows.append(dict(kind='detected',center_sec=p,start_sec=max(0,p-config.review_window_sec/2),
                             end_sec=min(n/fs,p+config.review_window_sec/2),manual_label=''))
    # Uniformly sampled candidate-free windows are retained even if signal quality is low;
    # reviewer sees quality flags on the plots/tables. These detect missed events too.
    duration=n/fs; attempts=0; background=0
    while duration>0 and background<config.review_sample_count and attempts<config.review_sample_count*50:
        attempts+=1; p=float(rng.uniform(0,duration)); s=max(0,p-config.review_window_sec/2); e=min(duration,p+config.review_window_sec/2)
        if len(spikes) and ((spikes.time_sec>=s)&(spikes.time_sec<e)).any(): continue
        if any(r['kind']=='no_detection' and abs(r['center_sec']-p)<config.review_window_sec/2 for r in rows): continue
        rows.append(dict(kind='no_detection',center_sec=p,start_sec=s,end_sec=e,manual_label='')); background+=1
    return pd.DataFrame(rows,columns=['kind','center_sec','start_sec','end_sec','manual_label'])


def plot_overview(raw,result,artifacts,events,config,path,start_sec=0,duration_sec=None):
    fs=config.fs; n=len(raw); end_sec=n/fs if duration_sec is None else min(n/fs,start_sec+duration_sec)
    s=max(0,int(start_sec*fs)); e=min(n,int(end_sec*fs))
    stride=max(1,(e-s)//25000); ii=np.arange(s,e,stride); tt=ii/fs
    fig,axes=plt.subplots(4,1,figsize=(15,10),sharex=True)
    axes[0].plot(tt,raw[ii]*1e6,color='0.7',lw=.5,label='Recorded / rereferenced')
    axes[0].plot(tt,result['preprocessed_signal'][ii]*1e6,lw=.5,label='Filtered EEG')
    spikes=result['spikes_df']; sub=spikes[(spikes.time_sec>=start_sec)&(spikes.time_sec<end_sec)]
    if len(sub): axes[0].scatter(sub.time_sec,sub.amplitude_uv,color='red',s=12,label='Candidates')
    for a in artifacts:
        if a['end_sample']>s and a['start_sample']<e:
            axes[0].axvspan(max(s,a['start_sample'])/fs,min(e,a['end_sample'])/fs,color='orange',alpha=.15)
    if not events.empty:
        colors={'Spike Train':'cyan','HVSW':'green','sHPD':'purple','iHPD':'magenta'}
        for row in events.to_dict('records'):
            if row['end_time_sec']>=start_sec and row['start_time_sec']<=end_sec:
                axes[0].axvspan(row['start_time_sec'],row['end_time_sec'],color=colors[row['event_type']],alpha=.12)
    axes[0].set_ylabel('EEG (uV)'); axes[0].legend(loc='upper right',fontsize=8)
    neo=result['neo_smoothed'][ii]; thr=result['background'].values_at(ii,'threshold_v2')
    axes[1].plot(tt,neo,lw=.5,label='Smoothed NEO'); axes[1].step(tt,np.where(np.isfinite(thr),thr,np.nan),where='post',color='red',label='Local ANT')
    if np.any(neo>0): axes[1].set_yscale('log')
    axes[1].set_ylabel('NEO (V^2)'); axes[1].legend(fontsize=8)
    table=result['baseline_df']; sub=table[(table.time_sec>=start_sec)&(table.time_sec<=end_sec)]
    axes[2].step(sub.time_sec,sub.amplitude_v*1e6,where='post',label='Amplitude background')
    axes[2].step(sub.time_sec,sub.sigma_v*1e6,where='post',label='Robust sigma')
    axes[2].set_ylabel('Background (uV)'); axes[2].legend(fontsize=8)
    axes[3].step(sub.time_sec,sub.clean_fraction,where='post',label='Clean background fraction')
    held=sub[sub.status=='held']; unavailable=sub[sub.status=='unavailable']; changed=sub[sub.state_change]
    for frame,color,label in ((held,'orange','Held'),(unavailable,'red','Unavailable'),(changed,'purple','State change')):
        if len(frame): axes[3].scatter(frame.time_sec,frame.clean_fraction,color=color,s=10,label=label)
    axes[3].set_ylabel('Clean fraction'); axes[3].set_ylim(-.05,1.05); axes[3].set_xlabel('Time (s)'); axes[3].legend(fontsize=8)
    for ax in axes: ax.grid(alpha=.2)
    fig.suptitle(f'{path.stem} | {config.profile} | C={config.C} | reference={config.reference}')
    fig.tight_layout(); fig.savefig(path,dpi=120); plt.close(fig)


def safe_channel_filename(name):
    import re
    # Deterministic hash prevents collisions (e.g. 'A/B' and 'A:B').
    import hashlib
    return re.sub(r'[^A-Za-z0-9_.-]+','_',name).strip('_.')[:60]+'_'+hashlib.sha256(name.encode()).hexdigest()[:8]


def save_tables(folder,base,tables,config):
    folder.mkdir(parents=True,exist_ok=True)
    for name,frame in tables.items():
        frame.to_csv(folder/f'{base}_{name.lower().replace(" ","_")}.csv',index=False)
    with pd.ExcelWriter(folder/f'{base}_results.xlsx',engine='openpyxl') as writer:
        for name,frame in tables.items():
            if len(frame)>1048575:
                # CSV is complete; Excel is split without losing rows.
                for offset in range(0,len(frame),1048575):
                    sheet=f'{name[:23]}_{offset//1048575+1}'
                    frame.iloc[offset:offset+1048575].to_excel(writer,sheet_name=sheet[:31],index=False)
            else: frame.to_excel(writer,sheet_name=name[:31],index=False)
    (folder/f'{base}_settings.json').write_text(json.dumps(config.to_dict(),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def process_single_file_scientific(edf_path,output_dir,config,save_plots=True):
    """Analyze one EDF; return legacy five DataFrames with expanded columns.

    output_dir/<recording>/ holds combined tables; channels/<name>/ holds plots.
    File Summary counts are deduplicated across channels. Metrics rows are per channel.
    """
    config=copy.deepcopy(config).validate(); edf_path=Path(edf_path); output_dir=Path(output_dir)
    data,fs,selected,info=load_recording(edf_path,config)
    config.fs=fs; config.validate()
    raw_channels,channel_artifacts,channel_qc=prepare_channels(data,selected,config,info)
    folder=output_dir/edf_path.stem; folder.mkdir(parents=True,exist_ok=True)
    all_spikes=[]; all_events=[]; all_artifacts=[]; all_discharges=[]; metric_rows=[]
    all_baselines=[]; all_quality=[]; all_hours=[]; all_qeeg=[]; all_review=[]
    n=len(next(iter(data.values()))); duration=n/fs; global_valid=np.zeros(n,bool)
    channel_failures=[]
    for channel,raw_signal in raw_channels.items():
        print(f'\n{edf_path.name}: {channel}; fs={fs:g} Hz; {duration:g} s')
        # Reference transformations can expose new jumps or invalid reference stretches.
        artifacts=copy.deepcopy(channel_artifacts[channel])
        if config.reference!='as_recorded': artifacts.extend(detect_channel_artifacts(raw_signal,config))
        aux_artifacts,aux_info=detect_auxiliary_artifacts(raw_signal,data,info,config)
        artifacts.extend(aux_artifacts)
        mask=build_artifact_mask(n,artifacts)
        detector=ScientificNEODetector(config)
        result=detector.detect_spikes(raw_signal,artifact_mask=mask)
        spikes=result['spikes_df'].copy(); spikes.insert(0,'channel',channel)
        background=result['baseline_df'].copy(); background.insert(0,'channel',channel)
        # Clean evaluable time excludes artifacts, filter edges AND unavailable background.
        valid=result['valid_detection_mask'] & ~mask
        spikes['clean_evaluable']=valid[spikes.time_samples.to_numpy(dtype=int)]
        global_valid |= valid
        barrier=~result['valid_detection_mask'] if config.remove_artifact_spikes else ~np.isfinite(result['preprocessed_signal'])
        events=EventClassifier(config).detect_events(result['spike_times'],result['spike_amplitudes'],
            result['baseline_amplitude'],duration,spikes.amplitude_ratio.to_numpy(),barrier)
        events.insert(0,'channel',channel)
        artifacts_frame=pd.DataFrame(artifacts)
        if artifacts_frame.empty:
            artifacts_frame=pd.DataFrame(columns=['type','start_sample','end_sample','start_sec','end_sec','duration_sec'])
        artifacts_frame.insert(0,'channel',channel)
        discharges=[]
        if config.enable_discharge_detection:
            # Legacy optional discharge definitions remain an LFP-only module.
            if config.profile=='scalp_eeg_human':
                raise ValueError('Legacy discharge detector has no scalp profile. Disable enable_discharge_detection.')
            clean=result['preprocessed_signal'].copy(); clean[~valid]=np.nan
            for start,end in _true_regions(valid):
                inside=(result['spike_times']>=start)&(result['spike_times']<end)
                local_amp=result['background'].values_at(np.array([(start+end)//2]),'amplitude_v')[0]
                if not np.isfinite(local_amp): continue
                found=DischargeDetector(config).detect_discharges(clean[start:end],result['neo_smoothed'][start:end],
                    result['spike_times'][inside]-start,result['spike_amplitudes'][inside],local_amp)
                for row in found:
                    row['start_sample']+=start; row['end_sample']+=start
                    row['start_sec']=row['start_sample']/fs; row['end_sec']=row['end_sample']/fs
                discharges.extend(found)
        discharges_frame=pd.DataFrame(discharges)
        if discharges_frame.empty: discharges_frame=pd.DataFrame(columns=['start_sample','end_sample','duration_sec'])
        discharges_frame.insert(0,'channel',channel)
        times=result['spike_times']; amps=result['spike_amplitudes']
        metrics=SpikeMetricsCalculator.calculate_all_metrics(times,amps,raw_signal,fs,result['baseline_amplitude'],config)
        drift=result['detrended_signal']; finite_drift=drift[np.isfinite(drift)]
        drift_power=qeeg_metrics(drift,fs,{'lf':(0.0,1.0)})
        metrics.update(lf_power_ratio=drift_power['relpower_lf'],
                       signal_std=float(np.std(finite_drift)) if len(finite_drift) else np.nan,
                       signal_mean=float(np.mean(finite_drift)) if len(finite_drift) else np.nan)
        clean_count=int(valid[times].sum()) if len(times) else 0
        valid_sec=float(valid.sum()/fs); artifact_free_sec=float((~mask).sum()/fs)
        in_event=np.zeros(len(times),bool); in_hpd=np.zeros(len(times),bool)
        for event in events.to_dict('records'):
            included=(times>=event['start_sample'])&(times<=event['end_sample']); in_event |= included
            if event['event_type'] in ('sHPD','iHPD'): in_hpd |= included
        metrics.update(dict(channel=channel,filename=edf_path.name,file_name=edf_path.name,profile=config.profile,
            fs_hz=fs,C=config.C,threshold=result['threshold'],voltage_unit='V',
            reference=config.reference,n_artifacts=len(artifacts),artifacts_duration_sec=float(mask.sum()/fs),
            adj_time=artifact_free_sec,valid_detection_sec=valid_sec,n_spikes_clean=clean_count,
            spikes_per_h_total=len(times)*3600/duration if duration else np.nan,
            spikes_per_h_valid=clean_count*3600/valid_sec if valid_sec else np.nan,
            normalization_status='ok' if valid_sec else 'no_valid_time',
            artifact_pct_nan=float(mask.mean()*100),artifact_remove_from_signal=config.artifact_remove_from_signal,
            remove_artifact_spikes=config.remove_artifact_spikes,n_discharges=len(discharges),
            discharge_duration_sec=sum(d['duration_sec'] for d in discharges),
            int_spikes=int((~in_event).sum()),nohpd_spikes=int((~in_hpd).sum()),
            event_classification_enabled=config.event_classification_enabled,
            int_spikes_interpretation='outside_configured_events; not a clinical interictal diagnosis',
            background_unavailable_fraction=float((background.status=='unavailable').mean()) if len(background) else 1.0,
            background_held_fraction=float((background.status=='held').mean()) if len(background) else 0.0,
            state_change_count=int(background.state_change.sum()) if len(background) else 0,
            initial_background_status=result['initial_background']['status'],
            eog_check=aux_info.get('eog','disabled'),ecg_check=aux_info.get('ecg','disabled')))
        for label,key in [('Spike Train','n_spike_train'),('HVSW','n_hvsw'),('sHPD','n_shpd'),('iHPD','n_ihpd')]:
            metrics[key]=int((events.event_type==label).sum())
        # Correct single-spike amplitude exports too (v11 returned before these metrics).
        metrics.update(amplitude_mean=float(np.mean(np.abs(amps))) if len(amps) else np.nan,
                       amplitude_std=float(np.std(amps)) if len(amps) else np.nan,
                       amplitude_min=float(np.min(np.abs(amps))) if len(amps) else np.nan,
                       amplitude_max=float(np.max(np.abs(amps))) if len(amps) else np.nan)
        quality=[]; epoch=max(1,int(config.qc_epoch_sec*fs))
        for s in range(0,n,epoch):
            e=min(n,s+epoch); amp_bg=result['background'].values_at(np.array([s]),'amplitude_v')[0]
            quality.append(dict(channel=channel,start_sec=s/fs,end_sec=e/fs,artifact_fraction=float(mask[s:e].mean()),
                                valid_fraction=float(valid[s:e].mean()),background_uv=amp_bg*1e6,
                                nonfinite_fraction=float((~np.isfinite(raw_signal[s:e])).mean())))
        review=review_samples(spikes,n,fs,config); review.insert(0,'channel',channel)
        for idx,row in review.iterrows():
            s=int(row.start_sec*fs); e=min(n,max(s+1,int(row.end_sec*fs)))
            review.loc[idx,'valid_fraction']=float(valid[s:e].mean())
        hours=hourly_metrics(spikes,events,valid,fs,channel)
        hours['n_spikes_clean']=[int(valid[spikes.loc[(spikes.time_sec>=r.start_sec)&(spikes.time_sec<r.end_sec),'time_samples'].to_numpy(dtype=int)].sum()) for r in hours.itertuples()]
        hours['spikes_per_h_valid']=hours.n_spikes_clean*3600/hours.valid_sec.replace(0,np.nan)
        qeegrows=[]
        if config.enable_qeeg_metrics:
            clean=raw_signal.copy()
            if config.artifact_remove_from_signal: clean[mask]=np.nan
            metrics.update(qeeg_metrics(clean,fs,config.qeeg_bands))
            qstep=max(1,int(config.qeeg_epoch_sec*fs))
            for s in range(0,n,qstep):
                e=min(n,s+qstep)
                qeegrows.append(dict(channel=channel,start_sec=s/fs,end_sec=e/fs,**qeeg_metrics(clean[s:e],fs,config.qeeg_bands)))
        metric_rows.append(metrics); all_spikes.append(spikes); all_events.append(events)
        all_artifacts.append(artifacts_frame); all_discharges.append(discharges_frame)
        all_baselines.append(background); all_quality.append(pd.DataFrame(quality))
        all_hours.append(hours); all_qeeg.append(pd.DataFrame(qeegrows)); all_review.append(review)
        cfolder=folder/'channels'/safe_channel_filename(channel); cfolder.mkdir(parents=True,exist_ok=True)
        (cfolder/'initial_background.json').write_text(json.dumps(result['initial_background'],ensure_ascii=False,indent=2),encoding='utf-8')
        if save_plots and not config.skip_plots:
            plot_overview(raw_signal,result,artifacts,events,config,cfolder/'overview.png')
            plot_overview(raw_signal,result,artifacts,events,config,cfolder/'detection_60sec.png',0,min(60,duration))
            plot_overview(raw_signal,result,artifacts,events,config,cfolder/'detection_30sec.png',0,min(30,duration))
            if len(times)>1:
                # v11 metrics plot had mV labels although EDF data are V; use actual mV conversion.
                plot_spike_metrics_v12(times,amps,fs,cfolder/'spike_metrics.png')
            if config.save_event_images:
                groups=[(label,frame.to_dict('records')) for label,frame in events.groupby('event_type')]
                groups.append(('artifacts',artifacts))
                for label,records in groups:
                    dest=cfolder/label.replace(' ','_'); dest.mkdir(exist_ok=True)
                    for k,row in enumerate(records[:config.max_event_images_per_type]):
                        s=row.get('start_time_sec',row.get('start_sample',0)/fs)
                        e=row.get('end_time_sec',row.get('end_sample',0)/fs)
                        start=max(0,s-config.event_image_pad_sec)
                        plot_overview(raw_signal,result,artifacts,events,config,dest/f'{k+1:04d}_{s:.3f}.png',start,min(duration-start,e-start+config.event_image_pad_sec))
            # Review images include detection-free windows to support assessment of misses.
            rfolder=cfolder/'review'; rfolder.mkdir(exist_ok=True)
            for idx,row in review.iterrows():
                image=rfolder/f'{idx+1:03d}_{row.kind}_{row.center_sec:.3f}.png'
                plot_overview(raw_signal,result,artifacts,events,config,image,row.start_sec,row.end_sec-row.start_sec)
        del result
    def concat(items,columns=None):
        frames=[frame for frame in items if not frame.empty]
        return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=columns or (list(items[0].columns) if items else []))
    spikes=concat(all_spikes,['channel','time_samples','time_sec','amplitude','amplitude_uv'])
    events=concat(all_events,['channel','event_type','start_time_sec','end_time_sec'])
    artifacts=concat(all_artifacts,['channel','type','start_sample','end_sample'])
    discharges=concat(all_discharges,['channel','start_sample','end_sample'])
    metrics=pd.DataFrame(metric_rows)
    global_spikes=union_channel_detections(spikes,events,config)
    global_events=union_channel_events(events)
    global_clean_spikes=int(global_spikes.clean_evaluable.sum()) if len(global_spikes) else 0
    # Deduplicated global event intervals are descriptive unions, not new classifications.
    file_summary=dict(filename=edf_path.name,profile=config.profile,duration_sec=duration,
                      n_channels_analyzed=len(raw_channels),n_channels_excluded=int(channel_qc.status.str.startswith('excluded').sum()),
                      n_spikes=len(global_spikes),n_spikes_channel_sum=len(spikes),
                      n_spikes_clean=global_clean_spikes,valid_detection_sec=float(global_valid.sum()/fs),
                      adj_time=float(global_valid.sum()/fs),
                      adj_time_definition='union of evaluable artifact-free channel times',
                      spikes_per_h_total=len(global_spikes)*3600/duration if duration else np.nan,
                      spikes_per_h_valid=global_clean_spikes*3600/(global_valid.sum()/fs) if global_valid.any() else np.nan,
                      status='ok' if global_valid.any() else 'no_valid_time',
                      reference=config.reference,event_classification_enabled=config.event_classification_enabled)
    for label,key in [('Spike Train','n_spike_train'),('HVSW','n_hvsw'),('sHPD','n_shpd'),('iHPD','n_ihpd')]:
        file_summary[key]=int((global_events.event_type==label).sum())
    rates=metrics[[key for key in ['channel','duration_sec','adj_time','valid_detection_sec','n_spikes','n_spikes_clean','spikes_per_h_total','spikes_per_h_valid','normalization_status'] if key in metrics]].copy()
    event_save=events.drop(columns=['spike_times','spike_amplitudes'],errors='ignore')
    global_temp=global_spikes.copy()
    global_temp['time_samples']=(global_temp.time_sec*fs).round().astype('int64')
    global_hourly=hourly_metrics(global_temp,global_events,global_valid,fs,'ALL_UNIQUE')
    for idx,row in global_hourly.iterrows():
        count=int(global_spikes.loc[(global_spikes.time_sec>=row.start_sec)&(global_spikes.time_sec<row.end_sec),'clean_evaluable'].sum()) if len(global_spikes) else 0
        global_hourly.loc[idx,'n_spikes_clean']=count
        global_hourly.loc[idx,'spikes_per_h_valid']=count*3600/row.valid_sec if row.valid_sec>0 else np.nan
    settings_rows=[]
    for name,value in config.to_dict().items():
        settings_rows.append(dict(parameter=name,value=json.dumps(value,ensure_ascii=False)))
    tables={'File Summary':pd.DataFrame([file_summary]),'Events':event_save,'Metrics':metrics,
            'Normalized rates':rates,'Hourly counts':concat(all_hours),'Global hourly counts':global_hourly,'Spikes':spikes,
            'Global spikes':global_spikes,'Global events':global_events,
            'Artifacts':artifacts,'Discharges':discharges,'Baseline':concat(all_baselines),
            'Quality':concat(all_quality),'Channel QC':channel_qc,
            'QEEG epochs':concat(all_qeeg),'Review samples':concat(all_review),
            'Settings':pd.DataFrame(settings_rows)}
    save_tables(folder,edf_path.stem,tables,config)
    info['analysis_channels']=list(raw_channels)
    info['algorithm']='local ANT; centered offline windows; two-pass background; morphology descriptive by default'
    info['baseline_window_sec']=config.baseline_window_sec
    info['caveat']='Research candidate detector; scalp profiles and morphology require independent validation'
    (folder/'recording_info.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    metrics.attrs['file_summary']=file_summary
    print(f'Saved {folder}; global candidates={len(global_spikes)}; channel sum={len(spikes)}')
    return spikes,events,artifacts,discharges,metrics


def plot_spike_metrics_v12(times,amps,fs,path):
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].hist(np.diff(times)*1000/fs,bins=50); axes[0].set_xlabel('ISI (ms)')
    axes[1].hist(np.abs(amps)*1e6,bins=50); axes[1].set_xlabel('Absolute amplitude (uV)')
    fig.tight_layout(); fig.savefig(path,dpi=120); plt.close(fig)


def process_folder_scientific(input_dir,output_dir,config,file_pattern='*.edf'):
    input_dir=Path(input_dir); output_dir=Path(output_dir); config.validate()
    if not input_dir.is_dir(): raise FileNotFoundError(f'Input folder not found: {input_dir}')
    paths=sorted(input_dir.glob(file_pattern))
    # Windows users often have uppercase EDF suffixes.
    if file_pattern=='*.edf': paths=sorted(set(paths)|set(input_dir.glob('*.EDF')))
    if not paths: raise FileNotFoundError(f'No matching EDF files in {input_dir}')
    if len({p.stem for p in paths})!=len(paths):
        raise ValueError('Input filenames collide by stem; rename before processing to avoid overwriting results')
    output_dir.mkdir(parents=True,exist_ok=True)
    file_rows=[]; all_metrics=[]; all_events=[]; all_artifacts=[]; failures=[]
    for i,path in enumerate(paths,1):
        print(f'[{i}/{len(paths)}] {path.name}')
        try:
            _,events,artifacts,_,metrics=process_single_file_scientific(path,output_dir,config)
            file_rows.append(metrics.attrs['file_summary'])
            if not metrics.empty: all_metrics.append(metrics)
            if not events.empty:
                e=events.drop(columns=['spike_times','spike_amplitudes'],errors='ignore').copy(); e.insert(0,'filename',path.name); all_events.append(e)
            if not artifacts.empty:
                a=artifacts.copy(); a.insert(0,'filename',path.name); all_artifacts.append(a)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            failures.append(dict(filename=path.name,error_type=type(exc).__name__,error=str(exc)))
    def cat(frames): return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
    tables={'File Summary':pd.DataFrame(file_rows),'Channel metrics':cat(all_metrics),
            'All Events':cat(all_events),'All Artifacts':cat(all_artifacts),
            'Failures':pd.DataFrame(failures,columns=['filename','error_type','error'])}
    save_tables(output_dir,'SUMMARY',tables,config)
    if failures: print(f'{len(failures)} file(s) failed; see SUMMARY_failures.csv')
    return tables


def evaluate_annotations(detections,annotations,valid_duration_sec,tolerance_sec=0.1):
    """One-to-one event matching on independently reviewed intervals only.

    Both inputs: time_sec column, optional channel. annotations must contain label
    ('ied' or 'non_ied'). Detection-free intervals must also have been reviewed.
    Supply duration of the reviewed evaluable signal, not the whole unreviewed file.
    """
    if valid_duration_sec<=0 or tolerance_sec<=0: raise ValueError('Positive duration and tolerance are required')
    truth=annotations[annotations.label=='ied'].copy().reset_index(drop=True)
    tp=0
    if 'channel' in truth and 'channel' in detections:
        keys=set(truth.channel)|set(detections.channel)
        partitions=[(detections[detections.channel==key],truth[truth.channel==key]) for key in keys]
    else:
        partitions=[(detections,truth)]
    # Chronological earliest-reference matching maximizes the number of matches
    # under a fixed symmetric time tolerance; nearest-first can lose valid pairs.
    for found,actual in partitions:
        dt=np.sort(found.time_sec.to_numpy(dtype=float)); at=np.sort(actual.time_sec.to_numpy(dtype=float))
        i=j=0
        while i<len(dt) and j<len(at):
            if at[j]<dt[i]-tolerance_sec: j+=1
            elif dt[i]<at[j]-tolerance_sec: i+=1
            else: tp+=1; i+=1; j+=1

    fp=len(detections)-tp; fn=len(truth)-tp
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else np.nan,
                sensitivity=tp/(tp+fn) if tp+fn else np.nan,
                false_positives_per_h=fp*3600/valid_duration_sec,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else np.nan)


def benchmark_parameters(lfp_signal,fs,annotations,reviewed_intervals,config,
                         window_values=(30.0,60.0,120.0),C_values=None,
                         artifact_mask=None,tolerance_sec=0.1):
    """Compare windows/C on manually fully reviewed intervals of ONE channel.

    reviewed_intervals: DataFrame start_sec/end_sec, including regions with no IEDs.
    annotations: DataFrame time_sec/label, all true events in those intervals.
    Interval boundaries and review denominator are independent of detector output.
    Use training recordings for selection, then evaluate untouched subjects.
    This helper never targets a desired event rate and does not alter config.
    """
    x=np.asarray(lfp_signal,float); review=np.zeros(len(x),bool)
    for row in reviewed_intervals.itertuples():
        a=max(0,int(row.start_sec*fs)); b=min(len(x),int(row.end_sec*fs))
        if b<=a: raise ValueError('Reviewed intervals must have positive in-recording duration')
        review[a:b]=True
    if not review.any(): raise ValueError('No reviewed samples')
    ann=annotations.copy()
    positions=np.round(ann.time_sec.to_numpy()*fs).astype(int)
    inside=(positions>=0)&(positions<len(x))
    take=np.zeros(len(positions),bool); take[inside]=review[positions[inside]]
    ann=ann.loc[take].reset_index(drop=True)
    rows=[]
    for window in window_values:
        for C in [config.C] if C_values is None else C_values:
            trial=copy.deepcopy(config); trial.fs=float(fs); trial.baseline_window_sec=float(window); trial.C=float(C)
            trial.validate()
            result=ScientificNEODetector(trial).detect_spikes(x,artifact_mask=artifact_mask,verbose=False)
            found=result['spikes_df']; found=found.loc[review[found.time_samples.to_numpy(dtype=int)]]
            score=evaluate_annotations(found,ann,review.sum()/fs,tolerance_sec)
            rows.append(dict(baseline_window_sec=window,C=C,n_detections_reviewed=len(found),
                             reviewed_sec=review.sum()/fs,**score))
    return pd.DataFrame(rows)


# -------------------------- USER SETTINGS --------------------------
# Edit these paths and profile, or use command-line arguments.
INPUT_FOLDER = Path('W:/EEG/EDFset7')
OUTPUT_FOLDER = Path('W:/EEG/EDFset7/results_v12')
PROFILE = 'hippocampal_lfp'  # or 'scalp_eeg_human' / 'surface_eeg_rodent'


def make_user_config(profile=PROFILE):
    config=ScientificConfig(profile)
    # Examples: uncomment only the settings you need.
    # config.channels = ['Fp1', 'F3', 'C3']  # names exactly as in EDF, or integer indices
    # config.target_fs = 1000               # None preserves the native sampling rate
    # config.reference = 'average'          # at least 3 good EEG channels by default
    # config.reference = 'named'
    # config.reference_channels = ['M1', 'M2']
    # config.bad_channels = ['Fp2']
    # config.eog_channels = ['EOG1']
    # config.ecg_channels = ['ECG']
    # config.mains_frequency_hz = 60.0
    # config.baseline_window_sec = 60.0
    # config.baseline_update_sec = 5.0
    # config.baseline_min_clean_sec = 30.0
    # config.C = 26.0  # tune using independent annotations; no expected-rate target
    # config.event_classification_enabled = True  # explicitly enable rodent labels on human EEG
    # config.spike_train_criteria.min_duration_sec = 2.0
    # config.spike_train_criteria.max_duration_sec = 5.0
    # config.spike_train_criteria.baseline_amplitude_factor = 3.0
    # config.hvsw_criteria.spike_frequency_hz = 2.0
    # config.shpd_criteria.hpd_window_sec = 5.0
    # config.shpd_criteria.hpd_min_spikes = 25
    # config.ihpd_criteria.max_duration_sec = None
    # config.ihpd_criteria.enabled = False
    # config.event_priority = ['iHPD', 'sHPD', 'HVSW', 'Spike Train']
    # config.morphology_filter_enabled = False  # measurements only by default
    # config.skip_plots = True
    return config


def main():
    parser=argparse.ArgumentParser(description='NEO+ANT v12 research EEG/LFP pipeline')
    parser.add_argument('--input',type=Path,default=INPUT_FOLDER)
    parser.add_argument('--output',type=Path,default=OUTPUT_FOLDER)
    parser.add_argument('--profile',choices=['hippocampal_lfp','scalp_eeg_human','surface_eeg_rodent'],default=PROFILE)
    parser.add_argument('--config',type=Path,help='JSON settings override; unknown keys fail explicitly')
    parser.add_argument('--skip-plots',action='store_true')
    parser.add_argument('--export-config',type=Path,help='Write editable JSON defaults and exit')
    args=parser.parse_args(); config=make_user_config(args.profile)
    if args.config:
        values=json.loads(args.config.read_text(encoding='utf-8'))
        if values.get('profile',args.profile)!=args.profile:
            parser.error('JSON profile differs from --profile; specify matching --profile explicitly')
        config.update(values)
    if args.skip_plots: config.skip_plots=True
    config.validate()
    if args.export_config:
        args.export_config.parent.mkdir(parents=True,exist_ok=True)
        args.export_config.write_text(json.dumps(config.to_dict(),ensure_ascii=False,indent=2),encoding='utf-8'); return
    tables=process_folder_scientific(args.input,args.output,config)
    if len(tables['Failures']): raise SystemExit(1)


if __name__=='__main__': main()
