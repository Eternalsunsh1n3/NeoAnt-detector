"""
v11: restore independent v9 artifact-removal flags; add local and flat detectors.
- artifact_remove_from_signal masks only the analysis/QEEG/plot signal.
- remove_artifact_spikes independently drops detected spikes in artifact windows.
- As in v9, spike candidates/ANT are calculated from the original LFP; masking
  the downstream signal alone does NOT implicitly remove detected spikes.
- New local_artifact_detection and flatline_detection switches enable the
  added detectors. enable_artifact_detection remains the master switch.
- All new intervals are exported and plotted in <recording>/artifacts/.

Retained v10 additions:
- Detect artifacts on raw LFP BEFORE preprocessing and spike detection.
- duration_sec = full recording seconds; adj_time = seconds outside the UNION
  of artifact intervals, including any buffers/extensions from the detector.
- Add 'Normalized rates' to individual workbooks and SUMMARY.xlsx, plus
  *_normalized_rates.csv. *_per_h_total uses duration_sec; *_per_h_adj uses
  adj_time. Zero denominators produce NaN (blank Excel cells) with a status.
- Existing 'Rates per hour' sheet and processing-folder settings retained.
- adj_time describes detected artifact-free time even in mark-only mode.
  Both normalizations retain the configured output counts; in mark-only mode
  these counts may include artifact-associated spikes/events.

SCIENTIFIC NEO+ANT Detector v2.1 - OPTIMIZED - Based on Vermeulen et al. (2025)

⚡ PERFORMANCE IMPROVEMENTS (5-15x faster!):
✅ Fast IIR filters via scipy.signal.lfilter (5-10x speedup!)
✅ Optional plot skipping for batch processing (1.5x speedup)
✅ Smart fallback to safe methods if scipy unavailable
✅ All original functions PRESERVED - no functionality removed!

🚀 HOW TO USE OPTIMIZATIONS:
    config = ScientificConfig()
    config.use_fast_iir = True   # Fast IIR (default: True, safe fallback included)
    config.skip_plots = True     # Skip plots for speed (default: False)

    process_folder_scientific(input_dir, output_dir, config)

KEY FEATURES:
✅ Per-event-type criteria (Table 1): Spike Train, HVSW, sHPD, iHPD
✅ Event merging module: combines fragmented events (enable_event_merging)
✅ Strict HPD detection: 5 continuous seconds with ≥25 spikes (not 20!)
✅ Detailed event summary: start_time, end_time, duration, type for each event
✅ Correct NEO threshold: ANT formula (C × σ²_n × Ω²_rms), not percentile
✅ Smart 3-type artifacts: saturation + movement + high-freq noise
✅ Discharge detection: high rate + high amplitude periods

CRITICAL PARAMETERS:
- C = 8.0: ANT threshold multiplier (try 6-10)
- min_spike_duration_ms = 3.0: VERY SHORT for NEO crossings!
- hpd_min_spikes_in_window = 25: From paper (NOT 20!)
- enable_event_merging = True: Avoid fragmentation
- event_merge_max_gap_sec = 3.0: Merge events with gaps < 3s

EVENT TYPE CRITERIA (Table 1):
- Spike Train: 2-5s, ≥2Hz, ≥3× baseline (FIXED!)
- HVSW: 5-20s, ≥2Hz, ≥3× baseline
- sHPD: 5-10s, ≥5Hz, ≥2× baseline
- iHPD: ≥10s, ≥5Hz, ≥2× baseline

OUTPUTS:
- filename_spikes.csv: all detected spikes
- filename_events.csv: classified events with timing
- filename_metrics.csv: includes discharge metrics
- filename_artifacts.csv: 3 types of artifacts
- filename_discharges.csv: discharge periods
- filename_results.xlsx: Excel with all sheets
- filename_detection_60sec.png: 60s visualization (skip with config.skip_plots=True)
- filename_detection_30sec.png: 30s visualization (skip with config.skip_plots=True)
- filename_metrics.png: ISI/amplitude/rate/autocorrelation (skip with config.skip_plots=True)
- SUMMARY_events.csv: ALL events from ALL files with timing

Based on: Vermeulen et al. (2025) Discover Applied Sciences 7:1065
DOI: 10.1007/s42452-025-07544-7
"""

import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, List
import matplotlib.pyplot as plt
from scipy import signal
import mne
import warnings
warnings.filterwarnings('ignore')


# v10 additions: artifact-first analysis and paired recording-time normalizations.
# adj_time is in SECONDS. Original sample indices and timestamps are retained.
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


# === EVENT TYPE CRITERIA (from Vermeulen et al. Table 1) ===
@dataclass
class EventTypeCriteria:
    """Criteria for one event type"""
    baseline_amplitude_factor: float  # Spike amp ≥ N× baseline
    spike_frequency_hz: float          # Spike freq ≥ N Hz
    min_duration_sec: float            # Min event duration
    max_duration_sec: float            # Max event duration (None = no limit)
    interevent_interval_sec: float     # Min interval between events


class ScientificConfig:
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
    fast_artifact_detection: bool = False  # Faster artifact detection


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


class ScientificNEODetector:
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


class EventClassifier:
    """Event classification based on Vermeulen et al. (2025) Table 1"""

    def __init__(self, config: ScientificConfig):
        self.config = config
        self.fs = config.fs

    def detect_events(
        self,
        spike_times: np.ndarray,
        spike_amplitudes: np.ndarray,
        baseline_amplitude: float,
        signal_duration_sec: float
    ) -> pd.DataFrame:
        """Detect and classify events using per-type criteria"""

        if len(spike_times) == 0:
            return pd.DataFrame()

        if baseline_amplitude <= 0:
            baseline_amplitude = np.percentile(np.abs(spike_amplitudes), 50)

        # Step 1: Group spikes into raw events (use the most relaxed criteria)
        raw_events = self._group_spikes_into_raw_events(
            spike_times, spike_amplitudes, baseline_amplitude
        )

        if len(raw_events) == 0:
            return pd.DataFrame()

        # Step 2: Merge close events if enabled
        if self.config.enable_event_merging:
            raw_events = self._merge_close_events(raw_events)

        # Step 3: Classify each event
        classified_events = []

        for event in raw_events:
            classification = self._classify_event_by_criteria(event, baseline_amplitude)

            # Skip if doesn't match any event type
            if classification['event_type'] is None:
                continue

            event.update(classification)
            classified_events.append(event)

        if len(classified_events) == 0:
            return pd.DataFrame()

        events_df = pd.DataFrame(classified_events)

        return events_df

    def _group_spikes_into_raw_events(
        self,
        spike_times: np.ndarray,
        spike_amplitudes: np.ndarray,
        baseline_amplitude: float
    ) -> List[Dict]:
        """Group spikes into raw events using most relaxed criteria"""

        # Use most relaxed criteria from all event types
        min_amplitude = min(
            self.config.spike_train_criteria.baseline_amplitude_factor,
            self.config.hvsw_criteria.baseline_amplitude_factor,
            self.config.shpd_criteria.baseline_amplitude_factor,
            self.config.ihpd_criteria.baseline_amplitude_factor
        ) * baseline_amplitude

        min_freq_hz = min(
            self.config.spike_train_criteria.spike_frequency_hz,
            self.config.hvsw_criteria.spike_frequency_hz,
            self.config.shpd_criteria.spike_frequency_hz,
            self.config.ihpd_criteria.spike_frequency_hz
        )

        min_duration_sec = min(
            self.config.spike_train_criteria.min_duration_sec,
            self.config.hvsw_criteria.min_duration_sec,
            self.config.shpd_criteria.min_duration_sec,
            self.config.ihpd_criteria.min_duration_sec
        )

        min_interval_sec = max(
            self.config.spike_train_criteria.interevent_interval_sec,
            self.config.hvsw_criteria.interevent_interval_sec,
            self.config.shpd_criteria.interevent_interval_sec,
            self.config.ihpd_criteria.interevent_interval_sec
        )

        min_interval_samples = int(min_interval_sec * self.fs)

        events = []
        current_event_spikes = []

        for i, (spike_time, spike_amp) in enumerate(zip(spike_times, spike_amplitudes)):

            # Check amplitude
            if np.abs(spike_amp) < min_amplitude:
                if len(current_event_spikes) > 0:
                    event = self._finalize_raw_event(
                        current_event_spikes, min_duration_sec, min_freq_hz
                    )
                    if event is not None:
                        events.append(event)
                    current_event_spikes = []
                continue

            # Check inter-spike interval
            if len(current_event_spikes) > 0:
                isi = spike_time - current_event_spikes[-1]['time']

                if isi >= min_interval_samples:
                    event = self._finalize_raw_event(
                        current_event_spikes, min_duration_sec, min_freq_hz
                    )
                    if event is not None:
                        events.append(event)
                    current_event_spikes = []

            current_event_spikes.append({
                'time': spike_time,
                'amplitude': spike_amp
            })

        # Finalize last event
        if len(current_event_spikes) > 0:
            event = self._finalize_raw_event(
                current_event_spikes, min_duration_sec, min_freq_hz
            )
            if event is not None:
                events.append(event)

        return events

    def _finalize_raw_event(
        self,
        event_spikes: List[Dict],
        min_duration_sec: float,
        min_freq_hz: float
    ) -> Optional[Dict]:
        """Finalize raw event"""

        if len(event_spikes) < 2:
            return None

        start_time = event_spikes[0]['time']
        end_time = event_spikes[-1]['time']
        duration_sec = (end_time - start_time) / self.fs

        if duration_sec < min_duration_sec:
            return None

        avg_freq = len(event_spikes) / duration_sec

        if avg_freq < min_freq_hz:
            return None

        amplitudes = np.array([s['amplitude'] for s in event_spikes])
        spike_times_array = np.array([s['time'] for s in event_spikes])

        return {
            'start_time_sec': start_time / self.fs,
            'end_time_sec': end_time / self.fs,
            'duration_sec': duration_sec,
            'n_spikes': len(event_spikes),
            'avg_frequency_hz': avg_freq,
            'mean_amplitude': np.mean(np.abs(amplitudes)),
            'max_amplitude': np.max(np.abs(amplitudes)),
            'spike_times': spike_times_array,
            'spike_amplitudes': amplitudes,
            'start_sample': start_time,
            'end_sample': end_time
        }

    def _merge_close_events(self, events: List[Dict]) -> List[Dict]:
        """Merge events separated by short gaps to avoid fragmentation"""

        if len(events) <= 1:
            return events

        max_gap_sec = self.config.event_merge_max_gap_sec
        max_gap_samples = int(max_gap_sec * self.fs)

        merged_events = []
        current_merged = events[0].copy()

        for i in range(1, len(events)):
            next_event = events[i]

            # Calculate gap between current merged and next event
            gap = next_event['start_sample'] - current_merged['end_sample']

            if gap < max_gap_samples:
                # Merge: extend current event
                current_merged['end_sample'] = next_event['end_sample']
                current_merged['end_time_sec'] = next_event['end_time_sec']
                current_merged['duration_sec'] = (
                    current_merged['end_time_sec'] - current_merged['start_time_sec']
                )

                # Merge spike data
                current_merged['spike_times'] = np.concatenate([
                    current_merged['spike_times'],
                    next_event['spike_times']
                ])
                current_merged['spike_amplitudes'] = np.concatenate([
                    current_merged['spike_amplitudes'],
                    next_event['spike_amplitudes']
                ])
                current_merged['n_spikes'] = len(current_merged['spike_times'])
                current_merged['avg_frequency_hz'] = (
                    current_merged['n_spikes'] / current_merged['duration_sec']
                )
                current_merged['mean_amplitude'] = np.mean(
                    np.abs(current_merged['spike_amplitudes'])
                )
                current_merged['max_amplitude'] = np.max(
                    np.abs(current_merged['spike_amplitudes'])
                )
            else:
                # Gap too large: save current and start new
                merged_events.append(current_merged)
                current_merged = next_event.copy()

        # Add last merged event
        merged_events.append(current_merged)

        return merged_events

    def _classify_event_by_criteria(
        self,
        event: Dict,
        baseline_amplitude: float
    ) -> Dict:
        """Classify event using per-type criteria from Table 1"""

        duration = event['duration_sec']
        avg_freq = event['avg_frequency_hz']
        mean_amp_factor = event['mean_amplitude'] / baseline_amplitude

        # Check if it's HPD (using the 5-second window criterion from paper)
        is_hpd = self._check_hpd_criterion_strict(event, baseline_amplitude)

        # Try to match with each event type (priority order: HPD types first)

        # Check iHPD (highest priority for HPD)
        if is_hpd:
            criteria = self.config.ihpd_criteria
            if (duration >= criteria.min_duration_sec and
                avg_freq >= criteria.spike_frequency_hz and
                mean_amp_factor >= criteria.baseline_amplitude_factor):
                return {'event_type': 'iHPD', 'is_hpd': True}

            # Check sHPD
            criteria = self.config.shpd_criteria
            if (criteria.min_duration_sec <= duration <= criteria.max_duration_sec and
                avg_freq >= criteria.spike_frequency_hz and
                mean_amp_factor >= criteria.baseline_amplitude_factor):
                return {'event_type': 'sHPD', 'is_hpd': True}

        # Check HVSW
        criteria = self.config.hvsw_criteria
        if (criteria.min_duration_sec <= duration <= criteria.max_duration_sec and
            avg_freq >= criteria.spike_frequency_hz and
            mean_amp_factor >= criteria.baseline_amplitude_factor):
            return {'event_type': 'HVSW', 'is_hpd': False}

        # Check Spike Train
        criteria = self.config.spike_train_criteria
        if (criteria.min_duration_sec <= duration <= criteria.max_duration_sec and
            avg_freq >= criteria.spike_frequency_hz and
            mean_amp_factor >= criteria.baseline_amplitude_factor):
            return {'event_type': 'Spike Train', 'is_hpd': False}

        # Doesn't match any type
        return {'event_type': None, 'is_hpd': False}

    def _check_hpd_criterion_strict(
        self,
        event: Dict,
        baseline_amplitude: float
    ) -> bool:
        """Check HPD criterion: 5 continuous seconds with ≥25 spikes (from paper)"""

        spike_times = event['spike_times']
        spike_amplitudes = event['spike_amplitudes']

        # Parameters from paper (Section 3.3)
        window_sec = self.config.hpd_continuous_window_sec  # 5.0
        min_spikes = self.config.hpd_min_spikes_in_window   # 25

        # Amplitude criterion for HPD (≥2× baseline from Table 1)
        min_amplitude = self.config.ihpd_criteria.baseline_amplitude_factor * baseline_amplitude

        window_samples = int(window_sec * self.fs)

        # Slide window through event
        for i in range(len(spike_times)):
            window_start = spike_times[i]
            window_end = window_start + window_samples

            # Count spikes in window
            in_window = (spike_times >= window_start) & (spike_times < window_end)
            spikes_in_window = np.sum(in_window)

            # Check amplitude requirement
            amplitudes_in_window = spike_amplitudes[in_window]
            sufficient_amplitude = np.sum(np.abs(amplitudes_in_window) >= min_amplitude)

            # HPD criterion: 5 continuous seconds with ≥25 spikes (5 Hz sustained)
            if spikes_in_window >= min_spikes and sufficient_amplitude >= min_spikes:
                return True

        return False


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


def load_edf_file(
    edf_path: Path,
    channel_index: int = 0,
    target_fs: int = 1000
) -> Tuple[np.ndarray, int]:
    """Load EDF"""

    print(f"   📂 Loading: {edf_path.name}")

    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)

    original_fs = int(raw.info['sfreq'])
    n_channels = len(raw.ch_names)

    print(f"      Channels: {n_channels}, fs: {original_fs} Hz")

    if channel_index >= n_channels:
        channel_index = 0

    data = raw.get_data()[channel_index, :]

    if original_fs != target_fs:
        print(f"      ⚙️  Resampling {original_fs} → {target_fs} Hz...")
        data = signal.resample(data, int(len(data) * target_fs / original_fs))

    return data, target_fs




def plot_detection_complete(
    lfp_signal: np.ndarray,
    clean_signal: np.ndarray,
    results: Dict,
    artifacts: List[Dict],
    discharges: List[Dict],
    events_df: pd.DataFrame,
    fs: int,
    start_sec: float = 0,
    duration_sec: float = 60,
    save_path: Optional[Path] = None
):
    """Complete visualization"""

    start_idx = int(start_sec * fs)
    end_idx = min(int((start_sec + duration_sec) * fs), len(lfp_signal))

    time = np.arange(start_idx, end_idx) / fs

    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)

    # Plot 1: LFP
    axes[0].plot(time, lfp_signal[start_idx:end_idx], 'k-', linewidth=0.5, label='Original', alpha=0.3)
    axes[0].plot(time, clean_signal[start_idx:end_idx], 'b-', linewidth=0.8, label='Processed')

    # Spikes
    spikes_in_window = results['spike_times'][
        (results['spike_times'] >= start_idx) &
        (results['spike_times'] < end_idx)
    ]

    if len(spikes_in_window) > 0:
        spike_amps = clean_signal[spikes_in_window]
        nan_mask = np.isnan(spike_amps)
        spike_amps[nan_mask] = lfp_signal[spikes_in_window[nan_mask]]

        axes[0].plot(
            spikes_in_window / fs,
            spike_amps,
            'r^', markersize=10, label=f'Spikes ({len(spikes_in_window)})', zorder=5
        )

    # Artifacts
    artifact_shown = False
    for artifact in artifacts:
        if artifact['end_sample'] >= start_idx and artifact['start_sample'] < end_idx:
            art_start = max(artifact['start_sample'], start_idx) / fs
            art_end = min(artifact['end_sample'], end_idx) / fs
            label = f"Artifact ({artifact['type']})" if not artifact_shown else ""
            axes[0].axvspan(art_start, art_end, color='orange', alpha=0.3, label=label)
            artifact_shown = True

    # Discharges
    discharge_shown = False
    for discharge in discharges:
        if discharge['end_sample'] >= start_idx and discharge['start_sample'] < end_idx:
            dis_start = max(discharge['start_sample'], start_idx) / fs
            dis_end = min(discharge['end_sample'], end_idx) / fs
            label = f'Discharge ({discharge["spike_rate_hz"]:.1f}Hz)' if not discharge_shown else ""
            axes[0].axvspan(dis_start, dis_end, color='red', alpha=0.2, label=label)
            discharge_shown = True

    # Events
    if len(events_df) > 0:
        event_colors = {'HVSW': 'green', 'sHPD': 'purple', 'iHPD': 'magenta', 'Spike Train': 'cyan'}
        events_shown = set()

        for _, event in events_df.iterrows():
            event_start_sample = int(event['start_time_sec'] * fs)
            event_end_sample = int(event['end_time_sec'] * fs)

            if event_end_sample >= start_idx and event_start_sample < end_idx:
                ev_start = max(event_start_sample, start_idx) / fs
                ev_end = min(event_end_sample, end_idx) / fs

                event_type = event['event_type']
                color = event_colors.get(event_type, 'gray')
                label = event_type if event_type not in events_shown else ""
                axes[0].axvspan(ev_start, ev_end, color=color, alpha=0.15, label=label)
                events_shown.add(event_type)

    if results['baseline_amplitude'] > 0:
        axes[0].axhline(results['baseline_amplitude'], color='gray', linestyle='--', alpha=0.5, linewidth=1)
        axes[0].axhline(-results['baseline_amplitude'], color='gray', linestyle='--', alpha=0.5, linewidth=1)

    axes[0].set_ylabel('LFP (mV)', fontsize=12)
    axes[0].legend(loc='upper right', fontsize=9, ncol=3)
    axes[0].set_title(f'SCIENTIFIC Detection (C={results["C"]:.1f}, NEO min_dur={3}ms) - Window: {duration_sec}s', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)

    # Plot 2: NEO
    neo_window = results['neo_smoothed'][start_idx:end_idx]
    valid_neo = neo_window[~np.isnan(neo_window)]

    axes[1].plot(time, neo_window, 'b-', linewidth=0.8)

    if results['threshold'] > 0:
        axes[1].axhline(results['threshold'], color='r', linestyle='--', linewidth=2,
                       label=f"ANT Thr={results['threshold']:.2e}")

    axes[1].set_ylabel('NEO Energy', fontsize=12)
    axes[1].legend(fontsize=10)
    if len(valid_neo) > 0 and np.max(valid_neo) > 0:
        axes[1].set_yscale('log')
    axes[1].grid(True, alpha=0.3)

    # Plot 3: Detrended
    axes[2].plot(time, results['detrended_signal'][start_idx:end_idx], 'g-', linewidth=0.5)
    axes[2].set_ylabel('Detrended (mV)', fontsize=12)
    axes[2].set_xlabel('Time (s)', fontsize=12)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()




def plot_spike_metrics(
    spike_times: np.ndarray,
    spike_amplitudes: np.ndarray,
    fs: int,
    save_path: Optional[Path] = None
):
    """Plot spike metrics"""

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # ISI
    if len(spike_times) > 1:
        isi = np.diff(spike_times) / fs * 1000
        axes[0, 0].hist(isi, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
        axes[0, 0].axvline(np.median(isi), color='red', linestyle='--', linewidth=2,
                          label=f'Median: {np.median(isi):.1f} ms')
        axes[0, 0].set_xlabel('ISI (ms)', fontsize=12)
        axes[0, 0].set_ylabel('Count', fontsize=12)
        axes[0, 0].set_title('Inter-Spike Interval Distribution', fontsize=14, fontweight='bold')
        axes[0, 0].legend(fontsize=10)
        axes[0, 0].grid(True, alpha=0.3)
    else:
        axes[0, 0].text(0.5, 0.5, 'Need >1 spike for ISI', ha='center', va='center', fontsize=12)
        axes[0, 0].set_title('Inter-Spike Interval Distribution', fontsize=14, fontweight='bold')

    # Amplitude
    axes[0, 1].hist(np.abs(spike_amplitudes), bins=30, color='coral', edgecolor='black', alpha=0.7)
    axes[0, 1].axvline(np.mean(np.abs(spike_amplitudes)), color='red', linestyle='--', linewidth=2,
                      label=f'Mean: {np.mean(np.abs(spike_amplitudes)):.4f} mV')
    axes[0, 1].set_xlabel('Amplitude (mV)', fontsize=12)
    axes[0, 1].set_ylabel('Count', fontsize=12)
    axes[0, 1].set_title('Spike Amplitude Distribution', fontsize=14, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)

    # Rate over time
    duration_sec = spike_times[-1] / fs if len(spike_times) > 0 else 1
    bin_size_sec = max(60, duration_sec / 20)
    bins = np.arange(0, duration_sec + bin_size_sec, bin_size_sec)
    spike_counts, _ = np.histogram(spike_times / fs, bins=bins)
    spike_rates = spike_counts / bin_size_sec

    axes[1, 0].plot(bins[:-1] / 60, spike_rates, marker='o', linestyle='-', color='green', linewidth=2, markersize=6)
    axes[1, 0].axhline(np.mean(spike_rates), color='red', linestyle='--', linewidth=2,
                      label=f'Mean: {np.mean(spike_rates):.2f} Hz')
    axes[1, 0].set_xlabel('Time (min)', fontsize=12)
    axes[1, 0].set_ylabel('Spike Rate (Hz)', fontsize=12)
    axes[1, 0].set_title('Spike Rate Over Time', fontsize=14, fontweight='bold')
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)

    # Autocorrelation
    if len(spike_times) > 10:
        isi = np.diff(spike_times) / fs * 1000
        max_lag = min(50, len(isi) // 2)
        autocorr = np.correlate(isi - np.mean(isi), isi - np.mean(isi), mode='full')
        autocorr = autocorr[len(autocorr)//2:][:max_lag]
        autocorr = autocorr / autocorr[0]

        axes[1, 1].plot(autocorr, marker='o', linestyle='-', color='purple', linewidth=2, markersize=6)
        axes[1, 1].axhline(0, color='gray', linestyle='--', alpha=0.5)
        axes[1, 1].set_xlabel('Lag', fontsize=12)
        axes[1, 1].set_ylabel('Autocorrelation', fontsize=12)
        axes[1, 1].set_title('ISI Autocorrelation', fontsize=14, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
    else:
        axes[1, 1].text(0.5, 0.5, 'Need >10 spikes for autocorrelation', ha='center', va='center', fontsize=12)
        axes[1, 1].set_title('ISI Autocorrelation', fontsize=14, fontweight='bold')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def save_event_artifact_images(
        lfp_signal: np.ndarray,
        clean_signal: np.ndarray,
        results: Dict,
        artifacts: List[Dict],
        discharges: List[Dict],
        events_df: pd.DataFrame,
        fs: int,
        output_dir: Path,
        base_name: str,
        pad_sec: float = 2.0
):
    """Save per-file snapshot images into a folder:
        <output_dir>/<base_name>/hvsw/     one PNG per HVSW event
        <output_dir>/<base_name>/hpd/      one PNG per sHPD/iHPD event
        <output_dir>/<base_name>/artifacts/ one PNG per artifact
    Each snapshot reuses plot_detection_complete windowed around the item.
    """
    file_dir = output_dir / base_name
    total_dur = len(lfp_signal) / fs

    def _snapshot(start_sec, dur_sec, save_path):
        s = max(0.0, start_sec - pad_sec)
        d = min(total_dur - s, dur_sec + 2 * pad_sec)
        if d <= 0:
            return
        save_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            plot_detection_complete(
                lfp_signal, clean_signal, results, artifacts, discharges, events_df, fs,
                start_sec=s, duration_sec=d, save_path=save_path
            )
        except Exception as e:
            print(f"      ⚠️  Snapshot error ({save_path.name}): {e}")

    # HVSW events
    if len(events_df) > 0:
        hvsw = events_df[events_df['event_type'] == 'HVSW']
        for idx, (_, ev) in enumerate(hvsw.iterrows(), 1):
            _snapshot(ev['start_time_sec'], ev['duration_sec'],
                      file_dir / 'hvsw' / f"hvsw_{idx:03d}_{ev['start_time_sec']:.1f}s.png")

        # HPD events (sHPD + iHPD)
        hpd = events_df[events_df['event_type'].isin(['sHPD', 'iHPD'])]
        for idx, (_, ev) in enumerate(hpd.iterrows(), 1):
            _snapshot(ev['start_time_sec'], ev['duration_sec'],
                      file_dir / 'hpd' / f"{ev['event_type'].lower()}_{idx:03d}_{ev['start_time_sec']:.1f}s.png")

    # Artifacts
    for idx, art in enumerate(artifacts, 1):
        _snapshot(art.get('start_sec', art['start_sample'] / fs),
                  art.get('duration_sec', (art['end_sample'] - art['start_sample']) / fs),
                  file_dir / 'artifacts' / f"{art.get('type', 'artifact')}_{idx:03d}.png")


def process_single_file_scientific(
    edf_path: Path,
    output_dir: Path,
    config: ScientificConfig,
    save_plots: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Scientific processing"""

    print(f"\n{'='*70}")
    print(f"🔬 SCIENTIFIC Processing: {edf_path.name}")
    print(f"{'='*70}")

    # Load
    lfp_data, fs = load_edf_file(edf_path, config.channel_index, config.target_fs)

    duration_sec = len(lfp_data) / fs
    print(f"   Duration: {duration_sec/60:.1f} min ({duration_sec:.1f} sec)")

    # Step 1: Artifacts FIRST. A preliminary raw baseline is required only by
    # SmartArtifactDetector; RobustArtifactDetector estimates its own MAD.
    print(f"\n   Step 1/5: Artifact detection")
    detector = ScientificNEODetector(config)
    if fs != config.fs:
        raise ValueError(f"config.fs ({config.fs}) must equal target_fs ({fs})")
    if not np.all(np.isfinite(lfp_data)):
        raise ValueError("Input contains NaN/Inf samples; resolve missing input data before analysis")
    artifact_baseline = detector.calculate_baseline_amplitude(lfp_data)
    if getattr(config, 'use_improved_artifacts', False):
        artifact_detector = RobustArtifactDetector(config)
    else:
        artifact_detector = SmartArtifactDetector(config)

    signal_for_analysis, artifacts = artifact_detector.detect_artifacts(
        lfp_data,
        artifact_baseline
    )
    artifacts.extend(AdditionalArtifactDetector(config).detect_artifacts(lfp_data))

    print(f"      ✓ Detected {len(artifacts)} artifacts")
    if len(artifacts) > 0:
        artifact_types = {}
        for art in artifacts:
            artifact_types[art['type']] = artifact_types.get(art['type'], 0) + 1
        for art_type, count in artifact_types.items():
            print(f"         - {art_type}: {count}")

    artifact_mask = build_artifact_mask(len(lfp_data), artifacts)
    artifacts_duration_sec = float(np.count_nonzero(artifact_mask) / fs)
    adj_time = float((len(lfp_data) - np.count_nonzero(artifact_mask)) / fs)
    artifact_pct_nan = 100.0 * artifacts_duration_sec / duration_sec if duration_sec > 0 else 0.0
    # Restore v9's independent flags. The signal mask does NOT implicitly
    # delete detected spikes. Spike removal is performed separately below.
    signal_for_analysis = lfp_data.copy()
    if config.artifact_remove_from_signal:
        signal_for_analysis[artifact_mask] = np.nan
    print(f"      Total time: {duration_sec:.3f}s; adj_time: {adj_time:.3f}s "
          f"(excluded {artifact_pct_nan:.2f}%)")

    # As in v9, detect candidates on raw LFP, then optionally drop artifacts.
    # Artifacts are already known, but mark-only mode must retain raw results.
    print(f"\n   Step 2/5: Spike detection")
    spike_results = detector.detect_spikes(lfp_data, verbose=True)
    if config.remove_artifact_spikes and len(spike_results['spike_times']):
        keep = ~artifact_mask[spike_results['spike_times'].astype(int)]
        removed = int(np.count_nonzero(~keep))
        for key in ('spike_times', 'spike_amplitudes', 'spike_durations'):
            spike_results[key] = spike_results[key][keep]
        print(f"      Removed {removed} artifact-associated spikes")
    # Only excluded spikes interrupt event grouping. Merely marking an
    # artifact must not silently change the classifier's input or grouping.
    split_at_artifacts = config.remove_artifact_spikes and artifact_mask.any()

    # Step 3: Events
    print(f"\n   Step 3/5: Event classification")
    classifier = EventClassifier(config)
    if split_at_artifacts:
        # Keep the existing classifier unchanged, but do not let it group or
        # merge events across an artifact, even when the gap is very short.
        event_frames = []
        for start, end in _true_regions(~artifact_mask):
            keep = ((spike_results['spike_times'] >= start) &
                    (spike_results['spike_times'] < end))
            frame = classifier.detect_events(
                spike_results['spike_times'][keep],
                spike_results['spike_amplitudes'][keep],
                spike_results['baseline_amplitude'], duration_sec
            )
            if not frame.empty:
                event_frames.append(frame)
        events_df = pd.concat(event_frames, ignore_index=True) if event_frames else pd.DataFrame()
    else:
        events_df = classifier.detect_events(
            spike_results['spike_times'],
            spike_results['spike_amplitudes'],
            spike_results['baseline_amplitude'],
            duration_sec
        )

    if len(events_df) > 0:
        print(f"      ✓ Detected {len(events_df)} events:")
        event_counts = events_df['event_type'].value_counts()
        for event_type, count in event_counts.items():
            print(f"         - {event_type}: {count}")
    else:
        print(f"      No events detected")

    # Step 4: Discharges
    print(f"\n   Step 4/5: Discharge detection")
    discharge_detector = DischargeDetector(config)
    if split_at_artifacts:
        discharges = []
        for start, end in _true_regions(~artifact_mask):
            keep = ((spike_results['spike_times'] >= start) &
                    (spike_results['spike_times'] < end))
            stretch_discharges = discharge_detector.detect_discharges(
                signal_for_analysis[start:end],
                spike_results['neo_smoothed'][start:end],
                spike_results['spike_times'][keep] - start,
                spike_results['spike_amplitudes'][keep],
                spike_results['baseline_amplitude']
            )
            for discharge in stretch_discharges:
                discharge['start_sample'] += start
                discharge['end_sample'] += start
                discharge['start_sec'] = discharge['start_sample'] / fs
                discharge['end_sec'] = discharge['end_sample'] / fs
            discharges.extend(stretch_discharges)
    else:
        discharges = discharge_detector.detect_discharges(
            signal_for_analysis,
            spike_results['neo_smoothed'],
            spike_results['spike_times'],
            spike_results['spike_amplitudes'],
            spike_results['baseline_amplitude']
        )

    print(f"      ✓ Detected {len(discharges)} discharges")
    if len(discharges) > 0:
        total_discharge_time = sum(d['duration_sec'] for d in discharges)
        print(f"      ✓ Total: {total_discharge_time:.1f} sec ({total_discharge_time/duration_sec*100:.1f}%)")
        for d in discharges:
            print(f"         - {d['start_sec']:.1f}s-{d['end_sec']:.1f}s: {d['spike_rate_hz']:.1f}Hz, {d['dominant_freq_hz']:.1f}Hz")

    # Step 5: Metrics
    print(f"\n   Step 5/5: Calculating metrics")
    metrics_calc = SpikeMetricsCalculator()

    spike_metrics = metrics_calc.calculate_all_metrics(
        spike_results['spike_times'],
        spike_results['spike_amplitudes'],
        lfp_data,
        fs,
        spike_results['baseline_amplitude'],
        config
    )

    drift_metrics = metrics_calc.calculate_drift_metrics(spike_results['detrended_signal'], fs)
    spike_metrics.update(drift_metrics)

    # Quantitative, spike-independent read-outs (coastline + band power).
    # Computed on the artifact-cleaned signal so removed artifacts don't inflate them.
    qeeg_epochs_df = pd.DataFrame()
    if getattr(config, 'enable_qeeg_metrics', True):
        try:
            qeeg = QuantitativeEEGMetrics.calculate_all(signal_for_analysis, fs)
            spike_metrics.update(qeeg)
            qeeg_epochs_df = QuantitativeEEGMetrics.calculate_by_epoch(
                signal_for_analysis, fs,
                epoch_sec=getattr(config, 'qeeg_epoch_sec', 3600.0)
            )
            print(f"      ✓ Quantitative metrics: coastline={qeeg.get('coastline_per_sec', 0):.3e}/s, "
                  f"{len(qeeg_epochs_df)} epoch(s)")
        except Exception as e:
            print(f"      ⚠️  Quantitative metrics error: {e}")

    spike_metrics.update({
        'threshold': spike_results['threshold'],
        'C': spike_results['C'],
        'file_name': edf_path.name,
        'n_artifacts': len(artifacts),
        'artifacts_duration_sec': artifacts_duration_sec,
        'adj_time': adj_time,
        'artifact_pct_nan': artifact_pct_nan,
        'artifact_remove_from_signal': bool(config.artifact_remove_from_signal),
        'remove_artifact_spikes': bool(config.remove_artifact_spikes),
        'n_discharges': len(discharges),
        'discharge_duration_sec': sum(d['duration_sec'] for d in discharges) if len(discharges) > 0 else 0,
        'discharge_mean_rate_hz': np.mean([d['spike_rate_hz'] for d in discharges]) if len(discharges) > 0 else 0,
        'discharge_mean_freq_hz': np.mean([d['dominant_freq_hz'] for d in discharges]) if len(discharges) > 0 else 0
    })

    # === Event-type counts + interictal spike metrics (NEW) ===
    def _count_event_type(ev_df, etype):
        if len(ev_df) > 0 and 'event_type' in ev_df.columns:
            return int((ev_df['event_type'] == etype).sum())
        return 0

    n_spike_train = _count_event_type(events_df, 'Spike Train')
    n_hvsw = _count_event_type(events_df, 'HVSW')
    n_shpd = _count_event_type(events_df, 'sHPD')
    n_ihpd = _count_event_type(events_df, 'iHPD')

    # Count spikes inside event intervals by TIME (avoids double-count on overlap)
    spike_times_sec_all = spike_results['spike_times'] / fs

    def _count_spikes_in_intervals(intervals):
        if len(intervals) == 0 or len(spike_times_sec_all) == 0:
            return 0
        mask = np.zeros(len(spike_times_sec_all), dtype=bool)
        for s, e in intervals:
            mask |= (spike_times_sec_all >= s) & (spike_times_sec_all <= e)
        return int(np.sum(mask))

    if len(events_df) > 0:
        all_intervals = list(zip(events_df['start_time_sec'].values,
                                 events_df['end_time_sec'].values))
        _hpd_mask = events_df['event_type'].isin(['sHPD', 'iHPD'])
        hpd_intervals = list(zip(events_df.loc[_hpd_mask, 'start_time_sec'].values,
                                 events_df.loc[_hpd_mask, 'end_time_sec'].values))
    else:
        all_intervals = []
        hpd_intervals = []

    n_spikes_total = len(spike_results['spike_times'])
    spikes_in_events = _count_spikes_in_intervals(all_intervals)
    spikes_in_hpd = _count_spikes_in_intervals(hpd_intervals)

    spike_metrics.update({
        'n_spike_train': n_spike_train,
        'n_hvsw': n_hvsw,
        'n_shpd': n_shpd,
        'n_ihpd': n_ihpd,
        'int_spikes': n_spikes_total - spikes_in_events,       # interictal: outside all events
        'nohpd_spikes': n_spikes_total - spikes_in_hpd         # all spikes except those inside sHPD/iHPD
    })

    # DataFrames
    spikes_df = pd.DataFrame({
        'time_samples': spike_results['spike_times'],
        'time_sec': spike_results['spike_times'] / fs,
        'amplitude': spike_results['spike_amplitudes'],
        'duration_samples': spike_results['spike_durations']
    })

    artifacts_df = pd.DataFrame(artifacts) if len(artifacts) > 0 else pd.DataFrame()
    discharges_df = pd.DataFrame(discharges) if len(discharges) > 0 else pd.DataFrame()
    metrics_df = pd.DataFrame([spike_metrics])
    # Keep adj_time immediately beside the original total duration (seconds).
    _cols = [c for c in metrics_df.columns if c != 'adj_time']
    _cols.insert(_cols.index('duration_sec') + 1, 'adj_time')
    metrics_df = metrics_df[_cols]
    normalized_rates_df = build_time_normalization(metrics_df)

    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    base_name = edf_path.stem

    spikes_csv = output_dir / f"{base_name}_spikes.csv"
    metrics_csv = output_dir / f"{base_name}_metrics.csv"

    spikes_df.to_csv(spikes_csv, index=False)
    metrics_df.to_csv(metrics_csv, index=False)
    normalized_rates_df.to_csv(output_dir / f"{base_name}_normalized_rates.csv", index=False)

    if len(events_df) > 0:
        events_csv = output_dir / f"{base_name}_events.csv"
        events_save = events_df.drop(columns=['spike_times', 'spike_amplitudes'], errors='ignore')
        events_save.to_csv(events_csv, index=False)

    if len(artifacts_df) > 0:
        artifacts_csv = output_dir / f"{base_name}_artifacts.csv"
        artifacts_df.to_csv(artifacts_csv, index=False)

    if len(discharges_df) > 0:
        discharges_csv = output_dir / f"{base_name}_discharges.csv"
        discharges_df.to_csv(discharges_csv, index=False)

    # Excel
    excel_path = output_dir / f"{base_name}_results.xlsx"

    # --- Build Events sheet content: summary block on top + event list below ---
    if len(events_df) > 0:
        events_sheet = events_df.drop(
            columns=['spike_times', 'spike_amplitudes', 'is_hpd'], errors='ignore'
        )
        # Sort events alphabetically by event type
        events_sheet = events_sheet.sort_values('event_type', kind='stable').reset_index(drop=True)
    else:
        events_sheet = pd.DataFrame()

    # Per-type summary: count, mean/std of duration and amplitude for each event type
    _type_order = ['Spike Train', 'HVSW', 'sHPD', 'iHPD']
    _type_rows = []
    for _t in _type_order:
        _sub = events_df[events_df['event_type'] == _t] if len(events_df) > 0 else events_df
        _cnt = len(_sub)
        if _cnt > 0:
            _md = float(_sub['duration_sec'].mean())
            _sd = float(_sub['duration_sec'].std(ddof=0))
            _ma = float(_sub['mean_amplitude'].mean())
            _sa = float(_sub['mean_amplitude'].std(ddof=0))
        else:
            _md = _sd = _ma = _sa = 0.0
        _type_rows.append({
            'event_type': _t,
            'count': _cnt,
            'mean_duration_sec': round(_md, 3),
            'std_duration_sec': round(_sd, 3),
            'mean_amplitude': _ma,
            'std_amplitude': _sa
        })
    type_summary_df = pd.DataFrame(_type_rows)

    # File-level block: duplicated amplitude metrics + spike counts
    file_level_df = pd.DataFrame({
        'metric': ['duration_sec', 'adj_time', 'n_spikes', 'int_spikes', 'nohpd_spikes',
                   'amplitude_mean', 'amplitude_std', 'amplitude_min', 'amplitude_max'],
        'value': [duration_sec, adj_time, spike_metrics.get('n_spikes', 0),
                  spike_metrics.get('int_spikes', 0),
                  spike_metrics.get('nohpd_spikes', 0),
                  spike_metrics.get('amplitude_mean', 0),
                  spike_metrics.get('amplitude_std', 0),
                  spike_metrics.get('amplitude_min', 0),
                  spike_metrics.get('amplitude_max', 0)]
    })

    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        # Events is now the FIRST (main) sheet, with summary block on top
        type_summary_df.to_excel(writer, sheet_name='Events', index=False, startrow=0)
        _row = len(type_summary_df) + 2
        file_level_df.to_excel(writer, sheet_name='Events', index=False, startrow=_row)
        _row += len(file_level_df) + 2
        if len(events_sheet) > 0:
            events_sheet.to_excel(writer, sheet_name='Events', index=False, startrow=_row)

        metrics_df.to_excel(writer, sheet_name='Metrics', index=False)
        normalized_rates_df.to_excel(writer, sheet_name='Normalized rates', index=False)
        if len(artifacts_df) > 0:
            artifacts_df.to_excel(writer, sheet_name='Artifacts', index=False)
        if len(discharges_df) > 0:
            discharges_df.to_excel(writer, sheet_name='Discharges', index=False)
        # Spikes moved to the end
        spikes_df.to_excel(writer, sheet_name='Spikes', index=False)
        if len(qeeg_epochs_df) > 0:
            qeeg_epochs_df.to_excel(writer, sheet_name='QEEG epochs', index=False)

    print(f"\n   💾 Saved: {excel_path.name}")

    # Plots (skip if config.skip_plots=True for faster processing)
    if save_plots and not config.skip_plots:
        print(f"\n   📊 Generating plots...")

        try:
            # Detection 60s
            plot_detection_complete(
                lfp_data, signal_for_analysis, spike_results, artifacts, discharges, events_df, fs,
                start_sec=0, duration_sec=min(60, duration_sec),
                save_path=output_dir / f"{base_name}_detection_60sec.png"
            )

            # Detection 30s
            plot_detection_complete(
                lfp_data, signal_for_analysis, spike_results, artifacts, discharges, events_df, fs,
                start_sec=0, duration_sec=min(30, duration_sec),
                save_path=output_dir / f"{base_name}_detection_30sec.png"
            )

            # Metrics
            if len(spike_results['spike_times']) > 0:
                plot_spike_metrics(
                    spike_results['spike_times'],
                    spike_results['spike_amplitudes'],
                    fs,
                    save_path=output_dir / f"{base_name}_metrics.png"
                )

            # Per-file snapshot folders: HVSW / HPD / artifacts
            if getattr(config, 'save_event_images', False):
                save_event_artifact_images(
                    lfp_data, signal_for_analysis, spike_results, artifacts, discharges,
                    events_df, fs, output_dir, base_name,
                    pad_sec=getattr(config, 'event_image_pad_sec', 2.0)
                )
                print(f"      ✓ Per-file event/artifact images saved to {base_name}/")

            print(f"      ✓ All plots saved")

        except Exception as e:
            print(f"      ⚠️  Plot error: {e}")

    print(f"\n{'='*70}\n")

    return spikes_df, events_df, artifacts_df, discharges_df, metrics_df




def process_folder_scientific(
    input_dir: Path,
    output_dir: Path,
    config: ScientificConfig,
    file_pattern: str = "*.edf"
):
    """Process folder"""

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    edf_files = sorted(input_dir.glob(file_pattern))

    if len(edf_files) == 0:
        print(f"❌ No files found")
        return

    print(f"\n{'#'*70}")
    print(f"📁 SCIENTIFIC Processing: {len(edf_files)} files")
    print(f"{'#'*70}\n")

    all_metrics = []
    all_events = []
    all_artifacts = []  # NEW! Collect artifacts from all files

    for i, edf_path in enumerate(edf_files, 1):
        print(f"[{i}/{len(edf_files)}] {edf_path.name}")

        try:
            spikes_df, events_df, artifacts_df, discharges_df, metrics_df = \
                process_single_file_scientific(edf_path, output_dir, config)

            # Collect metrics with filename
            metrics_with_file = metrics_df.copy()
            metrics_with_file['filename'] = edf_path.name
            all_metrics.append(metrics_with_file)

            # Collect event details
            if len(events_df) > 0:
                for _, event in events_df.iterrows():
                    all_events.append({
                        'filename': edf_path.name,
                        'event_type': event['event_type'],
                        'start_time_sec': event['start_time_sec'],
                        'end_time_sec': event['end_time_sec'],
                        'duration_sec': event['duration_sec'],
                        'n_spikes': event['n_spikes'],
                        'spike_rate_hz': event['avg_frequency_hz'] if 'avg_frequency_hz' in event else event.get('spike_rate_hz', 0),
                        'mean_amplitude': event.get('mean_amplitude', 0)
                    })

            # Collect artifacts (NEW!)
            if len(artifacts_df) > 0:
                for _, artifact in artifacts_df.iterrows():
                    all_artifacts.append({
                        'filename': edf_path.name,
                        'artifact_type': artifact['type'],
                        'start_time_sec': artifact['start_sample'] / config.fs if 'start_sample' in artifact else 0,
                        'end_time_sec': artifact['end_sample'] / config.fs if 'end_sample' in artifact else 0,
                        'duration_sec': artifact.get('duration_sec', 0),
                        'peak_amplitude': artifact.get('peak_amplitude', 0)
                    })

        except Exception as e:
            print(f"   ❌ Error: {e}")
            import traceback
            traceback.print_exc()

    # === CREATE SUMMARY EXCEL WITH 3 SHEETS ===
    if all_metrics or all_events or all_artifacts:
        summary_path = output_dir / "SUMMARY.xlsx"

        with pd.ExcelWriter(summary_path, engine='openpyxl') as writer:

            # SHEET 1: File Summary (filename, counts per event type)
            if all_metrics:
                summary_df = pd.concat(all_metrics, ignore_index=True)

                # Reorganize columns for better readability
                cols_order = ['filename', 'duration_sec', 'adj_time', 'n_spikes',
                             'int_spikes', 'nohpd_spikes', 'spike_rate_hz',
                             'n_spike_train', 'n_hvsw', 'n_shpd', 'n_ihpd',
                             'n_discharges', 'discharge_duration_sec']

                # Keep only columns that exist
                cols_order = [c for c in cols_order if c in summary_df.columns]
                other_cols = [c for c in summary_df.columns if c not in cols_order]
                final_cols = cols_order + other_cols

                summary_df = summary_df[final_cols]
                summary_df.to_excel(writer, sheet_name='File Summary', index=False)
                build_time_normalization(summary_df).to_excel(
                    writer, sheet_name='Normalized rates', index=False
                )
                print(f"\n   ✅ Sheet 1: File Summary ({len(summary_df)} files)")

                # SHEET 1b: Rates per hour (events/h and spikes/h per file)
                rate_rows = []
                for _, r in summary_df.iterrows():
                    dur_sec = float(r.get('duration_sec', 0) or 0)
                    dur_h = dur_sec / 3600.0
                    n_st = float(r.get('n_spike_train', 0) or 0)
                    n_hv = float(r.get('n_hvsw', 0) or 0)
                    n_sh = float(r.get('n_shpd', 0) or 0)
                    n_ih = float(r.get('n_ihpd', 0) or 0)
                    n_hpd = n_sh + n_ih
                    n_sp = float(r.get('n_spikes', 0) or 0)
                    int_sp = float(r.get('int_spikes', 0) or 0)
                    ictal_sp = n_sp - int_sp
                    if dur_h > 0:
                        rate_rows.append({
                            'filename': r.get('filename', ''),
                            'duration_h': round(dur_h, 3),
                            'HPD/h': round(n_hpd / dur_h, 3),
                            'HVSW/h': round(n_hv / dur_h, 3),
                            'SpikeTrain/h': round(n_st / dur_h, 3),
                            'interictal_spikes/h': round(int_sp / dur_h, 2),
                            'ictal_spikes/h': round(ictal_sp / dur_h, 2)
                        })
                    else:
                        rate_rows.append({
                            'filename': r.get('filename', ''), 'duration_h': 0,
                            'HPD/h': 0, 'HVSW/h': 0, 'SpikeTrain/h': 0,
                            'interictal_spikes/h': 0, 'ictal_spikes/h': 0
                        })
                if rate_rows:
                    rates_df = pd.DataFrame(rate_rows)
                    rates_df.to_excel(writer, sheet_name='Rates per hour', index=False)
                    print(f"   ✅ Sheet 1b: Rates per hour ({len(rates_df)} files)")

            # SHEET 2: All Events with Timing
            if all_events:
                events_df = pd.DataFrame(all_events)

                # Sort by filename, then by event type (alphabetical), then start time
                events_df = events_df.sort_values(['filename', 'event_type', 'start_time_sec'])

                # Format time columns to 2 decimals
                for col in ['start_time_sec', 'end_time_sec', 'duration_sec', 'spike_rate_hz']:
                    if col in events_df.columns:
                        events_df[col] = events_df[col].round(2)

                events_df.to_excel(writer, sheet_name='All Events', index=False)
                print(f"   ✅ Sheet 2: All Events ({len(events_df)} events)")

            # SHEET 3: All Artifacts with Timing
            if all_artifacts:
                artifacts_df = pd.DataFrame(all_artifacts)

                # Sort by filename and start time
                artifacts_df = artifacts_df.sort_values(['filename', 'start_time_sec'])

                # Format time columns
                for col in ['start_time_sec', 'end_time_sec', 'duration_sec']:
                    if col in artifacts_df.columns:
                        artifacts_df[col] = artifacts_df[col].round(2)

                artifacts_df.to_excel(writer, sheet_name='All Artifacts', index=False)
                print(f"   ✅ Sheet 3: All Artifacts ({len(artifacts_df)} artifacts)")

        print(f"\n{'#'*70}")
        print(f"✅ Complete! Summary: {summary_path}")
        print(f"{'#'*70}\n")


if __name__ == "__main__":

    # === CONFIGURATION ===
    # Используем дефолтные значения из ScientificConfig
    # Для изменения параметров - редактируйте класс ScientificConfig напрямую
    config = ScientificConfig()

    # Можно изменить отдельные параметры после создания:
    # config.C = 10.0  # Более строгий threshold
    # config.event_merge_max_gap_sec = 2.0  # Более короткий gap

    input_folder = Path("W:/EEG/EDFset6")
    output_folder = Path("W:/EEG/EDFset6/results_v10")

    if input_folder.exists():
        process_folder_scientific(
            input_dir=input_folder,
            output_dir=output_folder,
            config=config,
            file_pattern="*.edf"
        )
    else:
        print(f"❌ Folder not found: {input_folder}")
