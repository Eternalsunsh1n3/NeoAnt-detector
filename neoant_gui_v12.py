"""NEO+ANT GUI v12. Default: current v11 settings. Run: python neoant_gui_v12.py."""

import copy
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import traceback


NUMBER_FIELDS = (
    ("C", "Коэффициент ANT (C)", "26"),
    ("min_spike_duration_ms", "Мин. длительность спайка, мс", "20"),
    ("max_spike_duration_ms", "Макс. длительность спайка, мс", "200"),
    ("min_spike_amplitude_baseline", "Мин. амплитуда, × baseline", "1.5"),
)
FILTER_FIELDS = (
    ("bandpass_low_hz", "Нижняя граница, Гц", "2"),
    ("bandpass_high_hz", "Верхняя граница, Гц", "200"),
)
ARTIFACT_OPTIONS = (
    ("enable_artifact_detection", "Обнаруживать артефакты"),
    ("local_artifact_detection", "Искать локальные выбросы"),
    ("flatline_detection", "Искать плоские участки сигнала"),
    ("repeated_samples_detection", "Искать повторяющиеся отсчёты"),
    ("artifact_remove_from_signal", "Маскировать артефакты в сигнале для QEEG и графиков"),
    ("remove_artifact_spikes", "Исключать спайки в интервалах артефактов"),
)
# Key, label, reference value for stock v11, lower and upper limits.
# An empty override leaves the imported detector's own default in effect.
ADVANCED_GROUPS = {
    "Спайки и baseline": (
        ("channel_index", "Индекс канала EDF (с нуля)", 0, 0, None),
        ("refractory_period_ms", "Рефрактерный интервал, мс", 20.0, 0, None),
        ("merge_window_ms", "Окно слияния спайков, мс", 20.0, 0, None),
        ("merge_close_spikes", "Сливать близкие спайки", True, None, None),
        ("baseline_window_sec", "Окно baseline, с", 30.0, 0.001, None),
        ("baseline_analysis_sec", "Участок внутри окна baseline, с", 20.0, 0.001, None),
        ("baseline_percentile", "Перцентиль baseline, %", 90.0, 0, 100),
        ("ant_use_threshold_floor", "Включить нижнюю границу ANT", False, None, None),
        ("ant_threshold_floor_percentile", "Перцентиль нижней границы ANT, %", 85.0, 0, 100),
        ("remove_outliers", "Заменять выбросы перед полосовым фильтром", True, None, None),
        ("outlier_sigma_threshold", "Порог выбросов, × SD", 10.0, 0.001, None),
    ),
    "Артефакты": (
        ("saturation_detection", "Искать насыщение", True, None, None),
        ("saturation_rail_frac", "Порог насыщения, доля максимума", 0.98, 0.001, 1),
        ("saturation_min_duration_ms", "Мин. длительность насыщения, мс", 5.0, 0.001, None),
        ("movement_detection", "Искать артефакты движения", True, None, None),
        ("movement_mad_factor", "Порог движения, × робастная SD", 8.0, 0.001, None),
        ("movement_min_duration_ms", "Мин. длительность движения, мс", 50.0, 0.001, None),
        ("artifact_buffer_sec", "Буфер дополнительных артефактов, с", 0.5, 0, None),
        ("artifact_merge_gap_ms", "Промежуток для слияния артефактов, мс", 200.0, 0, None),
        ("return_hold_ms", "Удержание сигнала у baseline, мс", 100.0, 0.001, None),
        ("return_k_mad", "Граница возврата, × робастная SD", 2.0, 0.001, None),
        ("return_max_extend_sec", "Лимит расширения артефакта, с", 5.0, 0, None),
        ("local_mad_detection", "Локальный детектор MAD", True, None, None),
        ("local_rms_detection", "Локальный детектор RMS", True, None, None),
        ("local_derivative_detection", "Локальный детектор производной", True, None, None),
        ("local_window_sec", "Окно локальных признаков, с", 0.25, 0.001, None),
        ("local_reference_sec", "Окно локального фона, с", 30.0, 0.001, None),
        ("local_mad_z", "Порог локального MAD, z", 8.0, 0.001, None),
        ("local_rms_z", "Порог локального RMS, z", 8.0, 0.001, None),
        ("local_derivative_z", "Порог производной, z", 12.0, 0.001, None),
        ("local_min_ratio", "Мин. отношение к локальному фону", 3.0, 1, None),
        ("local_min_duration_ms", "Мин. длительность локального выброса, мс", 500.0, 0.001, None),
        ("derivative_min_duration_ms", "Мин. длительность скачка производной, мс", 5.0, 0.001, None),
        ("flatline_min_duration_ms", "Мин. длительность плоского участка, мс", 100.0, 0.001, None),
        ("flatline_relative_tolerance", "Допуск плоского участка, доля робастной SD", 0.001, 0, None),
        ("flatline_abs_tolerance", "Абсолютный допуск плоского участка, В", 0.0, 0, None),
        ("repeated_samples_min_duration_ms", "Мин. длительность повторов, мс", 100.0, 0.001, None),
    ),
    "События и экспорт": (
        ("hpd_continuous_window_sec", "Окно подтверждения HPD, с", 5.0, 0.001, None),
        ("hpd_min_spikes_in_window", "Мин. число спайков в окне HPD", 25, 1, None),
        ("enable_event_merging", "Сливать близкие события", True, None, None),
        ("event_group_gap_sec", "Разрыв между событиями при группировке, с", 3.0, 0.001, None),
        ("event_merge_max_gap_sec", "Допустимый промежуток между событиями, с", 1.0, 0, None),
        ("max_isi_for_burst_ms", "Макс. ISI внутри пачки, мс", 100.0, 0.001, None),
        ("min_spikes_in_burst", "Мин. число спайков в пачке", 3, 2, None),
        ("qeeg_epoch_sec", "Длительность эпохи QEEG, с", 3600.0, 0.001, None),
        ("event_image_pad_sec", "Поля на графике события, с", 2.0, 0, None),
    ),
}
for event, key, defaults in (
    ("Spike Train", "spike_train", (3.0, 2.0, 2.0, 5.0, 3.0)),
    ("HVSW", "hvsw", (3.0, 2.0, 5.0, 20.0, 3.0)),
    ("sHPD", "shpd", (2.0, 5.0, 5.0, 10.0, 3.0)),
    ("iHPD", "ihpd", (2.0, 5.0, 10.0, None, 3.0)),
):
    labels = (
        ("baseline_amplitude_factor", "амплитуда, × baseline"),
        ("spike_frequency_hz", "мин. частота, Гц"),
        ("min_duration_sec", "мин. длительность, с"),
        ("max_duration_sec", "макс. длительность, с"),
        ("interevent_interval_sec", "интервал между событиями, с"),
    )
    ADVANCED_GROUPS[event] = tuple(
        (f"{key}_criteria.{name}", label, default, 0.001, None)
        for (name, label), default in zip(labels, defaults)
        if name != "interevent_interval_sec" and default is not None
    )


def parse_advanced(raw, spec):
    key, label, default, lower, upper = spec
    value = raw.strip().lower().replace(",", ".")
    if isinstance(default, bool):
        if value in ("да", "1", "true"):
            return True
        if value in ("нет", "0", "false"):
            return False
        raise ValueError(f"«{label}»: введи «да» или «нет».")
    try:
        number = int(value) if isinstance(default, int) else float(value)
    except ValueError:
        raise ValueError(f"«{label}»: введи {'целое ' if isinstance(default, int) else ''}число.") from None
    if not math.isfinite(number) or (lower is not None and number < lower) or (upper is not None and number > upper):
        raise ValueError(f"«{label}»: допустимый диапазон {lower}–{upper if upper is not None else '∞'}.")
    return number


def install_notch(detector, config, notch):
    """Install the optional filter only in the worker's NEO preprocessing."""
    import numpy as np
    from scipy import signal

    frequency, quality = notch["frequency_hz"], notch["q"]
    nyquist = config.fs / 2
    if not 1 <= frequency < nyquist or not 0 < quality or not math.isfinite(quality):
        raise ValueError(f"Notch: частота должна быть от 1 до {nyquist:g} Гц (верхняя граница исключена), а Q положительным.")
    ceiling = min(nyquist, config.bandpass_high_hz) if config.apply_bandpass_filter else nyquist
    frequencies = [frequency]
    if notch["harmonics"]:
        frequencies.extend(
            harmonic for harmonic in np.arange(2, min(10, math.floor(ceiling / frequency)) + 1) * frequency
            if harmonic < nyquist
        )
    sections = np.vstack([
        signal.tf2sos(*signal.iirnotch(hz, quality, fs=config.fs))
        for hz in frequencies
    ])
    print("Notch перед NEO: " + ", ".join(f"{hz:g}" for hz in frequencies) + f" Гц (Q={quality:g})")

    class NotchDetector(detector.ScientificNEODetector):
        def preprocess_signal(self, samples):
            # The base class already separates nonfinite stretches by calling
            # this method on each valid slice.
            if np.isfinite(samples).all():
                padlen = 3 * (2 * len(sections) + 1)
                if len(samples) > padlen:
                    samples = signal.sosfiltfilt(sections, samples, padlen=padlen)
                else:
                    print("Notch пропущен: участок слишком короткий для выбранного фильтра.")
            return super().preprocess_signal(samples)

    detector.ScientificNEODetector = NotchDetector


STAGES = {
    "Loading:": ("1. Загрузка EDF", "#244a73"),
    "Step 1/5:": ("2. Поиск артефактов", "#844511"),
    "Step 2/5:": ("3. Детекция спайков", "#693a9e"),
    "Step 3/5:": ("4. Классификация событий", "#225e73"),
    "Step 4/5:": ("5. Обработка разрядов", "#9b3350"),
    "Step 5/5:": ("6. Метрики и запись таблиц", "#396029"),
    "Generating plots": ("7. Построение графиков", "#554687"),
}
EXCEL_SHEETS = {
    "По записи": {
        "Metrics": "Основные метрики",
        "Events": "События",
        "Spikes": "Спайки",
        "Artifacts": "Артефакты",
        "Discharges": "Разряды",
        "Normalized rates": "Нормированные частоты",
        "QEEG epochs": "Количественная ЭЭГ по эпохам",
    },
    "SUMMARY.xlsx": {
        "File Summary": "Сводка по файлам",
        "Rates per hour": "Частоты в час",
        "Normalized rates": "Нормированные частоты",
        "All Events": "Все события",
        "All Artifacts": "Все артефакты",
    },
}
REQUIRED_SHEETS = {"Metrics", "File Summary"}
OVERVIEW_MIN_SPIKES = 3
OVERVIEW_SEED = 0


def pick_overview_window(spike_times, samples, fs, duration_sec, rng):
    """Choose among windows with >=3 retained spikes, or the best available."""
    import numpy as np

    width = min(samples, max(1, int(round(duration_sec * fs))))
    spikes = np.asarray(spike_times, dtype=int)
    if not len(spikes) or width == samples:
        return 0.0, len(spikes)
    # A spike-aligned start ensures the best window is available even for short clusters.
    starts = np.unique(np.r_[0, np.clip(spikes, 0, samples - width)])
    counts = np.searchsorted(spikes, starts + width) - np.searchsorted(spikes, starts)
    eligible = np.flatnonzero(counts >= OVERVIEW_MIN_SPIKES)
    if not len(eligible):
        eligible = np.flatnonzero(counts == counts.max())
    index = rng.choice(eligible)
    # Keep the integer sample boundary when the detector converts seconds back to samples.
    return math.nextafter(int(starts[index]) / fs, math.inf), int(counts[index])


CUSTOM_COLUMNS = (
    ("name", "Название", ""),
    ("amplitude_factor", "Мин. амплитуда спайка, × baseline", "2"),
    ("min_spikes", "Мин. число спайков", "3"),
    ("min_frequency_hz", "Мин. частота, Гц", "2"),
    ("min_duration_sec", "Мин. длительность, с", "1"),
    ("max_duration_sec", "Макс. длительность, с (пусто — без лимита)", ""),
    ("max_isi_sec", "Макс. интервал между спайками, с", "0.5"),
)
CUSTOM_DETAIL_COLUMNS = ["file", "channel", "event_type", "start_sec", "end_sec", "duration_sec",
                         "n_spikes", "frequency_hz", "mean_abs_amplitude_uv"]


def validate_custom_events(raw_rules):
    if not isinstance(raw_rules, list):
        raise ValueError("Правила событий должны быть списком.")
    normalized = []
    used = {"spike train", "hvsw", "shpd", "ihpd"}
    for raw in raw_rules:
        if not isinstance(raw, dict):
            raise ValueError("Каждое правило должно быть набором параметров.")
        name = str(raw.get("name", "")).strip()
        if not name or len(name) > 60 or any(ord(ch) < 32 for ch in name) or name.startswith(("=", "+", "-", "@")):
            raise ValueError("Укажи название длиной 1–60 символов, без управляющих символов и начального =, +, - или @.")
        if name.casefold() in used:
            raise ValueError(f"Название «{name}» уже используется.")
        row = {"name": name}
        for key, label, default in CUSTOM_COLUMNS[1:]:
            value = raw.get(key, default)
            if key == "max_duration_sec" and (value is None or str(value).strip() == ""):
                row[key] = None
                continue
            try:
                value = float(str(value).replace(",", "."))
            except ValueError:
                raise ValueError(f"«{name}», {label}: укажи число.") from None
            if not math.isfinite(value) or (value <= 0 if key in ("max_duration_sec", "max_isi_sec") else value < 0):
                raise ValueError(f"«{name}», {label}: недопустимое значение.")
            if key == "min_spikes":
                if not value.is_integer() or value < 2:
                    raise ValueError("Минимальное число спайков должно быть целым и не меньше двух.")
                value = int(value)
            row[key] = value
        maximum = row["max_duration_sec"]
        if maximum is not None and maximum < row["min_duration_sec"]:
            raise ValueError(f"«{name}»: максимальная длительность меньше минимальной.")
        used.add(name.casefold())
        normalized.append(row)
    return normalized


def custom_event_details(spikes, artifacts, metrics, config, rules):
    """Group already accepted spikes independently for each custom rule."""
    import numpy as np

    if len(spikes) < 2:
        return []
    ordered = spikes.sort_values("time_samples", kind="stable")
    indices = ordered["time_samples"].to_numpy(dtype=np.int64)
    amps = np.abs(ordered["amplitude"].to_numpy(dtype=float))
    baseline = float(metrics.get("baseline_amplitude", 0.0))
    if baseline <= 0 or not math.isfinite(baseline):
        raise ValueError("Для пользовательских правил не определена положительная амплитуда baseline.")
    valid = np.isfinite(amps)
    segment_ids = np.zeros(len(indices), dtype=int)
    if config.enable_artifact_detection and config.remove_artifact_spikes and len(artifacts):
        spans = sorted(zip(artifacts["start_sample"], artifacts["end_sample"]))
        starts, ends = [], []
        for left, right in spans:
            if ends and left <= ends[-1]:
                ends[-1] = max(ends[-1], right)
            else:
                starts.append(left)
                ends.append(right)
        segment_ids = np.searchsorted(ends, indices, side="right")
        inside = np.searchsorted(starts, indices, side="right") > segment_ids
        valid &= ~inside
    events = []
    for rule in rules:
        eligible = valid & (amps >= rule["amplitude_factor"] * baseline)
        positions = indices[eligible]
        amplitudes = amps[eligible]
        ids = segment_ids[eligible]
        gaps = np.diff(positions) / config.fs
        splits = np.flatnonzero((gaps > rule["max_isi_sec"]) | (np.diff(ids) != 0)) + 1
        boundaries = np.r_[0, splits, len(positions)]
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            count = right - left
            if count < rule["min_spikes"]:
                continue
            duration = (positions[right - 1] - positions[left]) / config.fs
            maximum = rule["max_duration_sec"]
            if duration <= 0 or duration < rule["min_duration_sec"] or (maximum is not None and duration > maximum):
                continue
            frequency = (count - 1) / duration
            if frequency < rule["min_frequency_hz"]:
                continue
            events.append({"event_type": rule["name"], "start_sec": positions[left] / config.fs,
                           "end_sec": positions[right - 1] / config.fs, "duration_sec": duration,
                           "n_spikes": count, "frequency_hz": frequency,
                           "mean_abs_amplitude_uv": float(amplitudes[left:right].mean()) * 1e6})
    return events


@contextmanager
def atomic_excel_writer(factory, target, *args, **kwargs):
    """Only publish a completed workbook; preserve errors from sheet generation."""
    target = Path(target)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".xlsx", delete=False) as buffer:
        temp = Path(buffer.name)
        try:
            writer = factory(buffer, *args, **kwargs)
            writer._lfp_summary = target.name in ("SUMMARY.xlsx", "SUMMARY_results.xlsx")
            yield writer
            writer.close()
        except BaseException:
            buffer.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def install_exports(detector, job):
    import inspect
    import numpy as np

    original_plot = getattr(detector, "plot_detection_complete", None)
    signature = inspect.signature(original_plot) if original_plot is not None else None
    rng = np.random.default_rng(OVERVIEW_SEED)

    def overview_plot(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        params = bound.arguments
        target = params["save_path"]
        if target and Path(target).name.endswith(("_detection_30sec.png", "_detection_60sec.png")):
            params["start_sec"], count = pick_overview_window(
                params["results"]["spike_times"], len(params["lfp_signal"]),
                params["fs"], params["duration_sec"], rng,
            )
            print(f"Обзор {Path(target).name}: начало {params['start_sec']:.3f} с, спайков {count}")
        return original_plot(*bound.args, **bound.kwargs)

    if original_plot is not None:
        detector.plot_detection_complete = overview_plot
    original_excel = detector.pd.DataFrame.to_excel
    enabled = job.get("excel_sheets", {})

    def selected_to_excel(frame, writer, sheet_name="Sheet1", *args, **kwargs):
        group = "SUMMARY.xlsx" if getattr(writer, "_lfp_summary", False) else "По записи"
        if sheet_name in REQUIRED_SHEETS or enabled.get(group, {}).get(sheet_name, True):
            return original_excel(frame, writer, *args, sheet_name=sheet_name, **kwargs)

    # The v11 core writes Excel in this isolated analysis process.
    original_writer = detector.pd.ExcelWriter

    def marked_writer(path, *args, **kwargs):
        return atomic_excel_writer(original_writer, path, *args, **kwargs)

    detector.pd.DataFrame.to_excel = selected_to_excel
    detector.pd.ExcelWriter = marked_writer

    def restore():
        if original_plot is not None:
            detector.plot_detection_complete = original_plot
        detector.pd.DataFrame.to_excel = original_excel
        detector.pd.ExcelWriter = original_writer

    return restore


def configure_detector(job):
    from neoant_gui_backend import configure_engine
    return configure_engine(job, install_notch)


def inspect_edf_folder(source):
    """Read EDF headers without loading the signal."""
    from mne.io import read_raw_edf
    entries = []
    for path in sorted(p for p in Path(source).iterdir() if p.is_file() and p.suffix.lower()==".edf"):
        entry = {"file": path.name, "channels": [], "error": ""}
        try:
            with read_raw_edf(str(path), preload=False, verbose="ERROR") as raw:
                fs = float(raw.info["sfreq"])
                entry.update(channels=list(raw.ch_names), fs_hz=fs, duration_sec=raw.n_times / fs)
        except (OSError, ValueError, IndexError, RuntimeError, NotImplementedError) as error:
            entry["error"] = f"{type(error).__name__}: {error}"
        entries.append(entry)
    return entries


def resolve_channel(channels, requested_name, fallback_index):
    if not requested_name:
        if not 0 <= fallback_index < len(channels):
            raise ValueError(f"Канал с индексом {fallback_index} отсутствует в EDF.")
        return fallback_index
    exact = [i for i, name in enumerate(channels) if name == requested_name]
    matches = exact or [i for i, name in enumerate(channels) if name.casefold() == requested_name.casefold()]
    if len(matches) != 1:
        raise ValueError(f"Канал «{requested_name}» отсутствует или неоднозначен.")
    return matches[0]


def clean_segments(artifacts, total):
    """Complement of the union of artifact intervals, in seconds."""
    intervals = sorted((max(0, float(a)), min(total, float(b))) for a, b in
                       zip(artifacts.get("start_sec", []), artifacts.get("end_sec", [])))
    clean = []
    position = 0.0
    for left, right in intervals:
        if right <= left or right <= position:
            continue
        if left > position:
            clean.append((position, left))
        position = right
    if position < total:
        clean.append((position, total))
    return clean


def quality_row(metrics, artifacts, config, constant=False):
    total = float(metrics["duration_sec"])
    adjusted = float(metrics["adj_time"])
    n_spikes = int(metrics.get("n_spikes", 0))
    row = {
        "duration_sec": total, "n_spikes": n_spikes,
        "spikes_per_h_total": n_spikes * 3600 / total if total > 0 else None,
        "n_artifacts": len(artifacts), "drift_lf_power_ratio": metrics.get("lf_power_ratio"),
        "artifacts_masked": bool(config.artifact_remove_from_signal and config.enable_artifact_detection),
        "artifact_spikes_excluded": bool(config.remove_artifact_spikes and config.enable_artifact_detection),
        "quality_score": None, "quality_label": "not_scored",
        "estimated_clean_sec": None, "artifact_sec": None,
        "longest_clean_sec": None, "spikes_per_h_clean": None, "quality_note": "",
    }
    if constant:
        row.update(quality_score=0.0, quality_label="critical", quality_note="Сигнал постоянен по всей записи.")
    if not config.enable_artifact_detection or total <= 0:
        if not constant:
            row["quality_note"] = "Детекция артефактов отключена или длительность неизвестна."
        return row
    clean = clean_segments(artifacts, total)
    score = max(0.0, min(100.0, 100 * adjusted / total))
    row.update(estimated_clean_sec=adjusted, artifact_sec=total - adjusted,
               longest_clean_sec=max((b - a for a, b in clean), default=0.0),
               clean_segment_count=len(clean),
               spikes_per_h_clean=n_spikes * 3600 / adjusted
               if adjusted > 0 and config.remove_artifact_spikes else None)
    if not constant:
        if score >= 95:
            label = "high"
        elif score >= 80:
            label = "good"
        elif score >= 50:
            label = "review"
        else:
            label = "low"
        row.update(quality_score=round(score, 4), quality_label=label,
                   quality_note=f"Артефакты занимают {100 - score:.2f}% записи по текущим настройкам.")
        if total >= 30 and 0 < row["longest_clean_sec"] < 30:
            row["quality_note"] += " Нет непрерывного чистого окна 30 с."
    if "type" in artifacts:
        row["artifact_types"] = "; ".join(f"{kind}: {count}" for kind, count in artifacts["type"].value_counts().items())
    return row


def export_qc_examples(path, samples, fs, spikes, artifacts, count=15, seed=0):
    """Keep raw traces and final detection markers for manual review."""
    import numpy as np
    import pandas as pd
    from matplotlib import pyplot as plt

    rng = np.random.default_rng(seed)
    path.mkdir(parents=True, exist_ok=True)
    final = np.sort(spikes["time_samples"].to_numpy(dtype=int))
    final = final[(final >= 0) & (final < len(samples))]
    duration = len(samples) / fs
    # Independent uniform windows. Their placement never uses detection results.
    width = min(10.0, duration)
    random_count = min(6, max(1, int(duration / width))) if duration else 0
    random_starts = []
    if random_count:
        bins = np.linspace(0, duration - width, random_count + 1)
        random_starts = rng.uniform(bins[:-1], bins[1:])
    chosen = np.sort(rng.choice(final, size=min(count, len(final)), replace=False))
    samples_to_review = {
        "detected_examples": [(max(0.0, peak / fs - .5), min(duration, peak / fs + .5), peak / fs)
                              for peak in chosen],
        "random_windows": [(float(start), float(start + width), None) for start in random_starts],
    }
    spans = list(zip(artifacts.get("start_sec", []), artifacts.get("end_sec", [])))
    rows = []
    for category, windows in samples_to_review.items():
        if not windows:
            continue
        figure, axes = plt.subplots((len(windows) + 2) // 3, 3, squeeze=False,
                                   figsize=(12, 2.45 * ((len(windows) + 2) // 3)),
                                   layout="constrained")
        try:
            for index, ax in enumerate(axes.flat):
                if index >= len(windows):
                    ax.set_axis_off()
                    continue
                begin, end, peak = windows[index]
                left, right = round(begin * fs), min(len(samples), round(end * fs))
                local = final[np.searchsorted(final, left):np.searchsorted(final, right)]
                ax.plot(np.arange(left, right) / fs, samples[left:right] * 1e6, color="#345980", lw=.7)
                ax.scatter(local / fs, samples[local] * 1e6, color="#b92c46", s=14, zorder=4)
                for a, b in spans:
                    if a < end and b > begin:
                        ax.axvspan(max(a, begin), min(b, end), color="#e79831", alpha=.20)
                if peak is not None:
                    ax.axvline(peak, color="#b92c46", linestyle=":", lw=.85)
                ax.set(title=f"{index + 1}. {begin:.3f}–{end:.3f} с · {len(local)} сп.",
                       xlabel="с от начала EDF", ylabel="мкВ", xlim=(begin, end))
                rows.append({"category": category, "panel": index + 1, "start_sec": begin,
                             "end_sec": end, "selected_peak_sec": peak, "n_detections": len(local),
                             "figure": category + ".png", "manual_label": "", "notes": ""})
            figure.suptitle(("Случайные детекции" if category == "detected_examples" else
                             "Окна, выбранные независимо от детекций") + " · исходный LFP")
            figure.savefig(path / f"{category}.png", dpi=125)
        finally:
            plt.close(figure)
    pd.DataFrame(rows, columns=["category", "panel", "start_sec", "end_sec", "selected_peak_sec",
                                "n_detections", "figure", "manual_label", "notes"]).to_csv(
        path / "review_index.csv", index=False, encoding="utf-8-sig")


def process_with_qc(detector, config, job, destination, run_tag):
    import numpy as np

    entries = {entry["file"]: entry for entry in inspect_edf_folder(job["source"])}
    original_process = detector.process_single_file_scientific
    advanced_engine = getattr(detector, "_gui_advanced", False)
    load_name = "load_recording" if advanced_engine else "load_edf_file"
    original_load = getattr(detector, load_name)
    requested_name = job.get("channel_name", "")
    rows = []
    custom_details = []
    custom_counts = []
    rules = job.get("custom_events", [])
    loaded = None

    def load_for_qc(*args, **kwargs):
        nonlocal loaded
        value = original_load(*args, **kwargs)
        if advanced_engine:
            data, fs, selected, info = value
            chosen = selected[0]
            loaded = data[chosen], fs
        else:
            loaded = value
        return value

    def process(path, output, base_config, *args, **kwargs):
        nonlocal loaded
        entry = entries.get(path.name, {})
        file_config = copy.copy(base_config)
        row = {"file": path.name, "status": "error", "channel": requested_name,
               "original_fs_hz": entry.get("fs_hz"), "header_duration_sec": entry.get("duration_sec"),
               "channel_index": None, "quality_score": None, "quality_label": "not_scored", "error": ""}
        try:
            if entry.get("error"):
                raise ValueError(entry["error"])
            channels = entry.get("channels", [])
            file_config.channel_index = resolve_channel(channels, requested_name, base_config.channel_index)
            from neoant_gui_backend import configure_file_sampling
            configure_file_sampling(detector, file_config, job, path)
            if advanced_engine:
                file_config.channels = [channels[file_config.channel_index]]
            row.update(channel=channels[file_config.channel_index], channel_index=file_config.channel_index,
                       analysis_fs_hz=file_config.fs,
                       source_fs_hz=getattr(file_config,"_gui_source_fs",entry.get("fs_hz")),
                       recording_type=job.get("recording_type","current_v11"),
                       baseline_mode=job.get("baseline",{}).get("mode","legacy"))
            print(f"Канал EDF: {row['channel']} (индекс {row['channel_index']})")
            result = original_process(path, output, file_config, *args, **kwargs)
            spikes, _, artifacts, _, metrics = result
            samples, fs = loaded
            constant = bool(len(samples) and np.min(samples) == np.max(samples))
            row.update(quality_row(metrics.iloc[0], artifacts, file_config, constant), status="processed")
            if rules:
                try:
                    analyzed = metrics.iloc[0]
                    events = custom_event_details(spikes, artifacts, analyzed, file_config, rules)
                    for event in events:
                        custom_details.append({"file": path.name, "channel": row["channel"], **event})
                    for rule in rules:
                        name = rule["name"]
                        count = sum(event["event_type"] == name for event in events)
                        total = float(analyzed["duration_sec"])
                        custom_counts.append({"file": path.name, "channel": row["channel"], "event_type": name,
                                              "n_events": count, "duration_sec": total,
                                              "events_per_h_total": count * 3600 / total if total else None})
                except ValueError as error:
                    row.update(status="processed_custom_warning", error=str(error))
                    print(f"⚠️ Custom event error: {path.name}: {error}")
            if job.get("qc_examples", True):
                try:
                    qc_folder = output / "QC_examples" / run_tag / path.stem
                    export_qc_examples(qc_folder, samples, fs, spikes, artifacts)
                    row["review_index"] = str((qc_folder / "review_index.csv").relative_to(output))
                except (OSError, ValueError, RuntimeError) as error:
                    row.update(status="processed_qc_warning",
                               error="; ".join(filter(None, (row["error"], str(error)))))
                    print(f"⚠️ QC examples error: {error}")
            return result
        except Exception as error:
            row["error"] = str(error)
            raise
        finally:
            rows.append(row)
            loaded = None

    setattr(detector, load_name, load_for_qc)
    detector.process_single_file_scientific = process
    try:
        detector.process_folder_scientific(Path(job["source"]), destination, config)
    finally:
        setattr(detector, load_name, original_load)
        detector.process_single_file_scientific = original_process
        if rows:
            table = detector.pd.DataFrame(rows)
            table.to_csv(destination / "QC_SUMMARY.csv", index=False, encoding="utf-8-sig")
            metadata = detector.pd.DataFrame([
                ("Балл", "100 × время вне объединения интервалов артефактов / длительность записи."),
                ("Уровни", "high ≥95; good 80–<95; review 50–<80; low <50. Границы условные."),
                ("Постоянный сигнал", "critical, 0 баллов."),
                ("Без оценки", "Детекция артефактов отключена или запись не обработалась."),
                ("Фрагментация", "Смотри longest_clean_sec и clean_segment_count, особенно перед спектральным анализом."),
                ("Спайки", "Их число не используется для балла. Находки требуют ручной проверки."),
                ("Частота на чистый час", "Рассчитывается только когда спайки в артефактах исключены."),
                ("Сравнимость", "Сравнивай оценки только при одинаковых настройках артефактов."),
                ("Настройки", run_tag + ".json"),
            ], columns=["Показатель", "Описание"])
            with detector.pd.ExcelWriter(destination / "QC_SUMMARY.xlsx", engine="openpyxl") as writer:
                table.to_excel(writer, index=False, sheet_name="Quality")
                metadata.to_excel(writer, index=False, sheet_name="Методика")
            print(f"QC summary: {destination / 'QC_SUMMARY.xlsx'}")
        if rules:
            directory = destination / "Custom_events" / run_tag
            directory.mkdir(parents=True, exist_ok=True)
            events = detector.pd.DataFrame(custom_details, columns=CUSTOM_DETAIL_COLUMNS)
            counts = detector.pd.DataFrame(custom_counts, columns=["file", "channel", "event_type", "n_events",
                                                                   "duration_sec", "events_per_h_total"])
            events.to_csv(directory / "events.csv", index=False, encoding="utf-8-sig")
            counts.to_csv(directory / "counts.csv", index=False, encoding="utf-8-sig")
            with detector.pd.ExcelWriter(directory / "custom_events.xlsx", engine="openpyxl") as writer:
                events.to_excel(writer, index=False, sheet_name="Events")
                counts.to_excel(writer, index=False, sheet_name="Counts")
                detector.pd.DataFrame(rules).to_excel(writer, index=False, sheet_name="Rules")
            print(f"Пользовательские события: {directory / 'custom_events.xlsx'}")


def run_analysis(job):
    job = dict(job, custom_events=validate_custom_events(job.get("custom_events", [])))
    detector, config = configure_detector(job)
    destination = Path(job["destination"])
    destination.mkdir(parents=True, exist_ok=True)
    core_file = Path(detector.__file__)
    settings = vars(type(config)).keys() | vars(config).keys()
    effective = {}
    for key in sorted(settings):
        if key.startswith("_"):
            continue
        value = getattr(config, key)
        if is_dataclass(value):
            effective[key] = asdict(value)
        elif isinstance(value, (int, float, bool, str, tuple)) or value is None:
            effective[key] = value
    now = datetime.now(timezone.utc)
    manifest = destination / f"analysis_settings_{now:%Y%m%dT%H%M%S_%fZ}.json"
    receipt = {"started_utc": now.isoformat(), "input": job["source"],
               "output": str(destination), "detector": core_file.name,
               "detector_sha256": hashlib.sha256(core_file.read_bytes()).hexdigest(),
               "settings": effective, "notch": job.get("notch"),
               "channel_name": job.get("channel_name", ""), "qc_examples": job.get("qc_examples", True),
               "custom_events": job["custom_events"],
               "recording_type": job.get("recording_type","current_v11"),
               "sampling": job.get("sampling", {}),
               "baseline": job.get("baseline", {}),
               "excel_sheets": {group: {name: name in REQUIRED_SHEETS or job.get("excel_sheets", {}).get(group, {}).get(name, True)
                                        for name in sheets} for group, sheets in EXCEL_SHEETS.items()},
               "overview": {"min_spikes": OVERVIEW_MIN_SPIKES, "seed": OVERVIEW_SEED}}
    with manifest.open("x", encoding="utf-8") as out:
        json.dump(receipt, out, ensure_ascii=False, indent=2)
    def readable(mapping, prefix=""):
        for key, value in mapping.items():
            if isinstance(value, dict):
                yield from readable(value, prefix + key + " / ")
            elif key == "custom_events":
                for index, rule in enumerate(value, 1):
                    yield from readable(rule, f"{prefix}custom_events / {index} / ")
            else:
                shown = ("да" if value else "нет") if isinstance(value, bool) else value
                yield f"{prefix}{key} = {shown}"
    with manifest.with_suffix(".txt").open("x", encoding="utf-8-sig") as out:
        out.write("Настройки анализа LFP\n\n" + "\n".join(readable(receipt)) + "\n")
    print(f"Настройки запуска: {manifest.name} и {manifest.with_suffix('.txt').name}")
    restore = install_exports(detector, job)
    try:
        process_with_qc(detector, config, job, destination, manifest.stem)
    finally:
        restore()
    from neoant_gui_backend import summary_path
    complete=summary_path(job)
    if not complete.is_file():
        raise RuntimeError('Сводная таблица не создана. Проверь журнал и QC_SUMMARY.csv.')
    print(f'Complete! Summary: {complete}')


def run_preview(job):
    from neoant_gui_backend import create_preview
    detector, config = configure_detector(job)
    payload = create_preview(detector, config, job, resolve_channel)
    import numpy as np
    np.savez(Path(job["preview_dir"]) / "preview.npz", **payload)


def draw_preview(figure, data, selected_index=None):
    """Draw one reused EDF segment. Return its linked signal axes."""
    figure.clear()
    indices = list(range(len(data["values"]))) if selected_index is None else [selected_index]
    t = data["time"]
    fs = float(data["fs"])
    clean = data["filtered"]
    axes = figure.subplots(2 + len(indices), 1)
    overview, spectrum = axes[:2]
    overview.plot(t, data["raw"], color="#9299a4", lw=0.65, label="Исходный")
    overview.plot(t, clean, color="#345980", lw=0.65, label="Перед NEO")
    overview.set(ylabel="мкВ", title="LFP до и после фильтрации")
    overview.legend(loc="upper right", fontsize=8, ncol=2)
    spectrum.plot(data["frequency"], data["raw_db"], color="#9299a4", lw=0.8)
    spectrum.plot(data["frequency"], data["filtered_db"], color="#345980", lw=0.8)
    spectrum.set(xlim=(0, min(250, fs / 2)), ylabel="дБ (мкВ²/Гц)", xlabel="Гц", title="Спектр Welch")
    for ax, index in zip(axes[2:], indices):
        ax.sharex(overview)
        ax.plot(t, clean, color="#345980", lw=0.7)
        spikes = data[f"spikes_{index}"]
        ax.scatter(t[spikes], clean[spikes], s=24, color="#b92c46", zorder=4)
        for left, right in data["spans"]:
            ax.axvspan(t[left], t[0] + right / fs, color="#e79831", alpha=0.22)
        c, threshold = data["values"][index], data["thresholds"][index]
        ax.set_title(f"C = {c:g} · Спайки: {len(spikes)} · ANT: {threshold:.3g}", fontsize=10, loc="left")
        ax.set_ylabel("мкВ")
    overview.set_xlim(t[0], t[-1])
    for ax in axes:
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Время от начала EDF, с")
    heading = ("Сравнение C: " + ", ".join(f"{c:g}" for c in data["values"])
               if selected_index is None else f"C = {data['values'][selected_index]:g}")
    note=str(data.get('baseline_note',''))
    extra=f"\n{note}" if note else ""
    figure.suptitle(f"{data['filename'].item()} · {data['channel'].item()} · {heading}{extra}", fontsize=11)
    return [overview, *axes[2:]]


class AnalyzerWindow:
    def __init__(self, root):
        self.root = root
        root.title("LFP / EEG Analyzer · GUI v12 · текущие настройки v11")
        root.geometry("1000x810")
        root.minsize(850, 680)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.source = tk.StringVar()
        self.destination = tk.StringVar()
        self.stage = tk.StringVar(value="Выбери папку с EDF")
        self.elapsed = tk.StringVar()
        self.fields = {}
        self.options = {}
        self.advanced = {}
        self.loaded_settings = {}
        self.recording_type = "current_v11"
        self.sampling_policy = {"source_mode":"edf","source_hz":1000.0,
                                "analysis_mode":"legacy_1000","analysis_hz":1000.0}
        self.baseline_policy = {"mode":"legacy","window_sec":30.0,"analysis_sec":20.0,
                               "percentile":90.0,"update_sec":5.0,"min_clean_sec":30.0,
                               "initial_search_sec":300.0,"initial_target_sec":60.0}
        self.recording_summary = tk.StringVar(value="Текущая LFP v11")
        self.sampling_summary = tk.StringVar(value="Из EDF → анализ 1000 Гц")
        self.baseline_summary = tk.StringVar(value="Бейзлайн: 30 с / участок 20 с")
        self.detected_sampling = tk.StringVar(value="Частоты EDF ещё не проверены")
        self.custom_events = []
        self.custom_state = tk.StringVar(value="Правил: 0")
        self.channel_name = tk.StringVar()
        self.qc_examples = tk.BooleanVar(value=True)
        self.inspecting = False
        self.advanced_window = None
        self.notch_mode = tk.StringVar(value="Выкл.")
        self.notch_frequency = tk.StringVar(value="50")
        self.notch_q = tk.StringVar(value="30")
        self.notch_harmonics = tk.BooleanVar(value=False)
        self.messages = queue.Queue()
        self.running = False
        self.preview_running = False
        self.started = self.stage_started = 0.0
        self.destination_path = None
        self.file_label = ""
        self.total = 0
        self.next_file = 0
        self.file_started = None
        self.file_durations = []
        self.excel_options = {
            group: {name: tk.BooleanVar(value=True) for name in sheets}
            for group, sheets in EXCEL_SHEETS.items()
        }

        frame = ttk.Frame(root, padding=18)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(5, weight=1)

        folders = ttk.LabelFrame(frame, text="Папки", padding=10)
        folders.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        folders.columnconfigure(1, weight=1)
        self.folder_widgets = []
        for row, (label, variable) in enumerate(
            [("Записи EDF", self.source), ("Результаты", self.destination)]
        ):
            ttk.Label(folders, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=4)
            entry = ttk.Entry(folders, textvariable=variable)
            entry.grid(row=row, column=1, sticky="ew", padx=(0, 8))
            button = ttk.Button(folders, text="Выбрать…", command=lambda v=variable: self.choose_folder(v))
            button.grid(row=row, column=2)
            self.folder_widgets.extend((entry, button))

        channel_row = ttk.Frame(folders)
        channel_row.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        ttk.Label(channel_row, text="Канал EDF по имени").pack(side="left")
        ttk.Entry(channel_row, textvariable=self.channel_name, width=16).pack(side="left", padx=6)
        ttk.Button(channel_row, text="Проверить EDF…", command=self.show_edf_headers).pack(side="left")
        ttk.Label(channel_row, text="Пусто — использовать индекс из «Доп.»").pack(side="left", padx=6)

        record_row = ttk.Frame(folders)
        record_row.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        ttk.Button(record_row, text="Что за запись…", command=self.show_recording_type).pack(side="left")
        ttk.Label(record_row, textvariable=self.recording_summary).pack(side="left", padx=8)
        ttk.Button(record_row, text="Дискретизация…", command=self.show_sampling).pack(side="left", padx=(12, 0))
        ttk.Label(record_row, textvariable=self.sampling_summary).pack(side="left", padx=8)
        baseline_row = ttk.Frame(folders)
        baseline_row.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(5, 0))
        ttk.Button(baseline_row, text="Окно бейзлайна…", command=self.show_baseline).pack(side="left")
        ttk.Label(baseline_row, textvariable=self.baseline_summary).pack(side="left", padx=8)
        ttk.Label(baseline_row, textvariable=self.detected_sampling, foreground="#375e83").pack(side="left", padx=10)

        tabs = ttk.Frame(frame)
        tabs.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        self.tab_strip = ttk.Frame(tabs)
        self.tab_strip.pack(fill="x")
        self.tab_body = ttk.Frame(tabs, relief="groove", borderwidth=1)
        self.tab_body.pack(fill="x")
        self.tab_body.columnconfigure(0, weight=1)
        self.tabs = []
        filtering = self.tab("Фильтрация", "#185782")
        self.checkbox(filtering, "apply_bandpass_filter", "Полосовой фильтр Butterworth")
        self.number_fields(filtering, FILTER_FIELDS)
        notch_row = ttk.Frame(filtering)
        notch_row.pack(anchor="w", pady=(6, 0))
        ttk.Label(notch_row, text="Сетевая наводка").pack(side="left")
        ttk.Combobox(notch_row, textvariable=self.notch_mode, state="readonly", width=10,
                     values=("Выкл.", "50 Гц", "60 Гц", "Своя")).pack(side="left", padx=5)
        frequency_label = ttk.Label(notch_row, text="Своя, Гц")
        frequency_label.pack(side="left")
        frequency_entry = ttk.Entry(notch_row, textvariable=self.notch_frequency, width=6)
        frequency_entry.pack(side="left", padx=4)
        quality_label = ttk.Label(notch_row, text="Q (добротность фильтра)")
        quality_label.pack(side="left")
        quality_entry = ttk.Entry(notch_row, textvariable=self.notch_q, width=5)
        quality_entry.pack(side="left", padx=4)
        harmonics = ttk.Checkbutton(filtering, text="Подавлять гармоники до 10-й включительно",
                                    variable=self.notch_harmonics)
        harmonics.pack(anchor="w")
        ttk.Label(filtering, text="Чем больше Q, тем уже полоса подавления.").pack(anchor="w")

        def update_notch_controls(*_):
            mode = self.notch_mode.get()
            for widget in (frequency_label, frequency_entry):
                widget.state(["!disabled" if mode == "Своя" else "disabled"])
            for widget in (quality_label, quality_entry, harmonics):
                widget.state(["disabled" if mode == "Выкл." else "!disabled"])

        self.notch_mode.trace_add("write", update_notch_controls)
        update_notch_controls()
        artifacts = self.tab("Артефакты", "#8a4311")
        for name, label in ARTIFACT_OPTIONS:
            self.checkbox(artifacts, name, label)
        detection = self.tab("Детекция", "#673586")
        self.number_fields(detection, NUMBER_FIELDS)
        self.fields["C"].trace_add("write", self.update_title)
        self.update_title()
        ttk.Button(detection, text="Доп.", command=self.show_advanced).pack(anchor="w", pady=(6, 0))
        outputs = self.tab("Экспорт", "#216444")
        self.checkbox(outputs, "enable_qeeg_metrics", "Считать QEEG (количественную ЭЭГ) по записи и по эпохам")
        self.checkbox(outputs, "write_plots", "Сохранять обзорные графики и график метрик")
        self.checkbox(outputs, "save_event_images", "Сохранять отдельные PNG для HVSW, HPD и артефактов")
        ttk.Checkbutton(outputs, text="Сохранять подборку окон и спайков для ручной проверки",
                        variable=self.qc_examples).pack(anchor="w", pady=1)
        export_actions = ttk.Frame(outputs)
        export_actions.pack(anchor="w", pady=(6, 0))
        ttk.Button(export_actions, text="Листы Excel…", command=self.show_excel_options).pack(side="left")
        ttk.Button(export_actions, text="Загрузить настройки из JSON…",
                   command=self.load_settings).pack(side="left", padx=8)

        ttk.Button(export_actions, text="Доп. — типы событий…",
                   command=self.show_custom_events).pack(side="left", padx=(0, 6))
        ttk.Label(export_actions, textvariable=self.custom_state).pack(side="left")
        self.select_tab(0)

        actions = ttk.LabelFrame(frame, text="Предпросмотр и запуск", padding=7)
        actions.grid(row=2, column=0, sticky="ew")
        self.start_button = ttk.Button(actions, text="Проверить и запустить…", command=self.start)
        self.start_button.pack(side="left")
        ttk.Button(actions, text="Предпросмотр / C", command=self.show_preview).pack(side="left", padx=(8, 0))
        self.open_button = tk.Button(actions, text="Открыть результаты", command=self.open_results, state="disabled")
        self.open_default_color = self.open_button.cget("background")
        self.open_button.pack(side="left", padx=8)
        ttk.Label(actions, textvariable=self.elapsed).pack(side="right")

        self.status_label = tk.Label(frame, textvariable=self.stage, wraplength=710, anchor="w",
                                     justify="left", foreground="white", background="#475569", padx=9, pady=4)
        self.status_label.grid(row=3, column=0, sticky="w", pady=(8, 4))
        self.progress = ttk.Progressbar(frame, mode="determinate")
        self.progress.grid(row=4, column=0, sticky="ew", pady=(0, 8))

        log_frame = ttk.LabelFrame(frame, text="Журнал", padding=4)
        log_frame.grid(row=5, column=0, sticky="nsew")
        log_tools = ttk.Frame(log_frame)
        log_tools.pack(fill="x", pady=(0, 4))
        ttk.Button(log_tools, text="Копировать", command=self.copy_log).pack(side="left")
        ttk.Button(log_tools, text="Копировать весь журнал",
                   command=lambda: self.copy_log(True)).pack(side="left", padx=5)
        ttk.Button(log_tools, text="Сохранить журнал в TXT…", command=self.save_log).pack(side="left")
        log_body = ttk.Frame(log_frame)
        log_body.pack(fill="both", expand=True)
        self.log = tk.Text(log_body, wrap="word", height=9, state="disabled", takefocus=True)
        scroll = ttk.Scrollbar(log_body, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        for key in ("c", "C"):
            self.log.bind(f"<Control-KeyPress-{key}>", lambda _event: self.copy_log())
        for key in ("a", "A"):
            self.log.bind(f"<Control-KeyPress-{key}>", self.select_log)
        self.log.bind("<Control-Insert>", lambda _event: self.copy_log())
        self.log.bind("<<Copy>>", lambda _event: self.copy_log())
        menu = tk.Menu(self.log, tearoff=False)
        menu.add_command(label="Копировать", command=self.copy_log)
        menu.add_command(label="Копировать весь журнал", command=lambda: self.copy_log(True))
        menu.add_command(label="Выделить всё", command=self.select_log)
        menu.add_command(label="Сохранить в TXT…", command=self.save_log)
        self.log.bind("<Button-3>", lambda event: menu.tk_popup(event.x_root, event.y_root))
        self.root.after(100, self.poll)

    def effective_baseline_policy(self):
        b=dict(self.baseline_policy)
        mapping={'baseline_window_sec':'window_sec','baseline_analysis_sec':'analysis_sec',
                 'baseline_percentile':'percentile','baseline_update_sec':'update_sec',
                 'baseline_min_clean_sec':'min_clean_sec','baseline_initial_search_sec':'initial_search_sec',
                 'baseline_initial_target_sec':'initial_target_sec'}
        for setting,key in mapping.items():
            if setting in self.loaded_settings:b[key]=self.loaded_settings[setting]
            if setting in self.advanced:b[key]=self.advanced[setting]
        return b

    def refresh_recording_labels(self):
        from neoant_gui_backend import PROFILE_LABELS
        self.recording_summary.set(PROFILE_LABELS.get(self.recording_type,self.recording_type))
        s=self.sampling_policy
        source='Из EDF' if s['source_mode']=='edf' else f"Вручную {float(s['source_hz']):g} Гц"
        mode=s['analysis_mode']
        target='1000 Гц (v11)' if mode=='legacy_1000' else 'исходная частота' if mode=='native' else f"{float(s['analysis_hz']):g} Гц"
        self.sampling_summary.set(f'{source} → анализ {target}')
        b=self.effective_baseline_policy()
        if b['mode']=='legacy':text=f"Бейзлайн: {float(b['window_sec']):g} с / участок {float(b['analysis_sec']):g} с"
        else:text=f"Бейзлайн: скользящий {float(b['window_sec']):g} с / шаг {float(b['update_sec']):g} с"
        self.baseline_summary.set(text)
        self.update_title()

    def show_recording_type(self):
        if self.running or self.preview_running:return
        from neoant_gui_backend import PROFILE_LABELS,suggested_settings
        window=tk.Toplevel(self.root);window.title('Что за запись — выбор профиля')
        window.geometry('800x620');window.transient(self.root)
        body=ttk.Frame(window,padding=14);body.pack(fill='both',expand=True)
        ttk.Label(body,text='Выбор профиля изменяет обработку только после кнопки «Применить профиль».',
                  wraplength=750).pack(anchor='w')
        chosen=tk.StringVar(value=PROFILE_LABELS[self.recording_type])
        combo=ttk.Combobox(body,textvariable=chosen,values=list(PROFILE_LABELS.values()),state='readonly',width=65)
        combo.pack(fill='x',pady=10)
        ttk.Label(body,text='Основные параметры выбранного профиля:').pack(anchor='w')
        tree=ttk.Treeview(body,columns=('parameter','now','new'),show='headings',height=12)
        for key,title,width in [('parameter','Параметр',350),('now','Сейчас',170),('new','После применения',190)]:
            tree.heading(key,text=title);tree.column(key,width=width)
        tree.pack(fill='both',expand=True,pady=8)
        note=tk.StringVar();ttk.Label(body,textvariable=note,wraplength=740).pack(anchor='w',pady=8)
        def selected_key():return next(key for key,label in PROFILE_LABELS.items() if label==chosen.get())
        def fill(_event=None):
            key=selected_key();settings,b,s=suggested_settings(key)
            tree.delete(*tree.get_children())
            rows=[('C',self.fields['C'].get(),settings['C']),
                  ('Мин. превышение NEO, мс',self.fields['min_spike_duration_ms'].get(),settings['min_spike_duration_ms']),
                  ('Макс. превышение NEO, мс',self.fields['max_spike_duration_ms'].get(),settings['max_spike_duration_ms']),
                  ('Полоса, Гц',f"{self.fields['bandpass_low_hz'].get()}–{self.fields['bandpass_high_hz'].get()}",f"{settings['bandpass_low_hz']}–{settings['bandpass_high_hz']}"),
                  ('Окно бейзлайна, с',self.effective_baseline_policy()['window_sec'],b['window_sec']),
                  ('Режим бейзлайна',self.effective_baseline_policy()['mode'],b['mode']),
                  ('Частота анализа',self.sampling_policy['analysis_mode'],s['analysis_mode']),
                  ('Notch',self.notch_mode.get(),settings.get('mains_frequency_hz') or 'Выкл.'),
                  ('Классификация событий','Текущая',settings.get('event_classification_enabled',True))]
            for row in rows:tree.insert('', 'end',values=row)
            note.set('Текущий алгоритм v11 и его исходные параметры.' if key=='current_v11' else
                     'Новый алгоритм v12: профиль включает скользящий фон. Для человека классы Spike Train/HVSW/HPD по умолчанию выключены. Канал выбирается в основном окне.')
        def apply_profile():
            key=selected_key();settings,b,s=suggested_settings(key)
            flat={dotted:value for name,item in settings.items() for dotted,value in
                  ([(f'{name}.{f}',v) for f,v in item.items()] if isinstance(item,dict) and name.endswith('_criteria') else [(name,item)])}
            self.advanced={};self.loaded_settings={}
            for name,_,default in NUMBER_FIELDS+FILTER_FIELDS:self.fields[name].set(str(flat.pop(name,default)))
            for name,var in self.options.items():
                if name=='write_plots':var.set(not settings.get('skip_plots',False));flat.pop('skip_plots',None)
                else:var.set(bool(flat.pop(name,True)))
            self.loaded_settings=flat;self.recording_type=key;self.baseline_policy=b;self.sampling_policy=s
            notch=settings.get('mains_frequency_hz')
            self.notch_mode.set(f'{notch:g} Гц' if notch in (50,60) else 'Своя' if notch else 'Выкл.')
            if notch:self.notch_frequency.set(str(notch));self.notch_q.set(str(settings.get('notch_q',30)))
            self.notch_harmonics.set(False)
            if self.advanced_window is not None and self.advanced_window.winfo_exists():self.advanced_window.destroy()
            self.refresh_recording_labels();self.stage.set(f'Применён профиль: {PROFILE_LABELS[key]}');window.destroy()
        buttons=ttk.Frame(body);buttons.pack(fill='x',pady=5)
        ttk.Button(buttons,text='Применить профиль',command=apply_profile).pack(side='left')
        ttk.Button(buttons,text='Отмена',command=window.destroy).pack(side='right')
        combo.bind('<<ComboboxSelected>>',fill);fill()
        self._recording_dialog=(window,chosen,apply_profile)

    def detect_sampling(self,output=None):
        if self.running:return
        source=self.source.get().strip()
        if not Path(source).is_dir():
            messagebox.showerror('Дискретизация','Сначала выбери папку с EDF.',parent=self.root);return
        target=output or self.detected_sampling;target.set('Читаю заголовки EDF…')
        requested=self.channel_name.get().strip()
        index=int(self.advanced.get('channel_index',self.loaded_settings.get('channel_index',0)))
        def work():
            from neoant_gui_backend import channel_metadata
            entries=[]
            for path in sorted(p for p in Path(source).iterdir() if p.is_file() and p.suffix.lower()=='.edf'):
                try:entries.append(dict(file=path.name,**channel_metadata(path,requested,index),error=''))
                except Exception as exc:entries.append(dict(file=path.name,error=str(exc)))
            self.messages.put(('sampling_result',(target,entries)))
        threading.Thread(target=work,daemon=True).start()

    def show_sampling(self):
        if self.running or self.preview_running:return
        window=tk.Toplevel(self.root);window.title('Дискретизация записи и анализа');window.geometry('800x440');window.transient(self.root)
        body=ttk.Frame(window,padding=14);body.pack(fill='both',expand=True)
        s=self.sampling_policy
        source_mode=tk.StringVar(value=s['source_mode']);source_hz=tk.StringVar(value=str(s['source_hz']))
        analysis_mode=tk.StringVar(value=s['analysis_mode']);analysis_hz=tk.StringVar(value=str(s['analysis_hz']))
        ttk.Label(body,text='Исходная частота записи',font=('',11,'bold')).grid(row=0,column=0,columnspan=3,sticky='w',pady=5)
        ttk.Radiobutton(body,text='Определять из EDF для выбранного канала каждого файла',variable=source_mode,value='edf').grid(row=1,column=0,columnspan=3,sticky='w')
        ttk.Radiobutton(body,text='Указать вручную, Гц',variable=source_mode,value='manual').grid(row=2,column=0,sticky='w')
        manual_source=ttk.Entry(body,textvariable=source_hz,width=14);manual_source.grid(row=2,column=1,sticky='w')
        ttk.Label(body,text='Ручная исходная частота меняет временную шкалу, если заголовок EDF неверен.',wraplength=750).grid(row=3,column=0,columnspan=3,sticky='w',pady=5)
        ttk.Label(body,text='Частота анализа',font=('',11,'bold')).grid(row=4,column=0,columnspan=3,sticky='w',pady=5)
        ttk.Radiobutton(body,text='1000 Гц — как в моём v11',variable=analysis_mode,value='legacy_1000').grid(row=5,column=0,columnspan=3,sticky='w')
        ttk.Radiobutton(body,text='Использовать исходную частоту каждого файла',variable=analysis_mode,value='native').grid(row=6,column=0,columnspan=3,sticky='w')
        ttk.Radiobutton(body,text='Задать частоту анализа, Гц',variable=analysis_mode,value='manual').grid(row=7,column=0,sticky='w')
        manual_target=ttk.Entry(body,textvariable=analysis_hz,width=14);manual_target.grid(row=7,column=1,sticky='w')
        info=tk.StringVar(value=self.detected_sampling.get())
        ttk.Button(body,text='Определить частоты EDF',command=lambda:self.detect_sampling(info)).grid(row=8,column=0,sticky='w',pady=12)
        ttk.Label(body,textvariable=info,wraplength=540).grid(row=8,column=1,columnspan=2,sticky='w',padx=8)
        def controls(*_):
            manual_source.state(['!disabled'] if source_mode.get()=='manual' else ['disabled'])
            manual_target.state(['!disabled'] if analysis_mode.get()=='manual' else ['disabled'])
        def apply_sampling():
            from neoant_gui_backend import validate_acquisition,positive
            try:
                sample=dict(source_mode=source_mode.get(),source_hz=positive(source_hz.get(),'Исходная частота'),
                            analysis_mode=analysis_mode.get(),analysis_hz=positive(analysis_hz.get(),'Частота анализа'))
                validate_acquisition(dict(recording_type=self.recording_type,sampling=sample,baseline=self.effective_baseline_policy()))
            except ValueError as exc:messagebox.showerror('Дискретизация',str(exc),parent=window);return
            self.sampling_policy=sample;self.refresh_recording_labels();window.destroy()
        buttons=ttk.Frame(body);buttons.grid(row=9,column=0,columnspan=3,sticky='ew')
        ttk.Button(buttons,text='Применить',command=apply_sampling).pack(side='left')
        ttk.Button(buttons,text='Отмена',command=window.destroy).pack(side='right')
        for var in (source_mode,analysis_mode):var.trace_add('write',controls)
        controls();self._sampling_dialog=(window,source_mode,source_hz,analysis_mode,analysis_hz,apply_sampling)

    def show_baseline(self):
        if self.running or self.preview_running:return
        b=self.effective_baseline_policy()
        window=tk.Toplevel(self.root);window.title('Окно для бейзлайна');window.geometry('760x520');window.transient(self.root)
        body=ttk.Frame(window,padding=14);body.pack(fill='both',expand=True)
        mode=tk.StringVar(value=b['mode'])
        ttk.Radiobutton(body,text='Поиск v11 — прежняя логика',variable=mode,value='legacy').grid(row=0,column=0,columnspan=3,sticky='w')
        ttk.Radiobutton(body,text='Скользящий фон — новый алгоритм v12',variable=mode,value='adaptive').grid(row=1,column=0,columnspan=3,sticky='w')
        specs=[('window_sec','Размер окна, с'),('analysis_sec','Участок внутри окна v11, с'),
               ('percentile','Амплитудный перцентиль, %'),('update_sec','Шаг обновления скользящего фона, с'),
               ('min_clean_sec','Минимум пригодного фона в окне, с'),
               ('initial_search_sec','Начальная область поиска фона, с'),('initial_target_sec','Начальный набор пригодного фона, с')]
        values={};widgets={}
        for row,(key,label) in enumerate(specs,3):
            ttk.Label(body,text=label).grid(row=row,column=0,sticky='w',pady=5)
            var=tk.StringVar(value=str(b[key]));values[key]=var
            entry=ttk.Entry(body,textvariable=var,width=14);entry.grid(row=row,column=1,sticky='w');widgets[key]=entry
        note=tk.StringVar()
        ttk.Label(body,textvariable=note,wraplength=690).grid(row=10,column=0,columnspan=3,sticky='w',pady=12)
        def controls(*_):
            new=mode.get()=='adaptive'
            widgets['analysis_sec'].state(['disabled'] if new else ['!disabled'])
            for key in ('update_sec','min_clean_sec','initial_search_sec','initial_target_sec'):
                widgets[key].state(['!disabled'] if new else ['disabled'])
            note.set('Новый режим меняет оценку фона и порога. Остальные заданные в GUI параметры сохраняются.' if new else
                     'Размер окна и анализируемый участок меняются без перехода на новый алгоритм. По умолчанию: 30 с / 20 с.')
        def apply_baseline():
            from neoant_gui_backend import positive,validate_acquisition
            try:
                selected={key:positive(var.get(),label) for (key,label),var in zip(specs,values.values())}
                selected['mode']=mode.get()
                validate_acquisition(dict(recording_type=self.recording_type,sampling=self.sampling_policy,baseline=selected))
            except ValueError as exc:messagebox.showerror('Бейзлайн',str(exc),parent=window);return
            self.baseline_policy=selected
            for key in ('baseline_window_sec','baseline_analysis_sec','baseline_percentile','baseline_update_sec',
                        'baseline_min_clean_sec','baseline_initial_search_sec','baseline_initial_target_sec'):
                self.advanced.pop(key,None);self.loaded_settings.pop(key,None)
            self.refresh_recording_labels();window.destroy()
        buttons=ttk.Frame(body);buttons.grid(row=11,column=0,columnspan=3,sticky='ew')
        ttk.Button(buttons,text='Применить',command=apply_baseline).pack(side='left')
        ttk.Button(buttons,text='Отмена',command=window.destroy).pack(side='right')
        mode.trace_add('write',controls);controls();self._baseline_dialog=(window,mode,values,apply_baseline)


    def update_title(self, *_):
        c = self.fields["C"].get().strip()
        suffix = f" · C = {c}" if c else ""
        mode="v11" if self.recording_type=="current_v11" and self.effective_baseline_policy()['mode']=='legacy' else "v12"
        self.root.title(f"LFP / EEG Analyzer · GUI v12 · обработка {mode}{suffix}")

    def tab(self, name, color):
        index = len(self.tabs)
        page = ttk.Frame(self.tab_body, padding=10)
        page.grid(row=0, column=0, sticky="nsew")
        button = tk.Button(self.tab_strip, text=f"{index + 1}. {name}", background=color,
                           foreground="white", activebackground=color, activeforeground="white",
                           padx=10, pady=4, command=lambda: self.select_tab(index))
        button.pack(side="left", padx=(0, 4))
        self.tabs.append((button, page))
        return page

    def select_tab(self, index):
        for number, (button, page) in enumerate(self.tabs):
            button.configure(relief="sunken" if number == index else "raised",
                             font=("TkDefaultFont", 9, "bold" if number == index else "normal"))
            if number == index:
                page.tkraise()

    def checkbox(self, page, name, label):
        variable = tk.BooleanVar(value=True)
        self.options[name] = variable
        ttk.Checkbutton(page, text=label, variable=variable).pack(anchor="w", pady=1)

    def number_fields(self, page, fields):
        for name, label, default in fields:
            row = ttk.Frame(page)
            row.pack(anchor="w")
            ttk.Label(row, text=label, width=36).pack(side="left")
            variable = tk.StringVar(value=default)
            self.fields[name] = variable
            ttk.Entry(row, textvariable=variable, width=10).pack(side="left", pady=2)

    def copy_log(self, all_text=False):
        if not all_text and self.log.tag_ranges("sel"):
            value = self.log.get("sel.first", "sel.last")
        else:
            value = self.log.get("1.0", "end-1c")
        if value:
            self.root.clipboard_clear()
            self.root.clipboard_append(value)
        return "break"

    def select_log(self, _event=None):
        self.log.focus_set()
        self.log.tag_add("sel", "1.0", "end-1c")
        return "break"

    def save_log(self):
        path = filedialog.asksaveasfilename(parent=self.root, initialfile="analysis_log.txt",
                                                defaultextension=".txt", filetypes=[("Журнал", "*.txt")])
        if path:
            try:
                Path(path).write_text(self.log.get("1.0", "end-1c"), encoding="utf-8-sig")
            except OSError as error:
                messagebox.showerror("Сохранение журнала", str(error), parent=self.root)

    def show_custom_events(self):
        window = tk.Toplevel(self.root)
        window.title("Экспорт · Доп. · Пользовательские события")
        window.geometry("950x520")
        window.minsize(730, 460)
        window.transient(self.root)
        window.grab_set()
        frame = ttk.Frame(window, padding=10)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame,
                  text="Правила группируют уже найденные спайки и экспортируются отдельно. "
                       "Границы события: первый и последний подходящие спайки. "
                       "Частота: (число спайков − 1) / длительность.",
                  wraplength=690).pack(anchor="w", pady=(0, 8))
        table = ttk.Frame(frame)
        table.pack(fill="both", expand=True)
        keys = [key for key, _, _ in CUSTOM_COLUMNS]
        tree = ttk.Treeview(table, columns=keys, show="headings", selectmode="browse", height=5)
        for key, short, width in zip(keys,
            ("Название", "× baseline", "Мин. спайков", "Мин. Гц", "Мин. с", "Макс. с", "Макс. ISI, с"),
            (190, 90, 100, 80, 75, 75, 105),
        ):
            tree.heading(key, text=short)
            tree.column(key, width=width, minwidth=45, stretch=(key == "name"))
        scroll = ttk.Scrollbar(table, command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        tree.pack(fill="both", expand=True)
        editor = ttk.Frame(frame)
        editor.pack(fill="x", pady=(6, 0))
        values = {}
        for row, (key, label, default) in enumerate(CUSTOM_COLUMNS):
            ttk.Label(editor, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8))
            variable = tk.StringVar(value=default)
            values[key] = variable
            ttk.Entry(editor, textvariable=variable, width=30).grid(row=row, column=1, sticky="w", pady=1)

        def refresh():
            tree.delete(*tree.get_children())
            for i, rule in enumerate(self.custom_events):
                tree.insert("", "end", iid=str(i),
                            values=tuple("—" if rule[key] is None else rule[key] for key in keys))

        def show_selected(_event=None):
            if tree.selection():
                rule = self.custom_events[int(tree.selection()[0])]
                for key in keys:
                    values[key].set("" if rule[key] is None else str(rule[key]))

        def save(edit=False):
            selection = tree.selection()
            if edit and not selection:
                return
            raw = {key: value.get() for key, value in values.items()}
            rules = list(self.custom_events)
            i = int(selection[0]) if edit else len(rules)
            rules[i:i+1] = [raw]
            try:
                self.custom_events = validate_custom_events(rules)
            except ValueError as error:
                messagebox.showerror("Параметры события", str(error), parent=window)
                return
            self.custom_state.set(f"Правил: {len(self.custom_events)}")
            refresh()
            tree.selection_set(str(i))

        def remove():
            if tree.selection():
                del self.custom_events[int(tree.selection()[0])]
                self.custom_state.set(f"Правил: {len(self.custom_events)}")
                refresh()

        buttons = ttk.Frame(frame)
        buttons.pack(fill="x", pady=(6, 0))
        for label, command in (("Добавить", save), ("Обновить выбранное", lambda: save(True)), ("Удалить", remove)):
            ttk.Button(buttons, text=label, command=command).pack(side="left", padx=(0, 5))
        ttk.Button(buttons, text="Готово", command=window.destroy).pack(side="right")
        tree.bind("<<TreeviewSelect>>", show_selected)
        refresh()

    def load_settings(self):
        if self.running:
            return
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("Настройки JSON", "*.json")])
        if not path:
            return
        try:
            receipt = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            settings = receipt["settings"]
            if not isinstance(settings, dict) or "C" not in settings:
                raise ValueError("В файле нет настроек детектора.")
            if not math.isfinite(float(settings["C"])) or float(settings["C"]) <= 0:
                raise ValueError("В настройках недопустимое значение C.")
            notch = receipt.get("notch")
            if notch and (not math.isfinite(float(notch["frequency_hz"])) or
                          not math.isfinite(float(notch["q"])) or
                          float(notch["frequency_hz"]) < 1 or float(notch["q"]) <= 0):
                raise ValueError("В настройках недопустимые значения notch.")
            excel = receipt.get("excel_sheets", {})
            if not isinstance(excel, dict) or any(not isinstance(group, dict) for group in excel.values()):
                raise ValueError("Неверный список листов Excel.")
            custom = validate_custom_events(receipt.get("custom_events", []))
            from neoant_gui_backend import legacy_core_path
            chosen_core=receipt.get("detector", "")
            core_path=(Path(__file__).with_name(chosen_core) if chosen_core in ("neoantv12_advanced.py","neoantv11_compat.py","neoantv10.py","neoantv11.py") else legacy_core_path())
            saved_hash = receipt.get("detector_sha256")
            mismatch = bool(saved_hash and core_path.is_file() and
                            hashlib.sha256(core_path.read_bytes()).hexdigest() != saved_hash)
        except (OSError, ValueError, TypeError, KeyError) as error:
            messagebox.showerror("Настройки JSON", str(error), parent=self.root)
            return
        if mismatch and not messagebox.askyesno(
            "Версия детектора отличается",
            "Этот JSON сохранён с другой версией детектора. Загрузить параметры в текущую?",
            parent=self.root,
        ):
            return
        flat = {
            dotted: item
            for key, value in settings.items()
            for dotted, item in ([(f"{key}.{field}", element) for field, element in value.items()]
                                 if isinstance(value, dict) and key.endswith("_criteria") else [(key, value)])
        }
        # Advanced manifests also contain inherited v11 duration attributes.
        # Restore the actual NEO limits rather than those unused inherited values.
        for key, alias in (("neo_min_crossing_ms","min_spike_duration_ms"),
                           ("neo_max_crossing_ms","max_spike_duration_ms")):
            if key in flat:flat[alias]=flat.pop(key)
        if any(f"{kind}_criteria.hpd_window_sec" in flat for kind in ("shpd","ihpd")):
            flat.pop("hpd_continuous_window_sec",None)
        if any(f"{kind}_criteria.hpd_min_spikes" in flat for kind in ("shpd","ihpd")):
            flat.pop("hpd_min_spikes_in_window",None)
        advanced_keys = {spec[0] for group in ADVANCED_GROUPS.values() for spec in group}
        self.advanced = {key: value for key, value in flat.items() if key in advanced_keys}
        for key in self.advanced:
            flat.pop(key, None)
        for name, _, default in NUMBER_FIELDS + FILTER_FIELDS:
            self.fields[name].set(str(flat.pop(name, default)))
        for name, item in self.options.items():
            item.set(not bool(flat.pop("skip_plots", False)) if name == "write_plots"
                     else bool(flat.pop(name, True)))
        self.loaded_settings = flat
        self.channel_name.set(receipt.get("channel_name", ""))
        self.qc_examples.set(bool(receipt.get("qc_examples", True)))
        self.custom_events = custom
        self.custom_state.set(f"Правил: {len(custom)}")
        for group, sheets in self.excel_options.items():
            for name, flag in sheets.items():
                flag.set(name in REQUIRED_SHEETS or bool(excel.get(group, {}).get(name, True)))
        if notch:
            frequency = float(notch["frequency_hz"])
            self.notch_frequency.set(str(frequency))
            self.notch_q.set(str(notch["q"]))
            self.notch_harmonics.set(bool(notch.get("harmonics", False)))
            self.notch_mode.set(f"{frequency:g} Гц" if frequency in (50, 60) else "Своя")
        else:
            self.notch_mode.set("Выкл.")
        if self.advanced_window is not None and self.advanced_window.winfo_exists():
            self.advanced_window.destroy()
        self.recording_type = receipt.get("recording_type", "current_v11")
        self.sampling_policy = receipt.get("sampling") or {"source_mode":"edf","source_hz":1000.0,
                                                          "analysis_mode":"manual","analysis_hz":settings.get("target_fs",1000)}
        self.baseline_policy = receipt.get("baseline") or dict(self.baseline_policy,
            mode="legacy", window_sec=settings.get("baseline_window_sec",30.0),
            analysis_sec=settings.get("baseline_analysis_sec",20.0),
            percentile=settings.get("baseline_percentile",90.0))
        self.refresh_recording_labels()
        self.stage.set(f"Загружены настройки: {Path(path).name}")

    def show_edf_headers(self):
        if self.running or self.inspecting:
            return
        raw_source = self.source.get().strip()
        if not raw_source or not Path(raw_source).is_dir():
            messagebox.showerror("Проверка EDF", "Выбери папку с EDF.", parent=self.root)
            return
        source = str(Path(raw_source).resolve())
        window = tk.Toplevel(self.root)
        window.title("Проверка EDF и выбор канала")
        window.geometry("1000x440")
        window.transient(self.root)
        window.grab_set()
        frame = ttk.Frame(window, padding=10)
        frame.pack(fill="both", expand=True)
        note = tk.StringVar(value="Читаю заголовки EDF…")
        ttk.Label(frame, textvariable=note, wraplength=925).pack(anchor="w", pady=4)
        selected = tk.StringVar(value=self.channel_name.get())
        bar = ttk.Frame(frame)
        bar.pack(fill="x")
        ttk.Label(bar, text="Канал по имени").pack(side="left")
        combo = ttk.Combobox(bar, textvariable=selected, state="disabled")
        combo.pack(side="left", padx=6)
        table = ttk.Frame(frame)
        table.pack(fill="both", expand=True, pady=6)
        tree = ttk.Treeview(table, columns=("file", "duration", "fs", "channels", "status"), show="headings")
        for key, title, width in (("file", "Файл EDF", 190), ("duration", "Длит., с", 75),
                                  ("fs", "Гц", 70), ("channels", "Каналы EDF", 305), ("status", "Проверка", 260)):
            tree.heading(key, text=title)
            tree.column(key, width=width, stretch=(key in ("channels", "status")))
        vertical = ttk.Scrollbar(table, orient="vertical", command=tree.yview)
        horizontal = ttk.Scrollbar(table, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        vertical.pack(side="right", fill="y")
        horizontal.pack(side="bottom", fill="x")
        tree.pack(fill="both", expand=True)
        tree.tag_configure("error", foreground="#9d2333")
        queue_result = queue.Queue()
        entries = []
        self.inspecting = True

        def refresh(_event=None):
            tree.delete(*tree.get_children())
            good = 0
            for entry in entries:
                issue = entry["error"]
                if not issue and selected.get():
                    try:
                        resolve_channel(entry["channels"], selected.get(), 0)
                    except ValueError as error:
                        issue = str(error)
                good += not bool(issue)
                tree.insert("", "end", values=(entry["file"], round(entry.get("duration_sec", 0), 2),
                            entry.get("fs_hz", ""), ", ".join(entry["channels"]), issue or "Готов"),
                            tags=("error",) if issue else ())
            note.set(f"Файлов: {len(entries)} · доступно для выбранного канала: {good}. "
                     "Записи без выбранного канала будут пропущены.")

        def apply_channel():
            self.channel_name.set(selected.get())
            self.detect_sampling()
            window.destroy()

        apply = ttk.Button(bar, text="Применить канал", command=apply_channel, state="disabled")
        apply.pack(side="left")
        ttk.Button(bar, text="Закрыть", command=window.destroy).pack(side="right")
        combo.bind("<<ComboboxSelected>>", refresh)

        def worker():
            try:
                queue_result.put((inspect_edf_folder(source), None))
            except Exception as error:
                queue_result.put(([], str(error)))

        def finish():
            nonlocal entries
            try:
                entries, error = queue_result.get_nowait()
            except queue.Empty:
                self.root.after(100, finish)
                return
            self.inspecting = False
            if not window.winfo_exists():
                return
            if error:
                note.set(error)
                return
            names = sorted({name for entry in entries for name in entry["channels"]}, key=str.casefold)
            combo.configure(values=("", *names), state="readonly")
            apply.configure(state="normal")
            refresh()

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(100, finish)

    def show_excel_options(self):
        window = tk.Toplevel(self.root)
        window.title("Листы Excel")
        window.transient(self.root)
        window.grab_set()
        content = ttk.Frame(window, padding=12)
        content.pack(fill="both", expand=True)
        ttk.Label(content, text="Обязательные листы отмечены. Остальные можно отключить.").pack(anchor="w")
        for group, sheets in EXCEL_SHEETS.items():
            section = ttk.LabelFrame(content, text=group, padding=6)
            section.pack(fill="x", pady=5)
            for name, label in sheets.items():
                item = ttk.Checkbutton(section, text=f"{label} ({name})", variable=self.excel_options[group][name])
                item.pack(anchor="w")
                if name in REQUIRED_SHEETS:
                    item.state(["disabled"])
        ttk.Button(content, text="Готово", command=window.destroy).pack(anchor="e")

    def show_advanced(self):
        if self.advanced_window is not None and self.advanced_window.winfo_exists():
            self.advanced_window.lift()
            return
        window = tk.Toplevel(self.root)
        self.advanced_window = window
        window.title("Дополнительные параметры")
        window.geometry("810x540")
        window.minsize(650, 400)
        window.transient(self.root)
        body = ttk.Frame(window, padding=12)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Щёлкни по строке, измени значение и нажми «Применить». "
                            "Пустое поле возвращает значение из детектора.", wraplength=610).pack(anchor="w")
        toolbar = ttk.Frame(body)
        toolbar.pack(fill="x", pady=6)
        group = tk.StringVar(value=next(iter(ADVANCED_GROUPS)))
        groups = ttk.Combobox(toolbar, textvariable=group, values=list(ADVANCED_GROUPS), state="readonly")
        groups.pack(side="left")
        table = ttk.Frame(body)
        table.pack(fill="both", expand=True)
        tree = ttk.Treeview(table, columns=("parameter", "value", "default"), show="headings", selectmode="browse")
        for key, title, width in (("parameter", "Параметр", 410), ("value", "Значение", 130), ("default", "В v11", 105)):
            tree.heading(key, text=title)
            tree.column(key, width=width, stretch=(key == "parameter"))
        scroll = ttk.Scrollbar(table, command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        tree.pack(side="left", fill="both", expand=True)
        editor = ttk.Frame(body)
        editor.pack(fill="x", pady=(8, 0))
        value = tk.StringVar()
        entry = ttk.Entry(editor, textvariable=value, width=18)
        entry.pack(side="left", padx=(0, 8))

        def display(item):
            if isinstance(item, bool):
                return "да" if item else "нет"
            return "без лимита" if item is None else str(item)

        def populate(_event=None):
            tree.delete(*tree.get_children())
            for key, label, default, _, _ in ADVANCED_GROUPS[group.get()]:
                chosen = display(self.advanced[key]) if key in self.advanced else "Из детектора"
                tree.insert("", "end", iid=key, values=(label, chosen, display(default)))
            value.set("")

        def selected(_event=None):
            keys = tree.selection()
            value.set(display(self.advanced[keys[0]]) if keys and keys[0] in self.advanced else "")

        def apply(_event=None):
            keys = tree.selection()
            if not keys:
                return
            key = keys[0]
            raw = value.get().strip()
            if raw:
                spec = next(spec for spec in ADVANCED_GROUPS[group.get()] if spec[0] == key)
                try:
                    self.advanced[key] = parse_advanced(raw, spec)
                except ValueError as error:
                    messagebox.showerror("Проверь значение", str(error), parent=window)
                    return
            else:
                self.advanced.pop(key, None)
            tree.set(key, "value", display(self.advanced[key]) if key in self.advanced else "Из детектора")
            self.refresh_recording_labels()
            selected()

        def reset_selected():
            if tree.selection():
                value.set("")
                apply()

        ttk.Button(editor, text="Применить", command=apply).pack(side="left")
        ttk.Button(editor, text="Из детектора", command=reset_selected).pack(side="left", padx=6)
        ttk.Button(editor, text="Закрыть", command=window.destroy).pack(side="right")
        tree.bind("<<TreeviewSelect>>", selected)
        tree.bind("<Double-1>", lambda _event: entry.focus_set())
        groups.bind("<<ComboboxSelected>>", populate)
        entry.bind("<Return>", apply)
        populate()

    def choose_folder(self, variable):
        chosen = filedialog.askdirectory(parent=self.root, mustexist=True)
        if chosen:
            variable.set(chosen)
            if variable is self.source:
                if not self.destination.get().strip():self.destination.set(str(Path(chosen) / "results"))
                self.detect_sampling()

    def make_job(self):
        if not self.source.get().strip() or not self.destination.get().strip():
            raise ValueError("Укажи папки с записями и для результатов.")
        source = Path(self.source.get().strip()).expanduser().resolve()
        destination = Path(self.destination.get().strip()).expanduser().resolve()
        if not source.is_dir():
            raise ValueError("Папка с записями не найдена.")
        if not any(p.is_file() and p.suffix.lower()==".edf" for p in source.iterdir()):
            raise ValueError("В выбранной папке нет файлов *.edf. Вложенные папки не проверяются.")
        if destination.exists() and not destination.is_dir():
            raise ValueError("По пути для результатов уже существует файл.")
        return dict(self.analysis_settings(), source=str(source), destination=str(destination),
                    excel_sheets={group: {name: flag.get() for name, flag in sheets.items()}
                                  for group, sheets in self.excel_options.items()})

    def analysis_settings(self):
        settings = dict(self.loaded_settings)
        settings.update({name: value.get() for name, value in self.options.items()})
        settings["skip_plots"] = not settings.pop("write_plots")
        for name, label, _ in NUMBER_FIELDS + FILTER_FIELDS:
            if name.startswith("bandpass_") and not settings["apply_bandpass_filter"]:
                continue
            try:
                value = float(self.fields[name].get().strip().replace(",", "."))
            except ValueError:
                raise ValueError(f"Укажи число в поле «{label}».") from None
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Значение «{label}» должно быть положительным и конечным.")
            settings[name] = value
        if settings["min_spike_duration_ms"] > settings["max_spike_duration_ms"]:
            raise ValueError("Минимальная длительность спайка больше максимальной.")
        if settings["apply_bandpass_filter"] and settings["bandpass_low_hz"] >= settings["bandpass_high_hz"]:
            raise ValueError("Нижняя граница фильтра должна быть ниже верхней.")
        notch = None
        mode = self.notch_mode.get()
        if mode != "Выкл.":
            try:
                frequency = float(self.notch_frequency.get().replace(",", ".")) if mode == "Своя" else float(mode.split()[0])
                quality = float(self.notch_q.get().replace(",", "."))
            except ValueError:
                raise ValueError("Укажи числовые значения частоты notch и Q.") from None
            if not all(math.isfinite(n) and n > 0 for n in (frequency, quality)):
                raise ValueError("Частота notch и Q должны быть положительными и конечными.")
            if frequency < 1:
                raise ValueError("Частота notch должна быть не ниже 1 Гц.")
            notch = {"frequency_hz": frequency, "q": quality, "harmonics": self.notch_harmonics.get()}
        settings.update(self.advanced)
        from neoant_gui_backend import validate_acquisition
        job = {"settings": settings, "notch": notch, "channel_name": self.channel_name.get().strip(),
               "qc_examples": self.qc_examples.get(), "custom_events": list(self.custom_events),
               "recording_type": self.recording_type, "sampling": dict(self.sampling_policy),
               "baseline": self.effective_baseline_policy()}
        validate_acquisition(job)
        return job

    def show_preview(self):
        if self.running or self.preview_running:
            messagebox.showinfo("Обработка", "Дождись завершения текущей операции.", parent=self.root)
            return
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure

        window = tk.Toplevel(self.root)
        window.title("Предпросмотр EDF и подбор C")
        window.geometry("1000x825")
        window.minsize(730, 460)
        window.transient(self.root)
        window.grab_set()
        frame = ttk.Frame(window, padding=12)
        frame.pack(fill="both", expand=True)
        source_folder = self.source.get().strip()
        first = next(iter(sorted(Path(source_folder).glob("*.edf"))), None) if source_folder else None
        edf_name = tk.StringVar(value=str(first) if first else "")
        start = tk.StringVar(value="0")
        preview_window=self.effective_baseline_policy()
        default_preview=(max(60,2*float(preview_window['window_sec'])) if preview_window['mode']=='adaptive' else 30)
        duration = tk.StringVar(value=f"{default_preview:g}")
        try:
            current = float(self.fields["C"].get().replace(",", "."))
            if not math.isfinite(current) or current <= 0:
                current = 26.0
        except ValueError:
            current = 26.0
        candidates = tk.StringVar(value="; ".join(f"{current * scale:.4g}" for scale in (0.75, 1, 1.25)))
        selected = tk.StringVar()
        status = tk.StringVar(value="Выбери участок и сравни положение красных отметок. Оранжевым выделены артефакты.")
        path_row = ttk.Frame(frame)
        path_row.pack(fill="x")
        ttk.Label(path_row, text="EDF").pack(side="left")
        ttk.Entry(path_row, textvariable=edf_name).pack(side="left", fill="x", expand=True, padx=6)

        def browse():
            chosen = filedialog.askopenfilename(parent=window, filetypes=[("EDF", "*.edf"), ("Все файлы", "*.*")])
            if chosen:
                edf_name.set(chosen)

        ttk.Button(path_row, text="Выбрать…", command=browse).pack(side="left")
        controls = ttk.Frame(frame)
        controls.pack(fill="x", pady=7)
        for label, variable, width in (("Начало, с", start, 8), ("Длительность, с", duration, 6),
                                       ("C через «;»", candidates, 22)):
            ttk.Label(controls, text=label).pack(side="left")
            ttk.Entry(controls, textvariable=variable, width=width).pack(side="left", padx=(4, 10))

        review = ttk.Frame(frame)
        review.pack(fill="x", pady=(0, 5))
        ttk.Label(review, text="Выбранный C").pack(side="left")
        choice = ttk.Combobox(review, textvariable=selected, values=(), state="disabled", width=9)
        choice.pack(side="left", padx=5)
        def apply_c():
            self.fields["C"].set(selected.get())
            status.set(f"C = {selected.get()} перенесён в настройки пакетного анализа.")

        apply_button = ttk.Button(review, text="Применить C", state="disabled", command=apply_c)
        apply_button.pack(side="left")

        ttk.Label(frame, textvariable=status, wraplength=710).pack(anchor="w", pady=(0, 5))
        gesture_bar = ttk.Frame(frame)
        gesture_bar.pack(fill="x", pady=(0, 5))
        canvas_frame = ttk.Frame(frame)
        canvas_frame.pack(fill="both", expand=True)
        figure = Figure(figsize=(9.2, 6), layout="constrained")
        canvas = FigureCanvasTkAgg(figure, master=canvas_frame)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(canvas, canvas_frame, pack_toolbar=False)
        results = queue.Queue()
        data = None
        signal_axes = []
        shown_mode = "selected"
        navigation_mode = tk.StringVar(value="")

        def switch_navigation():
            requested = navigation_mode.get()
            if toolbar.mode.name == "ZOOM" and requested != "ZOOM":
                toolbar.zoom()
            elif toolbar.mode.name == "PAN" and requested != "PAN":
                toolbar.pan()
            if requested == "ZOOM" and toolbar.mode.name != "ZOOM":
                toolbar.zoom()
            elif requested == "PAN" and toolbar.mode.name != "PAN":
                toolbar.pan()

        def fit_y():
            if data is None or not signal_axes:
                return
            low, high = signal_axes[0].get_xlim()
            in_view = (data["time"] >= low) & (data["time"] <= high)
            if not in_view.any():
                return
            toolbar.push_current()
            for index, ax in enumerate(signal_axes):
                samples = data["filtered"][in_view]
                low_y, high_y = float(samples.min()), float(samples.max())
                if index == 0:
                    raw = data["raw"][in_view]
                    low_y, high_y = min(low_y, float(raw.min())), max(high_y, float(raw.max()))
                margin = max(0.08 * (high_y - low_y), 1e-6)
                ax.set_ylim(low_y - margin, high_y + margin)
            toolbar.push_current()
            canvas.draw_idle()

        def show_image(mode="selected", keep_view=True):
            nonlocal shown_mode, signal_axes
            if data is None:
                return
            previous_x = signal_axes[0].get_xlim() if keep_view and signal_axes else None
            previous_y = signal_axes[-1].get_ylim() if keep_view and signal_axes else None
            c = selected.get()
            shown_mode = mode
            title = ("Сравнение всех C" if mode == "comparison" else f"C = {float(c):g}")
            window.title(f"Предпросмотр EDF и подбор C · {title}")
            index = None if mode == "comparison" else list(choice["values"]).index(c)
            signal_axes = draw_preview(figure, data, index)
            toolbar.update()
            toolbar.push_current()
            if previous_x is not None:
                signal_axes[0].set_xlim(previous_x)
                for ax in signal_axes[1:]:
                    ax.set_ylim(previous_y)
                toolbar.push_current()
            canvas.draw_idle()
            toggle_button.configure(text="Показать выбранный C" if mode == "comparison" else "Сравнить все C")

        def exact_limits():
            from tkinter import simpledialog

            class LimitsDialog(simpledialog.Dialog):
                def body(self, master):
                    self.entries = []
                    for row, (label, value) in enumerate((
                        ("От, с", signal_axes[0].get_xlim()[0]),
                        ("До, с", signal_axes[0].get_xlim()[1]),
                        ("± мкВ (можно оставить пустым)", ""),
                    )):
                        ttk.Label(master, text=label).grid(row=row, column=0, sticky="w", padx=5, pady=3)
                        entry = ttk.Entry(master, width=14)
                        entry.grid(row=row, column=1)
                        entry.insert(0, f"{value:.6g}" if isinstance(value, (int, float)) else value)
                        self.entries.append(entry)
                    return self.entries[0]

                def validate(self):
                    try:
                        raw = [entry.get().strip().replace(",", ".") for entry in self.entries]
                        low, high = float(raw[0]), float(raw[1])
                        amplitude = float(raw[2]) if raw[2] else None
                        if not (math.isfinite(low) and math.isfinite(high) and low < high):
                            raise ValueError("Начало должно быть меньше конца.")
                        if amplitude is not None and not (math.isfinite(amplitude) and amplitude > 0):
                            raise ValueError("Масштаб по Y должен быть положительным.")
                        self.result = low, high, amplitude
                    except ValueError as error:
                        messagebox.showerror("Масштаб", str(error), parent=self)
                        return False
                    return True

            limits = LimitsDialog(window, title="Масштаб").result
            if limits is not None:
                low, high, amplitude = limits
                toolbar.push_current()
                signal_axes[0].set_xlim(low, high)
                if amplitude is not None:
                    for ax in signal_axes:
                        ax.set_ylim(-amplitude, amplitude)
                toolbar.push_current()
                canvas.draw_idle()

        nav_buttons = []
        for caption, command in (
            ("Назад", toolbar.back), ("Вперёд", toolbar.forward), ("Сброс масштаба", toolbar.home),
            ("Подогнать Y", fit_y), ("Границы…", exact_limits),
        ):
            button = ttk.Button(gesture_bar, text=caption, command=command, state="disabled")
            button.pack(side="left", padx=(0, 5))
            nav_buttons.append(button)
        for caption, mode in (("Зум мышью", "ZOOM"), ("Перемещение", "PAN"), ("Курсор", "")):
            button = ttk.Radiobutton(gesture_bar, text=caption, variable=navigation_mode,
                                     value=mode, command=switch_navigation, state="disabled")
            button.pack(side="left", padx=5)
            nav_buttons.append(button)

        def toggle_image():
            show_image("selected" if shown_mode == "comparison" else "comparison")

        choice.bind("<<ComboboxSelected>>", lambda _event: show_image())
        toggle_button = ttk.Button(review, text="Сравнить все C", command=toggle_image, state="disabled")
        toggle_button.pack(side="left", padx=6)

        def save_image():
            path = filedialog.asksaveasfilename(parent=window, defaultextension=".png",
                                                filetypes=[("PNG", "*.png")],
                                                initialfile=("C_comparison.png" if shown_mode == "comparison"
                                                             else f"C_{selected.get()}.png"))
            if path and data is not None:
                try:
                    figure.savefig(path, dpi=150)
                except OSError as error:
                    messagebox.showerror("Сохранение картинки", str(error), parent=window)

        save_button = ttk.Button(review, text="Сохранить PNG…", command=save_image, state="disabled")
        save_button.pack(side="left", padx=6)

        def finished():
            nonlocal data
            try:
                payload, values, error = results.get_nowait()
            except queue.Empty:
                window.after(100, finished)
                return
            self.preview_running = False
            render.configure(state="normal")
            if error:
                status.set("Не удалось построить предпросмотр.")
                if data is not None:
                    choice.configure(state="readonly")
                    for widget in (apply_button, save_button, toggle_button, *nav_buttons):
                        widget.configure(state="normal")
                messagebox.showerror("Предпросмотр", error, parent=window)
                return
            data = payload
            choice.configure(values=values, state="readonly")
            if selected.get() not in values:
                batch_c = float(self.fields["C"].get().replace(",", "."))
                selected.set(min(values, key=lambda x: abs(float(x) - batch_c)))
            show_image(keep_view=False)
            for widget in (apply_button, save_button, toggle_button, *nav_buttons):
                widget.configure(state="normal")
            status.set("Для зума обведи область мышью. Красные точки — спайки, оранжевые зоны — артефакты.")
            navigation_mode.set("ZOOM")
            switch_navigation()

        def request():
            try:
                job = self.analysis_settings()
                file = Path(edf_name.get().strip()).expanduser().resolve()
                if file.suffix.lower() != ".edf" or not file.is_file():
                    raise ValueError("Выбери существующий файл EDF.")
                begin, length = (float(field.get().replace(",", ".")) for field in (start, duration))
                values = list(dict.fromkeys(float(part.strip().replace(",", ".")) for part in candidates.get().split(";")))
                if not math.isfinite(begin) or begin < 0 or not 2 <= length <= 120:
                    raise ValueError("Укажи неотрицательное начало и длительность 2–120 с.")
                if not 1 <= len(values) <= 4 or not all(math.isfinite(n) and n > 0 for n in values):
                    raise ValueError("Укажи от 1 до 4 положительных значений C через «;».")
                job.update(file=str(file), start_sec=begin, duration_sec=length, candidates=values)
            except (ValueError, OSError) as error:
                messagebox.showerror("Проверь настройки", str(error), parent=window)
                return
            self.preview_running = True
            render.configure(state="disabled")
            for widget in (choice, apply_button, save_button, toggle_button, *nav_buttons):
                widget.configure(state="disabled")
            status.set("Читаю отрезок EDF и рассчитываю детекции…")
            threading.Thread(target=self.read_preview, args=(job, results), daemon=True).start()
            window.after(100, finished)

        def close_preview():
            if not self.preview_running:
                window.destroy()

        window.protocol("WM_DELETE_WINDOW", close_preview)
        render = ttk.Button(controls, text="Построить", command=request)
        render.pack(side="left")
        ttk.Button(review, text="Закрыть", command=close_preview).pack(side="right")

    def read_preview(self, job, results):
        try:
            with tempfile.TemporaryDirectory(prefix="neoant_preview_") as folder:
                directory = Path(folder)
                job["preview_dir"] = folder
                command = [sys.executable, "-u", str(Path(__file__).resolve()), "--preview", json.dumps(job)]
                result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace",
                                        env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if result.returncode:
                    lines = (result.stderr or result.stdout).strip().splitlines()
                    raise RuntimeError(lines[-1] if lines else "Процесс предпросмотра завершился с ошибкой.")
                import numpy as np
                with np.load(directory / "preview.npz", allow_pickle=False) as preview:
                    payload = {key: preview[key] for key in preview.files}
                results.put((payload, [str(n) for n in job["candidates"]], None))
        except (OSError, RuntimeError, ValueError, ImportError) as error:
            results.put((None, [], str(error)))

    def start(self):
        try:
            job = self.make_job()
        except (ValueError, OSError) as error:
            messagebox.showerror("Проверь настройки", str(error), parent=self.root)
            return

        destination = Path(job["destination"])
        settings = job["settings"]
        notch = job["notch"]
        notch_description = f"{notch['frequency_hz']:g} Гц, Q={notch['q']:g}" if notch else "выкл."
        band = (f"{settings['bandpass_low_hz']:g}–{settings['bandpass_high_hz']:g} Гц"
                if settings["apply_bandpass_filter"] else "выкл.")
        count = sum(1 for p in Path(job["source"]).iterdir() if p.is_file() and p.suffix.lower()==".edf")
        summary = (f"Всё готово к запуску?\n\nФайлов EDF: {count}\n"
                   f"Тип записи: {self.recording_summary.get()}\n"
                   f"Дискретизация: {self.sampling_summary.get()}\n"
                   f"{self.baseline_summary.get()}\n"
                   f"Канал EDF: {job['channel_name'] or settings.get('channel_index', 'из детектора')}\n"
                   f"C = {settings['C']:g}   ·   Butterworth: {band}   ·   Notch: {notch_description}\n"
                   f"Пользовательских типов событий: {len(job['custom_events'])}\n"
                   f"Папка результатов: {destination}")
        if (destination / "SUMMARY.xlsx").exists():
            summary += "\n\nВ этой папке уже есть SUMMARY.xlsx. Совпадающие файлы могут быть перезаписаны."
        if not messagebox.askyesno("Подтвердить запуск", summary,
                                   parent=self.root, default=messagebox.NO):
            return
        self.destination_path = destination
        self.destination.set(str(destination))
        for widget in self.folder_widgets:
            widget.configure(state="disabled")
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.running = True
        self.start_button.configure(state="disabled")
        self.open_button.configure(state="disabled", background=self.open_default_color,
                                   text="Открыть результаты")
        self.file_started = None
        self.file_durations.clear()
        self.status_label.configure(background="#175c91")
        self.elapsed.set("")
        self.started = self.stage_started = time.monotonic()
        self.file_label = ""
        self.total = self.next_file = 0
        self.stage.set("Запуск анализа…")
        self.progress.configure(value=0, maximum=1)
        threading.Thread(target=self.read_worker, args=(job,), daemon=True).start()

    def read_worker(self, job):
        success = False
        warnings = False
        try:
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", json.dumps(job)]
            env = dict(os.environ, PYTHONIOENCODING="utf-8")
            with subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                encoding="utf-8", errors="replace", env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ) as process:
                for line in process.stdout:
                    sheet = re.search(r"Sheet \w+: (.+?) \(", line)
                    if sheet and not job.get("excel_sheets", {}).get("SUMMARY.xlsx", {}).get(sheet[1], True):
                        line = f"   Лист {sheet[1]} отключён в настройках экспорта.\n"
                    self.messages.put(("log", line))
                    if "Complete! Summary:" in line:
                        reported = Path(line.split("Complete! Summary:", 1)[1].strip())
                        from neoant_gui_backend import summary_path
                        expected = summary_path(job)
                        success = reported.resolve() == expected.resolve() and expected.is_file()
                    warnings |= any(
                        token in line for token in ("❌ Error:", "file(s) failed", "Plot error:", "Snapshot error:", "Quantitative metrics error:", "QC examples error:", "Custom event error:")
                    )
                success = process.wait() == 0 and success
        except Exception:
            self.messages.put(("log", traceback.format_exc()))
        self.messages.put(("done", (success, warnings)))

    def poll(self):
        lines = []
        for _ in range(300):
            try:
                kind, payload = self.messages.get_nowait()
            except queue.Empty:
                break
            if kind == "sampling_result":
                target, entries = payload
                good=[e for e in entries if not e.get("error")]
                rates=sorted({e["fs_hz"] for e in good})
                text=(", ".join(f"{v:g}" for v in rates)+f" Гц; файлов: {len(good)}") if good else "Пригодных EDF не найдено"
                errors=len(entries)-len(good)
                if errors:text+=f"; ошибок: {errors}"
                self.detected_sampling.set(text)
                try:target.set(text)
                except tk.TclError:pass
                self.sampling_inspection=entries
                continue
            if kind == "log":
                lines.append(payload)
                self.update_progress(payload)
            else:
                success, warnings = payload
                self.running = False
                self.start_button.configure(state="normal")
                for widget in self.folder_widgets:
                    widget.configure(state="normal")
                self.elapsed.set(f"Итого {int(time.monotonic() - self.started)} с")
                if self.destination_path.is_dir():
                    self.open_button.configure(state="normal")
                if success:
                    self.open_button.configure(background="#17633c", foreground="white",
                                               activebackground="#124f30", activeforeground="white",
                                               text="✓ Открыть результаты")
                    self.progress.configure(value=self.total or 1)
                    self.status_label.configure(background="#844511" if warnings else "#17633c")
                    note = "Готово с предупреждениями. Проверь журнал." if warnings else "Готово."
                    self.stage.set(f"{note}   {self.destination_path}")
                else:
                    self.status_label.configure(background="#a02a2a")
                    self.stage.set("Обработка не завершена. Проверь журнал.")
        if lines:
            self.log.configure(state="normal")
            was_at_bottom = self.log.yview()[1] >= .999
            self.log.insert("end", "".join(lines))
            if was_at_bottom and not self.log.tag_ranges("sel"):
                self.log.see("end")
            self.log.configure(state="disabled")
        if self.running:
            now = time.monotonic()
            elapsed = f"Этап {int(now - self.stage_started)} с"
            if self.file_started is not None:
                elapsed += f" · файл {int(now - self.file_started)} с"
            if self.file_durations:
                typical = sum(self.file_durations) / len(self.file_durations)
                elapsed += f" · ≈{round(typical)} с/файл"
            self.elapsed.set(elapsed)
        self.root.after(100, self.poll)

    def update_progress(self, line):
        match = re.match(r"\[(\d+)/(\d+)\] (.+)", line)
        if match:
            current, total, name = match.groups()
            now = time.monotonic()
            if self.file_started is not None:
                self.file_durations.append(now - self.file_started)
            self.file_started = now
            self.next_file, self.total = int(current), int(total)
            self.status_label.configure(background="#175c91")
            self.file_label = f"{current}/{total} · {name}"
            self.progress.configure(maximum=self.total, value=self.next_file - 1)
            self.stage.set(self.file_label)
            self.stage_started = time.monotonic()
        else:
            for token, (title, color) in STAGES.items():
                if token in line:
                    self.stage.set(f"{self.file_label} · {title}")
                    self.status_label.configure(background=color)
                    self.stage_started = time.monotonic()
                    break

    def open_results(self):
        try:
            if sys.platform == "win32":
                os.startfile(self.destination_path)
            else:
                opener = "open" if sys.platform == "darwin" else "xdg-open"
                subprocess.Popen([opener, str(self.destination_path)])
        except OSError as error:
            messagebox.showerror("Папка результатов", str(error), parent=self.root)

    def close(self):
        if self.running or self.preview_running:
            messagebox.showinfo("Идёт обработка", "Дождись окончания записи результатов перед закрытием.", parent=self.root)
        else:
            self.root.destroy()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in ("--worker", "--preview"):
        job = json.loads(sys.argv[2])
        if sys.argv[1] == "--preview":
            run_preview(job)
        else:
            run_analysis(job)
    else:
        root = tk.Tk()
        AnalyzerWindow(root)
        root.mainloop()
