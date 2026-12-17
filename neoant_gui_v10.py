"""Windows desktop launcher for a v11 detector named neoantv10.py. Run: python neoant_gui_preview_v2.py."""

from base64 import b64encode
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
    "Loading:": "Загрузка EDF",
    "Step 1/5:": "Поиск артефактов",
    "Step 2/5:": "Детекция спайков",
    "Step 3/5:": "Классификация событий",
    "Step 4/5:": "Обработка разрядов",
    "Step 5/5:": "Расчёт метрик и запись таблиц",
    "Generating plots": "Построение графиков",
}


def configure_detector(job):
    """Use the same settings for preview and batch analysis."""
    os.environ["MPLBACKEND"] = "Agg"
    try:
        import neoantv10 as detector
    except ModuleNotFoundError as error:
        if error.name == "neoantv10":
            raise RuntimeError("Положи этот GUI рядом с neoantv10.py.") from None
        raise

    config = detector.ScientificConfig()
    required = {name for name, _ in ARTIFACT_OPTIONS}
    missing = sorted(name for name in required if not hasattr(config, name))
    if missing:
        raise RuntimeError(
            "В найденном neoantv10.py нет настроек артефактов из v11: "
            + ", ".join(missing)
            + ". Проверь, что GUI лежит рядом с обновлённым детектором."
        )
    for name, value in job["settings"].items():
        parent, dot, field = name.partition(".")
        if name == "event_group_gap_sec":
            for criteria in ("spike_train_criteria", "hvsw_criteria", "shpd_criteria", "ihpd_criteria"):
                setattr(config, criteria, replace(getattr(config, criteria), interevent_interval_sec=value))
        elif dot:
            current = getattr(config, parent)
            setattr(config, parent, replace(current, **{field: value}))
        elif hasattr(config, name):
            setattr(config, name, value)
        else:
            raise ValueError(f"Детектор не поддерживает настройку {name}.")
    if config.baseline_analysis_sec > config.baseline_window_sec:
        raise ValueError("Участок baseline должен помещаться в окно baseline.")
    if config.local_reference_sec < config.local_window_sec:
        raise ValueError("Окно локального фона должно быть не короче окна признаков.")
    for key in ("spike_train_criteria", "hvsw_criteria", "shpd_criteria", "ihpd_criteria"):
        criteria = getattr(config, key)
        if criteria.max_duration_sec is not None and criteria.min_duration_sec > criteria.max_duration_sec:
            raise ValueError(f"{key}: минимальная длительность больше максимальной.")
    if config.apply_bandpass_filter:
        if not 0 < config.bandpass_low_hz < config.bandpass_high_hz < config.fs / 2:
            raise ValueError(f"Для полосового фильтра нужна полоса внутри 0–{config.fs / 2:g} Гц.")
    if job.get("notch"):
        install_notch(detector, config, job["notch"])
    return detector, config


def run_analysis(job):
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
    with manifest.open("x", encoding="utf-8") as out:
        json.dump({"started_utc": now.isoformat(), "input": job["source"],
                   "output": str(destination), "detector": core_file.name,
                   "detector_sha256": hashlib.sha256(core_file.read_bytes()).hexdigest(),
                   "settings": effective, "notch": job.get("notch")},
                  out, ensure_ascii=False, indent=2)
    print(f"Настройки запуска: {manifest.name}")
    detector.process_folder_scientific(
        input_dir=Path(job["source"]),
        output_dir=Path(job["destination"]),
        config=config,
    )


def run_preview(job):
    """Read one EDF excerpt and render a comparison for manual selection of C."""
    detector, config = configure_detector(job)
    import numpy as np
    from matplotlib import pyplot as plt
    from mne.io import read_raw_edf
    from scipy import signal

    raw = read_raw_edf(job["file"], preload=False, verbose=False)
    source_fs = float(raw.info["sfreq"])
    start = round(job["start_sec"] * source_fs)
    stop = min(raw.n_times, start + round(job["duration_sec"] * source_fs))
    if stop - start < source_fs:
        raise ValueError("В выбранном окне меньше одной секунды записи.")
    if not 0 <= config.channel_index < len(raw.ch_names):
        raise ValueError(f"Канал с индексом {config.channel_index} отсутствует в EDF.")
    samples = raw.get_data(picks=[config.channel_index], start=start, stop=stop)[0]
    fs = config.target_fs
    if fs != config.fs:
        raise ValueError("Частота анализа должна совпадать с target_fs.")
    if int(source_fs) != fs:
        samples = signal.resample(samples, int(len(samples) * fs / int(source_fs)))
    if not np.isfinite(samples).all():
        raise ValueError("В выбранном окне есть значения NaN или Inf.")
    t = start / source_fs + np.arange(len(samples)) / fs
    engine = detector.ScientificNEODetector(config)
    artifact_type = detector.RobustArtifactDetector if config.use_improved_artifacts else detector.SmartArtifactDetector
    _, artifacts = artifact_type(config).detect_artifacts(samples, engine.calculate_baseline_amplitude(samples))
    artifacts.extend(detector.AdditionalArtifactDetector(config).detect_artifacts(samples))
    masked = detector.build_artifact_mask(len(samples), artifacts)
    spans = detector._true_regions(masked)
    detections = []
    for c in job["candidates"]:
        config.C = c
        levels = detector.ScientificNEODetector(config).detect_spikes(samples, verbose=False)
        filtered = levels["preprocessed_signal"]
        spikes = levels["spike_times"].astype(int)
        if config.remove_artifact_spikes:
            spikes = spikes[~masked[spikes]]
        detections.append((c, spikes, levels["threshold"]))
    spectra = []
    for trace, name, color in ((samples, "Исходный", "#9299a4"), (filtered, "Перед NEO", "#345980")):
        freq, psd = signal.welch(trace * 1e6, fs=fs, nperseg=min(len(trace), 4 * fs))
        spectra.append((freq, 10 * np.log10(np.maximum(psd, np.finfo(float).tiny)), name, color))

    def render(rows, heading, path):
        fig, axes = plt.subplots(2 + len(rows), 1, figsize=(9.2, 3.75 + 1.15 * len(rows)),
                                 layout="constrained")
        try:
            axes[0].plot(t, samples * 1e6, color="#9299a4", lw=0.65, label="Исходный")
            axes[0].plot(t, filtered * 1e6, color="#345980", lw=0.65, label="Перед NEO")
            axes[0].set(ylabel="мкВ", xlim=(t[0], t[-1]), title="LFP до и после фильтрации")
            axes[0].legend(loc="upper right", ncol=2, fontsize=8)
            for freq, psd, name, color in spectra:
                axes[1].plot(freq, psd, color=color, label=name)
            axes[1].set(xlim=(0, min(250, fs / 2)), ylabel="дБ (мкВ²/Гц)", xlabel="Гц", title="Спектр Welch")
            for ax, (c, spikes, threshold) in zip(axes[2:], rows):
                ax.plot(t, filtered * 1e6, lw=0.65, color="#345980")
                ax.scatter(t[spikes], filtered[spikes] * 1e6, s=22, color="#b92c46", zorder=4)
                for left, right in spans:
                    ax.axvspan(t[left], t[0] + right / fs, color="#e79831", alpha=0.22)
                ax.set_title(f"C = {c:g}   ·   Спайки: {len(spikes)}   ·   ANT: {threshold:.3g}",
                             fontsize=10, loc="left")
                ax.set(ylabel="мкВ", xlim=(t[0], t[-1]))
            for ax in axes:
                ax.grid(alpha=0.2)
            axes[-1].set_xlabel("Время от начала EDF, с")
            fig.suptitle(f"{Path(job['file']).name}  ·  {raw.ch_names[config.channel_index]}  ·  {heading}", fontsize=11)
            fig.savefig(path, dpi=100)
        finally:
            plt.close(fig)

    directory = Path(job["preview_dir"])
    render(detections, "Сравнение C: " + ", ".join(f"{c:g}" for c, _, _ in detections),
           directory / "comparison.png")
    for index, row in enumerate(detections):
        render([row], f"C = {row[0]:g}", directory / f"candidate_{index}.png")


class AnalyzerWindow:
    def __init__(self, root):
        self.root = root
        root.title("LFP Analyzer · NEO + ANT · артефакты v11")
        root.geometry("790x670")
        root.minsize(620, 530)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.source = tk.StringVar()
        self.destination = tk.StringVar()
        self.stage = tk.StringVar(value="Выбери папку с EDF")
        self.elapsed = tk.StringVar()
        self.fields = {}
        self.options = {}
        self.advanced = {}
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

        frame = ttk.Frame(root, padding=18)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(5, weight=1)

        folders = ttk.LabelFrame(frame, text="Папки", padding=10)
        folders.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        folders.columnconfigure(1, weight=1)
        for row, (label, variable) in enumerate(
            [("Записи EDF", self.source), ("Результаты", self.destination)]
        ):
            ttk.Label(folders, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=4)
            ttk.Entry(folders, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=(0, 8))
            ttk.Button(folders, text="Выбрать…", command=lambda v=variable: self.choose_folder(v)).grid(row=row, column=2)

        tabs = ttk.Notebook(frame)
        tabs.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        filtering = self.tab(tabs, "Фильтрация")
        self.checkbox(filtering, "apply_bandpass_filter", "Полосовой фильтр Butterworth")
        self.number_fields(filtering, FILTER_FIELDS)
        notch_row = ttk.Frame(filtering)
        notch_row.pack(anchor="w", pady=(6, 0))
        ttk.Label(notch_row, text="Сетевая наводка").pack(side="left")
        ttk.Combobox(notch_row, textvariable=self.notch_mode, state="readonly", width=10,
                     values=("Выкл.", "50 Гц", "60 Гц", "Своя")).pack(side="left", padx=5)
        ttk.Label(notch_row, text="Своя, Гц").pack(side="left")
        ttk.Entry(notch_row, textvariable=self.notch_frequency, width=6).pack(side="left", padx=4)
        ttk.Label(notch_row, text="Q").pack(side="left")
        ttk.Entry(notch_row, textvariable=self.notch_q, width=5).pack(side="left", padx=4)
        ttk.Checkbutton(filtering, text="Подавлять гармоники до 10-й включительно", variable=self.notch_harmonics).pack(anchor="w")
        ttk.Label(filtering, text="Notch применяется перед NEO.").pack(anchor="w")
        artifacts = self.tab(tabs, "Артефакты")
        for name, label in ARTIFACT_OPTIONS:
            self.checkbox(artifacts, name, label)
        detection = self.tab(tabs, "Детекция")
        self.number_fields(detection, NUMBER_FIELDS)
        self.fields["C"].trace_add("write", self.update_title)
        self.update_title()
        ttk.Button(detection, text="Доп.", command=self.show_advanced).pack(anchor="w", pady=(6, 0))
        outputs = self.tab(tabs, "Экспорт")
        self.checkbox(outputs, "enable_qeeg_metrics", "Считать QEEG по записи и по часам")
        self.checkbox(outputs, "write_plots", "Сохранять обзорные графики и график метрик")
        self.checkbox(outputs, "save_event_images", "Сохранять отдельные PNG для HVSW, HPD и артефактов")
        ttk.Label(outputs, text="Анализ сохраняет CSV, Excel и общую таблицу SUMMARY.xlsx.").pack(anchor="w", pady=(6, 0))

        actions = ttk.Frame(frame)
        actions.grid(row=2, column=0, sticky="ew")
        self.start_button = ttk.Button(actions, text="Запустить анализ", command=self.start)
        self.start_button.pack(side="left")
        ttk.Button(actions, text="Предпросмотр / C", command=self.show_preview).pack(side="left", padx=(8, 0))
        self.open_button = ttk.Button(actions, text="Открыть результаты", command=self.open_results, state="disabled")
        self.open_button.pack(side="left", padx=8)
        ttk.Label(actions, textvariable=self.elapsed).pack(side="right")

        status = ttk.Label(frame, textvariable=self.stage, wraplength=560)
        status.grid(row=3, column=0, sticky="w", pady=(8, 4))
        self.progress = ttk.Progressbar(frame, mode="determinate")
        self.progress.grid(row=4, column=0, sticky="ew", pady=(0, 8))

        log_frame = ttk.LabelFrame(frame, text="Журнал", padding=4)
        log_frame.grid(row=5, column=0, sticky="nsew")
        self.log = tk.Text(log_frame, wrap="word", height=9, state="disabled")
        scroll = ttk.Scrollbar(log_frame, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.root.after(100, self.poll)

    def update_title(self, *_):
        c = self.fields["C"].get().strip()
        suffix = f" · C = {c}" if c else ""
        self.root.title(f"LFP Analyzer · NEO + ANT · артефакты v11{suffix}")

    def tab(self, notebook, name):
        page = ttk.Frame(notebook, padding=10)
        notebook.add(page, text=name)
        return page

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
            selected()

        ttk.Button(editor, text="Применить", command=apply).pack(side="left")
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
            if variable is self.source and not self.destination.get().strip():
                self.destination.set(str(Path(chosen) / "results"))

    def make_job(self):
        if not self.source.get().strip() or not self.destination.get().strip():
            raise ValueError("Укажи папки с записями и для результатов.")
        source = Path(self.source.get().strip()).expanduser().resolve()
        destination = Path(self.destination.get().strip()).expanduser().resolve()
        if not source.is_dir():
            raise ValueError("Папка с записями не найдена.")
        if not any(source.glob("*.edf")):
            raise ValueError("В выбранной папке нет файлов *.edf. Вложенные папки не проверяются.")
        if destination.exists() and not destination.is_dir():
            raise ValueError("По пути для результатов уже существует файл.")
        return dict(self.analysis_settings(), source=str(source), destination=str(destination))

    def analysis_settings(self):
        settings = {name: value.get() for name, value in self.options.items()}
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
        return {"settings": settings, "notch": notch}

    def show_preview(self):
        if self.running or self.preview_running:
            messagebox.showinfo("Обработка", "Дождись завершения текущей операции.", parent=self.root)
            return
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
        duration = tk.StringVar(value="30")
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
        canvas_frame = ttk.Frame(frame)
        canvas_frame.pack(fill="both", expand=True)
        canvas = tk.Canvas(canvas_frame, background="white", highlightthickness=1)
        vertical = ttk.Scrollbar(canvas_frame, orient="vertical", command=canvas.yview)
        horizontal = ttk.Scrollbar(canvas_frame, orient="horizontal", command=canvas.xview)
        canvas.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        vertical.pack(side="right", fill="y")
        horizontal.pack(side="bottom", fill="x")
        canvas.pack(fill="both", expand=True)
        results = queue.Queue()
        image_data = None
        images = {}
        shown_mode = "selected"

        def show_image(mode="selected"):
            nonlocal image_data, shown_mode
            c = selected.get()
            key = "comparison" if mode == "comparison" else c
            if key not in images:
                return
            shown_mode = mode
            title = ("Сравнение всех C" if mode == "comparison" else f"C = {float(c):g}")
            window.title(f"Предпросмотр EDF и подбор C · {title}")
            image_data = images[key]
            canvas.image = tk.PhotoImage(master=window, data=b64encode(image_data).decode("ascii"))
            canvas.delete("all")
            canvas.create_image(0, 0, image=canvas.image, anchor="nw")
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.xview_moveto(0)
            canvas.yview_moveto(0)
            toggle_button.configure(text="Показать выбранный C" if mode == "comparison" else "Сравнить все C")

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
            if path and image_data is not None:
                try:
                    Path(path).write_bytes(image_data)
                except OSError as error:
                    messagebox.showerror("Сохранение картинки", str(error), parent=window)

        save_button = ttk.Button(review, text="Сохранить PNG…", command=save_image, state="disabled")
        save_button.pack(side="left", padx=6)

        def finished():
            nonlocal images
            try:
                payload, values, error = results.get_nowait()
            except queue.Empty:
                window.after(100, finished)
                return
            self.preview_running = False
            render.configure(state="normal")
            if error:
                status.set("Не удалось построить предпросмотр.")
                if images:
                    choice.configure(state="readonly")
                    for widget in (apply_button, save_button, toggle_button):
                        widget.configure(state="normal")
                messagebox.showerror("Предпросмотр", error, parent=window)
                return
            images = payload
            choice.configure(values=values, state="readonly")
            if selected.get() not in values:
                batch_c = float(self.fields["C"].get().replace(",", "."))
                selected.set(min(values, key=lambda x: abs(float(x) - batch_c)))
            show_image()
            for widget in (apply_button, save_button, toggle_button):
                widget.configure(state="normal")
            status.set("Порог и baseline рассчитаны по этому отрезку. На полной записи результат может отличаться.")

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
            for widget in (choice, apply_button, save_button, toggle_button):
                widget.configure(state="disabled")
            status.set("Читаю отрезок EDF и строю графики…")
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
                values = [str(n) for n in job["candidates"]]
                images = {value: (directory / f"candidate_{index}.png").read_bytes()
                          for index, value in enumerate(values)}
                images["comparison"] = (directory / "comparison.png").read_bytes()
                results.put((images, values, None))
        except (OSError, RuntimeError) as error:
            results.put((None, [], str(error)))

    def start(self):
        try:
            job = self.make_job()
        except (ValueError, OSError) as error:
            messagebox.showerror("Проверь настройки", str(error), parent=self.root)
            return

        self.destination_path = Path(job["destination"])
        if (self.destination_path / "SUMMARY.xlsx").exists():
            proceed = messagebox.askyesno(
                "Повторный анализ",
                "В этой папке уже есть SUMMARY.xlsx. Новый запуск может перезаписать таблицы "
                "и графики с совпадающими именами. Продолжить?",
                parent=self.root,
            )
            if not proceed:
                return
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.running = True
        self.start_button.configure(state="disabled")
        self.open_button.configure(state="disabled")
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
                    self.messages.put(("log", line))
                    success |= "Complete! Summary:" in line
                    warnings |= any(
                        token in line for token in ("❌ Error:", "Plot error:", "Snapshot error:", "Quantitative metrics error:")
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
            if kind == "log":
                lines.append(payload)
                self.update_progress(payload)
            else:
                success, warnings = payload
                self.running = False
                self.start_button.configure(state="normal")
                if self.destination_path.is_dir():
                    self.open_button.configure(state="normal")
                if success:
                    self.progress.configure(value=self.total or 1)
                    self.stage.set("Готово с предупреждениями. Проверь журнал." if warnings else "Готово. SUMMARY.xlsx сохранён.")
                else:
                    self.stage.set("Обработка не завершена. Проверь журнал.")
        if lines:
            self.log.configure(state="normal")
            self.log.insert("end", "".join(lines))
            self.log.see("end")
            self.log.configure(state="disabled")
        if self.running:
            now = time.monotonic()
            self.elapsed.set(f"Этап {int(now - self.stage_started)} с · всего {int(now - self.started)} с")
        self.root.after(100, self.poll)

    def update_progress(self, line):
        match = re.match(r"\[(\d+)/(\d+)\] (.+)", line)
        if match:
            current, total, name = match.groups()
            self.next_file, self.total = int(current), int(total)
            self.file_label = f"{current}/{total} · {name}"
            self.progress.configure(maximum=self.total, value=self.next_file - 1)
            self.stage.set(self.file_label)
            self.stage_started = time.monotonic()
        else:
            for token, title in STAGES.items():
                if token in line:
                    self.stage.set(f"{self.file_label} · {title}")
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
