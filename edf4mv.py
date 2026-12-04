import numpy as np
import csv
from pyedflib import highlevel
from datetime import datetime
from pathlib import Path
from scipy import signal as sp_signal
import warnings

# ================= НАСТРОЙКИ =================
CSV_FOLDER = Path(r"W:\EEG\Wdq2csv_set2")  # 📂 папка с CSV
EDF_FOLDER = Path(r"W:\EEG\EDFset2")  # 📂 папка для EDF
EDF_FOLDER.mkdir(exist_ok=True)

SAMPLE_RATE = 1000  # Гц

SIGNAL_LABEL = "EEG"  # MATLAB ожидает именно это
SIGNAL_UNIT = "mV"  # Единица хранения в EDF (после конвертации)

HEADER_ROWS_TO_SKIP = 1
VOLTAGE_COLUMN_INDEX = 1

GAIN_ESTIMATE = 10000.0  # коэффициент усиления электроды/усилителя
V_TO_MV = 1e3  # В → мВ

# --- Параметры фильтрации ---
BASELINE_HIGHPASS_HZ = 0.1  # убрать дрейф бейзлайна
LOWPASS_HZ = 200.0  # LFP lowpass (граница LFP/MUA)
NOTCH_FREQS_HZ = [50, 100, 150, 200]  # сетевая наводка 50 Гц и гармоники
NOTCH_Q = 30  # добротность notch-фильтра

# --- Удаление артефактов ---
ARTIFACT_THRESHOLD_V = 3.0  # порог в вольтах (до конвертации)


# ============================================


# ─────────────────────────────────────────────
#  1. ЗАГРУЗКА CSV
# ─────────────────────────────────────────────
def load_csv(csv_path: Path) -> np.ndarray:
    """Загружает сырые значения напряжения в вольтах."""
    values_v = []

    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        for _ in range(HEADER_ROWS_TO_SKIP):
            next(f)
        reader = csv.reader(f, delimiter=',')
        for row in reader:
            if len(row) > VOLTAGE_COLUMN_INDEX:
                try:
                    values_v.append(float(row[VOLTAGE_COLUMN_INDEX]))
                except ValueError:
                    continue

    if not values_v:
        raise RuntimeError(f"❌ Нет числовых данных в {csv_path.name}")

    return np.asarray(values_v, dtype=np.float64)


# ─────────────────────────────────────────────
#  2. УДАЛЕНИЕ АРТЕФАКТОВ
# ─────────────────────────────────────────────
def remove_artifacts(signal_v: np.ndarray, threshold_v: float = ARTIFACT_THRESHOLD_V) -> np.ndarray:
    """
    Заменяет сэмплы с |амплитудой| > threshold_v линейной интерполяцией.
    Работает с сырым сигналом в вольтах — до усиления и фильтрации,
    чтобы артефакт не «размазался» фильтром.
    """
    clean = signal_v.copy()
    bad = np.abs(clean) > threshold_v
    n_bad = bad.sum()

    if n_bad == 0:
        print("   ✔ Артефактов не обнаружено")
        return clean

    # Линейная интерполяция по соседним «хорошим» точкам
    good_idx = np.where(~bad)[0]
    if len(good_idx) == 0:
        warnings.warn("Весь сигнал выше порога — данные не обработаны!")
        return clean

    bad_idx = np.where(bad)[0]
    clean[bad_idx] = np.interp(bad_idx, good_idx, clean[good_idx])

    duration_ms = n_bad / SAMPLE_RATE * 1000
    print(f"   ⚡ Удалено артефактов: {n_bad} сэмплов ({duration_ms:.1f} мс)")
    return clean


# ─────────────────────────────────────────────
#  3. ФИЛЬТРАЦИЯ
# ─────────────────────────────────────────────
def design_bandpass(lowcut: float, highcut: float, fs: float, order: int = 4):
    """Butterworth bandpass (или highpass/lowpass в зависимости от параметров)."""
    nyq = fs / 2.0
    return sp_signal.butter(order, [lowcut / nyq, highcut / nyq], btype='band', output='sos')


def design_highpass(cutoff: float, fs: float, order: int = 4):
    nyq = fs / 2.0
    return sp_signal.butter(order, cutoff / nyq, btype='high', output='sos')


def design_lowpass(cutoff: float, fs: float, order: int = 4):
    nyq = fs / 2.0
    return sp_signal.butter(order, cutoff / nyq, btype='low', output='sos')


def design_notch(freq: float, fs: float, Q: float = NOTCH_Q):
    return sp_signal.iirnotch(freq, Q, fs=fs)


def apply_filters(signal_raw: np.ndarray, fs: float = SAMPLE_RATE) -> np.ndarray:
    """
    Полный пайплайн фильтрации LFP:
      1. Highpass 0.1 Гц  — убираем дрейф бейзлайна
      2. Notch 50/100/150/200 Гц  — убираем сетевую наводку
      3. Lowpass 200 Гц  — граница LFP-диапазона

    Все фильтры применяются с sosfiltfilt (zero-phase, без сдвига фазы).
    """
    sig = signal_raw.copy()

    # 1. Highpass — убрать медленный дрейф
    sos_hp = design_highpass(BASELINE_HIGHPASS_HZ, fs, order=4)
    sig = sp_signal.sosfiltfilt(sos_hp, sig)
    print(f"   ✔ Highpass {BASELINE_HIGHPASS_HZ} Гц применён")

    # 2. Notch-фильтры — сетевые наводки
    for freq in NOTCH_FREQS_HZ:
        if freq >= fs / 2:
            print(f"   ⚠ Notch {freq} Гц пропущен (выше Найквиста {fs / 2} Гц)")
            continue
        b, a = design_notch(freq, fs)
        sig = sp_signal.filtfilt(b, a, sig)
        print(f"   ✔ Notch {freq} Гц применён")

    # 3. Lowpass — граница LFP
    if LOWPASS_HZ < fs / 2:
        sos_lp = design_lowpass(LOWPASS_HZ, fs, order=8)
        sig = sp_signal.sosfiltfilt(sos_lp, sig)
        print(f"   ✔ Lowpass {LOWPASS_HZ} Гц применён")
    else:
        warnings.warn(f"Lowpass {LOWPASS_HZ} Гц ≥ Найквист {fs / 2} Гц — пропущен!")

    return sig


# ─────────────────────────────────────────────
#  4. КОНТРОЛЬ КАЧЕСТВА
# ─────────────────────────────────────────────
def quality_check(raw_v: np.ndarray, processed_v: np.ndarray, fs: float = SAMPLE_RATE):
    """
    Проверяет, что фильтрация не исказила данные.
    Вычисляет спектральную мощность до/после в ключевых диапазонах.
    """
    print("\n   📊 Контроль качества:")

    # --- Базовые статистики ---
    print(f"   Сырой:      mean={raw_v.mean():.4f} V,  std={raw_v.std():.4f} V,  "
          f"min={raw_v.min():.4f}, max={raw_v.max():.4f}")
    print(f"   Обработан.: mean={processed_v.mean():.6f} V,  std={processed_v.std():.4f} V,  "
          f"min={processed_v.min():.4f}, max={processed_v.max():.4f}")

    # --- Спектральная мощность в ключевых полосах ---
    bands = {
        "Дельта (0.5–4 Гц)": (0.5, 4),
        "Тета (4–12 Гц)": (4, 12),
        "Гамма (30–80 Гц)": (30, 80),
        "50 Гц ±2": (48, 52),
        "100 Гц ±2": (98, 102),
    }

    f, Pxx_raw = sp_signal.welch(raw_v, fs=fs, nperseg=min(len(raw_v), 4096))
    f, Pxx_proc = sp_signal.welch(processed_v, fs=fs, nperseg=min(len(processed_v), 4096))

    for name, (flo, fhi) in bands.items():
        idx = np.where((f >= flo) & (f <= fhi))[0]
        if len(idx) == 0:
            continue
        p_raw = np.mean(Pxx_raw[idx])
        p_proc = np.mean(Pxx_proc[idx])
        ratio = (p_proc / p_raw * 100) if p_raw > 0 else float('nan')
        print(f"   {name:25s}  сырой={p_raw:.3e}  →  фильтр={p_proc:.3e}  ({ratio:.1f}%)")

    # --- Проверка смещения среднего (бейзлайн) ---
    mean_shift = abs(processed_v.mean())
    if mean_shift < 1e-6:
        print("   ✔ Бейзлайн убран успешно (среднее ≈ 0)")
    else:
        print(f"   ⚠ Остаточное смещение среднего: {mean_shift:.6f} V")

    # --- Предупреждение о насыщении ---
    if processed_v.max() > 0.95 * raw_v.max():
        print("   ⚠ Возможно насыщение — проверьте GAIN_ESTIMATE")
    else:
        print("   ✔ Насыщения нет")


# ─────────────────────────────────────────────
#  5. ЗАПИСЬ EDF
# ─────────────────────────────────────────────
def convert_to_edf(signal_mv: np.ndarray, edf_path: Path):
    """Записывает сигнал в мВ в EDF-файл."""
    signal_reshaped = signal_mv.reshape(1, -1)

    phys_min = float(np.floor(signal_reshaped.min() * 10) / 10)
    phys_max = float(np.ceil(signal_reshaped.max() * 10) / 10)

    # EDF требует phys_min < phys_max
    if phys_min == phys_max:
        phys_min -= 0.1
        phys_max += 0.1

    sig_header = [{
        'label': SIGNAL_LABEL,
        'dimension': SIGNAL_UNIT,
        'sample_frequency': SAMPLE_RATE,
        'physical_min': phys_min,
        'physical_max': phys_max,
        'digital_min': -32768,
        'digital_max': 32767,
        'transducer': 'LFP electrode (hippocampus)',
        'prefilter': f'HP:0.1Hz LP:{LOWPASS_HZ}Hz N:50Hz'
    }]

    header = {
        'patientname': 'Mouse',
        'recording_additional': f'LFP hippocampus | gain~{GAIN_ESTIMATE:.0e} | HP0.1 LP{LOWPASS_HZ} N50',
        'technician': 'CSV2EDF',
        'equipment': 'Python/pyEDFlib',
        'startdate': datetime.now()
    }

    highlevel.write_edf(str(edf_path), signal_reshaped, sig_header, header)
    print(f"   ✅ EDF записан: {edf_path.name}")


# ─────────────────────────────────────────────
#  6. ПОЛНЫЙ ПАЙПЛАЙН ДЛЯ ОДНОГО ФАЙЛА
# ─────────────────────────────────────────────
def process_file(csv_path: Path):
    print(f"\n{'─' * 55}")
    print(f"🔄 {csv_path.name}")

    # Загрузка сырого сигнала (В)
    raw_v = load_csv(csv_path)
    print(f"   Загружено: {len(raw_v)} сэмплов  ({len(raw_v) / SAMPLE_RATE:.1f} с)")

    # Удаление амплитудных артефактов (до фильтрации, в вольтах!)
    clean_v = remove_artifacts(raw_v)

    # Фильтрация (сигнал остаётся в вольтах)
    filtered_v = apply_filters(clean_v)

    # Контроль качества
    quality_check(clean_v, filtered_v)

    # Конвертация усилителя + В → мВ
    signal_mv = (filtered_v * V_TO_MV) / GAIN_ESTIMATE

    print(f"\n   Диапазон готового сигнала: "
          f"{signal_mv.min():.4f} … {signal_mv.max():.4f} мВ")

    # Запись EDF
    edf_path = EDF_FOLDER / (csv_path.stem + ".edf")
    convert_to_edf(signal_mv, edf_path)


# ─────────────────────────────────────────────
#  7. MAIN
# ─────────────────────────────────────────────
def main():
    csv_files = sorted(CSV_FOLDER.glob("*.csv"))

    if not csv_files:
        raise RuntimeError(f"❌ Нет CSV-файлов в {CSV_FOLDER}")

    print(f"📂 Найдено файлов: {len(csv_files)}")

    errors = []
    for csv_path in csv_files:
        try:
            process_file(csv_path)
        except Exception as e:
            print(f"   ❌ Ошибка: {e}")
            errors.append((csv_path.name, str(e)))

    print(f"\n{'═' * 55}")
    print(f"🎯 Готово: {len(csv_files) - len(errors)}/{len(csv_files)} файлов")
    if errors:
        print("Ошибки:")
        for name, err in errors:
            print(f"  • {name}: {err}")


if __name__ == "__main__":
    main()