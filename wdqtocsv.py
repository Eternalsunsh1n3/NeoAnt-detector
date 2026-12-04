#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wdq2csv.py — пакетная конвертация WinDaq .wdq -> CSV (формат WinDaq/CODAS).

Запуск из консоли:
    python wdq2csv.py
Папки задаются ниже в блоке НАСТРОЙКИ (INPUT_DIR / OUTPUT_DIR).
Можно также передать их аргументами и переопределить конфиг:
    python wdq2csv.py <входная_папка> <выходная_папка>

Что делает:
  - берёт все *.wdq из входной папки;
  - из каждого файла достаёт каналы CHANNELS (по умолчанию 1,4,5,7,9,12,13,15);
  - на каждый канал пишет отдельный CSV: <имя_wdq><SEP><номер>.csv;
  - записи НЕ режет;
  - если запрошенного канала в файле нет — создаёт пустой (~0 байт) файл-заглушку.

Формат выходного CSV (как в примере):
    "Samples per sec. = 1000/1"
    "Seconds per row = 0.001"
    "Time","<имя канала>"
    .0000,-1.4648E-01,21.08.25,12:09:17
    ...
  колонки строк данных: время(с) , значение(науч.нотация) , дата DD.MM.YY , время HH:MM:SS
  дата/время — это стартовое время записи + прошедшие секунды (обновляется раз в секунду).

Зависимости: numpy.  Ридер .wdq встроен ниже (по мотивам sdp8483/windaq3, DATAQ file-format doc).
"""

import os
import sys
import glob
import struct
import datetime
from datetime import timezone, timedelta

import numpy as np

# ======================= НАСТРОЙКИ =======================
# Впиши сюда пути к папкам (на Windows оставляй r"" — сырые строки, чтобы \ не экранировались).
INPUT_DIR  = r"W:/EEG/leftovers"     # папка с исходными .wdq, например: r"C:\eeg\wdq"
OUTPUT_DIR = r"W:/EEG/leftovers"     # куда складывать .csv,        например: r"C:\eeg\csv"

CHANNELS = [1, 4, 5, 7, 9, 12, 13, 15]   # нумерация каналов как в WinDaq (с 1)
SEP = "_"                                 # разделитель между именем файла и номером канала
CHUNK = 1_000_000                         # строк за проход записи (память/скорость)

# Стартовое время записи хранится в .wdq как «секунды с 1970».
# WinDaq пишет туда локальное настенное время, поэтому берём его без сдвига часового пояса.
# Если дата/время в CSV окажутся смещены на N часов — поставь TREAT_TIMESTAMP_AS_UTC = False.
TREAT_TIMESTAMP_AS_UTC = True
# ------------------------------------------------------------


class windaq(object):
    """Чтение .wdq без конвертации. Источник разбора: DATAQ file-format doc, sdp8483/windaq3."""

    def __init__(self, filename):
        UI, I, B, UL, D, L, F = "<H", "<h", "B", "<L", "<d", "<l", "<f"
        with open(filename, "rb") as f:
            self._fcontents = f.read()
        c = self._fcontents

        self.nChannels     = struct.unpack_from(B,  c, 0)[0]
        self._hChannels    = struct.unpack_from(B,  c, 4)[0]
        self._hChannelSize = struct.unpack_from(B,  c, 5)[0]
        self._headSize     = struct.unpack_from(I,  c, 6)[0]
        self._dataSize     = struct.unpack_from(UL, c, 8)[0]
        self.nSample       = self._dataSize / (2 * self.nChannels)
        self._trailerSize  = struct.unpack_from(UL, c, 12)[0]
        self._annoSize     = struct.unpack_from(UI, c, 16)[0]
        self.timeStep      = struct.unpack_from(D,  c, 28)[0]   # секунд на строку (на канал)
        e14                = struct.unpack_from(L,  c, 36)[0]   # время открытия записи, сек с 1970
        self.fileCreatedRaw = datetime.datetime.fromtimestamp(e14, timezone.utc)
        self._packed = ((struct.unpack_from(UI, c, 100)[0]) & 16384) >> 14
        self._HiRes  = ((struct.unpack_from(UI, c, 100)[0]) & 2)

        self.calScaling, self.calIntercept = [], []
        for ch in range(self.nChannels):
            off = self._hChannels + self._hChannelSize * ch
            self.calScaling.append(struct.unpack_from(D, c, off + 8)[0])
            self.calIntercept.append(struct.unpack_from(D, c, off + 16)[0])

        # пользовательские аннотации каналов (имена)
        aOffset = self._headSize + self._dataSize + self._trailerSize
        aTemp = c[aOffset:aOffset + self._annoSize].decode("utf-8", "replace")
        self._annotations = aTemp.split("\x00")

        dt = np.dtype(np.int16).newbyteorder("<")
        self.npdata = np.frombuffer(
            c, dtype=dt, count=int(self.nSample * self.nChannels), offset=self._headSize
        )

    def data(self, ch):
        """Данные канала ch (с 1), уже отмасштабированные."""
        d = self.npdata[(ch - 1)::self.nChannels]
        temp = d * 0.25 if self._HiRes else np.floor(d * 0.25)
        return self.calScaling[ch - 1] * temp + self.calIntercept[ch - 1]

    def chAnnotation(self, ch):
        try:
            return self._annotations[ch - 1]
        except IndexError:
            return ""


def start_datetime(w):
    ts = w.fileCreatedRaw  # tz-aware UTC
    if TREAT_TIMESTAMP_AS_UTC:
        return ts.replace(tzinfo=None)          # настенное время как записано
    return ts.astimezone().replace(tzinfo=None)  # пересчёт в локальную зону машины


def build_datetime_lut(start, max_sec):
    """Строки даты/времени для каждой целой прошедшей секунды 0..max_sec."""
    dates, times = [], []
    for s in range(max_sec + 1):
        wall = start + timedelta(seconds=s)
        dates.append(wall.strftime("%d.%m.%y"))
        times.append(wall.strftime("%H:%M:%S"))
    return np.array(dates), np.array(times)


def convert_channel(w, ch, start, out_path):
    n = int(w.nSample)
    values = w.data(ch)
    name = (w.chAnnotation(ch) or "").replace("\x00", "").strip() or f"Channel {ch}"

    sps = round(1.0 / w.timeStep)
    spr = f"{w.timeStep:.6g}"
    max_sec = int(np.floor((n - 1) * w.timeStep + 1e-9)) if n > 0 else 0
    date_lut, time_lut = build_datetime_lut(start, max_sec)

    with open(out_path, "w", newline="") as f:
        f.write(f'"Samples per sec. = {sps}/1"\r\n')
        f.write(f'"Seconds per row = {spr}"\r\n')
        f.write(f'"Time","{name}"\r\n')

        for a in range(0, n, CHUNK):
            b = min(a + CHUNK, n)
            idx = np.arange(a, b)
            t = idx * w.timeStep

            tstr = np.char.mod("%.4f", t)                 # 0.0010
            m = np.char.startswith(tstr, "0.")
            if m.any():                                       # чинит краш на чанках, где t>=1 везде
                tstr[m] = np.char.replace(tstr[m], "0.", ".", 1)  # -> .0010

            vstr = np.char.mod("%.4E", values[a:b])       # -1.4648E-01
            sec = np.floor(t + 1e-9).astype(np.int64)
            dcol, tcol = date_lut[sec], time_lut[sec]

            line = np.char.add(tstr, ",")
            line = np.char.add(line, vstr)
            line = np.char.add(line, ",")
            line = np.char.add(line, dcol)
            line = np.char.add(line, ",")
            line = np.char.add(line, tcol)
            f.write("\r\n".join(line.tolist()))
            f.write("\r\n")


def convert_file(path, outdir):
    w = windaq(path)
    start = start_datetime(w)
    stem = os.path.splitext(os.path.basename(path))[0]
    print(f"[{stem}] каналов в файле: {w.nChannels}, отсчётов/канал: {int(w.nSample)}")

    for ch in CHANNELS:
        out_path = os.path.join(outdir, f"{stem}{SEP}{ch}.csv")
        if ch > w.nChannels:
            open(out_path, "w").close()   # заглушка ~0 байт
            print(f"   канал {ch}: нет в файле -> пустой файл")
            continue
        convert_channel(w, ch, start, out_path)
        print(f"   канал {ch}: OK -> {os.path.basename(out_path)}")


def main():
    if len(sys.argv) == 3:
        indir, outdir = sys.argv[1], sys.argv[2]
    else:
        indir, outdir = INPUT_DIR, OUTPUT_DIR

    if not indir or not outdir:
        print("Укажи папки: впиши INPUT_DIR и OUTPUT_DIR в коде, "
              "или запусти  python wdq2csv.py <вход> <выход>")
        sys.exit(1)

    os.makedirs(outdir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(indir, "*.wdq")) +
                   glob.glob(os.path.join(indir, "*.WDQ")))
    if not files:
        print(f"В {indir} не найдено .wdq файлов.")
        sys.exit(1)

    for path in files:
        try:
            convert_file(path, outdir)
        except Exception as e:
            print(f"ОШИБКА на {os.path.basename(path)}: {e}")

    print(f"Готово. Обработано файлов: {len(files)}")


if __name__ == "__main__":
    main()