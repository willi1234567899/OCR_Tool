# -*- coding: utf-8 -*-
"""
GUI-Erweiterung für OCR_Grundpumpe_N-Regler_Leistung_LS
Features:
1) GUI-Fenster (Tkinter)
2) Auswahl Input/Output Folder + Start-Button
3) Stop (Pause) + danach Resume oder Cancel
4) Live-Konsole (stdout/stderr) im GUI, Update ~ alle 30ms
5) Progressbar + Prozent mit 2 Nachkommastellen

Hinweis:
- Tesseract-Pfad ggf. anpassen.
- Bestehende Funktionen wurden nur minimal erweitert (optionale control-/callback-Parameter).
"""

import sys, importlib.util, io, threading, time, queue, os, re, csv, json, shutil
from dataclasses import dataclass
from typing import Callable, Optional, List, Tuple, Dict

print("Exe:", sys.executable)
print("Has pytesseract:", importlib.util.find_spec("pytesseract") is not None)

# ==== Original-Imports ====
import pytesseract
from PIL import Image, ImageEnhance
import pandas as pd
import numpy as np, cv2
from rapidfuzz import process

# =========================
# --- Konfiguration (Pfad anpassen, wenn nötig) ---
# --- Konfiguration (Pfad wird durch GUI gesetzt/erkannt) ---
pytesseract.pytesseract.tesseract_cmd = os.environ.get("TESSERACT_CMD", "")

# Wird durch GUI überschrieben
output_pfad = os.path.join(os.path.expanduser("~"), "tesseract_output")
os.makedirs(output_pfad, exist_ok=True)

# Erwartete Messgrößen
VALID_KEYS = [
    "Drehzahl [rpm]",
    "Hauptdruck [bar]",
    "Leckölvolumenstrom [l/min]",
    "Hauptvolumenstrom [l/min]",
    "Drehmoment [Nm]",
    "Wirkungsgrad [eta]",
    "Lecköltemperatur [°C]",
    "Öltemperatur [°C]",
    "Druck-LS [bar]",
    "deltaP [bar]"
]

REPLACEMENTS = {
    ";": "",
    ".": "",
}

# =========================
# ==== Steuerung / Control-Objekt für Stop/Resume/Cancel ====

class CancelledError(Exception):
    pass

@dataclass
class WorkerControl:
    """Thread-sicheres Control-Objekt für Pause/Cancel."""
    _pause_evt: threading.Event = threading.Event()
    _cancel_evt: threading.Event = threading.Event()

    def pause(self) -> None:
        self._pause_evt.set()

    def resume(self) -> None:
        self._pause_evt.clear()

    def cancel(self) -> None:
        self._cancel_evt.set()

    def reset(self) -> None:
        self._pause_evt.clear()
        self._cancel_evt.clear()

    def check_pause_cancel(self) -> None:
        # Bei Pause "parken", bis resume oder cancel
        while self._pause_evt.is_set() and not self._cancel_evt.is_set():
            time.sleep(0.05)
        if self._cancel_evt.is_set():
            raise CancelledError("Abgebrochen (Cancel/Stop).")


# =========================
# ==== Logging-Redirect für Live-Konsole ====

class QueueWriter(io.TextIOBase):
    """Leitet Schreibzugriffe (stdout/stderr) in eine Queue um."""
    def __init__(self, q: queue.Queue):
        super().__init__()
        self.q = q

    def write(self, s: str) -> int:
        if s:
            self.q.put(s)
        return len(s)

    def flush(self) -> None:
        pass


# =========================
# ==== Original-Helfer (leicht erweitert, aber kompatibel) ====

def clean_ocr_line(line):
    for wrong, right in REPLACEMENTS.items():
        line = line.replace(wrong, right)

    parts = line.split()
    if not parts:
        return line

    candidate_tokens = []
    for p in parts:
        if any(ch.isdigit() for ch in p):
            break
        candidate_tokens.append(p)

    candidate = " ".join(candidate_tokens).strip()

    if candidate:
        match = process.extractOne(candidate, VALID_KEYS, score_cutoff=75)
        if match:
            best_key, score, _ = match
            parts = [best_key] + parts[len(candidate_tokens):]
            line = " ".join(parts)

    return line


def fix_missing_commas(line):
    if "Leckölvolumenstrom [l/min]" in line or "Wirkungsgrad [eta]" in line:
        parts = line.split()
        corrected = [parts[0]]
        for val in parts[1:]:
            if val.isdigit() and len(val) >= 2:
                corrected.append(val[:-1] + "," + val[-1])
            else:
                corrected.append(val)
        return corrected
    return line.split()


def ocr_with_retries(image_path, seriennummer, datum, pruefung,
                     stats, multi_iter_files, max_iter=10,
                     control: Optional[WorkerControl] = None):
    """Erweitert: optionales 'control' für Pause/Cancel während OCR-Iterationen."""
    def preprocess_image(image, block_size, c_const=10):
        image = ImageEnhance.Brightness(image).enhance(1.3)
        image = ImageEnhance.Contrast(image).enhance(2.0)

        def _pil2cv(im):
            return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
        def _cv2pil(im):
            return Image.fromarray(im) if len(im.shape) == 2 else Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))

        gray = cv2.cvtColor(_pil2cv(image), cv2.COLOR_BGR2GRAY)
        gray = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            c_const
        )
        return _cv2pil(gray)

    fixed_values = {}
    measurement_order = []
    allowed_empty_cols = [False] * 10
    bad_result = None
    filename_bad = None

    for i in range(max_iter):
        if control:
            control.check_pause_cancel()

        img = Image.open(image_path).convert("RGB")
        if i == 0:
            image_cv = np.array(img)
            image_cv = cv2.cvtColor(image_cv, cv2.COLOR_RGB2GRAY)
            proc = Image.fromarray(image_cv)
            proc = ImageEnhance.Contrast(proc).enhance(1.9)
        else:
            block_size = 11 + 2 * (i - 1)
            proc = preprocess_image(img, block_size, c_const=10)

        ocr_result = pytesseract.image_to_string(proc, lang='deu')
        lines = ocr_result.strip().split("\n")
        cleaned_lines = [clean_ocr_line(line.strip()) for line in lines if line.strip()]

        merged_lines = []
        skip_next = False
        for j, line in enumerate(cleaned_lines):
            if skip_next:
                skip_next = False
                continue
            if not any(ch.isdigit() for ch in line):
                if j + 1 < len(cleaned_lines):
                    next_line = cleaned_lines[j + 1]
                    if all(ch.isdigit() or ch in ",. " for ch in next_line):
                        merged_lines.append(line + " " + next_line)
                        skip_next = True
                        continue
            merged_lines.append(line)

        tabbed_rows = [fix_missing_commas(line) for line in merged_lines]
        tabbed_rows = [r for r in tabbed_rows if r and any(ch.isalnum() for ch in r[0])]

        iteration_rows = []
        for row in tabbed_rows:
            if len(row) >= 2:
                row2 = row[0] + " " + row[1]
                row = [row2] + row[2:]
            else:
                continue

            if row[0] not in VALID_KEYS:
                continue

            messwerte = row[1:]
            base = [row[0]] + messwerte + [seriennummer, datum, pruefung]

            while len(base) < 10:
                base.insert(len(base) - 3, "")
            if len(base) > 10:
                base = base[:10]

            iteration_rows.append(base)

        for row in iteration_rows:
            name = row[0]
            if name not in fixed_values:
                fixed_values[name] = list(row)
                measurement_order.append(name)

            for c_idx in [0, 7, 8, 9]:
                fixed_values[name][c_idx] = row[c_idx]

            for c_idx, val in enumerate(row[1:7], start=1):
                if val and re.match(r"^[0-9,]*$", val):
                    current = fixed_values[name][c_idx]
                    if not (current and re.match(r"^[0-9,]*$", current)):
                        fixed_values[name][c_idx] = val

        if i == 0 and iteration_rows:
            for c_idx in range(1, 7):
                all_empty = True
                for name in measurement_order:
                    val = fixed_values[name][c_idx]
                    if val:
                        all_empty = False
                        break
                allowed_empty_cols[c_idx] = all_empty

        all_ok = True
        for name in measurement_order:
            row = fixed_values[name]
            for c_idx in range(1, 7):
                if allowed_empty_cols[c_idx]:
                    continue
                val = row[c_idx]
                if not (val and re.match(r"^[0-9,]*$", val)):
                    all_ok = False
                    break
            if not all_ok:
                break

        if all_ok:
            stats[i + 1] = stats.get(i + 1, 0) + 1
            if i + 1 > 1:
                multi_iter_files.setdefault(i + 1, []).append(os.path.basename(image_path))
            result_rows = [fixed_values[name] for name in measurement_order]
            return result_rows, False

        bad_result = [fixed_values[name] for name in measurement_order]
        filename_bad = os.path.basename(image_path)

    stats["fail"] = stats.get("fail", 0) + 1
    return bad_result, filename_bad


def map_druckstufen(messdaten, seriennummer="", test=""):
    if "Grundpumpe" in test:
        if "63-" in seriennummer:
            druckstufen_ranges = {
                "30bar": (10, 50),
                "100bar": (80, 120),
                "200bar": (180, 220),
                "250bar": (230, 270),
                "300bar": (280, 314),
                "320bar": (315, 329),
                "350bar": (330, 370)
            }
            allowed_order = ["30bar", "100bar", "200bar", "250bar", "300bar", "320bar", "350bar", "30bar_2"]
        else:
            druckstufen_ranges = {
                "30bar": (10, 50),
                "100bar": (80, 120),
                "200bar": (180, 220),
                "250bar": (230, 270),
                "300bar": (280, 320),
                "350bar": (330, 370)
            }
            allowed_order = ["30bar", "100bar", "200bar", "250bar", "300bar", "350bar", "30bar_2"]

    elif "Leistungsregler" in test:
        druckstufen_ranges = {
            "50bar": (30, 70),
            "100bar": (80, 120),
            "150bar": (130, 170),
            "200bar": (180, 220),
            "250bar": (230, 270),
            "300bar": (280, 320),
            "350bar": (330, 370)
        }
        allowed_order = ["50bar", "100bar", "150bar", "200bar", "250bar", "300bar", "350bar"]

    elif "N-Regler" in test:
        druckstufen_ranges = {
            "100bar": (80, 120),
            "150bar": (130, 170),
            "200bar": (180, 220),
            "300bar": (280, 320),
            "350bar": (330, 370),
            "400bar": (380, 420)
        }
        allowed_order = None

    elif "LS-Pr" in test:
        druckstufen_ranges = {
            "127bar": (100, 150),
            "227bar": (200, 250),
            "Standby": (0, 50)
        }
        allowed_order = ["127bar", "227bar", "Standby"]

    else:
        druckstufen_ranges = {"NA": (-1000, 1000)}
        allowed_order = None

    druckwerte = pd.to_numeric(messdaten["Hauptdruck [bar]"], errors="coerce").tolist()
    n = len(druckwerte)
    result = [""] * n
    used = set()
    last_index = -1

    for i, val in enumerate(druckwerte):
        if pd.isna(val):
            continue

        assigned = ""
        for stufe, (low, high) in druckstufen_ranges.items():
            if low <= val <= high:
                if stufe == "30bar":
                    if i == 0 and "30bar" not in used:
                        assigned = "30bar"
                    elif i == n - 1 and "30bar_2" not in used:
                        assigned = "30bar_2"
                    else:
                        assigned = ""
                else:
                    if allowed_order is None:
                        assigned = stufe
                    else:
                        if stufe not in used:
                            assigned = stufe
                        else:
                            assigned = ""
                break

        if assigned:
            if allowed_order is not None:
                idx = allowed_order.index(assigned)
                if idx <= last_index:
                    assigned = ""
                else:
                    last_index = idx
                    used.add(assigned)
            result[i] = assigned

    return result


def restructure_and_save_csv(rows, output_csv=output_pfad):
    filtered_rows = [r for r in rows if r and isinstance(r, (list, tuple)) and len(r) >= 1 and r[0] in VALID_KEYS]
    if not filtered_rows:
        print("Keine gültigen Messgrößen gefunden. Umstrukturierung übersprungen.")
        return

    norm_rows = []
    for r in filtered_rows:
        r2 = list(r)
        if len(r2) < 10:
            r2 += [""] * (10 - len(r2))
        elif len(r2) > 10:
            r2 = r2[:10]
        norm_rows.append(r2)

    df = pd.DataFrame(norm_rows)
    df.columns = [
        "Messgröße", "Wert1", "Wert2", "Wert3", "Wert4", "Wert5", "Wert6",
        "Seriennummer", "Datum_Zeit", "Test"
    ]

    records = []
    grouped = df.groupby(["Seriennummer", "Datum_Zeit", "Test"])

    for (sn, dt, test), group in grouped:
        group_unique = group.drop_duplicates(subset="Messgröße", keep="first")

        try:
            messdaten = group_unique.set_index("Messgröße").iloc[:, 0:6].T
        except Exception as e:
            print(f" Fehler beim Erstellen von messdaten für {sn} / {dt} / {test}: {e}")
            continue

        messdaten.columns.name = None

        for key in VALID_KEYS:
            if key not in messdaten.columns:
                messdaten[key] = ""

        if "Hauptdruck [bar]" in messdaten.columns:
            druckwerte = pd.to_numeric(messdaten["Hauptdruck [bar]"], errors="coerce")
            messdaten = messdaten[druckwerte.notna()]
            druckstufen = map_druckstufen(messdaten, seriennummer=sn, test=test)
        else:
            druckstufen = ["" for _ in range(len(messdaten))]

        messdaten["Seriennummer"] = sn
        messdaten["Datum_Zeit"] = dt

        if "_" in dt:
            datum_part, zeit_part = dt.split("_", 1)
            zeit_formatiert = zeit_part.replace(".", ":")
        else:
            datum_part = dt
            zeit_formatiert = ""

        messdaten["Datum"] = datum_part
        messdaten["Uhrzeit"] = zeit_formatiert

        messdaten["Test"] = test

        if "Grundpumpe" in test:
            if "63-" in sn:
                druckstufen_map = {
                    "30bar": 1, "100bar": 2, "200bar": 3, "250bar": 4,
                    "300bar": 5, "320bar": 6, "350bar": 7, "30bar_2": 8
                }
            else:
                druckstufen_map = {
                    "30bar": 1, "100bar": 2, "200bar": 3, "250bar": 4,
                    "300bar": 5, "350bar": 6, "30bar_2": 7
                }

        elif "Leistungsregler" in test:
            druckstufen_map = {
                "50bar": 1, "100bar": 2, "150bar": 3, "200bar": 4,
                "250bar": 5, "300bar": 6, "350bar": 7
            }

        elif "N-Regler" in test:
            druckstufen_map = {
                "100bar": 1, "150bar": 2, "200bar": 3,
                "300bar": 4, "350bar": 5, "400bar": 6
            }

        elif "LS-Pr" in test:
            druckstufen_map = {"127bar": 1, "227bar": 2, "Standby": 3}

        else:
            druckstufen_map = {"NA": 9}

        messdaten["Druckstufen"] = druckstufen
        messdaten["Druckstufe_Nr"] = messdaten["Druckstufen"].map(druckstufen_map)

        messgroessen_cols = [k for k in VALID_KEYS if k in messdaten.columns]
        other_cols = [c for c in messdaten.columns if c not in VALID_KEYS]
        messdaten = messdaten[messgroessen_cols + other_cols]

        records.append(messdaten)

    if not records:
        print("Keine Datensätze zum Schreiben nach Umstrukturierung.")
        return

    df_result = pd.concat(records, ignore_index=True)

    fixed_columns = ["Seriennummer", "Datum_Zeit", "Druckstufen"]
    messgroessen = [col for col in df_result.columns if col not in fixed_columns + ["Test"]]
    df_result = df_result[fixed_columns + messgroessen + ["Test"]]

    df_result.to_csv(output_csv, sep=";", index=False, encoding="utf-8-sig")
    print(f"Umstrukturierte Datei geschrieben: {output_csv}")


def process_folder(folder_path, output_csv=output_pfad,
                   control: Optional[WorkerControl] = None,
                   progress_cb: Optional[Callable[[int, int], None]] = None):
    """Erweitert: optionales 'control' (Pause/Cancel) und progress_cb(processed, total)."""
    all_rows = []
    filename_to_sn: Dict[str, Tuple[str, str, str]] = {}
    sn_counter: Dict[str, int] = {}
    bad_files: List[str] = []
    stats: Dict = {}
    multi_iter_files: Dict[int, List[str]] = {}

    filenames = [fn for fn in os.listdir(folder_path) if fn.lower().endswith((".jpg", ".jpeg", ".png", ".tif"))]
    filenames.sort()
    total = len(filenames)

    # Vorab Exit?
    if control:
        control.check_pause_cancel()

    for filename in filenames:
        elems = re.findall(r"\[([^\]]+)\]", filename)
        seriennummer = "NA"
        datum = "NA"
        pruefung = "NA"

        for e in elems:
            if re.match(r"^\d{2}-", e):
                seriennummer = e.strip()
                break

        for e in elems:
            m = re.search(r"(\d{2}\.\d{2}\.\d{4}_[\d\.]+)", e)
            if m:
                datum = m.group(1)
                rest = e[m.end():].strip(" _[]")
                if rest:
                    pruefung = rest
                break

        if pruefung == "NA":
            for e in reversed(elems):
                if e == seriennummer:
                    continue
                if re.search(r"\d{2}\.\d{2}\.\d{4}_[\d\.]+", e):
                    continue
                if e.lower() == "prüfblatt":
                    continue
                pruefung = e.strip()
                break

        count = sn_counter.get(seriennummer, 0)
        unique_sn = seriennummer if count == 0 else f"{seriennummer}_{count}"
        sn_counter[seriennummer] = count + 1
        filename_to_sn[filename] = (unique_sn, datum, pruefung)

    processed = 0
    for filename in filenames:
        if control:
            control.check_pause_cancel()

        image_path = os.path.join(folder_path, filename)
        print(f"{processed+1}/{total} Verarbeite: {image_path}")

        seriennummer, datum, pruefung = filename_to_sn.get(filename, ("NA", "NA", "NA"))

        try:
            final_rows, bad_file = ocr_with_retries(
                image_path, seriennummer, datum, pruefung,
                stats, multi_iter_files, control=control
            )
            if final_rows:
                all_rows.extend(final_rows)
            if bad_file:
                bad_files.append(bad_file)
        except CancelledError:
            print("Verarbeitung abgebrochen (Cancel/Stop ausgelöst).")
            return  # sauberer Abbruch
        except Exception as e:
            print(f" Fehler bei {filename}: {e}")

        processed += 1
        if progress_cb:
            progress_cb(processed, total)

    # === Pfade für CSV-Dateien vorbereiten ===
    output_csv1 = os.path.join(output_pfad, "output1.csv")
    output_csv2 = os.path.join(output_pfad, "output_restructured.csv")
    output_csv3 = os.path.join(output_pfad, "ocr_stats.csv")

    # === CSV-Speicherung mit Rohdaten ===
    with open(output_csv1, "w", newline='', encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerows(all_rows)

    # === CSV-Speicherung mit restrukturierten Daten ===
    restructure_and_save_csv(all_rows, output_csv=output_csv2)

    # === OCR-Statistik Ausgabe im Terminal ===
    print("\n OCR-Statistik:")
    for i in range(1, 11):
        if i in stats:
            print(f"   Iteration {i}: {stats[i]} Bilder")
            if i in multi_iter_files:
                for fn in multi_iter_files[i]:
                    print(f"      - {fn}")
    if "fail" in stats:
        print(f"   Fehlgeschlagen (nach 10 Iterationen): {stats['fail']} Bilder")

    if bad_files:
        print("\n Dateien mit nicht-numerischen Werten nach 10 Iterationen:")
        for bf in bad_files:
            print("  -", bf)

    with open(output_csv3, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["OCR-Statistik"])
        for i in range(1, 11):
            if i in stats:
                writer.writerow([f"Iteration {i}: {stats[i]} Bilder"])
                if i in multi_iter_files:
                    for fn in multi_iter_files[i]:
                        writer.writerow([f"{fn}"])
        if "fail" in stats:
            writer.writerow([f"FAIL - nicht-numerische Werte nach 10 Iterationen: {stats['fail']} Bilder"])
            for bf in bad_files:
                writer.writerow([f"{bf}"])

    print("\nVerarbeitung abgeschlossen.")


# =========================
# ===== GUI (Tkinter) =====

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

CONFIG_PATH = os.path.join(os.path.expanduser("~"), ".ocr_gui_config.json")

def detect_tesseract_path() -> str:
    # 1) Systemweite Suche
    cand = shutil.which("tesseract")
    if cand:
        return cand

    # 2) Häufige Installationspfade
    common = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Users\%USERNAME%\AppData\Local\Programs\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/opt/homebrew/bin/tesseract",   # Apple Silicon
    ]
    for p in common:
        p_expanded = os.path.expandvars(p)
        if os.path.isfile(p_expanded):
            return p_expanded
    return ""

def load_config() -> dict:
    try:
        if os.path.isfile(CONFIG_PATH):
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {}

def save_config(cfg: dict) -> None:
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


class OCRGuiApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("OCR – Grundpumpe / Regler – Batch")
        self.root.geometry("980x680")

        # State
        self.worker_thread: Optional[threading.Thread] = None
        self.ctrl = WorkerControl()
        self.running = False
        self.paused = False
        self.last_input = ""
        self.last_output = ""

        # Queues
        self.log_q: queue.Queue[str] = queue.Queue()
        self.progress_q: queue.Queue[Tuple[int, int]] = queue.Queue()


        # Top: Pfad-Auswahl
        path_frame = ttk.LabelFrame(self.root, text="Ordner auswählen")
        path_frame.pack(fill="x", padx=10, pady=10)

        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.tesseract_var = tk.StringVar()
        _cfg = load_config()
        prefill_tess = _cfg.get("tesseract_cmd") or detect_tesseract_path() or pytesseract.pytesseract.tesseract_cmd
        self.tesseract_var.set(prefill_tess)

        ttk.Label(path_frame, text="Input-Ordner:").grid(row=0, column=0, sticky="w", padx=8, pady=6)
        ttk.Entry(path_frame, textvariable=self.input_var, width=80).grid(row=0, column=1, padx=8, pady=6)
        ttk.Button(path_frame, text="Browse…", command=self.browse_input).grid(row=0, column=2, padx=8, pady=6)

        ttk.Label(path_frame, text="Output-Ordner:").grid(row=1, column=0, sticky="w", padx=8, pady=6)
        ttk.Entry(path_frame, textvariable=self.output_var, width=80).grid(row=1, column=1, padx=8, pady=6)
        ttk.Button(path_frame, text="Browse…", command=self.browse_output).grid(row=1, column=2, padx=8, pady=6)

        ttk.Label(path_frame, text="Tesseract-Pfad").grid(row=2, column=0, sticky="w", padx=8, pady=6)
        ttk.Entry(path_frame, textvariable=self.tesseract_var, width=80).grid(row=2, column=1, padx=8, pady=6)
        ttk.Button(path_frame, text="Browse…", command=self.browse_tesseract).grid(row=2, column=2, padx=8, pady=6)

        # Buttons
        btn_frame = ttk.Frame(self.root)
        btn_frame.pack(fill="x", padx=10)

        self.start_btn = ttk.Button(btn_frame, text="Start", command=self.on_start)
        self.stop_btn = ttk.Button(btn_frame, text="Stop (Pause)", command=self.on_stop, state="disabled")
        self.resume_btn = ttk.Button(btn_frame, text="Resume", command=self.on_resume, state="disabled")
        self.cancel_btn = ttk.Button(btn_frame, text="Cancel", command=self.on_cancel, state="disabled")

        self.start_btn.pack(side="left", padx=5, pady=5)
        self.stop_btn.pack(side="left", padx=5, pady=5)
        self.resume_btn.pack(side="left", padx=5, pady=5)
        self.cancel_btn.pack(side="left", padx=5, pady=5)

        # Live-Konsole
        console_frame = ttk.LabelFrame(self.root, text="Live-Konsole")
        console_frame.pack(fill="both", expand=True, padx=10, pady=10)

        self.console = tk.Text(console_frame, wrap="word", height=20)
        self.console.pack(fill="both", expand=True, padx=6, pady=6)
        self.console.configure(state="disabled")

        # Progressbar + Prozent
        # Progress (unter Konsole, volle Breite wie die Konsole)
        self.progress = ttk.Progressbar(console_frame, mode="determinate")
        self.progress.pack(fill="x", padx=6, pady=(0,4))  # gleicher Innenabstand wie die Konsole

        self.percent_label = ttk.Label(
            console_frame,
            text="0.00 %",
            anchor="center",
            justify="center"
        )
        self.percent_label.pack(fill="x", padx=6, pady=(0,6))


        # Poller für Live-Update (~30ms)
        self.root.after(30, self.poll_queues)

    def browse_input(self):
        path = filedialog.askdirectory(title="Input-Ordner wählen")
        if path:
            self.input_var.set(path)

    def browse_output(self):
        path = filedialog.askdirectory(title="Output-Ordner wählen")
        if path:
            self.output_var.set(path)

    def browse_tesseract(self):
            if os.name == "nt":
                ft = [("tesseract.exe", "tesseract.exe"), ("Alle Dateien", "*.*")]
            else:
                ft = [("tesseract", "tesseract"), ("Alle Dateien", "*.*")]
            path = filedialog.askopenfilename(title="Tesseract-Binärdatei wählen", filetypes=ft)
            if path:
                self.tesseract_var.set(path)

    # --- Button-Handler ---
    def on_start(self):
        if self.running:
            messagebox.showinfo("Info", "Ein Lauf ist bereits aktiv.")
            return

        input_dir = self.input_var.get().strip()
        output_dir = self.output_var.get().strip()

        if not input_dir or not os.path.isdir(input_dir):
            messagebox.showerror("Fehler", "Bitte einen gültigen Input-Ordner wählen.")
            return
        if not output_dir or not os.path.isdir(output_dir):
            messagebox.showerror("Fehler", "Bitte einen gültigen Output-Ordner wählen.")
            return

        # Globales output_pfad für die bestehenden Funktionen setzen
        global output_pfad
        output_pfad = output_dir

        # State vorbereiten
        self.ctrl.reset()
        self.running = True
        self.paused = False
        self.last_input = input_dir
        self.last_output = output_dir

        self.console_clear()
        self.set_buttons_running()
        self.reset_progress()

        # --- Tesseract prüfen/setzen ---
        tess = self.tesseract_var.get().strip()
        if not tess:
            tess = detect_tesseract_path()
            if tess:
                self.tesseract_var.set(tess)
        if not tess or not os.path.isfile(tess):
            messagebox.showerror(
                "Fehler",
                "Tesseract wurde nicht gefunden.\n"
                "Bitte wähle die ausführbare Datei (tesseract bzw. tesseract.exe)."
            )
            return

        # An pytesseract übergeben
        pytesseract.pytesseract.tesseract_cmd = tess

        # In Config speichern
        cfg = load_config()
        cfg["tesseract_cmd"] = tess
        save_config(cfg)


        # Worker-Thread starten
        self.worker_thread = threading.Thread(
            target=self.worker_main,
            args=(input_dir,),
            daemon=True
        )
        self.worker_thread.start()

    def on_stop(self):
        # Stop == Pause
        if self.running and not self.paused:
            self.ctrl.pause()
            self.paused = True
            self.set_buttons_paused()
            self.log_q.put("\n[PAUSE] Verarbeitung angehalten. Wähle 'Resume' oder 'Cancel'.\n")

    def on_resume(self):
        if self.running and self.paused:
            self.ctrl.resume()
            self.paused = False
            self.set_buttons_running()
            self.log_q.put("\n[RESUME] Verarbeitung wird fortgesetzt …\n")

    def on_cancel(self):
        # Cancel aktuellen Lauf + neu starten (gleiche Ordner)
        if self.running:
            self.ctrl.cancel()
            self.join_worker()
            # Reset UI
            self.ctrl.reset()
            self.paused = False
            self.console_clear()
            self.reset_progress()
            self.set_buttons_running()
            
    # --- Worker ---
    def worker_main(self, input_dir: str):
        # stdout/stderr temporär umleiten (auch Prints aus OCR-Funktionen)
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout = QueueWriter(self.log_q)
        sys.stderr = QueueWriter(self.log_q)
        try:
            def progress_cb(done, total):
                self.progress_q.put((done, total))
            process_folder(input_dir, output_csv=output_pfad, control=self.ctrl, progress_cb=progress_cb)
        except CancelledError:
            print("[ABBRUCH] Durch Benutzeraktion (Cancel/Stop).")
        except Exception as e:
            print(f"[FEHLER] Unerwarteter Fehler: {e}")
        finally:
            # Zurücksetzen
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            self.running = False
            self.paused = False
            self.set_buttons_idle()
            self.log_q.put("\n[FERTIG] Lauf beendet.\n")

    def join_worker(self):
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=1.0)

    # --- UI Helpers ---
    def console_clear(self):
        self.console.configure(state="normal")
        self.console.delete(1.0, "end")
        self.console.configure(state="disabled")

    def console_append(self, text: str):
        self.console.configure(state="normal")
        self.console.insert("end", text)
        self.console.see("end")
        self.console.configure(state="disabled")

    def reset_progress(self):
        self.progress["value"] = 0
        self.progress["maximum"] = 100
        self.percent_label.configure(text="0.00 %")

    def set_buttons_running(self):
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.resume_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")

    def set_buttons_paused(self):
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="disabled")
        self.resume_btn.configure(state="normal")
        self.cancel_btn.configure(state="normal")

    def set_buttons_idle(self):
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.resume_btn.configure(state="disabled")
        self.cancel_btn.configure(state="disabled")

    # Pollt Queues alle ~30ms
    def poll_queues(self):
        # Logs
        try:
            while True:
                chunk = self.log_q.get_nowait()
                self.console_append(chunk)
        except queue.Empty:
            pass

        # Fortschritt
        try:
            last = None
            while True:
                last = self.progress_q.get_nowait()
        except queue.Empty:
            pass
        if last:
            done, total = last
            pct = (done / total * 100.0) if total else 0.0
            # 2 Nachkommastellen
            self.percent_label.configure(text=f"{pct:.2f} %")
            self.progress["value"] = pct

        # Nächster Poll
        self.root.after(30, self.poll_queues)


def main():
    root = tk.Tk()
    app = OCRGuiApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
