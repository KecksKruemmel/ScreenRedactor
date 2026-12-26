"""Übersetzungen: der deutsche Text ist der Schlüssel, die Tabelle liegt in sprachen.txt."""
import ctypes
import os

CODES = ("de", "en", "fr", "es", "pl", "tr")
CHOICES = [("auto", "Auto")] + [(code, code.upper()) for code in CODES]
WINDOWS = {7: "de", 12: "fr", 10: "es", 21: "pl", 31: "tr"}

current = 0


def read(path):
    with open(path, encoding="utf-8") as file:
        rows = [line.split("|") for line in file.read().splitlines()[1:] if line]
    return {row[0].replace("\\n", "\n"): [cell.replace("\\n", "\n") for cell in row] for row in rows}


TABLE = read(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sprachen.txt"))


def system():
    try:
        return WINDOWS.get(ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF, "en")
    except AttributeError:
        return "en"


def set(choice):
    global current
    current = CODES.index(choice if choice in CODES else system())


def tr(text):
    row = TABLE.get(text)
    return row[current] if row else text


def upper(text):
    return (text.replace("i", "İ") if CODES[current] == "tr" else text).upper()
