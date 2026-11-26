import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from redactor_core import BoxHistory, FrameDelay, TextMatcher, find_sensitive, luhn_ok


class MatcherTests(unittest.TestCase):
    def setUp(self):
        self.m = TextMatcher(custom_terms=["Musterstraße 12", "Joel Beispiel"])

    def test_hits(self):
        cases = {
            "max.mustermann@example.com": "E-Mail",
            "sk-proj-abcdefghijklmnopqrstuv": "API-Schluessel",
            "ghp_abcdefghijklmnopqrstuvwxyz0123": "API-Schluessel",
            "DE89 3704 0044 0532 0130 00": "IBAN",
            "DE89 3704 0044 0532 0130 01": "IBAN",
            "4111 1111 1111 1111": "Kartennummer",
            "+49 151 23456789": "Telefonnummer",
            "192.168.178.189": "IP-Adresse",
            "Passwort": "Passwort/Token",
            "Pa55w0rd": "Passwort/Token",
            "wohnt in der Musterstrasse 12": "Eigener Begriff",
        }
        for text, kind in cases.items():
            self.assertEqual(self.m.classify(text), kind, text)

    def test_no_false_positives(self):
        for text in ("Hallo Chat, willkommen im Stream", "Version 2.4.1", "Level 28", "4111 1111 1111 1112",
                     "Termin 26.11.2026", "Score 1234 5678"):
            self.assertIsNone(self.m.classify(text), text)

    def test_checksums(self):
        self.assertTrue(luhn_ok("4111111111111111"))
        self.assertFalse(luhn_ok("4111111111111112"))

    def test_label(self):
        self.assertTrue(self.m.is_label("Passwort:"))
        self.assertTrue(self.m.is_label("API Key"))
        self.assertFalse(self.m.is_label("Bitte gib dein Passwort nie an andere weiter, auch nicht an den Support oder Freunde"))


class NeighbourTests(unittest.TestCase):
    def setUp(self):
        self.m = TextMatcher()

    def flagged(self, items):
        return [box for box, _ in find_sensitive(items, self.m)]

    def test_value_right_of_label(self):
        label, value, far = (100, 100, 190, 124), (210, 100, 330, 124), (900, 100, 1000, 124)
        self.assertEqual(set(self.flagged([(label, "Passwort:"), (value, "hunter2"), (far, "Hilfe")])), {label, value})

    def test_value_below_label(self):
        label, value, other = (100, 100, 180, 120), (100, 128, 400, 150), (100, 300, 400, 320)
        self.assertEqual(set(self.flagged([(label, "Token"), (value, "a8f9c2e1b7"), (other, "Speichern")])), {label, value})

    def test_plain_text_untouched(self):
        self.assertEqual(self.flagged([((0, 0, 100, 20), "Einstellungen"), ((120, 0, 220, 20), "Speichern")]), [])


class DelayTests(unittest.TestCase):
    def test_frame_delay(self):
        d = FrameDelay(0.4)
        self.assertIsNone(d.push(0.0, "a"), "nothing goes out before OCR had time")
        self.assertIsNone(d.push(0.2, "b"))
        self.assertEqual(d.push(0.4, "c"), (0.0, "a"))
        self.assertEqual(d.push(0.65, "d"), (0.2, "b"))
        self.assertEqual(len(d.frames), 3)

    def test_zero_delay_passes_through(self):
        d = FrameDelay(0)
        self.assertEqual(d.push(1.0, "x"), (1.0, "x"))

    def test_box_history_keeps_moved_text_covered(self):
        h = BoxHistory()
        h.add(0.0, [])
        h.add(0.3, [(0, 0, 10, 10)])
        h.add(0.5, [(0, 40, 10, 50)])
        self.assertEqual(h.since(0.1), [(0, 0, 10, 10), (0, 40, 10, 50)])
        self.assertEqual(h.since(0.5), [(0, 40, 10, 50)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
