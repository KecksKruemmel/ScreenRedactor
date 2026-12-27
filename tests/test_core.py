import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from redactor_core import FULL, BoxHistory, FrameDelay, TextMatcher, combine_plans, find_sensitive, luhn_ok, plan_crops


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
            "sk-pro.j?abodefghi_jklmnopqrstuvy": "API-Schluessel",
            "ghp abcdefghijklmnopqrstuvwxyz": "API-Schluessel",
            "token: 9f8e7d6c5b4a39281706f5e4d3c2b1a0": "API-Schluessel",
            "a1B2c3D4e5F6g7H8i9J0k1L2m3N4": "API-Schluessel",
        }
        for text, kind in cases.items():
            self.assertEqual(self.m.classify(text), kind, text)

    def test_phone_formats(self):
        for text in ("015123456789", "0151 234 567 89", "(0151) 2345678", "0151/2345678", "089 1234", "030 123456",
                     "+49 (0)151 2345678", "+49 151 23 45 67 89", "0049 151 2345678", "Tel: 0151 - 234 567 89"):
            self.assertEqual(self.m.classify(text), "Telefonnummer", text)

    def test_no_false_positives(self):
        for text in ("Hallo Chat, willkommen im Stream", "Version 2.4.1", "Level 28", "4111 1111 1111 1112",
                     "Termin 26.11.2026", "Score 1234 5678", "realtime_screen_redactor_virtualcam.py",
                     "Donaudampfschifffahrtsgesellschaft", "https://github.com/KecksKruemmel/ScreenRedactor",
                     "Skip intro", "skills", "Preis 0,1234567", "2026-12-26 08:15", "100 000 000"):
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

    def test_padded_boxes_overlap_and_only_nearest_value_counts(self):
        label = (319, 329, 649, 415)
        value = (601, 329, 1025, 415)
        email = (321, 425, 1081, 502)
        below_email = (319, 511, 1220, 593)
        items = [(label, "Passwort: "), (email, "max@example.com"), (value, "hunter2secret"), (below_email, "Willkommen im Stream")]
        self.assertEqual(set(self.flagged(items)), {label, value, email})

    def test_below_only_when_nothing_on_the_right(self):
        label, right, below = (100, 100, 180, 120), (200, 100, 300, 120), (100, 126, 300, 146)
        self.assertEqual(set(self.flagged([(label, "PIN"), (right, "4711"), (below, "Hinweis")])), {label, right})

    def test_plain_text_untouched(self):
        self.assertEqual(self.flagged([((0, 0, 100, 20), "Einstellungen"), ((120, 0, 220, 20), "Speichern")]), [])


class DelayTests(unittest.TestCase):
    def test_frame_delay(self):
        d = FrameDelay(0.4)
        self.assertIsNone(d.due(0.0))
        d.add(0.0, "a")
        self.assertIsNone(d.due(0.2), "nothing goes out before the delay has passed")
        d.add(0.2, "b")
        self.assertEqual(d.due(0.4), (0.0, "a"))
        d.add(0.6, "c")
        self.assertEqual(d.due(0.65), (0.2, "b"))
        self.assertEqual(d.due(5.0), (0.6, "c"), "the last picture stays")
        d.clear()
        self.assertIsNone(d.due(5.0))

    def test_zero_delay_passes_through(self):
        d = FrameDelay(0)
        d.add(1.0, "x")
        self.assertEqual(d.due(1.0), (1.0, "x"))

    def test_box_history_keeps_moved_text_covered(self):
        h = BoxHistory()
        h.add(0.0, [])
        h.add(0.3, [(0, 0, 10, 10)])
        h.add(0.5, [(0, 40, 10, 50)])
        self.assertEqual(h.since(0.1), [(0, 0, 10, 10), (0, 40, 10, 50)])
        self.assertEqual(h.since(0.5), [(0, 40, 10, 50)])


class CropTests(unittest.TestCase):
    def test_small_change_gives_padded_crop(self):
        crops = plan_crops([(100, 100, 110, 105)], 2560, 1440)
        self.assertEqual(len(crops), 1)
        x1, y1, x2, y2 = crops[0]
        self.assertTrue(x1 <= 68 and y1 <= 68 and x2 >= 142 and y2 >= 137)

    def test_close_changes_merge(self):
        self.assertEqual(len(plan_crops([(100, 100, 120, 120), (150, 100, 170, 120)], 2560, 1440)), 1)
        self.assertEqual(len(plan_crops([(100, 100, 120, 120), (1500, 900, 1520, 920)], 2560, 1440)), 2)

    def test_big_change_is_full_scan(self):
        self.assertEqual(plan_crops([(0, 0, 2000, 1000)], 2560, 1440), FULL)
        self.assertEqual(plan_crops([], 2560, 1440), [])

    def test_pending_changes_are_not_lost(self):
        a, b = [(0, 0, 50, 50)], [(500, 500, 550, 550)]
        self.assertEqual(combine_plans(a, b), [(0, 0, 50, 50), (500, 500, 550, 550)])
        self.assertEqual(combine_plans(a, FULL), FULL)
        self.assertEqual(combine_plans(None, a), a)


if __name__ == "__main__":
    unittest.main(verbosity=2)
