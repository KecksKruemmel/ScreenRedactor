import sys
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

for name in ("customtkinter", "mss", "pyvirtualcam", "rapidocr"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["customtkinter"].CTk = object
sys.modules["pyvirtualcam"].PixelFormat = SimpleNamespace(RGB="RGB")
sys.modules["rapidocr"].EngineType = SimpleNamespace(ONNXRUNTIME="onnx")
sys.modules["rapidocr"].ModelType = SimpleNamespace(TINY="t", SMALL="s", MEDIUM="m")
sys.modules["rapidocr"].RapidOCR = object

import realtime_screen_redactor_virtualcam as app

W, H = 400, 200
LABEL = [[20, 20], [100, 20], [100, 40], [20, 40]]
VALUE = [[120, 20], [220, 20], [220, 40], [120, 40]]
OTHER = [[20, 150], [120, 150], [120, 170], [20, 170]]


def screen():
    return np.full((H, W, 3), 200, dtype=np.uint8)


class FakeEngine:
    def __call__(self, frame, **kw):
        return SimpleNamespace(boxes=[LABEL, VALUE, OTHER], txts=["Passwort:", "hunter2", "Einstellungen"])


class DetectTests(unittest.TestCase):
    def test_label_and_value_are_redacted(self):
        state = app.StreamerState()
        worker = app.OCRWorker(app.Config(padding=0), app.TextMatcher(), state)
        regions = worker._detect(FakeEngine(), screen())
        boxes = sorted(r.box for r in regions)
        self.assertEqual(boxes, [(20, 20, 100, 40), (120, 20, 220, 40)])
        frame = app.redact(screen(), boxes, "black")
        self.assertEqual(int(frame[30, 60].sum()), 0, "label covered")
        self.assertEqual(int(frame[30, 170].sum()), 0, "password value covered")
        self.assertEqual(int(frame[160, 60].sum()), 600, "normal text stays visible")
        self.assertEqual([label for _, label in state.log], ["Passwort/Token", "Wert zu Passwort:"])


class FakeCapture:
    def __init__(self, monitor):
        self.width, self.height = W, H

    def grab(self):
        return screen()

    def close(self):
        pass


class FakeCam:
    sent = []

    def __init__(self, **kw):
        self.device = "fake"

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def send(self, frame):
        FakeCam.sent.append((time.perf_counter(), frame.copy()))

    def sleep_until_next_frame(self):
        time.sleep(0.02)


class FakeWorker(app.OCRWorker):
    def _run(self):
        time.sleep(0.15)
        self.ready = True
        while not self.stop_event.is_set():
            try:
                frame = self.input.get(timeout=0.05)
            except Exception:
                continue
            time.sleep(0.1)
            with self.lock:
                self.regions = self._merge(self.regions, self._detect(FakeEngine(), frame))


class StreamTests(unittest.TestCase):
    def test_nothing_leaks_before_ocr_and_curtain_blacks_out(self):
        app.ScreenCapture, app.OCRWorker = FakeCapture, FakeWorker
        app.pyvirtualcam.Camera = FakeCam
        FakeCam.sent = []
        state = app.StreamerState()
        t = app.StreamThread(app.Config(fps=50, ocr_every=1, padding=0, safety_delay_ms=400), state)
        start = time.perf_counter()
        t.start()
        time.sleep(1.2)
        state.set_curtain(True)
        time.sleep(0.2)
        t.request_stop()
        t.join(3)
        early = [f for ts, f in FakeCam.sent if ts - start < 0.35]
        self.assertTrue(early and all(int(f.sum()) == 0 for f in early), "only black until the delay has passed")
        middle = [f for ts, f in FakeCam.sent if 0.7 < ts - start < 1.15]
        self.assertTrue(middle, "frames went out")
        for f in middle:
            self.assertEqual(int(f[30, 170].sum()), 0, "password value never visible")
            self.assertEqual(int(f[160, 60].sum()), 600, "rest of the screen visible")
        self.assertEqual(int(FakeCam.sent[-1][1].sum()), 0, "curtain blacks out everything")


if __name__ == "__main__":
    unittest.main(verbosity=2)
