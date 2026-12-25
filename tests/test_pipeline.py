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
sys.modules["customtkinter"].CTkFrame = object
sys.modules["mss"].mss = object
sys.modules["pyvirtualcam"].PixelFormat = SimpleNamespace(RGB="RGB")
sys.modules["rapidocr"].EngineType = SimpleNamespace(ONNXRUNTIME="onnx")
sys.modules["rapidocr"].ModelType = SimpleNamespace(TINY="t", SMALL="s", MEDIUM="m")
sys.modules["rapidocr"].OCRVersion = SimpleNamespace(PPOCRV6="v6")
sys.modules["rapidocr"].RapidOCR = object

import ocr_engine
import realtime_screen_redactor_virtualcam as app

W, H = 1600, 900
TEXTS = {
    "label": ((40, 40, 200, 70), (10, 10, 10), "Passwort:"),
    "value": ((230, 40, 420, 70), (20, 20, 20), "hunter2"),
    "other": ((40, 700, 300, 730), (30, 30, 30), "Einstellungen"),
    "key": ((1200, 400, 1500, 430), (40, 40, 40), "sk-proj-abcdefghijklmnopqrstuv"),
}


def screen(*names):
    img = np.full((H, W, 3), 200, dtype=np.uint8)
    for n in names:
        (x1, y1, x2, y2), color, _ = TEXTS[n]
        img[y1:y2, x1:x2] = color
    return img


class FakeEngine:
    def __call__(self, img, **kw):
        boxes, txts = [], []
        for (_, color, text) in TEXTS.values():
            ys, xs = np.where(np.abs(img.astype(int) - color).sum(axis=2) < 12)
            if len(xs) < 20:
                continue
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            boxes.append([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
            txts.append(text)
        return SimpleNamespace(boxes=boxes or None, txts=txts or None)


class FakeBackend:
    def __init__(self, latency=0.08):
        self.latency, self.jobs = latency, []

    def start(self):
        time.sleep(0.1)
        return False

    def run(self, job):
        self.jobs.append([(x0, y0, scale, img.shape) for x0, y0, scale, img in job])
        time.sleep(self.latency)
        return ocr_engine.run_job(FakeEngine(), job, {}), self.latency * 1000

    def stop(self):
        pass


def close_to(a, b, tol=4):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


class DetectTests(unittest.TestCase):
    def test_full_scan_maps_scaled_boxes_back(self):
        state = app.StreamerState()
        worker = app.OCRWorker(app.Config(padding=0, ocr_max_width=800), app.TextMatcher(), state, backend=FakeBackend())
        job = worker._job(screen("label", "value", "other"), app.FULL)
        self.assertEqual(job[0][3].shape[1], 800, "full scan is downscaled")
        found = worker._regions((H, W), ocr_engine.run_job(FakeEngine(), job, {}))
        boxes = sorted(r.box for r, _ in found)
        self.assertEqual(len(boxes), 2)
        self.assertTrue(close_to(boxes[0], TEXTS["label"][0]) and close_to(boxes[1], TEXTS["value"][0]), boxes)
        self.assertEqual([label for _, label in found], ["Passwort/Token", "Wert zu Passwort:"])

    def test_small_change_scans_only_a_crop(self):
        worker = app.OCRWorker(app.Config(padding=0), app.TextMatcher(), app.StreamerState(), backend=FakeBackend())
        self.assertEqual(worker._plan(screen("other")), app.FULL)
        self.assertIsNone(worker._plan(screen("other")), "nothing changed, nothing to read")
        plan = worker._plan(screen("other", "key"))
        self.assertEqual(len(plan), 1)
        x1, y1, x2, y2 = plan[0]
        self.assertTrue(x1 <= 1200 and y1 <= 400 and x2 >= 1500 and y2 >= 430 and (x2 - x1) * (y2 - y1) < 0.1 * W * H, plan)
        items = ocr_engine.run_job(FakeEngine(), worker._job(screen("other", "key"), plan), {})
        self.assertEqual([t for *_, t in items], [TEXTS["key"][2]])
        self.assertTrue(close_to(items[0][:4], TEXTS["key"][0]), items)


class FakeCapture:
    content = ("label", "value", "other")

    def __init__(self, monitor):
        self.width, self.height = W, H

    def grab(self):
        return screen(*FakeCapture.content)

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


backend = FakeBackend()


class FakeWorker(app.OCRWorker):
    def __init__(self, cfg, matcher, state):
        super().__init__(cfg, matcher, state, backend=backend)


def covered(frame, name):
    (x1, y1, x2, y2), color, _ = TEXTS[name]
    return not np.any(np.all(frame[y1:y2, x1:x2] == color, axis=2))


class StreamTests(unittest.TestCase):
    def test_nothing_leaks_and_new_secrets_are_caught(self):
        app.ScreenCapture, app.OCRWorker = FakeCapture, FakeWorker
        app.pyvirtualcam.Camera = FakeCam
        FakeCam.sent = []
        FakeCapture.content = ("label", "value", "other")
        state = app.StreamerState()
        t = app.StreamThread(app.Config(fps=50, ocr_every=1, padding=6, safety_delay_ms=400), state)
        start = time.perf_counter()
        t.start()
        time.sleep(0.8)
        appeared = time.perf_counter()
        FakeCapture.content = ("label", "value", "other", "key")
        time.sleep(1.0)
        state.set_curtain(True)
        time.sleep(0.2)
        t.request_stop()
        t.join(3)
        early = [f for ts, f in FakeCam.sent if ts - start < 0.35]
        self.assertTrue(early and all(int(f.sum()) == 0 for f in early), "only black until the delay has passed")
        shown = [f for ts, f in FakeCam.sent if ts - start > 0.45 and ts < appeared + 0.95]
        self.assertTrue(shown, "frames went out")
        for f in shown:
            self.assertTrue(covered(f, "value"), "password value never visible")
            self.assertTrue(covered(f, "key"), "the API key that appeared mid-stream never leaks")
            self.assertEqual(int(f[715, 100].sum()), 90, "normal text stays visible")
        crops = [j for j in backend.jobs if j[0][2] == 1.0 and j[0][3][1] < W]
        self.assertTrue(crops, "the new key was read from a crop, not a full scan")
        self.assertEqual(int(FakeCam.sent[-1][1].sum()), 0, "curtain blacks out everything")
        labels = [label for _, label in state.log]
        self.assertEqual(sorted(labels), sorted(["Passwort/Token", "Wert zu Passwort:", "API-Schluessel"]), "every find is logged once")

    def _stream_black(self, broken):
        class Worker(app.OCRWorker):
            def __init__(self, cfg, matcher, state):
                super().__init__(cfg, matcher, state, backend=broken)

        app.ScreenCapture, app.OCRWorker = FakeCapture, Worker
        app.pyvirtualcam.Camera = FakeCam
        FakeCam.sent = []
        FakeCapture.content = ("label", "value", "other")
        state = app.StreamerState()
        t = app.StreamThread(app.Config(fps=50, ocr_every=1, safety_delay_ms=50, change_max_interval=0.2), state)
        t.start()
        time.sleep(0.8)
        t.request_stop()
        t.join(3)
        return state, FakeCam.sent

    def test_black_until_first_scan_and_when_ocr_fails(self):
        class Slow(FakeBackend):
            def start(self):
                time.sleep(2)
                return False

        class NoStart(FakeBackend):
            def start(self):
                raise RuntimeError("kaputt")

        class Crash(FakeBackend):
            def run(self, job):
                if self.jobs:
                    raise RuntimeError("kaputt")
                return super().run(job)

        real = app.OCRWorker
        try:
            for broken in (Slow(), NoStart()):
                app.OCRWorker = real
                _, sent = self._stream_black(broken)
                self.assertTrue(sent and not any(f.any() for _, f in sent), type(broken).__name__)
            FakeCapture.content = ("label", "value", "other")
            app.OCRWorker = real
            state, sent = self._stream_black(Crash())
            self.assertEqual(state.status, "fehler")
            self.assertFalse(sent[-1][1].any(), "black after a crash")
        finally:
            app.OCRWorker = real


if __name__ == "__main__":
    unittest.main(verbosity=2)
