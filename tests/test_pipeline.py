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
            ys, xs = np.where(np.all(img == color, axis=2))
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
    def test_full_scan_keeps_full_resolution(self):
        state = app.StreamerState()
        worker = app.OCRWorker(app.Config(padding=0), app.TextMatcher(), state, backend=FakeBackend())
        job = worker._job(screen("label", "value", "other"), app.FULL)
        self.assertEqual(job[0][3].shape[:2], (H, W), "small text must not be scaled away")
        found = worker._regions((H, W), ocr_engine.run_job(FakeEngine(), job, {}))
        boxes = sorted(box for box, _ in found)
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
        self.assertTrue(x1 <= 1200 and y1 <= 400 and x2 >= 1500 and y2 >= 430 and (x2 - x1) * (y2 - y1) < 0.2 * W * H, plan)
        items = ocr_engine.run_job(FakeEngine(), worker._job(screen("other", "key"), plan), {})
        self.assertEqual([t for *_, t in items], [TEXTS["key"][2]])
        self.assertTrue(close_to(items[0][:4], TEXTS["key"][0]), items)

    def test_typing_beside_a_label_reads_the_label_too(self):
        worker = app.OCRWorker(app.Config(padding=0), app.TextMatcher(), app.StreamerState(), backend=FakeBackend())
        before = screen("label", "value")
        before[40:70, 400:420] = 200
        worker._plan(before)
        after = screen("label", "value")
        found = worker._regions((H, W), ocr_engine.run_job(FakeEngine(), worker._job(after, worker._plan(after)), {}))
        self.assertTrue(any(close_to(box, TEXTS["value"][0]) for box, _ in found), found)

    def test_only_scanned_areas_reach_the_picture(self):
        worker = app.OCRWorker(app.Config(), app.TextMatcher(), app.StreamerState(), backend=FakeBackend())
        worker._finish(screen("other"), 0.0, app.FULL, [])
        worker._finish(screen("other", "key"), 1.0, [(0, 600, W, H)], [])
        self.assertTrue(covered(worker.take()[-1][1], "key"), "unread change stays out")

    def test_visible_secret_stays_covered_when_ocr_misses_it(self):
        worker = app.OCRWorker(app.Config(ttl=-1.0), app.TextMatcher(), app.StreamerState(), backend=FakeBackend())
        (x1, y1, x2, y2), _, text = TEXTS["key"]
        worker._finish(screen("key"), 0.0, app.FULL, [(x1, y1, x2, y2, text)])
        worker._finish(screen("key"), 1.0, app.FULL, [])
        self.assertEqual(len(worker.regions), 1, "still on screen, still covered")
        moved = np.roll(screen("key"), 50, axis=0)
        worker._finish(moved, 2.0, app.FULL, [])
        self.assertTrue(close_to(worker.regions[0].box, (x1 - 12, y1 + 38, x2 + 12, y2 + 62)), "box follows the text")
        worker._finish(screen(), 3.0, app.FULL, [])
        self.assertEqual(worker.regions, [], "gone from screen, box goes too")

    def test_sweep_rereads_a_static_screen_in_strips(self):
        worker = app.OCRWorker(app.Config(sweep_interval=0.0), app.TextMatcher(), app.StreamerState(), backend=FakeBackend())
        worker._plan(screen("other"))
        seen = np.zeros(H, dtype=bool)
        for _ in range(app.SWEEP_STRIPS):
            for x1, y1, x2, y2 in worker._plan(screen("other")):
                self.assertEqual((x1, x2), (0, W))
                seen[y1:y2] = True
        self.assertTrue(seen.all())


REAL_CAPTURE = app.ScreenCapture


class MonitorTests(unittest.TestCase):
    def test_missing_monitor_is_an_error(self):
        class Shots:
            monitors = [{"width": W, "height": H}] * 2

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        before, app._MSS = app._MSS, Shots
        try:
            with self.assertRaises(RuntimeError):
                REAL_CAPTURE(2)
        finally:
            app._MSS = before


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
    def setUp(self):
        for owner, name in ((app, "OCRWorker"), (app, "ScreenCapture")):
            self.addCleanup(setattr, owner, name, getattr(owner, name))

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
        shown = [f for ts, f in FakeCam.sent if ts - start > 0.6 and ts < appeared + 0.95]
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
        t = app.StreamThread(app.Config(fps=50, ocr_every=1, safety_delay_ms=50, sweep_interval=0.2), state)
        t.start()
        time.sleep(0.8)
        t.request_stop()
        t.join(3)
        return state, FakeCam.sent

    def _stream(self, engine, steps, **cfg):
        class Worker(app.OCRWorker):
            def __init__(self, c, matcher, state):
                super().__init__(c, matcher, state, backend=engine)

        real = app.OCRWorker
        app.ScreenCapture, app.OCRWorker, app.pyvirtualcam.Camera = FakeCapture, Worker, FakeCam
        FakeCam.sent = []
        FakeCapture.content = ("label", "value", "other")
        state = app.StreamerState()
        t = app.StreamThread(app.Config(fps=50, **{"safety_delay_ms": 50, **cfg}), state)
        try:
            steps(state, t)
        finally:
            t.request_stop()
            t.join(5)
            app.OCRWorker = real
        return FakeCam.sent

    def test_slow_ocr_holds_the_picture_instead_of_leaking(self):
        def steps(state, t):
            t.start()
            time.sleep(1.2)
            FakeCapture.content = ("label", "value", "other", "key")
            time.sleep(1.6)

        sent = self._stream(FakeBackend(latency=0.5), steps)
        self.assertTrue(any(f.any() for _, f in sent), "picture is not black for good")
        self.assertTrue(all(covered(f, "key") and covered(f, "value") for _, f in sent))
        self.assertFalse(sent[-1][1][410, 1350].any(), "new key arrives as a black box")

    def test_flip_happens_after_the_redaction(self):
        def steps(state, t):
            state.set_flip(True, False)
            t.start()
            time.sleep(0.9)

        shown = [f[:, ::-1] for _, f in self._stream(FakeBackend(), steps) if f.any()]
        self.assertTrue(shown)
        self.assertTrue(all(covered(f, "value") and int(f[715, 100].sum()) == 90 for f in shown))

    def test_nothing_from_curtain_time_after_opening(self):
        def steps(state, t):
            t.start()
            time.sleep(0.8)
            state.set_curtain(True)
            time.sleep(0.1)
            FakeCapture.content = ("other", "label")
            time.sleep(0.4)
            FakeCapture.content = ("other",)
            time.sleep(0.05)
            steps.opened = time.perf_counter()
            state.set_curtain(False)
            time.sleep(1.2)

        after = [f for ts, f in self._stream(FakeBackend(), steps, safety_delay_ms=300, ttl=0.1) if ts > steps.opened + 0.05]
        self.assertFalse(after[0].any(), "black until a fresh picture was read")
        self.assertTrue(after[-1].any(), "picture comes back without any change on screen")
        self.assertTrue(all(not f.any() or int(f[50, 100].sum()) == 600 for f in after), "no box and no text from curtain time")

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
