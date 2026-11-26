from __future__ import annotations

import queue
import time

import numpy as np
from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR

TIERS = {"tiny": ModelType.TINY, "small": ModelType.SMALL, "medium": ModelType.MEDIUM}


def make_params(opts: dict) -> dict:
    tier = TIERS.get(opts["tier"], ModelType.TINY)
    lang = opts["lang"]
    return {
        "Global.log_level": "error",
        "Global.use_det": True,
        "Global.use_cls": False,
        "Global.use_rec": True,
        "Global.min_side_len": 24,
        "Global.max_side_len": opts["max_side"],
        "Global.return_word_box": False,
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Det.lang_type": lang,
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Det.model_type": tier,
        "Det.limit_side_len": opts["max_side"],
        "Det.limit_type": "max",
        "Det.thresh": opts["det_thresh"],
        "Det.box_thresh": opts["box_thresh"],
        "Det.unclip_ratio": opts["unclip"],
        "Det.score_mode": "fast",
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Rec.lang_type": lang,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Rec.model_type": tier,
        "Rec.rec_img_shape": [3, 48, 160],
        "Rec.rec_batch_num": 6,
        "EngineConfig.onnxruntime.intra_op_num_threads": opts["threads"],
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "EngineConfig.onnxruntime.enable_cpu_mem_arena": False,
        "EngineConfig.onnxruntime.cpu_ep_cfg.arena_extend_strategy": "kSameAsRequested",
        "EngineConfig.onnxruntime.use_dml": opts["dml"],
    }


def build(opts: dict):
    try:
        return RapidOCR(params=make_params(opts)), opts["dml"]
    except Exception:
        if not opts["dml"]:
            raise
        return RapidOCR(params=make_params({**opts, "dml": False})), False


def run_job(engine, job, call: dict):
    items = []
    for x0, y0, scale, img in job:
        out = engine(img, **call)
        boxes, texts = getattr(out, "boxes", None), getattr(out, "txts", None)
        if boxes is None or texts is None:
            continue
        for box, text in zip(boxes, texts):
            pts = np.asarray(box, dtype=np.float32) / scale
            items.append((float(pts[:, 0].min() + x0), float(pts[:, 1].min() + y0),
                          float(pts[:, 0].max() + x0), float(pts[:, 1].max() + y0), text or ""))
    return items


def serve(opts: dict, call: dict, jobs, results) -> None:
    try:
        engine, dml = build(opts)
    except Exception as exc:
        results.put(("error", str(exc)))
        return
    results.put(("ready", dml))
    while True:
        job = jobs.get()
        if job is None:
            break
        t0 = time.perf_counter()
        try:
            items = run_job(engine, job, call)
        except Exception as exc:
            results.put(("error", str(exc)))
            continue
        results.put(("result", items, (time.perf_counter() - t0) * 1000.0))


class ProcessBackend:
    def __init__(self, opts: dict, call: dict) -> None:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        self.jobs = ctx.Queue()
        self.results = ctx.Queue()
        self.proc = ctx.Process(target=serve, args=(opts, call, self.jobs, self.results), daemon=True)

    def start(self, timeout: float = 300.0) -> bool:
        self.proc.start()
        msg = self._get(timeout)
        if msg[0] == "error":
            raise RuntimeError(msg[1])
        return bool(msg[1])

    def _get(self, timeout: float):
        deadline = time.perf_counter() + timeout
        while True:
            try:
                return self.results.get(timeout=0.5)
            except queue.Empty:
                if not self.proc.is_alive():
                    raise RuntimeError("OCR-Prozess wurde beendet")
                if time.perf_counter() > deadline:
                    raise RuntimeError("OCR-Prozess antwortet nicht")

    def run(self, job):
        self.jobs.put(job)
        msg = self._get(60.0)
        if msg[0] == "error":
            raise RuntimeError(msg[1])
        return msg[1], msg[2]

    def stop(self) -> None:
        if self.proc.pid is None:
            return
        try:
            self.jobs.put(None)
        except Exception:
            pass
        self.proc.join(timeout=2.0)
        if self.proc.is_alive():
            self.proc.terminate()
