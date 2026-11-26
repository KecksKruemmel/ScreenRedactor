from __future__ import annotations

import json
import multiprocessing
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import customtkinter as ctk
import mss
import numpy as np
import pyvirtualcam
from pyvirtualcam import PixelFormat

from ocr_engine import ProcessBackend
from redactor_core import FULL, Box, BoxHistory, FrameDelay, TextMatcher, combine_plans, find_sensitive, iou, plan_crops

SETTINGS = Path(os.environ.get("APPDATA", Path.home())) / "ScreenRedactor" / "settings.json"
OBS_VCAM_CLSID = "{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"


def obs_vcam_problem() -> Optional[str]:
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Classes\CLSID\{OBS_VCAM_CLSID}\InprocServer32") as key:
            dll = winreg.QueryValue(key, None)
    except ImportError:
        return None
    except OSError:
        return "OBS Virtual Camera fehlt: bitte OBS Studio installieren, es bringt die virtuelle Kamera mit."
    if dll and not os.path.exists(dll):
        return ("OBS Virtual Camera ist kaputt: sie zeigt auf eine geloeschte OBS-Installation. "
                "Bitte OBS Studio neu installieren, sonst kommt kein Bild in Discord, Teams oder OBS an.")
    return None

@dataclass(frozen=True)
class Config:
    monitor: int = 1
    fps: int = 30
    ocr_every: int = 2
    ocr_max_width: int = 960
    min_conf: float = 0.3
    ttl: float = 12.0
    lang: str = "de"
    model_tier: str = "tiny"
    det_thresh: float = 0.3
    box_thresh: float = 0.4
    unclip_ratio: float = 1.6
    onnx_threads: int = max(2, min(8, (os.cpu_count() or 4) // 2))
    mode: str = "black"
    padding: int = 12
    use_dml: bool = False
    track_margin: int = 80
    track_thresh: float = 0.6
    track_max_extend: float = 15.0
    change_pixel_threshold: int = 12
    change_max_interval: float = 4.0
    crop_max_width: int = 1600
    safety_delay_ms: int = 400
    custom_terms: Tuple[str, ...] = ()


@dataclass
class Region:
    box: Box
    updated: float
    created: float
    template: Optional[np.ndarray] = None


_MSS = getattr(mss, "MSS", None) or mss.mss


class ScreenCapture:
    def __init__(self, monitor_index: int) -> None:
        with _MSS() as sct:
            idx = monitor_index if 0 <= monitor_index < len(sct.monitors) else 1
            self.monitor = dict(sct.monitors[idx])
        self.width = int(self.monitor["width"])
        self.height = int(self.monitor["height"])
        self.cond = threading.Condition()
        self.latest: Optional[np.ndarray] = None
        self.seq = 0
        self.taken = 0
        self.error: Optional[BaseException] = None
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            with _MSS() as sct:
                while self.running:
                    raw = np.asarray(sct.grab(self.monitor), dtype=np.uint8)
                    frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB)
                    with self.cond:
                        self.latest = frame
                        self.seq += 1
                        self.cond.notify_all()
                        self.cond.wait_for(lambda: self.taken >= self.seq or not self.running, timeout=1.0)
        except Exception as exc:
            with self.cond:
                self.error = exc
                self.cond.notify_all()

    def grab(self) -> np.ndarray:
        with self.cond:
            self.cond.wait_for(lambda: self.seq > self.taken or self.error is not None, timeout=2.0)
            if self.error is not None:
                raise self.error
            if self.latest is None:
                raise RuntimeError("Keine Bildschirmaufnahme")
            self.taken = self.seq
            self.cond.notify_all()
            return self.latest

    def close(self) -> None:
        with self.cond:
            self.running = False
            self.cond.notify_all()
        self.thread.join(timeout=2.0)


class StreamerState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.status = "gestoppt"
        self.fps = 0.0
        self.texts = 0
        self.hits_now = 0
        self.hits_total = 0
        self.error = ""
        self.log: deque = deque(maxlen=300)
        self.flip_h = False
        self.flip_v = False
        self.curtain = False
        self.ocr_ms = 0.0

    def set_status(self, status: str) -> None:
        with self.lock:
            self.status = status

    def set_error(self, message: str) -> None:
        with self.lock:
            self.status = "fehler"
            self.error = message

    def update_stats(self, fps: float, texts: int, hits_now: int, ocr_ms: float = 0.0) -> None:
        with self.lock:
            self.fps = fps
            self.texts = texts
            self.hits_now = hits_now
            self.ocr_ms = ocr_ms

    def set_curtain(self, on: bool) -> None:
        with self.lock:
            self.curtain = on

    def get_curtain(self) -> bool:
        with self.lock:
            return self.curtain

    def set_flip(self, flip_h: bool, flip_v: bool) -> None:
        with self.lock:
            self.flip_h = flip_h
            self.flip_v = flip_v

    def get_flip(self) -> Tuple[bool, bool]:
        with self.lock:
            return self.flip_h, self.flip_v

    def add_log(self, label: str) -> None:
        with self.lock:
            self.hits_total += 1
            self.log.append((time.strftime("%H:%M:%S"), label))

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "status": self.status,
                "fps": self.fps,
                "texts": self.texts,
                "hits_now": self.hits_now,
                "hits_total": self.hits_total,
                "ocr_ms": self.ocr_ms,
                "error": self.error,
                "log": list(self.log),
            }


def ocr_options(cfg: Config) -> Tuple[dict, dict]:
    lang = cfg.lang.strip().lower()
    if not (2 <= len(lang) <= 3 and lang.isalpha()):
        lang = "de"
    opts = {"tier": cfg.model_tier, "lang": lang, "max_side": max(cfg.ocr_max_width, cfg.crop_max_width),
            "threads": cfg.onnx_threads, "dml": cfg.use_dml, "det_thresh": cfg.det_thresh,
            "box_thresh": cfg.box_thresh, "unclip": cfg.unclip_ratio}
    call = {"text_score": cfg.min_conf, "box_thresh": cfg.box_thresh, "unclip_ratio": cfg.unclip_ratio}
    return opts, call


class OCRWorker:
    def __init__(self, cfg: Config, matcher: TextMatcher, state: StreamerState, backend=None) -> None:
        self.cfg = cfg
        self.matcher = matcher
        self.state = state
        self.backend = backend or ProcessBackend(*ocr_options(cfg))
        self.cond = threading.Condition()
        self.pending = None
        self.pending_job = None
        self.pending_since = 0.0
        self.shape = (0, 0)
        self.ref: Optional[np.ndarray] = None
        self.last_full = 0.0
        self.lock = threading.Lock()
        self.regions: List[Region] = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.ready = False
        self.used_dml = False
        self.last_total_texts = 0
        self.last_detect_ms = 0.0

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        with self.cond:
            self.cond.notify_all()
        self.thread.join(timeout=3.0)
        self.backend.stop()

    def _plan(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        s = 4
        gray = cv2.cvtColor(cv2.resize(frame, (w // s, h // s), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        now = time.perf_counter()
        if self.ref is None or now - self.last_full >= self.cfg.change_max_interval:
            self.ref, self.last_full = gray, now
            return FULL
        mask = (cv2.absdiff(gray, self.ref) > self.cfg.change_pixel_threshold).astype(np.uint8)
        if not mask.any():
            return None
        self.ref = gray
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        rects = [(int(x) * s, int(y) * s, int(x + bw) * s, int(y + bh) * s) for x, y, bw, bh, _ in stats[1:]]
        return plan_crops(rects, w, h)

    def submit(self, frame: np.ndarray) -> None:
        plan = self._plan(frame)
        if not plan:
            return
        with self.cond:
            if self.pending is None:
                self.pending_since = time.perf_counter()
            self.pending = combine_plans(self.pending, plan)
            self.pending_job = self._job(frame, self.pending)
            self.shape = frame.shape[:2]
            self.cond.notify()

    def _job(self, frame: np.ndarray, plan):
        h, w = frame.shape[:2]
        if plan == FULL:
            scale = min(1.0, self.cfg.ocr_max_width / float(w))
            img = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame.copy()
            return [(0, 0, scale, img)]
        job = []
        for x1, y1, x2, y2 in plan:
            crop = frame[y1:y2, x1:x2]
            scale = min(1.0, self.cfg.crop_max_width / float(max(1, x2 - x1)))
            img = cv2.resize(crop, (max(1, int((x2 - x1) * scale)), max(1, int((y2 - y1) * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else np.ascontiguousarray(crop)
            job.append((x1, y1, scale, img))
        return job

    def active(self, frame_rgb: Optional[np.ndarray] = None) -> List[Region]:
        now = time.perf_counter()
        with self.lock:
            self.regions = [r for r in self.regions if now - r.updated <= self.cfg.ttl]
            if frame_rgb is None or not self.regions:
                return self.regions

            gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
            h, w = gray.shape[:2]
            tracked: List[Region] = []
            for r in self.regions:
                x1, y1, x2, y2 = r.box
                bw, bh = x2 - x1, y2 - y1
                if r.template is None and bw >= 6 and bh >= 6:
                    tracked.append(Region(r.box, r.updated, r.created, gray[y1:y2, x1:x2].copy()))
                    continue
                if r.template is None or bw < 6 or bh < 6 or float(r.template.std()) < 4.0:
                    tracked.append(r)
                    continue

                m = self.cfg.track_margin
                sx1, sy1 = max(0, x1 - m), max(0, y1 - m)
                sx2, sy2 = min(w, x2 + m), min(h, y2 + m)
                search = gray[sy1:sy2, sx1:sx2]
                if search.shape[0] < bh or search.shape[1] < bw:
                    tracked.append(r)
                    continue

                res = cv2.matchTemplate(search, r.template, cv2.TM_CCOEFF_NORMED)
                _, score, _, loc = cv2.minMaxLoc(res)
                if score < self.cfg.track_thresh:
                    tracked.append(r)
                    continue

                nx1, ny1 = sx1 + loc[0], sy1 + loc[1]
                nx2, ny2 = nx1 + bw, ny1 + bh
                new_template = gray[ny1:ny2, nx1:nx2].copy()
                within_budget = (now - r.created) <= self.cfg.track_max_extend
                new_updated = now if within_budget else r.updated
                tracked.append(Region((nx1, ny1, nx2, ny2), new_updated, r.created, new_template))

            self.regions = tracked
            return tracked

    def _run(self) -> None:
        print(f"[OCR] Lade Modell '{self.cfg.model_tier}' in eigenem Prozess (DirectML: {self.cfg.use_dml}) ...")
        try:
            self.used_dml = self.backend.start()
        except Exception as exc:
            print(f"[OCR] FEHLER beim Laden des Modells: {exc}")
            self.state.set_error(str(exc))
            return
        self.ready = True
        print(f"[OCR] Modell bereit ({'DirectML' if self.used_dml else 'CPU'}). Erkennung laeuft.")
        while not self.stop_event.is_set():
            with self.cond:
                self.cond.wait_for(lambda: self.pending is not None or self.stop_event.is_set(), timeout=0.2)
                if self.stop_event.is_set() or self.pending is None:
                    continue
                job, since, shape = self.pending_job, self.pending_since, self.shape
                self.pending, self.pending_job = None, None
            try:
                items, _ = self.backend.run(job)
            except Exception as exc:
                print(f"[OCR] FEHLER: {exc}")
                self.state.set_error(str(exc))
                return
            self.last_detect_ms = (time.perf_counter() - since) * 1000.0
            self.last_total_texts = len(items)
            found = self._regions(shape, items)
            with self.lock:
                for region, label in found:
                    if all(iou(region.box, old.box) < 0.3 for old in self.regions):
                        self.state.add_log(label)
                self.regions = self._merge(self.regions, [region for region, _ in found])

    def _merge(self, old_regions: List[Region], new_regions: List[Region]) -> List[Region]:
        now = time.perf_counter()
        matched: set = set()
        result: List[Region] = []
        for new in new_regions:
            best_i, best_iou = -1, 0.0
            for i, old in enumerate(old_regions):
                if i in matched:
                    continue
                ov = iou(old.box, new.box)
                if ov > best_iou:
                    best_i, best_iou = i, ov
            created = new.created
            if best_i != -1 and best_iou >= 0.15:
                matched.add(best_i)
                created = old_regions[best_i].created
            result.append(Region(new.box, new.updated, created, new.template))
        for i, old in enumerate(old_regions):
            if i not in matched and now - old.updated <= self.cfg.ttl:
                result.append(old)
        return result

    def _regions(self, shape: Tuple[int, int], raw_items) -> List[Tuple[Region, str]]:
        h, w = shape
        now = time.perf_counter()
        pad = self.cfg.padding
        items: List[Tuple[Box, str]] = []
        for x1, y1, x2, y2, text in raw_items:
            box = (max(0, int(x1) - pad), max(0, int(y1) - pad), min(w - 1, int(x2) + pad), min(h - 1, int(y2) + pad))
            items.append((box, text))
        return [(Region(rect, now, now, None), label) for rect, label in find_sensitive(items, self.matcher)]


def redact(frame: np.ndarray, boxes: Sequence[Box], mode: str) -> np.ndarray:
    for x1, y1, x2, y2 in boxes:
        if x2 <= x1 or y2 <= y1:
            continue
        if mode == "blur":
            frame[y1:y2, x1:x2] = cv2.blur(frame[y1:y2, x1:x2], (25, 25))
        else:
            frame[y1:y2, x1:x2] = 0
    return frame


class StreamThread(threading.Thread):
    def __init__(self, cfg: Config, state: StreamerState) -> None:
        super().__init__(daemon=True)
        self.cfg = cfg
        self.state = state
        self.stop_event = threading.Event()

    def request_stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        self.state.set_status("laedt")
        try:
            capture = ScreenCapture(self.cfg.monitor)
        except Exception as exc:
            print(f"[CAM] FEHLER: {exc}")
            self.state.set_error(str(exc))
            return
        print(f"[CAM] Monitor {self.cfg.monitor}: {capture.width}x{capture.height}, Ziel-FPS {self.cfg.fps}")
        matcher = TextMatcher(self.cfg.custom_terms)
        ocr = OCRWorker(self.cfg, matcher, self.state)
        ocr.start()
        try:
            with pyvirtualcam.Camera(
                width=capture.width,
                height=capture.height,
                fps=self.cfg.fps,
                fmt=PixelFormat.RGB,
                print_fps=False,
            ) as cam:
                print(f"[CAM] Virtuelle Kamera aktiv: {cam.device}, Sicherheitsverzoegerung {self.cfg.safety_delay_ms} ms")
                delay = FrameDelay(self.cfg.safety_delay_ms / 1000.0)
                history = BoxHistory()
                black = np.zeros((capture.height, capture.width, 3), dtype=np.uint8)
                i = 0
                frame_count = 0
                last_stat = time.perf_counter()
                while not self.stop_event.is_set():
                    frame = capture.grab()
                    flip_h, flip_v = self.state.get_flip()
                    if flip_h and flip_v:
                        frame = cv2.flip(frame, -1)
                    elif flip_h:
                        frame = cv2.flip(frame, 1)
                    elif flip_v:
                        frame = cv2.flip(frame, 0)
                    if i % self.cfg.ocr_every == 0:
                        ocr.submit(frame)
                    regions = ocr.active(frame)
                    now = time.perf_counter()
                    history.add(now, [r.box for r in regions])
                    due = delay.push(now, frame)
                    if due is None or self.state.get_curtain():
                        out = black
                    else:
                        out = redact(due[1], history.since(due[0]), self.cfg.mode)
                    cam.send(np.ascontiguousarray(out))
                    cam.sleep_until_next_frame()
                    i += 1
                    frame_count += 1
                    now = time.perf_counter()
                    elapsed = now - last_stat
                    if elapsed >= 1.0:
                        fps = frame_count / elapsed
                        self.state.update_stats(fps, ocr.last_total_texts, len(regions), ocr.last_detect_ms)
                        if ocr.ready and self.state.status != "fehler":
                            self.state.set_status("aktiv")
                        print(
                            f"[STAT] FPS={fps:.1f} erkannte_Textfelder={ocr.last_total_texts} "
                            f"zensiert_jetzt={len(regions)} OCR_Dauer={ocr.last_detect_ms:.0f}ms"
                        )
                        frame_count = 0
                        last_stat = now
        except Exception as exc:
            print(f"[CAM] FEHLER: {exc}")
            self.state.set_error(str(exc))
        finally:
            ocr.stop()
            capture.close()
            print("[DONE] Gestoppt.")
            if self.state.status != "fehler":
                self.state.set_status("gestoppt")


class App(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        self.title("ScreenRedactor")
        self.geometry("660x880")
        self.resizable(False, False)

        self.rstate = StreamerState()
        self.stream_thread: Optional[StreamThread] = None
        self.logged_count = 0

        self.monitor_var = ctk.StringVar(value="1")
        self.fps_var = ctk.StringVar(value="30")
        self.width_var = ctk.StringVar(value="960")
        self.every_var = ctk.StringVar(value="2")
        self.mode_var = ctk.StringVar(value="black")
        self.model_var = ctk.StringVar(value="tiny")
        self.lang_var = ctk.StringVar(value="de")
        self.dml_var = ctk.BooleanVar(value=False)
        self.flip_h_var = ctk.BooleanVar(value=False)
        self.flip_v_var = ctk.BooleanVar(value=False)
        self.curtain_var = ctk.BooleanVar(value=False)
        self.delay_var = ctk.StringVar(value="400")
        self.terms_var = ctk.StringVar(value="")
        self._load_settings()

        self._build_ui()
        self.after(200, self._hide_from_capture)
        self.after(400, self._refresh)

    def _build_ui(self) -> None:
        problem = obs_vcam_problem()
        if problem:
            print(f"[CAM] WARNUNG: {problem}")
            ctk.CTkLabel(self, text=problem, text_color="orange", wraplength=620, justify="left").pack(fill="x", padx=16, pady=(12, 0))
        cfg_frame = ctk.CTkFrame(self)
        cfg_frame.pack(fill="x", padx=14, pady=14)

        ctk.CTkLabel(cfg_frame, text="Monitor").grid(row=0, column=0, sticky="w", padx=8, pady=6)
        ctk.CTkEntry(cfg_frame, textvariable=self.monitor_var, width=110).grid(row=0, column=1, padx=8, pady=6)
        ctk.CTkLabel(cfg_frame, text="FPS").grid(row=1, column=0, sticky="w", padx=8, pady=6)
        ctk.CTkEntry(cfg_frame, textvariable=self.fps_var, width=110).grid(row=1, column=1, padx=8, pady=6)
        ctk.CTkLabel(cfg_frame, text="OCR max. Breite").grid(row=2, column=0, sticky="w", padx=8, pady=6)
        ctk.CTkEntry(cfg_frame, textvariable=self.width_var, width=110).grid(row=2, column=1, padx=8, pady=6)
        ctk.CTkLabel(cfg_frame, text="OCR alle N Frames").grid(row=3, column=0, sticky="w", padx=8, pady=6)
        ctk.CTkEntry(cfg_frame, textvariable=self.every_var, width=110).grid(row=3, column=1, padx=8, pady=6)

        ctk.CTkLabel(cfg_frame, text="Modus").grid(row=0, column=2, sticky="w", padx=8, pady=6)
        ctk.CTkOptionMenu(cfg_frame, values=["black", "blur"], variable=self.mode_var, width=130).grid(row=0, column=3, padx=8, pady=6)
        ctk.CTkLabel(cfg_frame, text="Modell").grid(row=1, column=2, sticky="w", padx=8, pady=6)
        ctk.CTkOptionMenu(cfg_frame, values=["tiny", "small", "medium"], variable=self.model_var, width=130).grid(row=1, column=3, padx=8, pady=6)
        ctk.CTkLabel(cfg_frame, text="Sprache").grid(row=2, column=2, sticky="w", padx=8, pady=6)
        ctk.CTkEntry(cfg_frame, textvariable=self.lang_var, width=130).grid(row=2, column=3, padx=8, pady=6)
        ctk.CTkCheckBox(cfg_frame, text="GPU (DirectML), oft langsamer als CPU", variable=self.dml_var).grid(row=3, column=2, columnspan=2, sticky="w", padx=8, pady=6)

        ctk.CTkLabel(cfg_frame, text="Sicherheitsverzoegerung (ms)").grid(row=4, column=0, sticky="w", padx=8, pady=6)
        ctk.CTkEntry(cfg_frame, textvariable=self.delay_var, width=110).grid(row=4, column=1, padx=8, pady=6)
        ctk.CTkLabel(cfg_frame, text="Eigene Begriffe").grid(row=5, column=0, sticky="w", padx=8, pady=6)
        ctk.CTkEntry(cfg_frame, textvariable=self.terms_var, width=380,
                     placeholder_text="Name, Adresse, ... (mit Komma trennen)").grid(row=5, column=1, columnspan=3, sticky="w", padx=8, pady=6)

        flip_frame = ctk.CTkFrame(self)
        flip_frame.pack(fill="x", padx=14, pady=(0, 14))
        ctk.CTkLabel(flip_frame, text="Bildausrichtung:").pack(side="left", padx=(10, 6), pady=10)
        ctk.CTkSwitch(
            flip_frame, text="Horizontal spiegeln", variable=self.flip_h_var, command=self._on_flip_change
        ).pack(side="left", padx=10, pady=10)
        ctk.CTkSwitch(
            flip_frame, text="Vertikal spiegeln", variable=self.flip_v_var, command=self._on_flip_change
        ).pack(side="left", padx=10, pady=10)
        ctk.CTkSwitch(
            flip_frame, text="Vorhang (alles schwarz)", variable=self.curtain_var, command=self._on_curtain_change
        ).pack(side="left", padx=10, pady=10)

        btn_frame = ctk.CTkFrame(self)
        btn_frame.pack(fill="x", padx=14, pady=(0, 14))
        self.start_btn = ctk.CTkButton(btn_frame, text="Start", command=self._start, fg_color="#2e8b57")
        self.start_btn.pack(side="left", padx=8, pady=10)
        self.stop_btn = ctk.CTkButton(btn_frame, text="Stop", command=self._stop, state="disabled", fg_color="#b33a3a")
        self.stop_btn.pack(side="left", padx=8, pady=10)
        self.status_label = ctk.CTkLabel(btn_frame, text="Status: gestoppt", text_color="gray")
        self.status_label.pack(side="left", padx=16)

        stat_frame = ctk.CTkFrame(self)
        stat_frame.pack(fill="x", padx=14, pady=(0, 14))
        self.fps_label = ctk.CTkLabel(stat_frame, text="FPS: -")
        self.fps_label.grid(row=0, column=0, padx=12, pady=8, sticky="w")
        self.texts_label = ctk.CTkLabel(stat_frame, text="Erkannte Textfelder: -")
        self.texts_label.grid(row=0, column=1, padx=12, pady=8, sticky="w")
        self.hits_now_label = ctk.CTkLabel(stat_frame, text="Aktuell zensiert: -")
        self.hits_now_label.grid(row=1, column=0, padx=12, pady=8, sticky="w")
        self.hits_total_label = ctk.CTkLabel(stat_frame, text="Gesamt zensiert: 0")
        self.hits_total_label.grid(row=1, column=1, padx=12, pady=8, sticky="w")
        self.ocr_label = ctk.CTkLabel(stat_frame, text="OCR-Dauer: -")
        self.ocr_label.grid(row=2, column=0, columnspan=2, padx=12, pady=8, sticky="w")

        ctk.CTkLabel(self, text="Zensur-Protokoll").pack(anchor="w", padx=16)
        self.log_box = ctk.CTkTextbox(self, height=230)
        self.log_box.pack(fill="both", expand=True, padx=14, pady=(6, 14))
        self.log_box.configure(state="disabled")

    def _on_flip_change(self) -> None:
        self.rstate.set_flip(self.flip_h_var.get(), self.flip_v_var.get())

    def _on_curtain_change(self) -> None:
        self.rstate.set_curtain(self.curtain_var.get())

    def _fields(self) -> dict:
        return {
            "monitor": self.monitor_var, "fps": self.fps_var, "width": self.width_var, "every": self.every_var,
            "mode": self.mode_var, "model": self.model_var, "lang": self.lang_var, "dml": self.dml_var,
            "flip_h": self.flip_h_var, "flip_v": self.flip_v_var, "delay": self.delay_var, "terms": self.terms_var,
        }

    def _load_settings(self) -> None:
        try:
            saved = json.loads(SETTINGS.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for key, var in self._fields().items():
            if key in saved:
                try:
                    var.set(saved[key])
                except Exception:
                    pass

    def _save_settings(self) -> None:
        try:
            SETTINGS.parent.mkdir(parents=True, exist_ok=True)
            SETTINGS.write_text(json.dumps({k: v.get() for k, v in self._fields().items()}, indent=2), encoding="utf-8")
        except OSError as exc:
            print(f"[CFG] Einstellungen nicht gespeichert: {exc}")

    def _start(self) -> None:
        try:
            cfg = Config(
                monitor=int(self.monitor_var.get()),
                fps=int(self.fps_var.get()),
                ocr_every=max(1, int(self.every_var.get())),
                ocr_max_width=max(320, int(self.width_var.get())),
                lang=self.lang_var.get().strip() or "de",
                model_tier=self.model_var.get(),
                mode=self.mode_var.get(),
                use_dml=self.dml_var.get(),
                safety_delay_ms=min(2000, max(0, int(self.delay_var.get()))),
                custom_terms=tuple(t.strip() for t in self.terms_var.get().split(",") if t.strip()),
            )
        except ValueError:
            self.status_label.configure(text="Status: ungueltige Einstellungen", text_color="orange")
            return

        self._save_settings()
        self.rstate = StreamerState()
        self.rstate.set_flip(self.flip_h_var.get(), self.flip_v_var.get())
        self.rstate.set_curtain(self.curtain_var.get())
        self.active_delay = cfg.safety_delay_ms
        self.logged_count = 0
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

        self.stream_thread = StreamThread(cfg, self.rstate)
        self.stream_thread.start()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")

    def _stop(self) -> None:
        if self.stream_thread is not None:
            self.stream_thread.request_stop()
            self.stream_thread.join(timeout=3.0)
            self.stream_thread = None
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")

    def _refresh(self) -> None:
        snap = self.rstate.snapshot()
        colors = {"aktiv": "#33cc66", "laedt": "#e6b800", "fehler": "#e63946", "gestoppt": "gray"}
        color = colors.get(snap["status"], "gray")
        text = f"Status: {snap['status']}"
        if snap["error"]:
            text += f" ({snap['error']})"
        self.status_label.configure(text=text, text_color=color)
        self.fps_label.configure(text=f"FPS: {snap['fps']:.1f}")
        self.texts_label.configure(text=f"Erkannte Textfelder: {snap['texts']}")
        self.hits_now_label.configure(text=f"Aktuell zensiert: {snap['hits_now']}")
        self.hits_total_label.configure(text=f"Gesamt zensiert: {snap['hits_total']}")
        ocr_ms, delay_ms = snap["ocr_ms"], getattr(self, "active_delay", 0)
        if ocr_ms and ocr_ms > delay_ms:
            self.ocr_label.configure(text=f"OCR-Dauer: {ocr_ms:.0f} ms, Verzoegerung {delay_ms} ms ist zu kurz: neuer Text kann kurz sichtbar sein",
                                     text_color="orange")
        else:
            self.ocr_label.configure(text=f"OCR-Dauer: {ocr_ms:.0f} ms" if ocr_ms else "OCR-Dauer: -", text_color=("gray10", "gray90"))

        log = snap["log"]
        if len(log) > self.logged_count:
            self.log_box.configure(state="normal")
            for ts, label in log[self.logged_count:]:
                self.log_box.insert("end", f"{ts}  {label}\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")
            self.logged_count = len(log)

        self.after(400, self._refresh)

    def _hide_from_capture(self) -> None:
        try:
            import ctypes

            user32 = ctypes.windll.user32
            hwnd = user32.GetAncestor(self.winfo_id(), 2)
            if not user32.SetWindowDisplayAffinity(hwnd, 0x11):
                print("[UI] Fenster konnte nicht von der Aufnahme ausgenommen werden (Windows 10 2004 oder neuer noetig).")
        except Exception as exc:
            print(f"[UI] Aufnahme-Ausschluss nicht moeglich: {exc}")

    def on_close(self) -> None:
        self._stop()
        self.destroy()


def main() -> None:
    multiprocessing.freeze_support()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    app = App()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()


if __name__ == "__main__":
    main()