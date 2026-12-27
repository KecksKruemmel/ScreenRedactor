from __future__ import annotations

import json
import multiprocessing
import os
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from collections import Counter, deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import customtkinter as ctk
import mss
import numpy as np
import pyvirtualcam
from PIL import Image, ImageTk
from pyvirtualcam import PixelFormat

import sprache
import stoff
import themen
from ocr_engine import ProcessBackend
from redactor_core import FULL, Box, BoxHistory, FrameDelay, TextMatcher, combine_plans, find_sensitive, iou, plan_crops
from sprache import tr

SETTINGS = Path(os.environ.get("APPDATA", Path.home())) / "ScreenRedactor" / "settings.json"
OBS_VCAM_CLSID = "{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"


@lru_cache(2)
def font_name(strong: bool = False) -> str:
    tail = " Semibold" if strong else ""
    return ("Segoe UI Variable Text" if "Segoe UI Variable Text" + tail in tkfont.families() else "Segoe UI") + tail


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
        return ("OBS Virtual Camera ist kaputt: sie zeigt auf eine gelöschte OBS-Installation. "
                "Bitte OBS Studio neu installieren, sonst kommt kein Bild in Discord, Teams oder OBS an.")
    return None


SWEEP_STRIPS = 8
MAX_SIDE = 16384
CURTAIN_GUARD = 0.1


@dataclass(frozen=True)
class Config:
    monitor: int = 1
    fps: int = 30
    ocr_every: int = 1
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
    change_pixel_threshold: int = 12
    sweep_interval: float = 4.0
    safety_delay_ms: int = 400
    custom_terms: Tuple[str, ...] = ()


@dataclass
class Region:
    box: Box
    updated: float
    template: np.ndarray


_MSS = getattr(mss, "MSS", None) or mss.mss


class ScreenCapture:
    def __init__(self, monitor_index: int) -> None:
        with _MSS() as sct:
            if not 0 <= monitor_index < len(sct.monitors):
                raise RuntimeError("Dieser Monitor ist nicht angeschlossen")
            self.monitor = dict(sct.monitors[monitor_index])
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
        self.sent: Optional[np.ndarray] = None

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
    opts = {"tier": cfg.model_tier, "lang": lang, "max_side": MAX_SIDE,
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
        self.pending_frame = None
        self.pending_since = 0.0
        self.ref: Optional[np.ndarray] = None
        self.last_sweep = 0.0
        self.sweep = 0
        self.canvas: Optional[np.ndarray] = None
        self.lock = threading.Lock()
        self.regions: List[Region] = []
        self.checked: list = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.ready = False
        self.scanned = False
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
        if self.ref is None:
            self.ref, self.last_sweep = gray, now
            return FULL
        rects = []
        mask = (cv2.absdiff(gray, self.ref) > self.cfg.change_pixel_threshold).astype(np.uint8)
        if mask.any():
            mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            rects = [(int(x) * s, int(y) * s, int(x + bw) * s, int(y + bh) * s) for x, y, bw, bh, _ in stats[1:]]
        if now - self.last_sweep >= self.cfg.sweep_interval:
            rects.append((0, h * self.sweep // SWEEP_STRIPS, w, h * (self.sweep + 1) // SWEEP_STRIPS))
            self.sweep, self.last_sweep = (self.sweep + 1) % SWEEP_STRIPS, now
        plan = plan_crops(rects, w, h)
        if plan == FULL:
            self.ref = gray
        else:
            for x1, y1, x2, y2 in plan:
                self.ref[y1 // s:y2 // s, x1 // s:x2 // s] = gray[y1 // s:y2 // s, x1 // s:x2 // s]
        return plan or None

    def submit(self, frame: np.ndarray, taken: float) -> None:
        plan = self._plan(frame)
        if plan is None:
            return
        with self.cond:
            if self.pending is None:
                self.pending_since = time.perf_counter()
            self.pending = combine_plans(self.pending, plan)
            self.pending_frame = (taken, frame)
            self.cond.notify()

    def reset(self) -> None:
        self.ref = None
        with self.cond:
            self.pending = self.pending_frame = None

    def take(self) -> list:
        with self.lock:
            checked, self.checked = self.checked, []
            return checked

    @staticmethod
    def _rects(shape, plan) -> List[Box]:
        return [(0, 0, shape[1], shape[0])] if plan == FULL else plan

    def _job(self, frame: np.ndarray, plan):
        return [(x1, y1, 1.0, np.ascontiguousarray(frame[y1:y2, x1:x2])) for x1, y1, x2, y2 in self._rects(frame.shape, plan)]

    def _track(self, gray: np.ndarray) -> List[Region]:
        now = time.perf_counter()
        h, w = gray.shape[:2]
        m = self.cfg.track_margin
        kept: List[Region] = []
        for r in self.regions:
            x1, y1, x2, y2 = r.box
            if cv2.absdiff(gray[y1:y2, x1:x2], r.template).max() <= self.cfg.change_pixel_threshold:
                kept.append(Region(r.box, now, r.template))
                continue
            if float(r.template.std()) >= 4.0:
                sx, sy = max(0, x1 - m), max(0, y1 - m)
                search = gray[sy:min(h, y2 + m), sx:min(w, x2 + m)]
                _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(search, r.template, cv2.TM_CCOEFF_NORMED))
                if score >= self.cfg.track_thresh and float(search[dy:dy + y2 - y1, dx:dx + x2 - x1].std()) >= 4.0:
                    nx, ny = sx + dx, sy + dy
                    kept.append(Region((nx, ny, nx + x2 - x1, ny + y2 - y1), now, r.template))
                    continue
            if now - r.updated <= self.cfg.ttl:
                kept.append(r)
        return kept

    def _finish(self, frame: np.ndarray, taken: float, plan, items) -> None:
        if plan == FULL:
            self.canvas = frame.copy()
        else:
            for x1, y1, x2, y2 in plan:
                self.canvas[y1:y2, x1:x2] = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(self.canvas, cv2.COLOR_RGB2GRAY)
        old = self._track(gray)
        new: List[Region] = []
        for box, label in self._regions(frame.shape[:2], items):
            x1, y1, x2, y2 = box
            new.append(Region(box, time.perf_counter(), gray[y1:y2, x1:x2].copy()))
            if all(iou(box, r.box) < 0.3 for r in old):
                self.state.add_log(label)
        regions = new + [r for r in old if all(iou(r.box, n.box) < 0.5 for n in new)]
        with self.lock:
            self.regions = regions
            self.checked.append((taken, self.canvas.copy(), [r.box for r in regions]))
        self.last_total_texts = len(items)
        self.scanned = True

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
                plan, (taken, frame), since = self.pending, self.pending_frame, self.pending_since
                self.pending = self.pending_frame = None
            try:
                items, _ = self.backend.run(self._job(frame, plan))
                self._finish(frame, taken, plan, items)
            except Exception as exc:
                self.scanned = False
                print(f"[OCR] FEHLER: {exc}")
                self.state.set_error(str(exc))
                return
            self.last_detect_ms = (time.perf_counter() - since) * 1000.0

    def _regions(self, shape: Tuple[int, int], raw_items) -> List[Tuple[Box, str]]:
        h, w = shape
        pad = self.cfg.padding
        items: List[Tuple[Box, str]] = []
        for x1, y1, x2, y2, text in raw_items:
            box = (max(0, int(x1) - pad), max(0, int(y1) - pad), min(w, int(x2) + pad), min(h, int(y2) + pad))
            if box[0] < box[2] and box[1] < box[3]:
                items.append((box, text))
        return find_sensitive(items, self.matcher)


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
                print(f"[CAM] Virtuelle Kamera aktiv: {cam.device}, Sicherheitsverzögerung {self.cfg.safety_delay_ms} ms")
                delay = FrameDelay(self.cfg.safety_delay_ms / 1000.0)
                history = BoxHistory()
                black = np.zeros((capture.height, capture.width, 3), dtype=np.uint8)
                shown = last_due = None
                curtain_end = float("-inf")
                i = 0
                frame_count = 0
                last_stat = time.perf_counter()
                while not self.stop_event.is_set():
                    frame = capture.grab()
                    now = time.perf_counter()
                    curtain = self.state.get_curtain()
                    if curtain:
                        ocr.reset()
                        delay.clear()
                        shown, curtain_end = None, now + CURTAIN_GUARD
                    elif now >= curtain_end and i % self.cfg.ocr_every == 0:
                        ocr.submit(frame, now)
                    for taken, checked, boxes in ocr.take():
                        if taken >= curtain_end:
                            history.add(taken, boxes)
                            delay.add(taken, checked)
                    due = delay.due(now)
                    if due is not None and due is not last_due:
                        shown, last_due = redact(due[1], history.since(due[0]), self.cfg.mode), due
                    out = shown if shown is not None and ocr.scanned else black
                    flip_h, flip_v = self.state.get_flip()
                    if flip_h or flip_v:
                        out = cv2.flip(out, -1 if flip_h and flip_v else 1 if flip_h else 0)
                    cam.send(np.ascontiguousarray(out))
                    self.state.sent = out
                    cam.sleep_until_next_frame()
                    i += 1
                    frame_count += 1
                    now = time.perf_counter()
                    elapsed = now - last_stat
                    if elapsed >= 1.0:
                        fps = frame_count / elapsed
                        hits = len(ocr.regions)
                        self.state.update_stats(fps, ocr.last_total_texts, hits, ocr.last_detect_ms)
                        if ocr.ready and self.state.status != "fehler":
                            self.state.set_status("aktiv")
                        print(
                            f"[STAT] FPS={fps:.1f} erkannte_Textfelder={ocr.last_total_texts} "
                            f"zensiert_jetzt={hits} OCR_Dauer={ocr.last_detect_ms:.0f}ms"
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


class Part(tk.Canvas):

    def __init__(self, master, width: int, height: int, back: str) -> None:
        self.scale_by = ctk.ScalingTracker.get_widget_scaling(master)
        self.back, self.size = back, (width, height)
        super().__init__(master, width=round(width * self.scale_by), height=round(height * self.scale_by), bg=back, bd=0, highlightthickness=0)

    def paint(self, *layers) -> None:
        img = Image.new("RGBA", self.size, stoff.rgb(self.back) + (255,))
        for layer, at in layers:
            img.alpha_composite(layer, at)
        size = (int(self["width"]), int(self["height"]))
        self.photo = ImageTk.PhotoImage(img if img.size == size else img.resize(size, Image.Resampling.LANCZOS))
        self.delete("all")
        self.create_image(0, 0, image=self.photo, anchor="nw")


class Key(Part):
    def __init__(self, master, text: str, command, look: dict, size: tuple = (150, 48), main: bool = False) -> None:
        super().__init__(master, *size, look["plate"])
        self.text, self.command, self.look, self.main = text, command, look, main
        self.hover = False
        self.configure(cursor="hand2", takefocus=1)
        for event in ("<Button-1>", "<Return>", "<space>"):
            self.bind(event, lambda e: self.command())
        for event, on in (("<Enter>", True), ("<Leave>", False), ("<FocusIn>", True), ("<FocusOut>", False)):
            self.bind(event, lambda e, on=on: self._over(on))
        self._draw()

    def say(self, text: str) -> None:
        self.text = text
        self._draw()

    def _over(self, on: bool) -> None:
        self.hover = on
        self._draw()

    def _draw(self) -> None:
        l, f, (w, h) = self.look, self.scale_by, self.size
        face = l["accent"] if self.main else l["key"]
        self.paint((stoff.key(w - 10, h - 10, stoff.mix(face, l["text"], 0.12) if self.hover else face), (0, 0)))
        self.create_text(w / 2 * f, h / 2 * f, text=tr(self.text), fill=l["ink"] if self.main else l["text"], font=(font_name(self.main), round(-14 * f)))


class Switch(ctk.CTkFrame):
    def __init__(self, master, text: str, variable, command, look: dict) -> None:
        super().__init__(master, fg_color="transparent")
        self.variable, self.command, self.look = variable, command, look
        self.part = Part(self, 48, 28, look["plate"])
        self.part.pack(side="left")
        label = ctk.CTkLabel(self, text=tr(text), text_color=look["text"])
        label.pack(side="left", padx=(6, 0))
        self.pos = 1.0 if variable.get() else 0.0
        for item in (self.part, label):
            item.bind("<Button-1>", lambda e: self._flip())
        self._show()

    def _flip(self) -> None:
        self.variable.set(not self.variable.get())
        self._slide()
        if self.command:
            self.command()

    def _slide(self) -> None:
        if not self.winfo_exists():
            return
        goal = 1.0 if self.variable.get() else 0.0
        self.pos = goal if abs(goal - self.pos) < 0.08 else self.pos + (goal - self.pos) * 0.45
        self._show()
        if self.pos != goal:
            self.after(16, self._slide)

    def _show(self) -> None:
        l, pos = self.look, round(self.pos, 2)
        self.part.paint((stoff.switch(40, 20, pos, (l["plate"], l["accent"])), (0, 0)))


class Chips(Part):
    def __init__(self, master, options, value: str, command, look: dict, size: tuple, columns: int, themed: bool = False, quiet: bool = False) -> None:
        self.options, self.value, self.command, self.look, self.themed, self.quiet = options, value, command, look, themed, quiet
        self.cell, self.columns, self.hover = size, columns, None
        super().__init__(master, size[0] * columns + 5, size[1] * -(-len(options) // columns) + 5, look["plate"])
        self.configure(cursor="hand2")
        self.bind("<Button-1>", self._click)
        self.bind("<Motion>", lambda e: self._over(self._at(e)))
        self.bind("<Leave>", lambda e: self._over(None))
        self._draw()

    def _at(self, e) -> Optional[int]:
        col, row = int(e.x / self.scale_by // self.cell[0]), int(e.y / self.scale_by // self.cell[1])
        i = row * self.columns + col
        return i if 0 <= col < self.columns and 0 <= i < len(self.options) else None

    def _over(self, i: Optional[int]) -> None:
        if i != self.hover:
            self.hover = i
            self._draw()

    def _click(self, e) -> None:
        i = self._at(e)
        if i is not None and self.options[i][0] != self.value:
            self.value = self.options[i][0]
            self._draw()
            self.command(self.value)

    def _draw(self) -> None:
        (cw, ch), f, layers, labels = self.cell, self.scale_by, [], []
        w, h = cw - 5, ch - 6
        for i, (name, label) in enumerate(self.options):
            on, x, y = name == self.value, i % self.columns * cw, i // self.columns * ch
            l = stoff.look(name) if self.themed else self.look
            face = stoff.mix(l["key"], l["text"], 0.1) if i == self.hover and not on else l["key"]
            if on or not self.quiet:
                layers.append((stoff.chip(w, h, face, l["accent"], on) if self.themed else stoff.key(w, h, face, down=on), (x, y)))
            labels.append((x + (14 if self.themed else 5 + w / 2), y + 5 + h / 2, tr(label), l["accent"] if on and not self.themed else l["text"] if self.themed or i == self.hover else l["muted"]))
        self.paint(*layers)
        for x, y, label, color in labels:
            self.create_text(x * f, y * f, text=label, fill=color, anchor="w" if self.themed else "center", font=(font_name(), round(-13 * f)))


class Preview(Part):
    def __init__(self, master, look: dict, size: tuple) -> None:
        super().__init__(master, *size, look["plate"])
        self.look, self.frame = look, None
        self._draw()

    def show(self, frame: Optional[np.ndarray]) -> None:
        if frame is not self.frame:
            self.frame = frame
            self._draw()

    def _draw(self) -> None:
        l, f, (w, h) = self.look, self.scale_by, self.size
        layers = [(stoff.key(w - 10, h - 10, l["key"], radius=9), (0, 0)), (stoff.well(w - 22, h - 22, "#000000" if self.frame is not None else l["hole"], radius=5), (6, 6))]
        if self.frame is not None:
            fh, fw = self.frame.shape[:2]
            by = min((w - 24) / fw, (h - 24) / fh)
            small = cv2.resize(self.frame, (max(1, round(fw * by)), max(1, round(fh * by))), interpolation=cv2.INTER_AREA)
            layers.append((Image.fromarray(small).convert("RGBA"), ((w - small.shape[1]) // 2, (h - small.shape[0]) // 2)))
        self.paint(*layers)
        if self.frame is None:
            self.create_text(w / 2 * f, h / 2 * f, text=tr("Nach dem Start siehst du hier, was die anderen sehen"), fill=l["muted"], width=(w - 80) * f, justify="center", font=(font_name(), round(-14 * f)))


def spoken(label: str) -> str:
    before, found, name = label.partition("Wert zu ")
    return tr("Wert zu {}").format(name) if found and not before else tr(label)


class App(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()
        ctk.ThemeManager.theme["CTkFont"]["family"] = font_name()
        self.title("ScreenRedactor")
        self.resizable(False, False)

        self.rstate = StreamerState()
        self.stream_thread: Optional[StreamThread] = None
        self.logged_count = 0
        self.found: Counter = Counter()
        self.active: Optional[tuple] = None
        self.page = "live"

        self.monitor_var = ctk.StringVar(value="1")
        self.fps_var = ctk.StringVar(value="30")
        self.every_var = ctk.StringVar(value="1")
        self.mode_var = ctk.StringVar(value="black")
        self.model_var = ctk.StringVar(value="tiny")
        self.lang_var = ctk.StringVar(value="de")
        self.dml_var = ctk.BooleanVar(value=False)
        self.flip_h_var = ctk.BooleanVar(value=False)
        self.flip_v_var = ctk.BooleanVar(value=False)
        self.curtain_var = ctk.BooleanVar(value=False)
        self.delay_var = ctk.StringVar(value="400")
        self.terms_var = ctk.StringVar(value="")
        self.theme_var = ctk.StringVar(value="dunkel")
        self.ui_var = ctk.StringVar(value="auto")
        self._load_settings()

        self._build_ui()
        self.after(200, self._hide_from_capture)
        self.after(400, self._refresh)

    def _use_style(self) -> None:
        l = self.look = stoff.look(self.theme_var.get())
        dark = l["dark"]
        steel = stoff.mix(l["plate"], "#ffffff" if dark else "#000000", 0.28)
        l["ink"], l["panel"], l["hole"] = stoff.ink(l["accent"]), stoff.mix(l["plate"], l["key"], 0.6), stoff.deep(l["plate"], l["key"])
        l["good"], l["warn"], l["bad"] = ("#6fcf87", "#f0b44c", "#ff6b57") if dark else ("#1f7a3a", "#8a5a00", "#b3261a")
        ctk.set_appearance_mode("dark" if dark else "light")
        self.after(60, self._tint_title)
        self.configure(fg_color=l["plate"])
        self.field = {"fg_color": l["hole"], "border_color": steel, "border_width": 1, "text_color": l["text"]}
        self.words = {"text_color": l["text"]}

    def _restyle(self, variable, value: str) -> None:
        variable.set(value)
        self._save_settings()
        self.after(1, self._rebuild)

    def _rebuild(self) -> None:
        log = self.log_box.get("1.0", "end-1c")
        for child in self.winfo_children():
            child.destroy()
        self._build_ui()
        self.log_box.configure(state="normal")
        self.log_box.insert("end", log)
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _build_ui(self) -> None:
        sprache.set(self.ui_var.get())
        self._use_style()
        l = self.look
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.pack(fill="x", padx=20, pady=(12, 8))
        title = ctk.CTkFont(font_name(True), 17)
        ctk.CTkLabel(head, text="Screen", font=title, **self.words).pack(side="left")
        ctk.CTkLabel(head, text="Redactor", font=title, text_color=l["accent"]).pack(side="left", padx=(0, 20))
        pages = [("live", "Live"), ("log", "Protokoll"), ("setup", "Einstellungen")]
        Chips(head, pages, self.page, self._open, l, (124, 38), 3, quiet=True).pack(side="left")
        self._line(self).pack(fill="x")
        problem = obs_vcam_problem()
        if problem:
            print(f"[CAM] WARNUNG: {problem}")
            ctk.CTkLabel(self, text=tr(problem), text_color=l["warn"], wraplength=930, justify="left", anchor="w").pack(fill="x", padx=22, pady=(12, 0))
        self.geometry(f"980x{620 if problem else 570}")
        self.pages = {}
        for name, build in (("live", self._live_page), ("log", self._log_page), ("setup", self._setup_page)):
            self.pages[name] = ctk.CTkFrame(self, fg_color="transparent")
            build(self.pages[name])
        self._open(self.page)

    def _open(self, page: str) -> None:
        self.pages[self.page].pack_forget()
        self.page = page
        self.pages[page].pack(fill="both", expand=True, padx=15, pady=16)

    def _line(self, master) -> tk.Frame:
        return tk.Frame(master, height=1, bd=0, bg=stoff.mix(self.look["plate"], self.look["text"], 0.13))

    def _title(self, master, text: str, top: int = 0) -> None:
        ctk.CTkLabel(master, text=tr(text), font=ctk.CTkFont(font_name(True), 15), anchor="w", **self.words).pack(fill="x", padx=5, pady=(top, 6))

    def _row(self, master, text: str) -> ctk.CTkFrame:
        self._line(master).pack(fill="x", padx=5)
        row = ctk.CTkFrame(master, fg_color="transparent")
        row.pack(fill="x", padx=(5, 0), pady=5)
        ctk.CTkLabel(row, text=tr(text), **self.words).pack(side="left")
        return row

    def _live_page(self, page) -> None:
        l = self.look
        side = ctk.CTkFrame(page, fg_color="transparent", width=300)
        side.pack(side="right", fill="y", padx=(14, 0))
        side.pack_propagate(False)
        main = ctk.CTkFrame(page, fg_color="transparent")
        main.pack(side="left", fill="both", expand=True)
        self.preview = Preview(main, l, (626, 362))
        self.preview.pack(anchor="nw")
        foot = ctk.CTkFrame(main, fg_color="transparent")
        foot.pack(fill="x", pady=(12, 0))
        self.go_btn = Key(foot, "Stop" if self.stream_thread is not None else "Start", self._toggle, l, (160, 54), main=True)
        self.go_btn.pack(side="right")
        Switch(foot, "Vorhang (alles schwarz)", self.curtain_var, self._on_curtain_change, l).pack(side="right", padx=(0, 18))
        words = ctk.CTkFrame(foot, fg_color="transparent")
        words.pack(side="left", padx=(5, 0))
        self.status_label = ctk.CTkLabel(words, text=tr("gestoppt"), text_color=l["muted"], anchor="w", justify="left", wraplength=230, height=22)
        self.status_label.pack(anchor="w")
        self.hits_now_label = ctk.CTkLabel(words, text="", text_color=l["muted"], anchor="w", height=22)
        self.hits_now_label.pack(anchor="w")

        self._title(side, "Eigene Begriffe")
        ctk.CTkEntry(side, textvariable=self.terms_var, **self.field).pack(fill="x", padx=5)
        ctk.CTkLabel(side, text=tr("Name, Adresse, ... (mit Komma trennen)"), text_color=l["muted"], anchor="w", justify="left", wraplength=286).pack(fill="x", padx=5)
        self._title(side, "Modus", 14)
        Chips(side, [("black", "Schwarz"), ("blur", "Unscharf")], self.mode_var.get(), self.mode_var.set, l, (147, 36), 2).pack(anchor="w")
        self._title(side, "Gefunden", 14)
        self.found_rows = []
        for _ in range(4):
            self._line(side).pack(fill="x", padx=5)
            row = ctk.CTkFrame(side, fg_color="transparent")
            row.pack(fill="x", padx=5)
            pair = ctk.CTkLabel(row, text="", height=30, **self.words), ctk.CTkLabel(row, text="", height=30, **self.words)
            pair[0].pack(side="left")
            pair[1].pack(side="right")
            self.found_rows.append(pair)
        self.note_label = ctk.CTkLabel(side, text="", text_color=l["warn"], anchor="w", justify="left", wraplength=286)
        self.note_label.pack(side="bottom", fill="x", padx=5)
        self._show_found()

    def _log_page(self, page) -> None:
        stats = ctk.CTkFrame(page, fg_color="transparent")
        stats.pack(fill="x", padx=5, pady=(0, 12))
        self.stats = {}
        for i, name in enumerate(("FPS", "Erkannte Textfelder", "Gesamt zensiert", "OCR-Dauer")):
            stats.grid_columnconfigure(i, weight=1, uniform="stats")
            ctk.CTkLabel(stats, text=tr(name), text_color=self.look["muted"], anchor="w").grid(row=0, column=i, sticky="w")
            self.stats[name] = ctk.CTkLabel(stats, text="-", font=ctk.CTkFont(font_name(), 20), anchor="w", **self.words)
            self.stats[name].grid(row=1, column=i, sticky="w")
        self.slow_label = ctk.CTkLabel(page, text="", text_color=self.look["warn"], anchor="w", height=20)
        self.slow_label.pack(fill="x", padx=5)
        self.log_box = ctk.CTkTextbox(page, **self.field)
        self.log_box.pack(fill="both", expand=True, padx=5)
        self.log_box.configure(state="disabled")

    def _setup_page(self, page) -> None:
        l = self.look
        left, right = ctk.CTkFrame(page, fg_color="transparent", width=440), ctk.CTkFrame(page, fg_color="transparent")
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        right.pack(side="left", fill="both", expand=True, padx=(26, 0))
        self._title(left, "Aufnahme")
        for text, variable in (("Monitor", self.monitor_var), ("FPS", self.fps_var), ("OCR alle N Frames", self.every_var),
                               ("Sicherheitsverzögerung (ms)", self.delay_var), ("Lesesprache", self.lang_var)):
            ctk.CTkEntry(self._row(left, text), textvariable=variable, width=90, **self.field).pack(side="right", padx=5)
        models = [("tiny", "Tiny"), ("small", "Small"), ("medium", "Medium")]
        Chips(self._row(left, "Modell"), models, self.model_var.get(), self.model_var.set, l, (80, 34), 3).pack(side="right")
        self._line(left).pack(fill="x", padx=5, pady=(0, 6))
        for text, variable, command in (("Horizontal spiegeln", self.flip_h_var, self._on_flip_change), ("Vertikal spiegeln", self.flip_v_var, self._on_flip_change),
                                        ("GPU (DirectML), oft langsamer als CPU", self.dml_var, None)):
            Switch(left, text, variable, command, l).pack(anchor="w", pady=1)
        self._title(right, "Aussehen")
        themes = [(key, values[0]) for key, values in themen.THEMES.items()]
        Chips(right, themes, self.theme_var.get(), lambda key: self._restyle(self.theme_var, key), l, (150, 40), 3, themed=True).pack(anchor="w")
        self._title(right, "Sprache der App", 16)
        Chips(right, sprache.CHOICES, self.ui_var.get(), lambda code: self._restyle(self.ui_var, code), l, (62, 36), len(sprache.CHOICES)).pack(anchor="w")

    def _toggle(self) -> None:
        self._stop() if self.stream_thread is not None else self._start()

    def _stream_fields(self) -> tuple:
        live = ("theme", "ui_language", "flip_h", "flip_v")
        return tuple(var.get() for key, var in self._fields().items() if key not in live)

    def _show_found(self) -> None:
        top = self.found.most_common(len(self.found_rows))
        for i, (name, number) in enumerate(self.found_rows):
            label, count = top[i] if i < len(top) else ("", "")
            name.configure(text=tr(label) if label else "")
            number.configure(text=str(count))

    def _tint_title(self) -> None:
        l = self.look
        try:
            import ctypes

            hwnd = ctypes.windll.user32.GetAncestor(self.winfo_id(), 2)
            for part, color in ((35, l["plate"]), (36, l["text"]), (34, stoff.edge(l["key"]))):
                r, g, b = stoff.rgb(color)
                ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, part, ctypes.byref(ctypes.c_int(r | g << 8 | b << 16)), 4)
        except (AttributeError, OSError):
            pass

    def _on_flip_change(self) -> None:
        self.rstate.set_flip(self.flip_h_var.get(), self.flip_v_var.get())

    def _on_curtain_change(self) -> None:
        self.rstate.set_curtain(self.curtain_var.get())

    def _fields(self) -> dict:
        return {
            "monitor": self.monitor_var, "fps": self.fps_var, "every": self.every_var,
            "mode": self.mode_var, "model": self.model_var, "lang": self.lang_var, "dml": self.dml_var,
            "flip_h": self.flip_h_var, "flip_v": self.flip_v_var, "delay": self.delay_var, "terms": self.terms_var,
            "theme": self.theme_var, "ui_language": self.ui_var,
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
                lang=self.lang_var.get().strip() or "de",
                model_tier=self.model_var.get(),
                mode=self.mode_var.get(),
                use_dml=self.dml_var.get(),
                safety_delay_ms=min(2000, max(0, int(self.delay_var.get()))),
                custom_terms=tuple(t.strip() for t in self.terms_var.get().split(",") if t.strip()),
            )
        except ValueError:
            self.rstate.set_error("ungültige Einstellungen")
            return

        self._save_settings()
        self.rstate = StreamerState()
        self.rstate.set_flip(self.flip_h_var.get(), self.flip_v_var.get())
        self.rstate.set_curtain(self.curtain_var.get())
        self.active_delay = cfg.safety_delay_ms
        self.logged_count = 0
        self.found.clear()
        self.active = self._stream_fields()
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

        self.stream_thread = StreamThread(cfg, self.rstate)
        self.stream_thread.start()
        self.go_btn.say("Stop")

    def _stop(self) -> None:
        if self.stream_thread is not None:
            self.stream_thread.request_stop()
            self.stream_thread.join(timeout=3.0)
            self.stream_thread = None
        self.go_btn.say("Start")

    def _refresh(self) -> None:
        snap, l, running = self.rstate.snapshot(), self.look, self.stream_thread is not None
        status = tr({"laedt": "lädt"}.get(snap["status"], snap["status"]))
        if snap["error"]:
            status += f": {tr(snap['error'])}"
        self.status_label.configure(text=status, text_color={"aktiv": l["good"], "laedt": l["warn"], "fehler": l["bad"]}.get(snap["status"], l["muted"]))
        self.hits_now_label.configure(text=f"{tr('Aktuell zensiert')}: {snap['hits_now']}" if running else "")
        ocr_ms, delay_ms = snap["ocr_ms"], getattr(self, "active_delay", 0)
        for name, value in (("FPS", f"{snap['fps']:.1f}"), ("Erkannte Textfelder", snap["texts"]), ("Gesamt zensiert", snap["hits_total"]), ("OCR-Dauer", f"{ocr_ms:.0f} ms" if ocr_ms else "-")):
            self.stats[name].configure(text=str(value))
        slow = ocr_ms and ocr_ms > delay_ms
        self.slow_label.configure(text=tr("Die Erkennung dauert länger als {} ms, das Bild ruckelt").format(delay_ms) if slow else "")
        self.note_label.configure(text=tr("Gilt ab dem nächsten Start") if running and self.active != self._stream_fields() else "")
        if self.page == "live":
            self.preview.show(self.rstate.sent if running else None)

        fresh = snap["hits_total"] - self.logged_count
        if fresh > 0:
            self.log_box.configure(state="normal")
            for ts, label in snap["log"][-fresh:]:
                self.log_box.insert("end", f"{ts}  {spoken(label)}\n")
                self.found["Andere" if label.startswith("Wert zu ") else label] += 1
            self.log_box.see("end")
            self.log_box.configure(state="disabled")
            self.logged_count = snap["hits_total"]
            self._show_found()

        self.after(200, self._refresh)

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