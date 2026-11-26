from __future__ import annotations

import difflib
import re
from collections import deque
from typing import Iterable, List, Optional, Sequence, Tuple

Box = Tuple[int, int, int, int]

SECRET_WORDS = (
    "password", "passwort", "kennwort", "passwd", "pwd",
    "token", "tocken", "tokken", "t0ken",
    "secret", "apikey", "api_key", "bearer", "authorization",
    "auth", "session", "cookie", "credential", "credentials",
)


def fold_word(word: str) -> str:
    return (
        word.replace("0", "o")
        .replace("1", "l")
        .replace("3", "e")
        .replace("4", "a")
        .replace("5", "s")
        .replace("7", "t")
        .replace("_", "")
    )


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def luhn_ok(digits: str) -> bool:
    total, double = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if double:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        double = not double
    return total % 10 == 0


class TextMatcher:

    def __init__(self, custom_terms: Iterable[str] = ()) -> None:
        f = re.IGNORECASE
        self.email = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", f)
        self.secret_word = re.compile(
            r"\b(password|passwort|kennwort|passwd|pwd|token|tocken|tokken|t0ken|secret|"
            r"api[_ -]?key|apikey|access[_ -]?key|private[_ -]?key|bearer|"
            r"authorization|auth|client[_ -]?secret|refresh[_ -]?token|"
            r"session|cookie|credential|credentials|pin|tan|iban)\b",
            f,
        )
        self.api_key = re.compile(
            r"\b(?:sk-[A-Za-z0-9_-]{15,}|sk-proj-[A-Za-z0-9_-]{15,}|sk-ant-[A-Za-z0-9_-]{15,}|"
            r"pk_[A-Za-z0-9_-]{15,}|xox[baprs]-[A-Za-z0-9-]{15,}|"
            r"gh[pousr]_[A-Za-z0-9_]{15,}|github_pat_[A-Za-z0-9_]{15,}|"
            r"AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{25,}|"
            r"[MN][A-Za-z\d]{23,25}\.[\w-]{6}\.[\w-]{27,}|"
            r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})\b"
        )
        self.key_prefix = re.compile(r"\b(?:sk|pk|rk|gh[pousr]|xox[abprs])[\s\-_.?:]{1,2}[\w\-.?]{16,}", re.IGNORECASE)
        self.token_like = re.compile(r"[A-Za-z0-9_\-+/=]{24,}")
        self.ip = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
        self.iban = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b", f)
        self.card = re.compile(r"\b(?:\d[ -]?){13,19}\b")
        self.phone = re.compile(r"(?:\+|\b00)\d{1,3}[ /-]?\(?\d{2,5}\)?[ /-]?\d{3,}(?:[ /-]?\d{2,})*\b|\b0\d{2,5}[ /-]\d{4,}(?:[ /-]?\d{2,})*\b")
        self.custom = [t.strip().casefold() for t in custom_terms if len(t.strip()) >= 3]

    def _random_token(self, text: str) -> bool:
        for token in self.token_like.findall(text):
            digits = sum(c.isdigit() for c in token)
            letters = sum(c.isalpha() for c in token)
            if digits >= 3 and letters >= 3:
                return True
        return False

    def _card(self, text: str) -> bool:
        if re.search(r"\b[A-Z]{2}\d{2}\b", text, re.IGNORECASE):
            return False
        for m in self.card.finditer(text):
            digits = re.sub(r"\D", "", m.group())
            if 13 <= len(digits) <= 19 and luhn_ok(digits):
                return True
        return False

    def _iban(self, text: str) -> bool:
        return any(sum(c.isdigit() for c in m.group()) >= 12 for m in self.iban.finditer(text))

    def _custom(self, text: str) -> bool:
        low = text.casefold()
        words = re.findall(r"\w{4,}", low)
        for term in self.custom:
            if term in low:
                return True
            for part in re.findall(r"\w{5,}", term):
                if any(difflib.SequenceMatcher(None, w, part).ratio() >= 0.85 for w in words):
                    return True
        return False

    def classify(self, text: str) -> Optional[str]:
        cleaned = " ".join(text.split())
        if len(cleaned) < 3:
            return None
        if self._custom(cleaned):
            return "Eigener Begriff"
        if self.email.search(cleaned):
            return "E-Mail"
        if self.api_key.search(cleaned) or self.key_prefix.search(cleaned) or self._random_token(cleaned):
            return "API-Schluessel"
        if self._iban(cleaned):
            return "IBAN"
        if self._card(cleaned):
            return "Kartennummer"
        if self.phone.search(cleaned):
            return "Telefonnummer"
        if self.ip.search(cleaned):
            return "IP-Adresse"
        if self.secret_word.search(cleaned) or self._fuzzy(cleaned):
            return "Passwort/Token"
        return None

    def is_secret(self, text: str) -> bool:
        return self.classify(text) is not None

    def is_label(self, text: str) -> bool:
        cleaned = " ".join(text.split())
        return bool(cleaned) and len(cleaned) <= 40 and (bool(self.secret_word.search(cleaned)) or self._fuzzy(cleaned))

    def _fuzzy(self, text: str) -> bool:
        for w in re.findall(r"[A-Za-z0-9_]{3,}", text.lower()):
            folded = fold_word(w)
            for target in SECRET_WORDS:
                if folded == target:
                    return True
                if len(folded) >= 5 and difflib.SequenceMatcher(None, folded, target).ratio() >= 0.78:
                    return True
        return False


def _neighbour(label: Box, other: Box):
    lx1, ly1, lx2, ly2 = label
    ox1, oy1, ox2, oy2 = other
    lh = max(1, ly2 - ly1)
    v_overlap = min(ly2, oy2) - max(ly1, oy1)
    if v_overlap >= 0.5 * min(lh, oy2 - oy1) and ox1 > lx1 + 0.3 * (lx2 - lx1) and -lh <= ox1 - lx2 <= 4 * lh + 40:
        return 0, max(0, ox1 - lx2)
    h_overlap = min(lx2, ox2) - max(lx1, ox1)
    gap = oy1 - ly2
    if oy1 > ly1 + 0.5 * lh and -0.3 * lh <= gap <= 0.8 * lh and (h_overlap > 0 or abs(ox1 - lx1) <= 2 * lh):
        return 1, max(0, gap)
    return None


def find_sensitive(items: Sequence[Tuple[Box, str]], matcher: TextMatcher) -> List[Tuple[Box, str]]:
    out: List[Tuple[Box, str]] = []
    flagged = set()
    for i, (box, text) in enumerate(items):
        kind = matcher.classify(text) if text else None
        if kind:
            flagged.add(i)
            out.append((box, kind))
    for i, (box, text) in enumerate(items):
        if not text or not matcher.is_label(text):
            continue
        best = None
        for j, (other, other_text) in enumerate(items):
            if j == i or not other_text:
                continue
            rank = _neighbour(box, other)
            if rank is not None and (best is None or rank < best[0]):
                best = (rank, j)
        if best is not None and best[1] not in flagged:
            j = best[1]
            flagged.add(j)
            out.append((items[j][0], "Wert zu " + " ".join(text.split())[:24]))
    return out


class FrameDelay:

    def __init__(self, delay: float) -> None:
        self.delay = max(0.0, delay)
        self.frames: deque = deque()

    def push(self, now: float, frame):
        self.frames.append((now, frame))
        due = now - self.delay
        while len(self.frames) > 1 and self.frames[1][0] <= due:
            self.frames.popleft()
        return self.frames[0] if self.frames[0][0] <= due else None


class BoxHistory:

    def __init__(self) -> None:
        self.entries: deque = deque()

    def add(self, now: float, boxes: Sequence[Box]) -> None:
        self.entries.append((now, list(boxes)))

    def since(self, t: float) -> List[Box]:
        while len(self.entries) > 1 and self.entries[1][0] <= t:
            self.entries.popleft()
        out: List[Box] = []
        for _, boxes in self.entries:
            out.extend(boxes)
        return out


FULL = "full"


def merge_rects(rects: Sequence[Box], gap: int = 0) -> List[Box]:
    out = [tuple(r) for r in rects]
    changed = True
    while changed:
        changed = False
        merged: List[Box] = []
        while out:
            x1, y1, x2, y2 = out.pop()
            i = 0
            while i < len(out):
                a1, b1, a2, b2 = out[i]
                if a1 <= x2 + gap and x1 <= a2 + gap and b1 <= y2 + gap and y1 <= b2 + gap:
                    x1, y1, x2, y2 = min(x1, a1), min(y1, b1), max(x2, a2), max(y2, b2)
                    out.pop(i)
                    changed = True
                else:
                    i += 1
            merged.append((x1, y1, x2, y2))
        out = merged
    return sorted(out)


def plan_crops(rects: Sequence[Box], width: int, height: int, margin: int = 32, max_area: float = 0.4, min_side: int = 48):
    if not rects:
        return []
    grown = []
    for x1, y1, x2, y2 in rects:
        x1, y1, x2, y2 = max(0, x1 - margin), max(0, y1 - margin), min(width, x2 + margin), min(height, y2 + margin)
        if x2 - x1 < min_side:
            x1, x2 = max(0, x1 - (min_side - (x2 - x1)) // 2), min(width, x1 + min_side)
        if y2 - y1 < min_side:
            y1, y2 = max(0, y1 - (min_side - (y2 - y1)) // 2), min(height, y1 + min_side)
        grown.append((x1, y1, x2, y2))
    crops = merge_rects(grown, gap=margin)
    area = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in crops)
    return FULL if area > max_area * width * height else crops


def combine_plans(a, b):
    if a is None:
        return b
    if b is None:
        return a
    if a == FULL or b == FULL:
        return FULL
    return merge_rects(list(a) + list(b))
