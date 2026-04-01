"""
carousel.py
───────────
PlayStation 5-style game card carousel renderer.
OPTIMIZED for butter-smooth 30fps performance.
 
Key optimizations:
  - Cards cached as numpy arrays, only rebuilt on game change
  - Background image pre-loaded and cached (no imread per frame)
  - Shadow pre-blurred and cached
  - Fingertip EMA alpha tuned for responsiveness
  - Glow drawn with single addWeighted instead of 3x canvas.copy()
  - Animation uses easing curve, not fixed step
"""
 
import os
import cv2
import numpy as np
 
# ── card geometry ─────────────────────────────────────────────────────────────
CARD_W      = 200
CARD_H      = 280
SIDE_SCALE  = 0.82
 
# Card centers  (x, y)  in a 1280×720 canvas
FRONT_CENTER = (950, 510)
LEFT_CENTER  = (750, 528)
RIGHT_CENTER = (1120, 528)
 
# Carousel animation ease factor (higher = snappier)
ANIM_EASE    = 0.28     # lerp factor per frame ~30fps
 
# Genre tag colors  BGR
GENRE_COLORS = {
    "Creative": (255, 140,  60),
    "Action"  : ( 40, 100, 220),
    "Shooter" : ( 40, 180,  40),
    "Reflex"  : (  0, 200, 220),
    "Music"   : (200,  60, 200),
    "Puzzle"  : ( 20, 200, 180),
}
 
 
class GifPlayer:
    """Loops through a GIF (or MP4) using cv2.VideoCapture."""
 
    def __init__(self, path: str):
        self._cap = None
        self._ok  = False
        if path and os.path.exists(path):
            self._cap = cv2.VideoCapture(path)
            self._ok  = self._cap.isOpened()
 
    def next_frame(self, size: tuple | None = None) -> np.ndarray | None:
        if not self._ok:
            return None
        ret, frame = self._cap.read()
        if not ret:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self._cap.read()
        if not ret:
            return None
        if size:
            frame = cv2.resize(frame, size)
        return frame
 
    def release(self):
        if self._cap:
            self._cap.release()
 
 
class Carousel:
    """
    Manages the card carousel state and renders it onto a canvas.
    Fully cached / pre-computed for smooth rendering.
    """
 
    def __init__(self, registry: list, W: int = 1280, H: int = 720):
        self.registry  = registry
        self.W, self.H = W, H
        self.n         = len(registry)
 
        self._idx      = 0
        self._offset   = 0.0       # animated visual offset  [-1 … +1]
        self._target   = 0.0
 
        # ── per-game caches ───────────────────────────────────────────────────
        # card pixel data: key → numpy array  (rebuilt only when idx changes)
        self._card_cache: dict[tuple, np.ndarray] = {}
 
        # background image cache: idx → (W×H BGR ndarray)
        self._bg_cache:   dict[int,   np.ndarray] = {}
 
        # pre-blurred shadow (static shape, reused every frame)
        self._shadow_cache: np.ndarray | None = None
        self._shadow_key:   tuple | None      = None   # (cx, cy, w, h)
 
        # GIF players (lazy)
        self._gifs: list[GifPlayer | None] = [None] * self.n
 
        # stats panel
        self._last_stats:     dict = {}
        self._last_game_name: str  = ""
 
        # fingertip EMA state
        self._tip_sx: float | None = None
        self._tip_sy: float | None = None
 
        # pre-warm background cache for first card
        self._get_bg(0)
 
    # ─────────────────────────────────────────
    #  Public API
    # ─────────────────────────────────────────
 
    @property
    def selected(self) -> int:
        return self._idx
 
    def scroll_left(self):
        self._idx   = (self._idx - 1) % self.n
        self._target = -1.0
        # don't clear ALL cached cards – only ensure new front is ready
        self._shadow_cache = None   # shadow shape may change
 
    def scroll_right(self):
        self._idx   = (self._idx + 1) % self.n
        self._target =  1.0
        self._shadow_cache = None
 
    def update_stats(self, name: str, stats: dict):
        self._last_game_name = name
        self._last_stats     = stats
 
    # ─────────────────────────────────────────
    #  Main render
    # ─────────────────────────────────────────
 
    def render(self, canvas: np.ndarray, gesture: str, tip_pos) -> np.ndarray:
        # ── 1. background ─────────────────────────────────────────────────────
        self._draw_background(canvas)
 
        # ── 2. stats panel ────────────────────────────────────────────────────
        if self._last_stats:
            self._draw_stats_panel(canvas)
 
        # ── 3. hint bar ───────────────────────────────────────────────────────
        self._draw_hint_bar(canvas)
 
        # ── 4. animation tick (smooth easing) ─────────────────────────────────
        if self._target != 0.0:
            # ease toward zero
            self._offset += (0.0 - self._offset) * ANIM_EASE + self._target * ANIM_EASE
            self._target  = self._target * (1.0 - ANIM_EASE)
            if abs(self._target) < 0.01:
                self._offset = 0.0
                self._target = 0.0
 
        # ── 5. cards (painter order: sides first, front on top) ───────────────
        self._draw_side_card(canvas, -1)
        self._draw_side_card(canvas, +1)
        self._draw_front_card(canvas)
 
        # ── 6. gesture HUD ────────────────────────────────────────────────────
        self._draw_gesture_hud(canvas, gesture)
 
        # ── 7. fingertip cursor (EMA-smoothed, cheap draw) ────────────────────
        if tip_pos:
            self._draw_cursor(canvas, tip_pos)
 
        return canvas
 
    # ─────────────────────────────────────────
    #  Drawing helpers
    # ─────────────────────────────────────────
 
    def _get_bg(self, idx: int) -> np.ndarray | None:
        """Return cached background for idx, loading it once if needed."""
        if idx not in self._bg_cache:
            path = self.registry[idx].get("bg", "")
            if path and os.path.exists(path):
                img = cv2.imread(path)
                img = cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_CUBIC)
                # colour boost (done once, not every frame)
                hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.5, 0, 255)
                hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.1, 0, 255)
                img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
                self._bg_cache[idx] = img
            else:
                self._bg_cache[idx] = None
        return self._bg_cache[idx]
 
    def _draw_background(self, canvas: np.ndarray):
        bg = self._get_bg(self._idx)
        if bg is not None:
            np.copyto(canvas, bg)          # fastest possible copy
        else:
            canvas[:] = self.registry[self._idx]["color"]
 
    # ── cursor ────────────────────────────────────────────────────────────────
 
    def _draw_cursor(self, canvas: np.ndarray, tip_pos):
        """
        Smooth EMA cursor with glow.
        EMA alpha=0.75 → very responsive, still removes jitter.
        Glow done with a single pre-allocated overlay (no .copy() in hot path).
        """
        rx, ry = tip_pos
 
        # EMA smoothing
        if self._tip_sx is None:
            self._tip_sx, self._tip_sy = float(rx), float(ry)
        else:
            a = 0.75                        # ↑ higher = more responsive
            self._tip_sx += a * (rx - self._tip_sx)
            self._tip_sy += a * (ry - self._tip_sy)
 
        x = int(self._tip_sx)
        y = int(self._tip_sy)
 
        # pulse (cheap sine)
        t     = cv2.getTickCount() / cv2.getTickFrequency()
        pulse = int(6 + 3 * np.sin(t * 7))
 
        # glow: draw onto a temp surface once, then blend
        glow = np.zeros_like(canvas, dtype=np.uint8)
        cv2.circle(glow, (x, y), 18 + pulse, (200, 200, 200), -1)
        glow = cv2.GaussianBlur(glow, (21, 21), 0)   # 21×21 is fast enough
        cv2.addWeighted(glow, 0.22, canvas, 1.0, 0, canvas)
 
        # ring + dot (always crisp)
        cv2.circle(canvas, (x, y), 10 + pulse // 2, (255, 255, 255), 2,
                   lineType=cv2.LINE_AA)
        cv2.circle(canvas, (x, y), 3,  (255, 255, 255), -1,
                   lineType=cv2.LINE_AA)
 
    # ── cards ─────────────────────────────────────────────────────────────────
 
    def _draw_front_card(self, canvas: np.ndarray):
        scale = 1.05 + 0.15 * (1.0 - abs(self._offset))
        w = int(CARD_W * scale)
        h = int(CARD_H * scale)
 
        card = self._build_card(self._idx, w, h, front=True)
        cx, cy = FRONT_CENTER
 
        # offset in pixels (proportional to animation position)
        ox = int(self._offset * 80)
        cx += ox
 
        # shadow (cached – only recompute when card size changes)
        self._blit_shadow(canvas, cx, cy, w, h)
 
        self._blit_card(canvas, card, cx, cy)
 
    def _blit_shadow(self, canvas, cx, cy, w, h):
        key = (cx, cy, w, h)
        if self._shadow_key != key or self._shadow_cache is None:
            shadow = np.zeros((self.H, self.W, 3), dtype=np.uint8)
            sc = (cx, cy + h // 2 + 15)
            sa = (w // 2, 20)
            cv2.ellipse(shadow, sc, sa, 0, 0, 360, (60, 60, 60), -1)
            self._shadow_cache = cv2.GaussianBlur(shadow, (31, 31), 0)
            self._shadow_key   = key
        # blend cached shadow
        mask = self._shadow_cache > 0
        canvas[mask] = (canvas[mask].astype(np.uint16)
                        + self._shadow_cache[mask].astype(np.uint16)
                        ).clip(0, 255).astype(np.uint8)
        # darken slightly
        np.multiply(canvas, 0.92, out=canvas, casting="unsafe")
 
    def _draw_side_card(self, canvas: np.ndarray, direction: int):
        side_idx = (self._idx + direction) % self.n
        scale = SIDE_SCALE - 0.10 * abs(self._offset)
        sw = int(CARD_W * scale)
        sh = int(CARD_H * scale)
        card = self._build_card(side_idx, sw, sh, front=False)
 
        cx, cy = (LEFT_CENTER if direction == -1 else RIGHT_CENTER)
        ox = int(self._offset * 180)
        cx += ox
 
        self._blit_card(canvas, card, cx, cy, alpha=0.78)
 
    @staticmethod
    def _blit_card(canvas: np.ndarray, card: np.ndarray,
                   cx: int, cy: int, alpha: float = 1.0):
        h, w = card.shape[:2]
        x1, y1 = cx - w // 2, cy - h // 2
        x2, y2 = x1 + w,      y1 + h
 
        sx1 = max(0, -x1);  sy1 = max(0, -y1)
        sx2 = w - max(0, x2 - canvas.shape[1])
        sy2 = h - max(0, y2 - canvas.shape[0])
        dx1 = max(0, x1);   dy1 = max(0, y1)
        dx2 = min(canvas.shape[1], x2)
        dy2 = min(canvas.shape[0], y2)
 
        if dx2 <= dx1 or dy2 <= dy1:
            return
 
        roi  = canvas[dy1:dy2, dx1:dx2]
        tile = card[sy1:sy2, sx1:sx2]
        if roi.shape != tile.shape:
            return
 
        if alpha >= 1.0:
            canvas[dy1:dy2, dx1:dx2] = tile
        else:
            cv2.addWeighted(tile, alpha, roi, 1.0 - alpha, 0,
                            canvas[dy1:dy2, dx1:dx2])
 
    def _build_card(self, idx: int, w: int, h: int, front: bool) -> np.ndarray:
        """
        Returns a cached card surface.
        Cache key = (idx, w, h, front) – only rebuilt when dimensions change.
        """
        key = (idx, w, h, front)
        if key in self._card_cache:
            return self._card_cache[key]
 
        entry  = self.registry[idx]
        color  = entry["color"]
        name   = entry["name"]
        genre  = entry["genre"]
 
        card = np.zeros((h, w, 3), dtype=np.uint8)
        card[:] = color
 
        # preview area (top 62%)
        preview_h = int(h * 0.62)
        img_path  = self.registry[idx].get("thumb", "")
 
        if img_path and os.path.exists(img_path):
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (w, preview_h), interpolation=cv2.INTER_AREA)
                card[:preview_h, :] = img
        else:
            for row in range(preview_h):
                t = row / preview_h
                c = tuple(int(color[i] * (0.4 + 0.4 * (1 - t))) for i in range(3))
                card[row, :] = c
 
        # divider
        cv2.line(card, (0, preview_h), (w, preview_h), color, 2)
 
        # genre tag
        tag_color = GENRE_COLORS.get(genre, color)
        tag_h = 22
        cv2.rectangle(card, (0, preview_h + 2),
                      (w, preview_h + 2 + tag_h), tag_color, -1)
        (tw, _), _ = cv2.getTextSize(genre, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(card, genre,
                    ((w - tw) // 2, preview_h + 2 + tag_h - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1,
                    lineType=cv2.LINE_AA)
 
        # game name
        font_scale = 0.62 if front else 0.50
        thickness  = 2    if front else 1
        (nw, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX,
                                      font_scale, thickness)
        nx = (w - nw) // 2
        ny = preview_h + tag_h + 28
        cv2.putText(card, name, (nx + 1, ny + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0),
                    thickness + 1, lineType=cv2.LINE_AA)
        cv2.putText(card, name, (nx, ny),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255),
                    thickness, lineType=cv2.LINE_AA)
 
        # selected border + triangle
        if front:
            cv2.rectangle(card, (0, 0), (w - 1, h - 1), color, 3)
            pts = np.array([[w // 2 - 8, h - 6],
                            [w // 2 + 8, h - 6],
                            [w // 2,     h - 1]], np.int32)
            cv2.fillPoly(card, [pts], color)
 
        # cache and return
        self._card_cache[key] = card
        return card
 
    # ── panels ────────────────────────────────────────────────────────────────
 
    def _draw_stats_panel(self, canvas: np.ndarray):
        px, py = 20, 20
        pw, ph = 280, 30 + len(self._last_stats) * 28
 
        cv2.rectangle(canvas, (px, py), (px + pw, py + ph), (80, 80, 80), 1)
        cv2.putText(canvas, self._last_game_name,
                    (px + 10, py + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2,
                    lineType=cv2.LINE_AA)
 
        for i, (k, v) in enumerate(self._last_stats.items()):
            y = py + 22 + (i + 1) * 28
            cv2.putText(canvas, f"{k}:", (px + 10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)
            cv2.putText(canvas, str(v), (px + 130, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
 
    def _draw_hint_bar(self, canvas: np.ndarray):
        x1, y1 = 20, self.H - 150
        x2, y2 = 340, self.H - 20
        radius = 15
 
        roi  = canvas[y1:y2, x1:x2].copy()
        blur = cv2.GaussianBlur(roi, (21, 21), 0)   # 21 is plenty
 
        mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        cv2.rectangle(mask, (radius, 0), (x2 - x1 - radius, y2 - y1), 255, -1)
        cv2.rectangle(mask, (0, radius), (x2 - x1, y2 - y1 - radius), 255, -1)
        for cx2, cy2 in [(radius, radius), (x2-x1-radius, radius),
                         (radius, y2-y1-radius), (x2-x1-radius, y2-y1-radius)]:
            cv2.circle(mask, (cx2, cy2), radius, 255, -1)
 
        roi[mask == 255] = blur[mask == 255]
        overlay = roi.copy()
        cv2.rectangle(overlay, (0, 0), (x2 - x1, y2 - y1), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.25, roi, 0.75, 0, roi)
        canvas[y1:y2, x1:x2] = roi
 
        self._rounded_rect(canvas, x1, y1, x2, y2, radius, (255, 255, 255), 1)
 
        hints = [("Swipe", "Navigate"), ("Palm", "Start"), ("Hide Hand", "Exit")]
        col1_x = x1 + 20
        col2_x = col1_x + 140
 
        for i, (g, action) in enumerate(hints):
            y = y1 + 45 + i * 30
            cv2.putText(canvas, g,      (col1_x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0), 4)
            cv2.putText(canvas, g,      (col1_x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2,
                        lineType=cv2.LINE_AA)
            cv2.putText(canvas, action, (col2_x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 3)
            cv2.putText(canvas, action, (col2_x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220,220,220), 1,
                        lineType=cv2.LINE_AA)
 
    def _rounded_rect(self, img, x1, y1, x2, y2, radius, color, thickness):
        if thickness < 0:
            cv2.rectangle(img, (x1+radius, y1), (x2-radius, y2), color, -1)
            cv2.rectangle(img, (x1, y1+radius), (x2, y2-radius), color, -1)
            for cx2, cy2 in [(x1+radius, y1+radius), (x2-radius, y1+radius),
                             (x1+radius, y2-radius), (x2-radius, y2-radius)]:
                cv2.circle(img, (cx2, cy2), radius, color, -1)
        else:
            cv2.line(img, (x1+radius, y1), (x2-radius, y1), color, thickness)
            cv2.line(img, (x1+radius, y2), (x2-radius, y2), color, thickness)
            cv2.line(img, (x1, y1+radius), (x1, y2-radius), color, thickness)
            cv2.line(img, (x2, y1+radius), (x2, y2-radius), color, thickness)
            cv2.ellipse(img, (x1+radius, y1+radius), (radius,radius), 180,0,90, color, thickness)
            cv2.ellipse(img, (x2-radius, y1+radius), (radius,radius), 270,0,90, color, thickness)
            cv2.ellipse(img, (x1+radius, y2-radius), (radius,radius),  90,0,90, color, thickness)
            cv2.ellipse(img, (x2-radius, y2-radius), (radius,radius),   0,0,90, color, thickness)
 
    def _draw_gesture_hud(self, canvas: np.ndarray, gesture: str):
        colors = {
            "SWIPE_LEFT" : (255, 200,  50),
            "SWIPE_RIGHT": (255, 200,  50),
            "OPEN_PALM"  : ( 60, 220,  60),
            "FIST"       : (100, 100, 220),
            "IDLE"       : ( 90,  90,  90),
        }
        color = colors.get(gesture, (90, 90, 90))
        label = gesture.replace("_", " ")
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.putText(canvas, label, (self.W - tw - 30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
                    lineType=cv2.LINE_AA)
 
    # ── GIF management ────────────────────────────────────────────────────────
 
    def _get_gif(self, idx: int) -> GifPlayer | None:
        if self._gifs[idx] is None:
            path = self.registry[idx].get("preview", "")
            self._gifs[idx] = GifPlayer(path)
        return self._gifs[idx] if self._gifs[idx]._ok else None
 
    def release(self):
        for g in self._gifs:
            if g:
                g.release()
 
