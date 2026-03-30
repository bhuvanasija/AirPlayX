"""
carousel.py
───────────
PlayStation 5-style game card carousel renderer.
 
Layout (1280×720 canvas)
─────────────────────────
  Background  : animated GIF of front-card game, full-screen, dimmed
  Cards area  : bottom-right corner
    Front card : 200×280 px, fully visible, centered at (1050, 530)
    Left card  : 85% scale, partially hidden behind front, center (840, 545)
    Right card : 85% scale, partially hidden behind front, center (1210, 545)
  Stats panel : top-left  (last-played game stats)
  Gesture bar : bottom-left hint strip
  Gesture HUD : top-right  (current gesture name)
"""
 
import os
import cv2
import numpy as np
 
# ── card geometry ─────────────────────────────────────────────────────────────
CARD_W      = 200
CARD_H      = 280
SIDE_SCALE  = 0.82          # scale of left/right cards relative to front
 
# Card centers  (x, y)  in a 1280×720 canvas
FRONT_CENTER = (950, 510)
LEFT_CENTER  = (750, 528)
RIGHT_CENTER = (1120, 528)
 
# Carousel slide animation speed (pixels per frame)
SLIDE_SPEED  = 45
 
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
        self._cap   = None
        self._ok    = False
        if path and os.path.exists(path):
            self._cap = cv2.VideoCapture(path)
            self._ok  = self._cap.isOpened()
 
    def next_frame(self, size: tuple | None = None) -> np.ndarray | None:
        if not self._ok:
            return None
        ret, frame = self._cap.read()
        if not ret:                          # loop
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
 
    Parameters
    ──────────
    registry : list   – REGISTRY from game_registry.py
    W, H     : int    – canvas dimensions
    """
 
    def __init__(self, registry: list, W: int = 1280, H: int = 720):
        self.registry  = registry
        self.W, self.H = W, H
        self.n         = len(registry)
 
        self._idx      = 0          # currently selected (front) card
        self._offset   = 0.0        # fractional slide offset for animation
        self._target   = 0.0        # target offset
 
        # GIF players: one per game, lazy-opened
        self._gifs: list[GifPlayer | None] = [None] * self.n
 
        # Card surface cache (static part, rebuilt if idx changes)
        self._card_cache: dict[int, np.ndarray] = {}
 
        # Last-known stats from most-recently-played game
        self._last_stats: dict        = {}
        self._last_game_name: str     = ""
 
    # ─────────────────────────────────────────
    #  Public API
    # ─────────────────────────────────────────
 
    @property
    def selected(self) -> int:
        return self._idx
 
    def scroll_left(self):
        """Move selection one step to the left (previous game)."""
        self._idx    = (self._idx - 1) % self.n
        self._target = -1.0
        self._card_cache.clear()
 
    def scroll_right(self):
        """Move selection one step to the right (next game)."""
        self._idx    = (self._idx + 1) % self.n
        self._target =  1.0
        self._card_cache.clear()
 
    def update_stats(self, name: str, stats: dict):
        self._last_game_name = name
        self._last_stats     = stats
 
    def render(self, canvas: np.ndarray, gesture: str, tip_pos) -> np.ndarray:
        """
        Composite the full launcher menu onto canvas (in-place).
        Returns canvas.
        """
        # ── 1. animated background GIF ────────────────────────────────────────
        self._draw_background(canvas)

 
        # ── 3. stats panel top-left ───────────────────────────────────────────
        if self._last_stats:
            self._draw_stats_panel(canvas)
 
        # ── 4. gesture hint bar bottom-left ──────────────────────────────────
        self._draw_hint_bar(canvas)
 
        # ── 5. slide animation tick ───────────────────────────────────────────
        # 🔥 FAST + SNAPPY ANIMATION
        if self._target != 0.0:
            self._offset += self._target * 0.6   # 🔥 big step (fast)

    # snap quickly when near target
            if abs(self._offset) >= 0.95:
                self._offset = 0.0
                self._target = 0.0
 
        # ── 6. cards: left → right → front (painter's order) ─────────────────
        self._draw_side_card(canvas, -1)   # left
        self._draw_side_card(canvas, +1)   # right
        self._draw_front_card(canvas)      # front (on top)
 
        # ── 7. gesture indicator top-right ───────────────────────────────────
        self._draw_gesture_hud(canvas, gesture)
 
        # ── 8. fingertip cursor ───────────────────────────────────────────────
        if tip_pos:
            x, y = tip_pos

    # 🔥 pulse animation
            t = cv2.getTickCount() / cv2.getTickFrequency()
            pulse = int(8 + 4 * np.sin(t * 6))

    # 🔥 outer glow
            for r, alpha in [(20, 0.08), (14, 0.15), (10, 0.25)]:
                overlay = canvas.copy()
                cv2.circle(overlay, (x, y), r + pulse, (255, 255, 255), -1)
                cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, canvas)

    # 🔥 main ring
            cv2.circle(canvas, (x, y), 10 + pulse//2, (255, 255, 255), 2)

    # 🔥 center dot
            cv2.circle(canvas, (x, y), 3, (255, 255, 255), -1)
 
        return canvas
 
    # ─────────────────────────────────────────
    #  Drawing helpers
    # ─────────────────────────────────────────
 
    def _draw_background(self, canvas: np.ndarray):
        path = self.registry[self._idx].get("bg", "")

        if path and os.path.exists(path):
            img = cv2.imread(path)
            img = cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_CUBIC)

        # 🔥 STRONG BRIGHT + COLOR BOOST
            img = cv2.imread(path)
            img = cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_CUBIC)

# 🔥 FIX COLORS USING HSV (THIS IS KEY)
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# increase saturation (color intensity)
            hsv[:,:,1] = np.clip(hsv[:,:,1] * 1.5, 0, 255)

# slight brightness boost (not too much)
            hsv[:,:,2] = np.clip(hsv[:,:,2] * 1.1, 0, 255)

            img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

            canvas[:] = img
        else:
            canvas[:] = self.registry[self._idx]["color"]
 
    def _draw_vignette(self, canvas: np.ndarray):
        """Subtle dark border vignette for depth."""
        v = np.zeros_like(canvas, dtype=np.uint8)
        cv2.rectangle(v, (0,0), (self.W, self.H), (0,0,0), -1)
        # lighten the center
        cx, cy = self.W//2, self.H//2
        for r, alpha in [(min(cx,cy), 0.0), (int(min(cx,cy)*0.6), 0.45)]:
            ellipse = np.zeros_like(canvas, dtype=np.uint8)
            cv2.ellipse(ellipse, (cx,cy), (r, int(r*0.7)), 0, 0, 360,
                        (200,200,200), -1)
            v = cv2.subtract(v, ellipse)
        cv2.addWeighted(v, 0.35, canvas, 0.65, 0, canvas)
 
    def _draw_front_card(self, canvas: np.ndarray):
        scale = 1.05 + 0.15 * (1 - abs(self._offset))
        w = int(CARD_W * scale)
        h = int(CARD_H * scale)

        card = self._build_card(self._idx, w, h, front=True)
        cx, cy = FRONT_CENTER
 
        # slide offset in pixels
        ox = int(self._offset * SLIDE_SPEED * 3)
        cx += ox
 
        self._blit_card(canvas, card, cx, cy)
 
        # glow ring under front card
        # 🎯 soft shadow under front card
        shadow = np.zeros_like(canvas)

        shadow_center = (cx, cy + h//2 + 15)
        shadow_axes   = (w//2, 22)

        cv2.ellipse(shadow, shadow_center, shadow_axes,
                    0, 0, 360, (0, 0, 0), -1)

# blur shadow for softness
        shadow = cv2.GaussianBlur(shadow, (35, 35), 0)

# blend shadow
        # apply shadow ONLY under card (not whole screen)
        mask = shadow > 0
        canvas[mask] = (canvas[mask] * 0.85).astype(np.uint8)
 
    def _draw_side_card(self, canvas: np.ndarray, direction: int):
        """direction: -1 = left card, +1 = right card."""
        side_idx = (self._idx + direction) % self.n
        scale = SIDE_SCALE - 0.15 * abs(self._offset)
        sw = int(CARD_W * scale)
        sh = int(CARD_H * scale)
        card = self._build_card(side_idx, sw, sh, front=False)
 
        cx, cy = (LEFT_CENTER if direction == -1 else RIGHT_CENTER)
        ox = int(self._offset * SLIDE_SPEED * 6)
        cx += ox
 
        self._blit_card(canvas, card, cx, cy, alpha=0.75)
 
    @staticmethod
    def _blit_card(canvas: np.ndarray, card: np.ndarray,
                   cx: int, cy: int, alpha: float = 1.0):
        """Blit card centered at (cx, cy) with optional transparency."""
        h, w = card.shape[:2]
        x1, y1 = cx - w//2, cy - h//2
        x2, y2 = x1 + w,    y1 + h
 
        # clamp to canvas
        sx1 = max(0, -x1);    sy1 = max(0, -y1)
        sx2 = w - max(0, x2 - canvas.shape[1])
        sy2 = h - max(0, y2 - canvas.shape[0])
        dx1 = max(0, x1);    dy1 = max(0, y1)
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
            cv2.addWeighted(tile, alpha, roi, 1 - alpha, 0,
                            canvas[dy1:dy2, dx1:dx2])
 
    def _build_card(self, idx: int, w: int, h: int,
                    front: bool) -> np.ndarray:
        """Build a card surface for game at registry[idx]."""
        entry  = self.registry[idx]
        color  = entry["color"]        # BGR accent
        name   = entry["name"]
        genre  = entry["genre"]
 
        card = np.zeros((h, w, 3), dtype=np.uint8)
 
        # ── background: dark with color tint ─────────────────────────────────
        bg_color = color  # 🔥 full color, no dimming
        card[:] = bg_color
 
        # ── preview area (top 62% of card) ───────────────────────────────────
        preview_h = int(h * 0.62)
        img_path = self.registry[idx].get("thumb", "")

        if img_path and os.path.exists(img_path):
            img = cv2.imread(img_path)
            img = cv2.resize(img, (w, preview_h))
            card[:preview_h, :] = img
        else:
            # colored gradient placeholder
            for row in range(preview_h):
                t = row / preview_h
                c = tuple(int(color[i] * (0.4 + 0.4 * (1-t))) for i in range(3))
                card[row, :] = c
 
        # ── divider line ──────────────────────────────────────────────────────
        cv2.line(card, (0, preview_h), (w, preview_h), color, 2)
 
        # ── genre tag ────────────────────────────────────────────────────────
        tag_color = GENRE_COLORS.get(genre, color)
        tag_h = 22
        cv2.rectangle(card, (0, preview_h + 2),
                      (w, preview_h + 2 + tag_h), tag_color, -1)
        (tw, _), _ = cv2.getTextSize(
            genre, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(card, genre,
                    ((w - tw)//2, preview_h + 2 + tag_h - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255,255,255), 1)
 
        # ── game name ────────────────────────────────────────────────────────
        font_scale = 0.62 if front else 0.50
        thickness  = 2    if front else 1
        (nw, nh), _ = cv2.getTextSize(
            name, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        nx = (w - nw) // 2
        ny = preview_h + tag_h + 28
        # shadow
        cv2.putText(card, name, (nx+1, ny+1),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0,0,0), thickness+1)
        # text
        cv2.putText(card, name, (nx, ny),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255,255,255), thickness)
 
        # ── "SELECTED" indicator on front card ───────────────────────────────
        if front:
            cv2.rectangle(card, (0, 0), (w-1, h-1), color, 3)
            # small triangle indicator at bottom center
            pts = np.array([[w//2-8, h-6],
                            [w//2+8, h-6],
                            [w//2,   h-1]], np.int32)
            cv2.fillPoly(card, [pts], color)
 
        return card
 
    def _draw_stats_panel(self, canvas: np.ndarray):
        """Semi-transparent stats panel in top-left."""
        px, py = 20, 20
        pw, ph = 280, 30 + len(self._last_stats) * 28
 
        cv2.rectangle(canvas, (px, py), (px+pw, py+ph),
                      (80,80,80), 1)
 
        # title
        cv2.putText(canvas, self._last_game_name,
                    (px+10, py+22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220,220,220), 2)
 
        # stats rows
        for i, (k, v) in enumerate(self._last_stats.items()):
            y = py + 22 + (i+1) * 28
            cv2.putText(canvas, f"{k}:", (px+10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160,160,160), 1)
            cv2.putText(canvas, str(v), (px+130, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
 
    def _draw_hint_bar(self, canvas: np.ndarray):
        """Clean glass panel with rounded corners + readable text."""

        x1, y1 = 20, self.H - 150
        x2, y2 = 340, self.H - 20
        radius = 15

    # ── 1. Extract ROI ─────────────────────
        roi = canvas[y1:y2, x1:x2].copy()

    # ── 2. Blur for glass ──────────────────
        blur = cv2.GaussianBlur(roi, (25, 25), 0)

    # ── 3. Rounded mask ────────────────────
        mask = np.zeros((y2-y1, x2-x1), dtype=np.uint8)

        cv2.rectangle(mask, (radius,0), (x2-x1-radius, y2-y1), 255, -1)
        cv2.rectangle(mask, (0,radius), (x2-x1, y2-y1-radius), 255, -1)

        cv2.circle(mask, (radius,radius), radius, 255, -1)
        cv2.circle(mask, (x2-x1-radius,radius), radius, 255, -1)
        cv2.circle(mask, (radius,y2-y1-radius), radius, 255, -1)
        cv2.circle(mask, (x2-x1-radius,y2-y1-radius), radius, 255, -1)

    # ── 4. Apply blur ONLY inside mask ─────
        roi[mask==255] = blur[mask==255]

    # ── 5. Soft dark layer (for readability) ─
        overlay = roi.copy()
        cv2.rectangle(overlay, (0,0), (x2-x1, y2-y1), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.25, roi, 0.75, 0, roi)

    # put back
        canvas[y1:y2, x1:x2] = roi

    # ── 6. Rounded border ─────────────────
        self._rounded_rect(canvas, x1, y1, x2, y2, radius, (255,255,255), 1)

    # ── 7. TEXT ───────────────────────────
        start_x = x1 + 20
        start_y = y1 + 45
        gap = 30

        col1_x = start_x
        col2_x = start_x + 140

        hints = [
        ("Swipe", "Navigate"),
        ("Palm", "Start"),
        ("Remove Hands", "Exit"),
        ]

        for i, (g, action) in enumerate(hints):
            y = start_y + i * gap

        # outline
            cv2.putText(canvas, g, (col1_x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0,0,0), 4)

        # main
            cv2.putText(canvas, g, (col1_x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255,255,255), 2)

        # outline
            cv2.putText(canvas, action, (col2_x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0,0,0), 3)

        # main
            cv2.putText(canvas, action, (col2_x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (220,220,220), 1)
    
    def _rounded_rect(self, img, x1, y1, x2, y2, radius, color, thickness):
        """Clean rounded rectangle (no circle artifacts)."""

        if thickness < 0:
            # FILLED
            cv2.rectangle(img, (x1+radius, y1), (x2-radius, y2), color, -1)
            cv2.rectangle(img, (x1, y1+radius), (x2, y2-radius), color, -1)

            cv2.circle(img, (x1+radius, y1+radius), radius, color, -1)
            cv2.circle(img, (x2-radius, y1+radius), radius, color, -1)
            cv2.circle(img, (x1+radius, y2-radius), radius, color, -1)
            cv2.circle(img, (x2-radius, y2-radius), radius, color, -1)

        else:
        # BORDER ONLY (no circle outlines!)
            cv2.line(img, (x1+radius, y1), (x2-radius, y1), color, thickness)
            cv2.line(img, (x1+radius, y2), (x2-radius, y2), color, thickness)
            cv2.line(img, (x1, y1+radius), (x1, y2-radius), color, thickness)
            cv2.line(img, (x2, y1+radius), (x2, y2-radius), color, thickness)

            cv2.ellipse(img, (x1+radius, y1+radius), (radius, radius),
                    180, 0, 90, color, thickness)
            cv2.ellipse(img, (x2-radius, y1+radius), (radius, radius),
                    270, 0, 90, color, thickness)
            cv2.ellipse(img, (x1+radius, y2-radius), (radius, radius),
                    90, 0, 90, color, thickness)
            cv2.ellipse(img, (x2-radius, y2-radius), (radius, radius),
                    0, 0, 90, color, thickness)
 
    def _draw_gesture_hud(self, canvas: np.ndarray, gesture: str):
        """Current gesture name badge top-right."""
        colors = {
            "SWIPE_LEFT" : (255, 200,  50),
            "SWIPE_RIGHT": (255, 200,  50),
            "OPEN_PALM"  : ( 60, 220,  60),
            "FIST"       : (100, 100, 220),
            "IDLE"       : ( 90,  90,  90),
        }
        color = colors.get(gesture, (90,90,90))
        label = gesture.replace("_", " ")
        (tw, th), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        x = self.W - tw - 30
        y = 40
        cv2.putText(canvas, label, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
 
    # ─────────────────────────────────────────
    #  GIF management
    # ─────────────────────────────────────────
 
    def _get_gif(self, idx: int) -> GifPlayer | None:
        if self._gifs[idx] is None:
            path = self.registry[idx].get("preview", "")
            self._gifs[idx] = GifPlayer(path)
        return self._gifs[idx] if self._gifs[idx]._ok else None
 
    def release(self):
        for g in self._gifs:
            if g:
                g.release()
 