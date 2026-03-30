"""
puzzle.py  –  Launcher-compatible wrapper
──────────────────────────────────────────
Live AR puzzle game.
 
Asset layout (unchanged):
  assets/sound/pick.wav, drop.wav, celebration.wav
 
Keyboard shortcuts (standalone & launcher passthrough via handle_key):
  1 – 3×3 grid    2 – 4×4 grid    3 – 5×5 grid    Q/ESC – quit
 
Gesture flow (unchanged):
  IDLE    : two hands frame a region → pinch inside to capture & start
  PLAYING : pinch to drag/drop pieces, RETRY button (pinch) to restart
  WON     : confetti screen, launcher fist goes back to menu
"""
 
import math
import os
import random
import time
from collections import deque
 
import cv2
import mediapipe as mp
import numpy as np
import pygame
 
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
 
if not pygame.mixer.get_init():
    pygame.mixer.init(frequency=44100, buffer=256)
 
# ─────────────────────────────────────────────────────────────────────────────
#  State constants
# ─────────────────────────────────────────────────────────────────────────────
_IDLE    = 0
_PLAYING = 1
_WON     = 2
 
 
# ─────────────────────────────────────────────────────────────────────────────
#  Pure helpers  (stateless, identical to original)
# ─────────────────────────────────────────────────────────────────────────────
 
def _dist(p1, p2) -> float:
    return math.hypot(p2[0]-p1[0], p2[1]-p1[1])
 
 
def _get_center_grid(w: int, h: int, grid_size: int,
                     piece_w: int, piece_h: int) -> list:
    total_w = piece_w * grid_size
    total_h = piece_h * grid_size
    sx = w  // 2 - total_w // 2
    sy = h  // 2 - total_h // 2 + 40
    grid = []
    for i in range(grid_size * grid_size):
        col = i % grid_size
        row = i // grid_size
        grid.append((sx + col*piece_w, sy + row*piece_h))
    return grid
 
 
def _draw_piece(frame: np.ndarray, img: np.ndarray, dx: int, dy: int):
    h, w = img.shape[:2]
    if dx < 0 or dy < 0 or dx+w > frame.shape[1] or dy+h > frame.shape[0]:
        return
    frame[dy:dy+h, dx:dx+w] = img
 
 
def _is_inside(px, py, rect) -> bool:
    x, y, w, h = rect
    return x < px < x+w and y < py < y+h
 
 
def _get_pinch(hand_lm, w: int, h: int):
    pts    = [(int(lm.x*w), int(lm.y*h)) for lm in hand_lm.landmark]
    thumb  = pts[4]; index = pts[8]
    wrist  = pts[0]; middle = pts[9]
    hsize  = _dist(wrist, middle)
    ratio  = _dist(thumb, index) / hsize if hsize else 1
    return ratio < 0.30, ((thumb[0]+index[0])//2, (thumb[1]+index[1])//2)
 
 
def _create_confetti(w: int, h: int) -> list:
    return [{
        "x"    : random.randint(0, w),
        "y"    : random.randint(-h, 0),
        "vy"   : random.uniform(2, 6),
        "color": (random.randint(100,255), random.randint(100,255),
                  random.randint(100,255)),
    } for _ in range(80)]
 
 
# ══════════════════════════════════════════════════════════════════════════════
#  GAME CLASS
# ══════════════════════════════════════════════════════════════════════════════
class PuzzleGame:
    """
    Launcher-compatible wrapper for the Live AR Puzzle game.
 
    time.sleep() for FPS cap is removed — launcher controls frame rate.
    All globals converted to instance variables.
    handle_key(key) exposes grid-size switching (1/2/3).
    """
 
    NAME        = "Live Puzzle"
    GENRE       = "Puzzle"
    PREVIEW_GIF = "assets/previews/puzzle.gif"
 
    _ANIM_DURATION = 1.2
 
    def __init__(self, width: int = 640, height: int = 480):
        self.W, self.H = width, height
 
        # ── sounds ─────────────────────────────────────────────────────────────
        self._snd_pick = self._load_snd("assets/sound/pick.wav")
        self._snd_drop = self._load_snd("assets/sound/drop.wav")
        self._snd_win  = self._load_snd("assets/sound/celebration.wav")
 
        # ── game-owned hand tracker ───────────────────────────────────────────
        mp_hands          = mp.solutions.hands
        self._hands       = mp_hands.Hands(max_num_hands=2)
        self._mp_hands    = mp_hands
        self._mp_draw     = mp.solutions.drawing_utils
 
        # ── mutable state ─────────────────────────────────────────────────────
        self._grid_size   = 3
        self._reset_state()
 
    # ─────────────────────────────────────────
    #  Launcher API
    # ─────────────────────────────────────────
 
    def reset(self):
        self._reset_state()
 
    def update(self, frame: np.ndarray, _landmarks) -> tuple[np.ndarray, dict]:
        cam = cv2.resize(frame, (self.W, self.H))
        clean_frame = cam.copy()
        h, w = cam.shape[:2]
 
        # ── base canvas: frozen blur during PLAYING/WON, live cam in IDLE ────
        if self._state != _IDLE and self._blur_bg is not None:
            canvas = self._blur_bg.copy()
        else:
            canvas = cam.copy()
 
        # ── top UI bar ────────────────────────────────────────────────────────
        self._draw_top_ui(canvas, w)
 
        # ── hand tracking ────────────────────────────────────────────────────
        rgb     = cv2.cvtColor(cam, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)
 
        hands_data = []
        if results.multi_hand_landmarks:
            for lm in results.multi_hand_landmarks:
                pts    = [(int(l.x*w), int(l.y*h)) for l in lm.landmark]
                pinch, center = _get_pinch(lm, w, h)
                self._pinch_hist.append(pinch)
                stable = sum(self._pinch_hist) > len(self._pinch_hist) // 2
                hands_data.append({"index": pts[8], "pinch": stable, "center": center})
 
        # ══════════ STATE MACHINE ═════════════════════════════════════════════
 
        if self._state == _IDLE:
            self._update_idle(canvas, clean_frame, hands_data, w, h, results)
 
        elif self._state == _PLAYING:
            self._update_playing(canvas, hands_data, w, h)
 
        elif self._state == _WON:
            self._update_won(canvas, w, h)
 
        # ── cursor overlay ────────────────────────────────────────────────────
        self._draw_cursor(canvas, hands_data)
 
        return canvas, self.get_stats()
 
    def stop(self):
        """Called when returning to launcher menu."""
        self._state  = _IDLE
        self._pieces = []
        self._dragged = None
 
    def get_stats(self) -> dict:
        state_names = {_IDLE: "Framing", _PLAYING: "Playing", _WON: "Won!"}
        return {
            "State" : state_names.get(self._state, "–"),
            "Grid"  : f"{self._grid_size}×{self._grid_size}",
            "Moves" : self._moves,
            "Score" : max(0, 1000 - self._moves * 10),
        }
 
    def handle_key(self, key: int):
        """Forward keyboard presses from the launcher."""
        if key == ord('1'):
            self._grid_size = 3; self._go_idle()
        elif key == ord('2'):
            self._grid_size = 4; self._go_idle()
        elif key == ord('3'):
            self._grid_size = 5; self._go_idle()
 
    def __del__(self):
        try: self._hands.close()
        except Exception: pass
 
    # ─────────────────────────────────────────
    #  State update methods
    # ─────────────────────────────────────────
 
    def _update_idle(self, canvas, clean_frame, hands_data, w, h, results):
        # draw hand skeleton
        if results.multi_hand_landmarks:
            for lm in results.multi_hand_landmarks:
                self._mp_draw.draw_landmarks(
                    canvas, lm, self._mp_hands.HAND_CONNECTIONS,
                    self._mp_draw.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2),
                    self._mp_draw.DrawingSpec(color=(255,255,255), thickness=2),
                )
 
        if len(hands_data) >= 2:
            p1, p2 = hands_data[0]["index"], hands_data[1]["index"]
            xmin, xmax = min(p1[0],p2[0]), max(p1[0],p2[0])
            ymin, ymax = min(p1[1],p2[1]), max(p1[1],p2[1])
 
            if ymax > 120 and xmax-xmin > 80 and ymax-ymin > 80:
                cv2.rectangle(canvas, (xmin,ymin), (xmax,ymax), (0,255,0), 2)
                for hnd in hands_data:
                    if hnd["pinch"]:
                        cx, cy = hnd["center"]
                        if xmin < cx < xmax and ymin < cy < ymax:
                            roi = (xmin, ymin, xmax-xmin, ymax-ymin)
                            self._create_puzzle(clean_frame, roi)
                            self._state = _PLAYING
                            break
 
    def _update_playing(self, canvas, hands_data, w, h):
        # finish animation
        if self._is_animating:
            if time.time() - self._anim_start > self._ANIM_DURATION:
                self._is_animating = False
 
        pinch, px, py = False, 0, 0
        for hnd in hands_data:
            if hnd["pinch"]:
                pinch = True
                px, py = hnd["center"]
                break
 
        if not self._is_animating:
            if pinch:
                if self._dragged is None:
                    for p in self._pieces:
                        cx, cy = self._grid_cache[p["curr"]]
                        if cx < px < cx+p["w"] and cy < py < cy+p["h"]:
                            self._dragged = p
                            self._dragged["x"] = px - p["w"]//2
                            self._dragged["y"] = py - p["h"]//2
                            if self._snd_pick: self._snd_pick.play()
                            break
                else:
                    alpha = 0.6
                    self._dragged["x"] = int(alpha * (px - self._dragged["w"]//2) + (1-alpha) * self._dragged["x"])
                    self._dragged["y"] = int(alpha * (py - self._dragged["h"]//2) + (1-alpha) * self._dragged["y"])
            else:
                if self._dragged:
                    drop_x = self._dragged["x"] + self._dragged["w"]//2
                    drop_y = self._dragged["y"] + self._dragged["h"]//2
                    best, mind = self._dragged["curr"], 99999
                    for i, (cx, cy) in enumerate(self._grid_cache):
                        d = _dist((drop_x, drop_y),
                                  (cx+self._dragged["w"]//2, cy+self._dragged["h"]//2))
                        if d < mind and d < 120:
                            mind, best = d, i
 
                    if best != self._dragged["curr"]:
                        if self._snd_drop: self._snd_drop.play()
                        for p in self._pieces:
                            if p["curr"] == best:
                                p["curr"] = self._dragged["curr"]
                                break
                        self._dragged["curr"] = best
                        self._moves += 1
 
                    self._dragged = None
 
                    if self._check_win():
                        if self._snd_win: self._snd_win.play()
                        self._confetti  = _create_confetti(w, h)
                        self._final_time = int(time.time() - self._start_time)
                        self._state     = _WON
 
        # ── puzzle background darken ──────────────────────────────────────────
        if self._grid_cache and self._pieces:
            x0, y0 = self._grid_cache[0]
            pw, ph  = self._pieces[0]["w"], self._pieces[0]["h"]
            x1, y1  = self._grid_cache[-1]
            x1 += pw; y1 += ph
            roi  = canvas[y0:y1, x0:x1]
            dark = cv2.addWeighted(roi, 0.3, np.zeros_like(roi), 0.7, 0)
            canvas[y0:y1, x0:x1] = dark
 
        # ── draw non-dragged pieces ────────────────────────────────────────────
        for p in self._pieces:
            if p is self._dragged:
                continue
            if self._is_animating:
                t  = min((time.time()-self._anim_start) / self._ANIM_DURATION, 1)
                t  = 1 - (1-t)**3
                dx = int(p["sx"] + (p["tx"]-p["sx"]) * t)
                dy = int(p["sy"] + (p["ty"]-p["sy"]) * t)
            else:
                dx, dy = self._grid_cache[p["curr"]]
            _draw_piece(canvas, p["img"], dx, dy)
 
        # ── grid overlay ──────────────────────────────────────────────────────
        self._draw_grid_ui(canvas)
 
        # ── dragged piece on top ───────────────────────────────────────────────
        if self._dragged:
            _draw_piece(canvas, self._dragged["img"],
                        self._dragged["x"], self._dragged["y"])
 
        # ── timer ─────────────────────────────────────────────────────────────
        elapsed = time.time() - self._start_time
        self._draw_timer(canvas, w, elapsed)
 
        # ── RETRY button ──────────────────────────────────────────────────────
        btn = self._draw_retry_btn(canvas)
        for hnd in hands_data:
            if hnd["pinch"] and _is_inside(hnd["center"][0], hnd["center"][1], btn):
                self._go_idle()
                break
 
        # ── hand skeleton ─────────────────────────────────────────────────────
        # (drawn via cursor, not full skeleton in playing state – matches original)
 
    def _update_won(self, canvas, w, h):
        for p in self._confetti:
            p["y"] += p["vy"]
            if p["y"] > h: p["y"] = random.randint(-50, 0)
            cv2.circle(canvas, (int(p["x"]), int(p["y"])), 4, p["color"], -1)
 
        text = "WOOHOO!"
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
        cv2.putText(canvas, text, (w//2-tw//2, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,120), 3)
 
        t2 = f"Time: {self._final_time}s   Moves: {self._moves}"
        (tw2, _), _ = cv2.getTextSize(t2, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.putText(canvas, t2, (w//2-tw2//2, h//2+40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
 
    # ─────────────────────────────────────────
    #  Puzzle creation
    # ─────────────────────────────────────────
 
    def _create_puzzle(self, frame: np.ndarray, rect: tuple):
        x, y, rw, rh = rect
        clean = frame[y:y+rh, x:x+rw].copy()
 
        # freeze blurred background
        small = cv2.resize(frame, (self.W//2, self.H//2))
        blur  = cv2.GaussianBlur(small, (25, 25), 0)
        self._blur_bg = cv2.resize(blur, (self.W, self.H))
 
        gs = self._grid_size
        pw, ph = rw // gs, rh // gs
 
        self._pieces.clear()
        for r in range(gs):
            for c in range(gs):
                idx  = r*gs + c
                crop = clean[r*ph:(r+1)*ph, c*pw:(c+1)*pw].copy()
                self._pieces.append({
                    "img": crop, "orig": idx, "curr": idx,
                    "w": pw, "h": ph, "x": 0, "y": 0,
                    "sx": 0, "sy": 0, "tx": 0, "ty": 0,
                })
 
        order = list(range(len(self._pieces)))
        random.shuffle(order)
        for i, p in enumerate(self._pieces):
            p["curr"] = order[i]
 
        self._grid_cache = _get_center_grid(self.W, self.H, gs, pw, ph)
 
        for p in self._pieces:
            p["sx"] = random.randint(0, 400)
            p["sy"] = random.randint(0, 300)
            p["tx"], p["ty"] = self._grid_cache[p["curr"]]
 
        self._is_animating = True
        self._anim_start   = time.time()
        self._start_time   = time.time()
        self._moves        = 0
 
    def _check_win(self) -> bool:
        return all(p["orig"] == p["curr"] for p in self._pieces)
 
    # ─────────────────────────────────────────
    #  Draw helpers
    # ─────────────────────────────────────────
 
    def _draw_top_ui(self, frame: np.ndarray, w: int):
        overlay = frame.copy()
        cv2.rectangle(overlay, (0,0), (w,120), (0,0,0), -1)
        frame[:] = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)
 
        title = "LIVE PUZZLE"
        (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.putText(frame, title, (w//2-tw//2, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,120), 2)
 
        sub = "Frame it to Snap. Pinch & Drag to Swap."
        (tw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(frame, sub, (w//2-tw//2, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
 
        hint = f"1-3: Difficulty ({self._grid_size}x{self._grid_size})"
        (tw, _), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.putText(frame, hint, (w//2-tw//2, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
 
    def _draw_grid_ui(self, frame: np.ndarray):
        if not self._grid_cache or not self._pieces:
            return
        x0, y0 = self._grid_cache[0]
        pw, ph  = self._pieces[0]["w"], self._pieces[0]["h"]
        x1, y1  = self._grid_cache[-1]
        x1 += pw; y1 += ph
        cv2.rectangle(frame, (x0,y0), (x1,y1), (255,255,255), 4)
        cv2.rectangle(frame, (x0,y0), (x1,y1), (200,200,200), 2)
        gs = self._grid_size
        for i in range(1, gs):
            cv2.line(frame, (x0+i*pw, y0), (x0+i*pw, y1), (255,255,255), 1)
            cv2.line(frame, (x0, y0+i*ph), (x1, y0+i*ph), (255,255,255), 1)
 
    @staticmethod
    def _draw_timer(frame: np.ndarray, w: int, elapsed: float):
        text = f"{int(elapsed)}s"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        bw, bh = tw+30, th+15
        x = w//2 - bw//2; y = 130
        cv2.rectangle(frame, (x,y), (x+bw,y+bh), (40,40,40), -1)
        cv2.rectangle(frame, (x,y), (x+bw,y+bh), (0,255,120), 1)
        cv2.putText(frame, text, (x+15, y+bh-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
 
    @staticmethod
    def _draw_retry_btn(frame: np.ndarray) -> tuple:
        bw, bh = 100, 40
        x = 20; y = frame.shape[0] - bh - 20
        cv2.rectangle(frame, (x,y), (x+bw,y+bh), (30,30,30), -1)
        cv2.rectangle(frame, (x,y), (x+bw,y+bh), (255,255,255), 2)
        cv2.putText(frame, "RETRY", (x+15, y+27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        return (x, y, bw, bh)
 
    @staticmethod
    def _draw_cursor(frame: np.ndarray, hands_data: list):
        for hnd in hands_data:
            x, y = hnd["index"]
            if hnd["pinch"]:
                cv2.circle(frame, (x,y), 10, (0,255,0), -1)
            else:
                cv2.circle(frame, (x,y), 12, (0,255,0), 2)
 
    # ─────────────────────────────────────────
    #  Internal state helpers
    # ─────────────────────────────────────────
 
    def _reset_state(self):
        self._state        = _IDLE
        self._pieces: list = []
        self._dragged      = None
        self._grid_cache: list = []
        self._moves        = 0
        self._start_time   = 0.0
        self._final_time   = 0
        self._blur_bg      = None
        self._is_animating = False
        self._anim_start   = 0.0
        self._confetti: list = []
        self._pinch_hist   = deque(maxlen=8)
        self._roi_rect     = None
 
    def _go_idle(self):
        """Return to IDLE state cleanly."""
        self._state   = _IDLE
        self._pieces  = []
        self._dragged = None
        self._grid_cache = []
        self._blur_bg = None
        self._pinch_hist.clear()
 
    @staticmethod
    def _load_snd(path: str):
        try:    return pygame.mixer.Sound(path)
        except: return None
 
 
# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE
# ══════════════════════════════════════════════════════════════════════════════
def _run_standalone():
    game = PuzzleGame(640, 480)
    game.reset()
 
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
 
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame  = cv2.flip(frame, 1)
        canvas, _ = game.update(frame, None)
        cv2.imshow("AR Puzzle", canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27): break
        game.handle_key(key)
 
    game.stop()
    cap.release()
    cv2.destroyAllWindows()
 
 
if __name__ == "__main__":
    _run_standalone()