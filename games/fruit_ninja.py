"""
fruit_ninja.py  –  Launcher-compatible wrapper
───────────────────────────────────────────────
Swipe-to-slice fruit game.
 
Asset layout (unchanged):
  assets/sound/slice.wav, bomb.wav, game_over.wav
  assets/images/fruit_ninja.png          (background)
  assets/images/apple.png … pineapple.png, bomb.png  (RGBA 160×160)
"""
 
import math
import time
import os
import random
from collections import deque
 
import cv2
import mediapipe as mp
import numpy as np
import pygame
 
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
 
if not pygame.mixer.get_init():
    pygame.mixer.init()
 
 
# ─────────────────────────────────────────────────────────────────────────────
#  Pure helpers  (stateless, identical to original)
# ─────────────────────────────────────────────────────────────────────────────
 
def _overlay(bg: np.ndarray, ov: np.ndarray, x: int, y: int) -> np.ndarray:
    h, w = ov.shape[:2]
    if x < 0 or y < 0 or x + w > bg.shape[1] or y + h > bg.shape[0]:
        return bg
    if ov.shape[2] == 4:
        alpha = ov[:, :, 3] / 255.0
        for c in range(3):
            bg[y:y+h, x:x+w, c] = (alpha * ov[:, :, c]
                                    + (1 - alpha) * bg[y:y+h, x:x+w, c])
    else:
        bg[y:y+h, x:x+w] = ov[:, :, :3]
    return bg
 
 
def _seg_dist(p1, p2, p3) -> float:
    px, py = p2[0]-p1[0], p2[1]-p1[1]
    norm = px*px + py*py
    if norm == 0:
        return math.hypot(p3[0]-p1[0], p3[1]-p1[1])
    u = max(0, min(1, ((p3[0]-p1[0])*px + (p3[1]-p1[1])*py) / norm))
    return math.hypot(p1[0]+u*px - p3[0], p1[1]+u*py - p3[1])
 
 
# ─────────────────────────────────────────────────────────────────────────────
#  Internal game objects  (logic unchanged, globals removed)
# ─────────────────────────────────────────────────────────────────────────────
 
class _JuiceParticle:
    def __init__(self, x, y, color):
        self.x, self.y  = x, y
        self.vx = random.uniform(-6, 6)
        self.vy = random.uniform(-8, -2)
        self.life  = random.randint(15, 25)
        self.color = color
 
    def update(self):
        self.x += self.vx; self.y += self.vy
        self.vy += 0.5;    self.life -= 1
 
    def draw(self, frame):
        if self.life > 0:
            cv2.circle(frame, (int(self.x), int(self.y)), 4, self.color, -1)
 
 
class _HandTracker:
    """Game-owned MediaPipe hands (index-finger tip only)."""
 
    def __init__(self):
        self._hands = mp.solutions.hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
 
    def get_tip(self, frame: np.ndarray, w: int, h: int):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self._hands.process(rgb)
        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0].landmark[8]
            raw_x, raw_y = int(lm.x * w), int(lm.y * h)

            if not hasattr(self, "_sx"):
                self._sx, self._sy = raw_x, raw_y

            alpha = 0.3
            self._sx = int(alpha * raw_x + (1 - alpha) * self._sx)
            self._sy = int(alpha * raw_y + (1 - alpha) * self._sy)

            return self._sx, self._sy
        return None
 
    def close(self):
        try: self._hands.close()
        except Exception: pass
 
 
class _SwipeDetector:
    def __init__(self):
        self.trail      = deque(maxlen=12)
        self.is_slicing = False
        self.last_slice_time = 0
 
    def update(self, pt):
        if pt:
            self.trail.appendleft(pt)
            self.is_slicing = (
                len(self.trail) >= 2 and
                math.hypot(self.trail[0][0]-self.trail[1][0],
                           self.trail[0][1]-self.trail[1][1]) > 15
            )
        else:
            self.trail.clear()
            self.is_slicing = False
 
    def check(self, fruit) -> bool:
        now = time.time()

        if (not self.is_slicing 
               or fruit.is_cut 
               or now - self.last_slice_time < 0.1):
            return False
        for i in range(1, len(self.trail)):
            if _seg_dist(self.trail[i-1], self.trail[i],
                         (fruit.x, fruit.y)) < fruit.radius:
                self.last_slice_time = time.time()
                return True
        return False
 
    def draw(self, frame):
        for i in range(1, len(self.trail)):
            t = int(max(1, 12 - i))
            cv2.line(frame, self.trail[i-1], self.trail[i], (255, 220, 100), t+4)
            cv2.line(frame, self.trail[i-1], self.trail[i], (255, 255, 255), t)
 
 
class _Fruit:
    TYPES  = ["apple","orange","watermelon","mango","banana","pineapple"]
    COLORS = {
        "apple":      (0,   0, 255),
        "orange":     (0, 165, 255),
        "watermelon": (0, 255,   0),
        "mango":      (0, 220, 255),
        "banana":     (0, 255, 255),
        "pineapple":  (0, 200, 200),
        "bomb":       (0,   0,   0),
    }
 
    def __init__(self, w: int, h: int, images: dict):
        GRAVITY = 0.6
        self.radius = 80
        self.x      = random.randint(100, w-100)
        self.y      = h + 100
        peak_y      = random.randint(150, 220)
        self.vy     = -math.sqrt(2 * GRAVITY * (self.y - peak_y))
        target_x    = w // 2 + random.randint(-150, 150)
        self.vx     = (target_x - self.x) / 30
        self.is_cut = False
        self.cut_dist = 0
        self.angle  = 0
        self.is_bomb = random.random() < 0.2
        self.type   = "bomb" if self.is_bomb else random.choice(self.TYPES)
        self.color  = self.COLORS[self.type]
        self.image  = images.get(self.type)
        self.has_image = self.image is not None
 
    def cut(self, p1, p2, snd_slice, snd_bomb):
        self.is_cut = True
        self.angle  = math.degrees(math.atan2(p2[1]-p1[1], p2[0]-p1[0]))
        if self.is_bomb:
            if snd_bomb: snd_bomb.play()
        else:
            if snd_slice:
                snd_slice.play()
 
    def update(self, w: int):
        self.x += self.vx; self.y += self.vy; self.vy += 0.6
        if self.is_cut:
            self.cut_dist += 8
 
    def draw(self, frame: np.ndarray):
        cx, cy = int(self.x), int(self.y)
        if self.has_image:
            if not self.is_cut:
                _overlay(frame, self.image, cx-80, cy-80)
            else:
                M    = cv2.getRotationMatrix2D((80, 80), self.angle, 1)
                rot  = cv2.warpAffine(self.image, M, (160, 160))
                d    = int(self.cut_dist)
                _overlay(frame, rot[:, :80],  cx-80-d, cy-80)
                _overlay(frame, rot[:, 80:],  cx+d,    cy-80)
        else:
            cv2.circle(frame, (cx, cy), self.radius, self.color, -1)
 
 
# ══════════════════════════════════════════════════════════════════════════════
#  GAME CLASS
# ══════════════════════════════════════════════════════════════════════════════
class FruitNinjaGame:
    """
    Launcher-compatible wrapper for Fruit Ninja CV.
 
    GAME OVER change
    ────────────────
    Original used cv2.waitKey(0) which blocks forever — fatal in a shared loop.
    Now game_over=True simply keeps rendering the GAME OVER overlay every frame.
    The launcher's fist gesture takes the player back to the menu, which calls
    stop() / reset() automatically.  Pressing 'r' in standalone still works.
    """
 
    NAME        = "Fruit Ninja"
    GENRE       = "Action"
    PREVIEW_GIF = "assets/previews/fruit_ninja.gif"
 
    def __init__(self, width: int = 640, height: int = 480):
        self.W, self.H = width, height
 
        # ── load fruit images once ────────────────────────────────────────────
        self._images = {}
        for name in _Fruit.TYPES + ["bomb"]:
            path = f"assets/images/{name}.png"
            if os.path.exists(path):
                img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                if img is not None:
                    self._images[name] = cv2.resize(img, (160, 160))
 
        # ── background ────────────────────────────────────────────────────────
        bg = cv2.imread("assets/images/fruit_ninja.png")
        self._bg = cv2.resize(bg, (self.W, self.H)) if bg is not None else None
 
        # ── sounds ─────────────────────────────────────────────────────────────
        self._snd_slice    = self._load_snd("assets/sound/slice.wav")
        self._snd_bomb     = self._load_snd("assets/sound/bomb.wav")
        self._snd_gameover = self._load_snd("assets/sound/game_over.wav")
 
        # ── game-owned hand tracker & swipe detector ──────────────────────────
        self._tracker = _HandTracker()
        self._swipe   = _SwipeDetector()
 
        # ── mutable state ─────────────────────────────────────────────────────
        self._reset_state()
 
    # ─────────────────────────────────────────
    #  Launcher API
    # ─────────────────────────────────────────
 
    def reset(self):
        self._swipe.trail.clear()
        self._swipe.is_slicing = False
        self._reset_state()
 
    def update(self, frame: np.ndarray, _landmarks) -> tuple[np.ndarray, dict]:
        h, w = self.H, self.W
        cam  = cv2.resize(frame, (w, h))
 
        # base canvas
        canvas = (cv2.resize(self._bg, (w, h)).copy()
                  if self._bg is not None else cam.copy())
 
        # ── GAME OVER – render overlay, keep returning every frame ────────────
        if self._game_over:
            cv2.putText(canvas, "GAME OVER", (120, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 4)
            cv2.putText(canvas, f"Score: {self._score}", (180, 260),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
            cv2.putText(canvas, "Press R to retry", (160, 310),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180,180,180), 1)
            return canvas, self.get_stats()
 
        # ── difficulty ramp ───────────────────────────────────────────────────
        self._frame_count += 1
        if self._frame_count % 100 == 0:
            self._max_fruits  = min(8, self._max_fruits + 1)
            self._spawn_delay = max(15, self._spawn_delay - 3)
 
        # ── combo timer ───────────────────────────────────────────────────────
        if self._combo_timer > 0:
            self._combo_timer -= 1
        else:
            self._combo = 0
 
        # ── hand tip + swipe ─────────────────────────────────────────────────
        tip = self._tracker.get_tip(cam.copy(), w, h)
        self._swipe.update(tip)
 
        # ── spawn fruits ──────────────────────────────────────────────────────
        self._spawn += 1
        if (self._spawn > self._spawn_delay
                and len(self._fruits) < self._max_fruits):
            for _ in range(random.randint(1, 3)):
                if len(self._fruits) < self._max_fruits:
                    self._fruits.append(_Fruit(w, h, self._images))
            self._spawn = 0
 
        # ── update & draw fruits ──────────────────────────────────────────────
        active = []
        for f in self._fruits:
            f.update(w)
 
            still_alive = f.y < h - 50 or f.vy < 0
            if still_alive:
                active.append(f)
            else:
                if not f.is_cut and not f.is_bomb:
                    self._lives -= 1
 
            if not f.is_cut and self._swipe.check(f):
                f.cut(self._swipe.trail[0], self._swipe.trail[1],
                      self._snd_slice, self._snd_bomb)
                for _ in range(25):
                    self._particles.append(_JuiceParticle(f.x, f.y, f.color))
                if not f.is_bomb:
                    self._combo              += 1
                    self._combo_timer         = 20
                    self._combo_display_timer = 25
                    self._score              += 10 * self._combo
                else:
                    self._exploding       = True
                    self._explosion_timer = 30
 
            f.draw(canvas)
 
        self._fruits = active
 
        # ── explosion flash ───────────────────────────────────────────────────
        if self._exploding:
            self._explosion_timer -= 1
            if self._explosion_timer % 6 < 3:
                canvas[:] = (0, 0, 180)
            if self._explosion_timer <= 0 and not self._gameover_played:
                self._game_over      = True
                self._gameover_played = True
                if self._snd_gameover: self._snd_gameover.play()
 
        # ── lives check ───────────────────────────────────────────────────────
        if self._lives <= 0 and not self._gameover_played:
            self._game_over      = True
            self._gameover_played = True
            if self._snd_gameover: self._snd_gameover.play()
 
        # ── particles ─────────────────────────────────────────────────────────
        for p in self._particles:
            p.update(); p.draw(canvas)
        self._particles = [p for p in self._particles if p.life > 0]
 
        # ── swipe trail ───────────────────────────────────────────────────────
        self._swipe.draw(canvas)
 
        # ── HUD ───────────────────────────────────────────────────────────────
        cv2.putText(canvas, f"Score: {self._score}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        cv2.putText(canvas, f"Lives: {self._lives}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
 
        if self._combo_display_timer > 0 and self._combo > 1:
            text = f"x{self._combo} COMBO!"
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)
            x, y = (w - tw) // 2, h // 2
            for i in range(6, 0, -1):
                cv2.putText(canvas, text, (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,255), 3+i)
            cv2.putText(canvas, text, (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 3)
            self._combo_display_timer -= 1
 
        return canvas, self.get_stats()
 
    def stop(self):
        """Return to launcher menu — nothing to release."""
        pass
 
    def get_stats(self) -> dict:
        return {
            "Score" : self._score,
            "Lives" : self._lives,
            "Combo" : self._combo,
            "Fruits": len(self._fruits),
        }
 
    def handle_key(self, key: int):
        """Forward from launcher: 'r' retries after game over."""
        if key == ord('r') and self._game_over:
            self.reset()
 
    def __del__(self):
        try: self._tracker.close()
        except Exception: pass
 
    # ─────────────────────────────────────────
    #  Internal helpers
    # ─────────────────────────────────────────
 
    def _reset_state(self):
        self._fruits:    list = []
        self._particles: list = []
        self._spawn        = 0
        self._frame_count  = 0
        self._max_fruits   = 3
        self._spawn_delay  = 20
        self._combo              = 0
        self._combo_timer        = 0
        self._combo_display_timer = 0
        self._score        = 0
        self._lives        = 3
        self._game_over    = False
        self._gameover_played = False
        self._exploding    = False
        self._explosion_timer = 0
 
    @staticmethod
    def _load_snd(path: str):
        try:    return pygame.mixer.Sound(path)
        except: return None
 
 
# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE
# ══════════════════════════════════════════════════════════════════════════════
def _run_standalone():
    game = FruitNinjaGame(640, 480)
    game.reset()
 
    cap = cv2.VideoCapture(0)
    cap.set(3, 640); cap.set(4, 480)
    cv2.namedWindow("Fruit Ninja CV", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Fruit Ninja CV", 640, 480)
 
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame  = cv2.flip(frame, 1)
        canvas, _ = game.update(frame, None)
        cv2.imshow("Fruit Ninja CV", canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27): break
        game.handle_key(key)
 
    game.stop()
    cap.release()
    cv2.destroyAllWindows()
 
 
if __name__ == "__main__":
    _run_standalone()
 