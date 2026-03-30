"""
air_pistol.py  Launcher-compatible wrapper
──────────────────────────────────────────────
Gesture bird-shooter game.
 
Asset layout (unchanged from original):
  assets/sound/shoot.wav, hit.wav, reload.wav, celebration.wav
  assets/images/background.png
  assets/images/bird1.png … bird4.png   (RGBA 90×90)
  highscore_bird.txt                    (auto-created)
"""
 
import math
import os
import random
import time
 
import cv2
import mediapipe as mp
import numpy as np
import pygame
from collections import deque
 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
 
if not pygame.mixer.get_init():
    pygame.mixer.pre_init(44100, -16, 2, 128)
    pygame.mixer.init()
 
# ── asset paths ───────────────────────────────────────────────────────────────
_BIRD_SCORES  = [5, 10, 15, 20]
_SPAWN_WEIGHTS = [60, 25, 10, 5]
_HS_FILE      = "highscore_bird.txt"
 
 
# ─────────────────────────────────────────────────────────────────────────────
#  Helper classes  (identical logic to original, just organised)
# ─────────────────────────────────────────────────────────────────────────────
 
def _dist(p1, p2) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])
 
 
class _BloodEffect:
    def __init__(self):
        self.particles = []
 
    def spawn(self, x, y):
        for _ in range(40):
            self.particles.append(
                [x, y, random.uniform(-8, 8), random.uniform(-8, 8),
                 random.randint(15, 25)]
            )
 
    def update(self, frame):
        alive = []
        for x, y, vx, vy, life in self.particles:
            x += vx; y += vy; life -= 1
            if life > 0:
                cv2.circle(frame, (int(x), int(y)), 2, (0, 0, 255), -1)
                alive.append([x, y, vx, vy, life])
        self.particles = alive
 
 
class _ConfettiEffect:
    def __init__(self):
        self.particles = []
 
    def spawn(self, w, h, count=150):
        for _ in range(count):
            self.particles.append([
                random.randint(0, w), random.randint(0, h // 2),
                random.uniform(-3, 3), random.uniform(1, 5),
                random.randint(30, 60),
                random.choice([(255,0,0),(0,255,0),(0,0,255),
                               (255,255,0),(255,0,255),(0,255,255)])
            ])
 
    def update(self, frame):
        alive = []
        for x, y, vx, vy, life, color in self.particles:
            x += vx; y += vy; life -= 1
            if life > 0:
                cv2.circle(frame, (int(x), int(y)), 3, color, -1)
                alive.append([x, y, vx, vy, life, color])
        self.particles = alive
 
 
class _PistolTracker:
    """Owns its own MediaPipe hands instance (game-specific gestures)."""
 
    def __init__(self):
        self._hands = mp.solutions.hands.Hands(max_num_hands=1)
        self.prev_pinch   = False
        self.last_reload  = 0.0
        self.pinch_history = deque(maxlen=4)
 
    def analyze(self, frame_rgb, w, h):
        res = self._hands.process(frame_rgb)
        if not res.multi_hand_landmarks:
            self.prev_pinch = False
            return False, False, False, None
 
        lm  = res.multi_hand_landmarks[0].landmark
        pts = [(int(p.x * w), int(p.y * h)) for p in lm]
 
        pinch = _dist(pts[4], pts[8]) < 35
        self.pinch_history.append(pinch)
        stable = sum(self.pinch_history) >= 3
 
        fired = stable and not self.prev_pinch
        self.prev_pinch = stable
 
        reload_gesture = (
            _dist(pts[0], pts[8])  > _dist(pts[0], pts[6])  and
            _dist(pts[0], pts[12]) > _dist(pts[0], pts[10]) and
            _dist(pts[0], pts[16]) > _dist(pts[0], pts[14]) and
            _dist(pts[0], pts[20]) > _dist(pts[0], pts[18])
        )
        return stable, fired, reload_gesture, pts[8]
 
    def close(self):
        try:
            self._hands.close()
        except Exception:
            pass
 
 
class _Eagle:
    def __init__(self, w, h, bird_images):
        self.w, self.h = w, h
        self.radius = 40
        self.x = random.randint(50, w - 50)
        self.y = random.randint(50, h - 50)
        angle = random.uniform(0, 2 * math.pi)
        speed = random.uniform(3, 6)
        self.vx = math.cos(angle) * speed
        self.vy = math.sin(angle) * speed
        self.type  = random.choices([0, 1, 2, 3], weights=_SPAWN_WEIGHTS)[0]
        self.img   = bird_images[self.type]
        self.score = _BIRD_SCORES[self.type]
 
    def update(self):
        self.x += self.vx; self.y += self.vy
        if self.x < 50 or self.x > self.w - 50: self.vx *= -1
        if self.y < 50 or self.y > self.h - 50: self.vy *= -1
 
    def draw(self, frame):
        if self.img is None:
            cv2.circle(frame, (int(self.x), int(self.y)), 40, (0, 0, 0), -1)
            return
        img = self.img.copy()
        ih, iw = img.shape[:2]
        x1, y1 = int(self.x - iw // 2), int(self.y - ih // 2)
        x2, y2 = x1 + iw, y1 + ih
        if x1 < 0 or y1 < 0 or x2 > frame.shape[1] or y2 > frame.shape[0]:
            return
        roi = frame[y1:y2, x1:x2]
        if img.shape[2] == 4:
            alpha = img[:, :, 3] / 255.0
            alpha = np.stack([alpha] * 3, axis=2)
            frame[y1:y2, x1:x2] = (img[:, :, :3] * alpha + roi * (1 - alpha)).astype(np.uint8)
        else:
            frame[y1:y2, x1:x2] = img
 
 
# ─────────────────────────────────────────────────────────────────────────────
#  UI helpers (stateless)
# ─────────────────────────────────────────────────────────────────────────────
 
def _draw_crosshair(frame, cx, cy, firing):
    gap, length, thickness = (20 if firing else 12), 10, 2
    color = (0, 255, 0)
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        cv2.line(frame, (cx-gap+dx, cy+dy), (cx-gap-length+dx, cy+dy), (0,0,0), thickness+2)
        cv2.line(frame, (cx+gap+dx, cy+dy), (cx+gap+length+dx, cy+dy), (0,0,0), thickness+2)
        cv2.line(frame, (cx+dx, cy-gap+dy), (cx+dx, cy-gap-length+dy), (0,0,0), thickness+2)
        cv2.line(frame, (cx+dx, cy+gap+dy), (cx+dx, cy+gap+length+dy), (0,0,0), thickness+2)
    cv2.line(frame, (cx-gap, cy), (cx-gap-length, cy), color, thickness)
    cv2.line(frame, (cx+gap, cy), (cx+gap+length, cy), color, thickness)
    cv2.line(frame, (cx, cy-gap), (cx, cy-gap-length), color, thickness)
    cv2.line(frame, (cx, cy+gap), (cx, cy+gap+length), color, thickness)
 
 
def _draw_ammo(frame, ammo, w, h):
    max_ammo, bar_w = 10, 200
    filled = int((ammo / max_ammo) * bar_w)
    x, y = 20, h - 40
    cv2.rectangle(frame, (x, y), (x+bar_w, y+20), (50, 50, 50), -1)
    color = (0, 255, 0) if ammo > 3 else (0, 0, 255)
    cv2.rectangle(frame, (x, y), (x+filled, y+20), color, -1)
    cv2.rectangle(frame, (x, y), (x+bar_w, y+20), (255, 255, 255), 2)
    cv2.putText(frame, "AMMO", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
 
 
# ══════════════════════════════════════════════════════════════════════════════
#  GAME CLASS
# ══════════════════════════════════════════════════════════════════════════════
class AirPistolGame:
    """
    Launcher-compatible wrapper for the gesture bird-shooter.
 
    Launcher contract: __init__, reset, update(frame, landmarks), stop, get_stats
    """
 
    NAME        = "Air Pistol"
    GENRE       = "Shooter"
    PREVIEW_GIF = "assets/previews/air_pistol.gif"
 
    def __init__(self, width: int = 640, height: int = 480):
        self.W, self.H = width, height
 
        # ── load assets once ─────────────────────────────────────────────────
        self._bg = self._load_bg()
        self._bird_images = self._load_birds()
 
        # ── audio ─────────────────────────────────────────────────────────────
        self._ch_shoot       = pygame.mixer.Channel(4)
        self._ch_hit         = pygame.mixer.Channel(5)
        self._ch_reload      = pygame.mixer.Channel(6)
        self._ch_celebration = pygame.mixer.Channel(7)
        # Channels 0-3 reserved for anime_postures; use 4-7 here.
 
        self._snd_shoot       = self._load_snd("assets/sound/shoot.wav")
        self._snd_hit         = self._load_snd("assets/sound/hit.wav")
        self._snd_reload      = self._load_snd("assets/sound/reload.wav")
        self._snd_celebration = self._load_snd("assets/sound/celebration.wav")
 
        # ── game-owned hand tracker ───────────────────────────────────────────
        self._tracker = _PistolTracker()
 
        # ── highscore (persisted) ─────────────────────────────────────────────
        self._highscore = self._read_hs()
 
        # ── mutable state ─────────────────────────────────────────────────────
        self._reset_state()
 
    # ─────────────────────────────────────────
    #  Launcher API
    # ─────────────────────────────────────────
 
    def reset(self):
        self._reset_state()
 
    def update(self, frame: np.ndarray, _landmarks) -> tuple[np.ndarray, dict]:
        """
        frame    – shared webcam frame (BGR, flipped). Used for hand detection.
        landmarks – launcher nav landmarks, IGNORED (game owns its tracker).
        """
        w, h = self.W, self.H
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
 
        # ── render base ───────────────────────────────────────────────────────
        canvas = self._bg.copy()
 
        # ── slow-mo: frame skip counter instead of time.sleep() ──────────────
        if self._slowmo > 0:
            self._slowmo -= 1
            if self._slowmo % 3 != 0:           # render every 3rd frame only
                self._last_canvas = canvas
                return canvas, self.get_stats()
 
        # ── update & draw birds ───────────────────────────────────────────────
        for e in self._eagles:
            e.update()
            e.draw(canvas)
 
        # ── hand tracking ──────────────────────────────────────────────────────
        pinch, fired, reload_gesture, cross = self._tracker.analyze(frame_rgb, w, h)
 
        if cross is not None:
            if not self._hand_detected:
                self._sx, self._sy = cross
                self._hand_detected = True
            self._sx = int(self._sx + (cross[0] - self._sx) * 0.2)
            self._sy = int(self._sy + (cross[1] - self._sy) * 0.2)
        else:
            self._hand_detected = False
            self._sx, self._sy = w // 2, h // 2
 
        cx, cy = self._sx, self._sy
 
        # ── reload ─────────────────────────────────────────────────────────────
        if (reload_gesture and self._ammo < 10
                and time.time() - self._tracker.last_reload > 1.0):
            self._ammo = 10
            self._tracker.last_reload = time.time()
            if self._snd_reload: self._ch_reload.play(self._snd_reload)
 
        # ── shoot ──────────────────────────────────────────────────────────────
        if fired and self._ammo > 0:
            self._ammo -= 1
            if self._snd_shoot: self._ch_shoot.play(self._snd_shoot)
            for e in self._eagles:
                if _dist((cx, cy), (e.x, e.y)) < e.radius:
                    if self._snd_hit: self._ch_hit.play(self._snd_hit)
                    self._blood.spawn(e.x, e.y)
                    self._score += e.score
                    self._hit_texts.append([e.x, e.y, f"+{e.score}", 20])
                    if e.score == 20:
                        self._slowmo = 8
                        self._shake  = 8
                    self._eagles.remove(e)
                    self._eagles.append(_Eagle(w, h, self._bird_images))
                    break
 
        # ── highscore ──────────────────────────────────────────────────────────
        if self._score > self._highscore:
            self._highscore = self._score
            self._save_hs()
            if not self._celebrated:
                self._celebrated = True
                if self._snd_celebration:
                    self._ch_celebration.play(self._snd_celebration)
                self._confetti.spawn(w, h, count=200)
 
        # ── shake offset ───────────────────────────────────────────────────────
        ox = oy = 0
        if self._shake > 0:
            ox = random.randint(-15, 15)
            oy = random.randint(-15, 15)
            self._shake -= 1
 
        # ── UI ─────────────────────────────────────────────────────────────────
        cv2.putText(canvas, str(self._score),
                    (w//2 - 40, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255,255,255), 3)
        cv2.putText(canvas, f"BEST: {self._highscore}",
                    (w//2 - 80, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180,180,180), 2)
        _draw_ammo(canvas, self._ammo, w, h)
        _draw_crosshair(canvas, cx + ox, cy + oy, fired)
 
        # ── floating hit texts ────────────────────────────────────────────────
        for ht in self._hit_texts:
            ht[1] -= 2; ht[3] -= 1
            cv2.putText(canvas, ht[2], (int(ht[0]), int(ht[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        self._hit_texts = [h for h in self._hit_texts if h[3] > 0]
 
        self._blood.update(canvas)
        self._confetti.update(canvas)
 
        if self._ammo <= 2:
            cv2.putText(canvas, "LOW AMMO!", (w//2 - 80, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        if self._ammo == 0 and int(time.time() * 2) % 2 == 0:
            cv2.putText(canvas, "RELOAD!", (w//2 - 80, h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
 
        # ── apply screen shake ────────────────────────────────────────────────
        if ox != 0 or oy != 0:
    # 🔥 safe shake using translation matrix (no glitches)
            M = np.float32([[1, 0, ox], [0, 1, oy]])
            canvas = cv2.warpAffine(canvas, M, (w, h), borderMode=cv2.BORDER_REFLECT)
 
        self._last_canvas = canvas
        return canvas, self.get_stats()
 
    def stop(self):
        """Return to launcher menu."""
        self._ch_shoot.stop()
        self._ch_hit.stop()
        self._ch_reload.stop()
        self._ch_celebration.stop()
 
    def get_stats(self) -> dict:
        return {
            "Score"    : self._score,
            "Best"     : self._highscore,
            "Ammo"     : self._ammo,
            "Birds"    : len(self._eagles),
        }
 
    def __del__(self):
        try: self._tracker.close()
        except Exception: pass
 
    # ─────────────────────────────────────────
    #  Internal helpers
    # ─────────────────────────────────────────
 
    def _reset_state(self):
        self._score         = 0
        self._ammo          = 10
        self._highscore     = self._read_hs() if hasattr(self, '_highscore') else 0
        self._celebrated    = False
        self._slowmo        = 0
        self._shake         = 0
        self._sx, self._sy  = self.W // 2, self.H // 2
        self._hand_detected = False
        self._hit_texts     = []
        self._blood         = _BloodEffect()
        self._confetti      = _ConfettiEffect()
        self._eagles        = [_Eagle(self.W, self.H, self._bird_images)
                                for _ in range(8)]
        self._last_canvas   = np.zeros((self.H, self.W, 3), dtype=np.uint8)
 
    def _load_bg(self) -> np.ndarray:
        img = cv2.imread("assets/images/background.png")
        if img is None:
            img = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        return cv2.resize(img, (self.W, self.H))
 
    @staticmethod
    def _load_birds() -> list:
        imgs = []
        for i in range(1, 5):
            img = cv2.imread(f"assets/images/bird{i}.png", cv2.IMREAD_UNCHANGED)
            if img is not None:
                img = cv2.resize(img, (90, 90))
            imgs.append(img)
        return imgs
 
    @staticmethod
    def _load_snd(path):
        try:
            return pygame.mixer.Sound(path)
        except Exception as e:
            print(f"[AirPistol] sound not found: {path} – {e}")
            return None
 
    @staticmethod
    def _read_hs() -> int:
        try:
            with open(_HS_FILE) as f:
                return int(f.read().strip())
        except Exception:
            return 0
 
    def _save_hs(self):
        try:
            with open(_HS_FILE, "w") as f:
                f.write(str(self._highscore))
        except Exception:
            pass
 
 
# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE
# ══════════════════════════════════════════════════════════════════════════════
def _run_standalone():
    game = AirPistolGame(640, 480)
    game.reset()
 
    cap = cv2.VideoCapture(0)
    cap.set(3, 640); cap.set(4, 480)
 
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        canvas, stats = game.update(frame, None)
        cv2.imshow("Gesture Bird Shooter", canvas)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
 
    game.stop()
    cap.release()
    cv2.destroyAllWindows()
 
 
if __name__ == "__main__":
    _run_standalone()