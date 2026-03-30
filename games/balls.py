"""
balls.py  –  Launcher-compatible wrapper
─────────────────────────────────────────
Multi-mode ball-catch game.
 
Asset layout (unchanged):
  assets/sound/green.wav, yellow.wav, slow.wav, powerup.wav, freeze.wav, bomb.wav
  assets/balls/green.png, yellow.png, red.png, blue.png, purple.png, white.png
  assets/balls/goku.png
  assets/balls/balls_bg.png
"""
 
import math
import os
import random
import time
 
import cv2
import mediapipe as mp
import numpy as np
import pygame
 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
 
if not pygame.mixer.get_init():
    pygame.mixer.init()
    pygame.mixer.set_num_channels(16)
 
# ─────────────────────────────────────────────────────────────────────────────
#  Module-level image loader (loads once, shared across resets)
# ─────────────────────────────────────────────────────────────────────────────
 
def _load_img(path: str, size: int = 130):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"[Balls] missing image: {path}")
        blank = np.zeros((size, size, 4), dtype=np.uint8)
        blank[:, :, 3] = 255
        return blank
    return cv2.resize(img, (size, size))
 
 
def _draw_image(frame: np.ndarray, img: np.ndarray, x: int, y: int):
    h, w = img.shape[:2]
    x1, y1 = int(x - w // 2), int(y - h // 2)
    x2, y2 = x1 + w, y1 + h
    if x1 < 0 or y1 < 0 or x2 > frame.shape[1] or y2 > frame.shape[0]:
        return
    if img.shape[2] == 4:
        alpha = img[:, :, 3] / 255.0
        for c in range(3):
            frame[y1:y2, x1:x2, c] = (
                alpha * img[:, :, c] + (1 - alpha) * frame[y1:y2, x1:x2, c]
            )
    else:
        frame[y1:y2, x1:x2] = img[:, :, :3]
 
 
# ─────────────────────────────────────────────────────────────────────────────
#  Internal game objects
# ─────────────────────────────────────────────────────────────────────────────
 
class _FloatingText:
    def __init__(self, x, y, text, color):
        self.x, self.y = x, y
        self.text = text
        self.color = color
        self.life = 30
 
    def update(self):
        self.y -= 1
        self.life -= 1
 
 
class _Ball:
    TYPES_BY_MODE = {
        "zen"      : ["green", "yellow"],
        "hardcore" : ["green", "yellow", "red", "red"],
        "classic"  : ["green", "yellow", "red", "blue", "purple", "white"],
        "time"     : ["green", "yellow", "red", "blue", "purple", "white"],
    }
 
    def __init__(self, mode: str, w: int, h: int):
        self.x = random.randint(100, w - 100)
        self.y = 0
        self.radius = 65
        base = random.randint(5, 8) + (4 if mode == "hardcore" else 0)
        self.speed = base
        self.type  = random.choice(self.TYPES_BY_MODE.get(mode, self.TYPES_BY_MODE["classic"]))
 
    def move(self):
        self.y += self.speed
 
 
# ══════════════════════════════════════════════════════════════════════════════
#  GAME CLASS
# ══════════════════════════════════════════════════════════════════════════════
class BallsGame:
    """
    Launcher-compatible wrapper for the multi-mode ball-catch game.
 
    Extra API: reset(mode='classic') lets the launcher pick the starting mode.
    Keyboard shortcuts 1-4 still work in standalone; in-launcher the launcher
    can call reset(mode=x) directly.
    """
 
    NAME        = "Ball Catch"
    GENRE       = "Reflex"
    PREVIEW_GIF = "assets/previews/balls.gif"
 
    MODES = ["classic", "time", "zen", "hardcore"]
 
    def __init__(self, width: int = 640, height: int = 480):
        self.W, self.H = width, height
 
        # ── load images once ──────────────────────────────────────────────────
        self._images = {
            "green"  : _load_img("assets/balls/green.png"),
            "yellow" : _load_img("assets/balls/yellow.png"),
            "red"    : _load_img("assets/balls/red.png"),
            "blue"   : _load_img("assets/balls/blue.png"),
            "purple" : _load_img("assets/balls/purple.png"),
            "white"  : _load_img("assets/balls/white.png"),
        }
        self._goku = _load_img("assets/balls/goku.png", size=150)
        bg = cv2.imread("assets/balls/balls_bg.png")
        if bg is None:
            bg = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        self._bg = cv2.resize(bg, (self.W, self.H))
 
        # ── sounds ─────────────────────────────────────────────────────────────
        self._sounds = {k: self._load_snd(p) for k, p in {
            "green"  : "assets/sound/green.wav",
            "yellow" : "assets/sound/yellow.wav",
            "slow"   : "assets/sound/slow.wav",
            "power"  : "assets/sound/powerup.wav",
            "freeze" : "assets/sound/freeze.wav",
            "bomb"   : "assets/sound/bomb.wav",
        }.items()}
 
        # ── game-owned hand tracker ───────────────────────────────────────────
        self._hands = mp.solutions.hands.Hands(
                    max_num_hands=1,
                    min_detection_confidence=0.7,
                    min_tracking_confidence=0.7
                    )
 
        # ── mutable state ─────────────────────────────────────────────────────
        self._mode = "classic"
        self._reset_state()
 
    # ─────────────────────────────────────────
    #  Launcher API
    # ─────────────────────────────────────────
 
    def reset(self, mode: str = "classic"):
        self._mode = mode if mode in self.MODES else "classic"
        self._reset_state()
 
    def update(self, frame: np.ndarray, _landmarks) -> tuple[np.ndarray, dict]:
        frame_small = cv2.resize(frame, (self.W, self.H))
        frame_rgb = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)
 
        # ── build canvas ──────────────────────────────────────────────────────
        canvas = self._bg.copy()
 
        result = self._hands.process(frame_rgb)
 
        # ── finger positions ──────────────────────────────────────────────────
        finger_pts = []
        if result.multi_hand_landmarks:
            for hand in result.multi_hand_landmarks:
                lm  = hand.landmark[8]
                raw_x = int(lm.x * self.W)
                raw_y = int(lm.y * self.H)

                # smooth movement
                alpha = 0.3
                self._smooth_x = int(alpha * raw_x + (1 - alpha) * self._smooth_x)      
                self._smooth_y = int(alpha * raw_y + (1 - alpha) * self._smooth_y)

                fx, fy = self._smooth_x, self._smooth_y

                finger_pts.append((fx, fy))

# optional glow (recommended)
                cv2.circle(canvas, (fx, fy), 40, (255,255,255), 2)

                _draw_image(canvas, self._goku, fx, fy)
 
        # ── spawn balls ───────────────────────────────────────────────────────
        spawn_delay = {"hardcore": 0.45, "zen": 0.9, "time": 0.7}.get(self._mode, 1.0)
        if not self._game_over and time.time() - self._spawn_time > spawn_delay:
            self._balls.append(_Ball(self._mode, self.W, self.H))
            if self._mode == "hardcore":
                self._balls.append(_Ball(self._mode, self.W, self.H))
            self._spawn_time = time.time()
 
        # ── update balls ──────────────────────────────────────────────────────
        for ball in self._balls[:]:
            if not self._freeze_active:
                if self._slow_active:
                    ball.y += ball.speed * 0.4
                else:
                    ball.move()
 
            _draw_image(canvas, self._images[ball.type], ball.x, ball.y)
 
            hit = (not self._game_over and
                   any(math.hypot(fx - ball.x, fy - ball.y) < (ball.radius + 20)
                       for fx, fy in finger_pts))
 
            if hit:
                self._handle_hit(ball)
                self._balls.remove(ball)
                continue
 
            if ball.y > self.H:
                self._balls.remove(ball)
 
        # ── power-up timers ───────────────────────────────────────────────────
        now = time.time()
        if self._slow_active   and now > self._slow_end:   self._slow_active   = False
        if self._double_active and now > self._double_end: self._double_active = False
        if self._freeze_active and now > self._freeze_end: self._freeze_active = False
        if now - self._combo_time > 2:
            self._combo = 0
 
        # ── time mode countdown ───────────────────────────────────────────────
        if self._mode == "time":
            remaining = max(0, int(60 - (now - self._game_start)))
            if remaining == 0:
                self._game_over = True
            cv2.putText(canvas, "Time :", (15, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 0, 0), 2)
            cv2.putText(canvas, str(remaining), (90, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 220, 255), 2)
 
        # ── screen shake ──────────────────────────────────────────────────────
        if self._shake > 0:
            dx = int(random.uniform(-self._shake, self._shake))
            dy = int(random.uniform(-self._shake, self._shake))
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            canvas = cv2.warpAffine(canvas, M, (self.W, self.H))
            self._shake *= 0.85
 
        # ── floating texts ────────────────────────────────────────────────────
        for ft in self._float_texts[:]:
            ft.update()
            cv2.putText(canvas, ft.text, (int(ft.x), int(ft.y)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, ft.color, 2)
            if ft.life <= 0:
                self._float_texts.remove(ft)
 
        # ── combo display ─────────────────────────────────────────────────────
        if self._combo > 1:
            elapsed = now - self._combo_display_time
            if elapsed < 1.2:
                text  = f"COMBO x{self._combo}"
                scale = 1.0 + 0.5 * (1 - elapsed)
                thick = int(2 + 2 * (1 - elapsed))
                color = (0,0,255) if self._combo >= 6 else (0,165,255) if self._combo >= 3 else (0,255,255)
                (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
                cv2.putText(canvas, text, ((self.W-tw)//2, int(self.H*0.25)),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, (255,255,255), thick+2)
                cv2.putText(canvas, text, ((self.W-tw)//2, int(self.H*0.25)),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)
 
        # ── power-up text ─────────────────────────────────────────────────────
        if self._power_text:
            elapsed = now - self._power_text_time
            if elapsed < 1.5:
                scale = 1.2 + 0.3 * (1 - elapsed)
                thick = int(2 + 2 * (1 - elapsed))
                (tw, _), _ = cv2.getTextSize(self._power_text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
                x = (self.W - tw) // 2
                y = int(self.H * 0.5)
                cv2.putText(canvas, self._power_text, (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thick+3)
                cv2.putText(canvas, self._power_text, (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, (0,255,255), thick)
            else:
                self._power_text = ""
 
        # ── HUD ───────────────────────────────────────────────────────────────
        self._draw_hud(canvas)
 
        if self._game_over:
            cv2.putText(canvas, "GAME OVER", (self.W//2-150, self.H//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0,0,255), 4)
 
        return canvas, self.get_stats()
 
    def stop(self):
        pass   # no looping audio to stop
 
    def get_stats(self) -> dict:
        return {
            "Score" : self._score,
            "Combo" : self._combo,
            "Lives" : self._lives,
            "Mode"  : self._mode.upper(),
        }
    def handle_key(self, key):
        if key == ord('1'):
            self.reset("classic")
        elif key == ord('2'):
            self.reset("time")
        elif key == ord('3'):
            self.reset("zen")
        elif key == ord('4'):
            self.reset("hardcore")
 
    def __del__(self):
        try: self._hands.close()
        except Exception: pass
 
    # ─────────────────────────────────────────
    #  Internal helpers
    # ─────────────────────────────────────────
 
    def _reset_state(self):
        self._score               = 0
        self._combo               = 0
        self._lives               = 3
        self._game_over           = False
        self._game_start          = time.time()
        self._spawn_time          = time.time()
        self._combo_time          = time.time()
        self._combo_display_time  = 0.0
        self._slow_active         = False; self._slow_end    = 0.0
        self._freeze_active       = False; self._freeze_end  = 0.0
        self._double_active       = False; self._double_end  = 0.0
        self._power_text          = ""
        self._power_text_time     = 0.0
        self._shake               = 0.0
        self._balls: list[_Ball]  = []
        self._float_texts: list   = []
        self._smooth_x = self.W // 2
        self._smooth_y = self.H // 2
 
    def _handle_hit(self, ball: _Ball):
        now = time.time()
        self._combo += 1
        self._combo_time         = now
        self._combo_display_time = now
 
        val = 0
        t   = ball.type
 
        if t == "green":
            val = 10 * (2 if self._double_active else 1)
            self._score += val
            self._play("green")
            self._float_texts.append(_FloatingText(ball.x, ball.y, f"+{val}", (0,255,0)))
 
        elif t == "yellow":
            val = 20 * (2 if self._double_active else 1)
            self._score += val
            self._play("yellow")
            self._float_texts.append(_FloatingText(ball.x, ball.y, f"+{val}", (0,255,255)))
 
        elif t == "red":
            self._play("bomb")
            self._shake = 25
            self._lives -= 1
            if self._lives <= 0:
                self._lives    = 0
                self._game_over = True
 
        elif t == "blue":
            self._slow_active = True; self._slow_end = time.time() + 5
            self._play("slow")
            self._power_text = "SLOW MOTION"; self._power_text_time = now
 
        elif t == "purple":
            self._double_active = True; self._double_end = time.time() + 5
            self._play("power")
            self._power_text = "DOUBLE POINTS"; self._power_text_time = now
 
        elif t == "white":
            self._freeze_active = True; self._freeze_end = time.time() + 3
            self._play("freeze")
            self._power_text = "FREEZE"; self._power_text_time = now
 
    def _play(self, key: str):
        snd = self._sounds.get(key)
        if snd: snd.play()
 
    def _draw_hud(self, canvas: np.ndarray):
        cv2.putText(canvas, "Score:", (15, 30),  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128,0,0), 2)
        cv2.putText(canvas, str(self._score), (90, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,220,255), 2)
        cv2.putText(canvas, "Combo:", (15, 55),  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128,0,0), 2)
        cv2.putText(canvas, str(self._combo), (90, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,220,255), 2)
        cv2.putText(canvas, "Mode:",  (15, 80),  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128,0,0), 2)
        cv2.putText(canvas, self._mode.upper(), (90, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,220,255), 2)
        if self._mode in ("classic", "hardcore"):
            cv2.putText(canvas, "Lives:", (15, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128,0,0), 2)
            cv2.putText(canvas, str(self._lives), (90, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,220,255), 2)
 
        modes = ["1:Classic", "2:Time", "3:Zen", "4:Hardcore"]
        mw = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] for t in modes)
        mx = self.W - mw - 10
        my = self.H - 10
        for text in reversed(modes):
            cv2.putText(canvas, text, (mx, my), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
            my -= 20
 
    @staticmethod
    def _load_snd(path: str):
        try:
            return pygame.mixer.Sound(path)
        except Exception as e:
            print(f"[Balls] sound not found: {path} – {e}")
            return None
 
 
# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE
# ══════════════════════════════════════════════════════════════════════════════
def _run_standalone():
    game = BallsGame(640, 480)
    game.reset("classic")
 
    cap = cv2.VideoCapture(0)
    cv2.namedWindow("Ball Catch", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Ball Catch", 640, 480)
 
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        canvas, stats = game.update(frame, None)
        cv2.imshow("Ball Catch", canvas)
 
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key == ord('1'): game.reset("classic")
        elif key == ord('2'): game.reset("time")
        elif key == ord('3'): game.reset("zen")
        elif key == ord('4'): game.reset("hardcore")
 
    game.stop()
    cap.release()
    cv2.destroyAllWindows()
 
 
if __name__ == "__main__":
    _run_standalone()