"""
drumset.py  –  Launcher-compatible wrapper
──────────────────────────────────────────
Virtual drum kit with recording & playback.
 
Asset layout (unchanged):
  assets/sound/snare.wav, kick.wav, hihat.wav, crash.wav, clap.wav, tom.wav, ride.wav
  assets/images/bg.png
  assets/images/snare.png, kick.png, hihat.png, crash.png, ride.png, tom.png, clap.png
 
Keyboard shortcuts (standalone & launcher passthrough):
  R – start recording   S – stop recording   P – play back
"""
 
import os
import time
from collections import deque
 
import cv2
import mediapipe as mp
import numpy as np
import pygame
 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
 
if not pygame.mixer.get_init():
    pygame.mixer.init(buffer=256)
 
# ─────────────────────────────────────────────────────────────────────────────
#  Pad layout  (positions tuned for 640×480)
# ─────────────────────────────────────────────────────────────────────────────
_PADS = [
    {"name": "SNARE", "sound": "snare", "pos": (320, 300), "size": 160},
    {"name": "HIHAT", "sound": "hihat", "pos": (320, 150), "size": 140},
    {"name": "CRASH", "sound": "crash", "pos": (480, 210), "size": 140},
    {"name": "RIDE",  "sound": "ride",  "pos": (480, 360), "size": 140},
    {"name": "TOM",   "sound": "tom",   "pos": (320, 430), "size": 140},
    {"name": "CLAP",  "sound": "clap",  "pos": (160, 360), "size": 140},
    {"name": "KICK",  "sound": "kick",  "pos": (160, 210), "size": 140},
]
 
 
# ─────────────────────────────────────────────────────────────────────────────
#  Image helpers  (identical to original)
# ─────────────────────────────────────────────────────────────────────────────
 
def _load_png(path: str, size: tuple) -> np.ndarray | None:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"[Drumset] missing: {path}")
        return None
    return cv2.resize(img, size)
 
 
def _overlay_png(frame: np.ndarray, img: np.ndarray, x: int, y: int):
    h, w   = img.shape[:2]
    fh, fw = frame.shape[:2]
    if x < 0:      img = img[:, -x:];    w = img.shape[1]; x = 0
    if y < 0:      img = img[-y:, :];    h = img.shape[0]; y = 0
    if x+w > fw:   img = img[:, :fw-x];  w = img.shape[1]
    if y+h > fh:   img = img[:fh-y, :];  h = img.shape[0]
    if img.shape[2] == 4:
        alpha = img[:, :, 3] / 255.0
        for c in range(3):
            frame[y:y+h, x:x+w, c] = (
                alpha * img[:, :, c] + (1 - alpha) * frame[y:y+h, x:x+w, c]
            )
 
 
def _draw_shadow(frame: np.ndarray, img: np.ndarray,
                 cx: int, cy: int, size: int, press: float):
    if img.shape[2] != 4:
        return
    img_r = cv2.resize(img, (size, size))
    alpha = img_r[:, :, 3].copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    alpha = cv2.dilate(alpha, kernel)
    alpha = cv2.GaussianBlur(alpha, (15, 15), 0)
    x = int(cx - size // 2)
    y = int(cy - size // 2)
    fh, fw = frame.shape[:2]
    if x < 0 or y < 0 or x + size > fw or y + size > fh:
        return
    for c in range(3):
        frame[y:y+size, x:x+size, c] = (
            frame[y:y+size, x:x+size, c] * (1 - alpha / 255 * 0.4)
        )
 
 
# ══════════════════════════════════════════════════════════════════════════════
#  GAME CLASS
# ══════════════════════════════════════════════════════════════════════════════
class DrumsetGame:
    """
    Launcher-compatible wrapper for the virtual drum kit.
 
    No score / game-over concept – runs as a continuous instrument.
    Stats report total hits and last pad hit.
 
    Keyboard passthrough (launcher should forward key presses):
      R – record   S – stop   P – play
    """
 
    NAME        = "Drum Kit"
    GENRE       = "Music"
    PREVIEW_GIF = "assets/previews/drumset.gif"
 
    def __init__(self, width: int = 640, height: int = 480):
        self.W, self.H = width, height
 
        # ── background ────────────────────────────────────────────────────────
        bg = cv2.imread("assets/images/bg.png")
        if bg is None:
            bg = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        self._bg = cv2.resize(bg, (self.W, self.H))
 
        # ── pad images ────────────────────────────────────────────────────────
        self._pad_imgs = {
            "snare": _load_png("assets/images/snare.png", (100, 100)),
            "kick" : _load_png("assets/images/kick.png",  (120, 120)),
            "hihat": _load_png("assets/images/hihat.png", (100, 100)),
            "crash": _load_png("assets/images/crash.png", (110, 110)),
            "ride" : _load_png("assets/images/ride.png",  (100, 100)),
            "tom"  : _load_png("assets/images/tom.png",   (110, 110)),
            "clap" : _load_png("assets/images/clap.png",  (100, 100)),
        }
 
        # ── sounds ─────────────────────────────────────────────────────────────
        self._sounds = {}
        for name in ("snare","kick","hihat","crash","clap","tom","ride"):
            snd = self._load_snd(f"assets/sound/{name}.wav")
            if snd: snd.set_volume(0.7)
            self._sounds[name] = snd
 
        # ── game-owned hand tracker ───────────────────────────────────────────
        self._mp_hands = mp.solutions.hands
        self._hands    = self._mp_hands.Hands(max_num_hands=2)
 
        # ── mutable state (also reset by reset()) ─────────────────────────────
        self._reset_state()
 
    # ─────────────────────────────────────────
    #  Launcher API
    # ─────────────────────────────────────────
 
    def reset(self):
        self._reset_state()
 
    def update(self, frame: np.ndarray, _landmarks) -> tuple[np.ndarray, dict]:
        cam = cv2.resize(frame, (self.W, self.H))
        rgb = cv2.cvtColor(cam, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)
 
        canvas = self._bg.copy()
        fh, fw = canvas.shape[:2]
 
        # ── title & controls ──────────────────────────────────────────────────
        title = "Virtual Drum"
        (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
        cv2.putText(canvas, title, (fw//2 - tw//2, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        ctrl = "R:Record  S:Stop  P:Play"
        (cw, _), _ = cv2.getTextSize(ctrl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(canvas, ctrl, (fw//2 - cw//2, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
 
        # ── recording / playback indicator ────────────────────────────────────
        if self._recording:
            cv2.putText(canvas, "REC", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 3)
        if self._playing:
            cv2.putText(canvas, "PLAYING", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
 
        # ── draw pads ─────────────────────────────────────────────────────────
        for pad in _PADS:
            cx, cy     = pad["pos"]
            base_size  = pad["size"]
            press      = self._press[pad["name"]]
            size       = int(base_size * (1 - press * 0.2))
            img        = self._pad_imgs.get(pad["sound"])
            if img is None:
                continue
            _draw_shadow(canvas, img, cx, cy, size, press)
            img_r = cv2.resize(img, (size, size))
            _overlay_png(canvas, img_r, int(cx - size//2), int(cy - size//2))
            if press > 0:
                self._press[pad["name"]] = max(0.0, press - 0.08)
 
        # ── hand tracking & hit detection ─────────────────────────────────────
        if results.multi_hand_landmarks:
            for hand, handedness in zip(results.multi_hand_landmarks,
                                        results.multi_handedness):
                label = handedness.classification[0].label.lower()
                lm    = hand.landmark[8]
                raw_x = int(lm.x * fw)
                raw_y = int(lm.y * fh)
 
                if label == "left":
                    self._hist_l.append((raw_x, raw_y))
                    hist = self._hist_l
                else:
                    self._hist_r.append((raw_x, raw_y))
                    hist = self._hist_r
 
                sx = int(sum(p[0] for p in hist) / len(hist))
                sy = int(sum(p[1] for p in hist) / len(hist))
                cv2.circle(canvas, (sx, sy), 10, (255,255,255), -1)
 
                for pad in _PADS:
                    pcx, pcy = pad["pos"]
                    inside   = ((sx-pcx)**2 + (sy-pcy)**2)**0.5 < pad["size"]//2
 
                    now = time.time()

                    if (inside 
                        and not self._inside[label][pad["name"]] 
                        and now - self._last_hit_time[pad["name"]] > 0.15):

                        self._hit_pad(pad["sound"])
                        self._press[pad["name"]] = 1.0
                        self._ripples.append([pcx, pcy, 0])

                        self._last_hit_time[pad["name"]] = now

                        if self._recording:
                                self._rec_events.append(
                                (now - self._rec_start, pad["sound"])
                                )
 
                    self._inside[label][pad["name"]] = inside
 
        # ── ripples ───────────────────────────────────────────────────────────
        for r in self._ripples:
            r[2] += 4
            cv2.circle(canvas, (r[0], r[1]), r[2], (255,255,255), 2)
        self._ripples = [r for r in self._ripples if r[2] < 60]
 
        # ── non-blocking playback ─────────────────────────────────────────────
        if self._playing and self._play_idx < len(self._rec_events):
            ev_time, snd_name = self._rec_events[self._play_idx]
            if time.time() - self._play_start >= ev_time:
                self._hit_pad(snd_name)
                self._play_idx += 1
        if self._playing and self._play_idx >= len(self._rec_events):
            self._playing = False
 
        # ── stats HUD ─────────────────────────────────────────────────────────
        cv2.putText(canvas, f"Hits: {self._total_hits}", (20, fh - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
        if self._last_pad:
            cv2.putText(canvas, f"Last: {self._last_pad}", (150, fh - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
 
        return canvas, self.get_stats()
 
    def stop(self):
        """Called when returning to launcher menu."""
        self._recording = False
        self._playing   = False
 
    def get_stats(self) -> dict:
        return {
            "Hits"     : self._total_hits,
            "Last Pad" : self._last_pad or "–",
            "Recording": "ON" if self._recording else "OFF",
            "Score"    : self._total_hits * 5,
        }
 
    def handle_key(self, key: int):
        """
        Forward keyboard presses from the launcher.
        Launcher should call this with cv2.waitKey() result while game is active.
        """
        if key == ord('r'):
            self._recording   = True
            self._rec_events  = []
            self._rec_start   = time.time()
        elif key == ord('s'):
            self._recording = False
        elif key == ord('p') and self._rec_events:
            self._playing    = True
            self._play_start = time.time()
            self._play_idx   = 0
 
    def __del__(self):
        try: self._hands.close()
        except Exception: pass
 
    # ─────────────────────────────────────────
    #  Internal helpers
    # ─────────────────────────────────────────
 
    def _reset_state(self):
        self._press     = {pad["name"]: 0.0 for pad in _PADS}
        self._inside    = {
            "left" : {pad["name"]: False for pad in _PADS},
            "right": {pad["name"]: False for pad in _PADS},
        }
        self._last_hit_time = {pad["name"]: 0 for pad in _PADS}
        self._hist_l    = deque(maxlen=6)
        self._hist_r    = deque(maxlen=6)
        self._ripples   = []
        self._recording = False
        self._rec_events: list = []
        self._rec_start = 0.0
        self._playing   = False
        self._play_start = 0.0
        self._play_idx  = 0
        self._total_hits = 0
        self._last_pad  = ""
 
    def _hit_pad(self, sound_name: str):
        snd = self._sounds.get(sound_name)
        if snd:
            snd.play()
        self._total_hits += 1
        self._last_pad    = sound_name.upper()
 
    @staticmethod
    def _load_snd(path: str):
        try:
            return pygame.mixer.Sound(path)
        except Exception as e:
            print(f"[Drumset] sound not found: {path} – {e}")
            return None
 
 
# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE
# ══════════════════════════════════════════════════════════════════════════════
def _run_standalone():
    game = DrumsetGame(640, 480)
    game.reset()
 
    cap = cv2.VideoCapture(0)
    cap.set(3, 640); cap.set(4, 480)
 
    while cap.isOpened():
        ret, cam = cap.read()
        if not ret: break
        cam = cv2.flip(cam, 1)
        canvas, stats = game.update(cam, None)
        cv2.imshow("Virtual Drum Kit", canvas)
 
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        game.handle_key(key)
 
    game.stop()
    cap.release()
    cv2.destroyAllWindows()
 
 
if __name__ == "__main__":
    _run_standalone()