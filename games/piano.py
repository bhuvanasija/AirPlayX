"""
piano.py  –  Launcher-compatible wrapper
─────────────────────────────────────────
Finger-bend virtual piano (10 notes across both hands).
Built from hybrid_test_2 (richer version: background, black keys, glow).
 
Asset layout:
  assets/images/piano_bg.jpg
  assets/sound/piano/C4.mp3 … E5.mp3   (via play_notes.SoundPlayer)
"""
 
import os
import sys
 
import cv2
import mediapipe as mp
import numpy as np
import pygame
 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
 
# play_notes.py lives in the same games/ folder
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
 
from play_notes import SoundPlayer   # noqa: E402
 
if not pygame.mixer.get_init():
    pygame.mixer.init(buffer = 256)
    pygame.mixer.set_num_channels(16)
 
# ─────────────────────────────────────────────────────────────────────────────
#  Note layout  (unchanged from original)
# ─────────────────────────────────────────────────────────────────────────────
_LEFT_NOTES  = ['D4', 'E4', 'F4', 'G4', 'A4']
_RIGHT_NOTES = ['A4', 'B4', 'C5', 'D5', 'E5']
_ALL_NOTES   = _LEFT_NOTES + _RIGHT_NOTES
 
_COOLDOWN_FRAMES = 6
 
# Black-key pattern: positions relative to white keys that get a black key
# to their right (skip E-F boundary at index 2, and B-C boundary at index 6/7)
_BLACK_PATTERN = [0, 1, 3, 4, 5, 7, 8]
 
 
# ─────────────────────────────────────────────────────────────────────────────
#  Pure helpers  (identical logic to original)
# ─────────────────────────────────────────────────────────────────────────────
 
def _smooth(curr, prev, a: float = 0.3):
    if prev is None:
        return curr
    return (int(a*curr[0] + (1-a)*prev[0]),
            int(a*curr[1] + (1-a)*prev[1]))
 
 
def _is_bent(hand_lm, tip_id, pip_id, is_thumb: bool = False) -> bool:
    tip = hand_lm.landmark[tip_id]
    pip = hand_lm.landmark[pip_id]
    if is_thumb:
        return abs(tip.x - pip.x) > 0.03
    return tip.y > pip.y
 
 
# ══════════════════════════════════════════════════════════════════════════════
#  GAME CLASS
# ══════════════════════════════════════════════════════════════════════════════
class PianoGame:
    """
    Launcher-compatible wrapper for the finger-bend virtual piano.
 
    Launcher contract: __init__, reset, update(frame, landmarks), stop, get_stats
    handle_key(key) – no shortcuts needed for this game.
 
    Note on `landmarks` param
    ─────────────────────────
    The launcher's nav tracker provides hand landmarks for gesture navigation.
    This game IGNORES them and uses its own full MediaPipe hands instance
    because it needs:
      • max_num_hands=2  (launcher nav uses 1)
      • multi_handedness labels (Left/Right) for note assignment
      • high confidence thresholds (0.8/0.9) for reliable bend detection
    """
 
    NAME        = "Piano"
    GENRE       = "Music"
    PREVIEW_GIF = "assets/previews/piano.gif"
 
    # MediaPipe landmark IDs
    _TIPS = [
        mp.solutions.hands.HandLandmark.THUMB_TIP,
        mp.solutions.hands.HandLandmark.INDEX_FINGER_TIP,
        mp.solutions.hands.HandLandmark.MIDDLE_FINGER_TIP,
        mp.solutions.hands.HandLandmark.RING_FINGER_TIP,
        mp.solutions.hands.HandLandmark.PINKY_TIP,
    ]
    _PIPS = [
        mp.solutions.hands.HandLandmark.THUMB_IP,
        mp.solutions.hands.HandLandmark.INDEX_FINGER_PIP,
        mp.solutions.hands.HandLandmark.MIDDLE_FINGER_PIP,
        mp.solutions.hands.HandLandmark.RING_FINGER_PIP,
        mp.solutions.hands.HandLandmark.PINKY_PIP,
    ]
 
    def __init__(self, width: int = 640, height: int = 480):
        self.W, self.H = width, height
 
        # ── background ────────────────────────────────────────────────────────
        bg = cv2.imread("assets/images/piano_bg.jpg")
        if bg is None:
            print("[Piano] piano_bg.jpg not found – using plain background.")
            bg = np.full((height, width, 3), (20, 20, 30), dtype=np.uint8)
        self._bg = cv2.resize(bg, (width, height))
 
        # ── sound player ──────────────────────────────────────────────────────
        self._player = SoundPlayer(_ALL_NOTES)
 
        # ── game-owned hand tracker ───────────────────────────────────────────
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.8,
            min_tracking_confidence=0.9,
        )
 
        # ── mutable state ─────────────────────────────────────────────────────
        self._reset_state()
 
    # ─────────────────────────────────────────
    #  Launcher API
    # ─────────────────────────────────────────
 
    def reset(self):
        self._reset_state()
 
    def update(self, frame: np.ndarray, _landmarks) -> tuple[np.ndarray, dict]:
        cam    = cv2.resize(frame, (self.W, self.H))
        canvas = self._bg.copy()
 
        rgb     = cv2.cvtColor(cam, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)
 
        # ── cooldown tick ─────────────────────────────────────────────────────
        for i in range(10):
            if self._cooldown[i] > 0:
                self._cooldown[i] -= 1
 
        # ── reset if no hands ─────────────────────────────────────────────────
        if not results.multi_hand_landmarks:
            self._pressed_l = [False] * 5
            self._pressed_r = [False] * 5
 
        # ── process each detected hand ────────────────────────────────────────
        if results.multi_hand_landmarks:
            for idx, hand_lm in enumerate(results.multi_hand_landmarks):
                label    = results.multi_handedness[idx].classification[0].label
                is_left  = (label == "Left")
                pressed  = self._pressed_l  if is_left else self._pressed_r
                prev     = self._prev_l     if is_left else self._prev_r
                base_idx = 0               if is_left else 5
 
                for i, (tip_id, pip_id) in enumerate(zip(self._TIPS, self._PIPS)):
                    lm  = hand_lm.landmark[tip_id]
                    pos = (int(lm.x * self.W), int(lm.y * self.H))
                    sm  = _smooth(pos, prev[i])
                    prev[i] = sm
 
                    g_idx = base_idx + i
                    bent  = _is_bent(hand_lm, tip_id, pip_id, is_thumb=(i == 0))
 
                    if bent and not pressed[i] and self._cooldown[g_idx] == 0:
                        pressed[i]             = True
                        self._cooldown[g_idx]  = _COOLDOWN_FRAMES
                        note = _ALL_NOTES[g_idx]
                        self._player.play_note(note)
                        self._notes_played    += 1
                        self._last_note        = _ALL_NOTES[g_idx]
                    elif not bent:
                        pressed[i] = False
 
                    # draw fingertip dot
                    col = (0, 255, 0) if pressed[i] else (0, 0, 255)
                    cv2.circle(canvas, sm, 10, col, -1)
 
        # ── draw piano UI ─────────────────────────────────────────────────────
        self._draw_piano(canvas)
 
        return canvas, self.get_stats()
 
    def stop(self):
        """Return to launcher menu."""
        self._pressed_l = [False] * 5
        self._pressed_r = [False] * 5
 
    def get_stats(self) -> dict:
        return {
            "Notes"  : self._notes_played,
            "Last"   : self._last_note or "–",
            "L hand" : sum(self._pressed_l),
            "R hand" : sum(self._pressed_r),
            "Score"  : self._notes_played * 5,
        }
 
    def handle_key(self, key: int):
        pass  # no keyboard shortcuts for this game
 
    def __del__(self):
        try: self._hands.close()
        except Exception: pass
 
    # ─────────────────────────────────────────
    #  Internal helpers
    # ─────────────────────────────────────────
 
    def _reset_state(self):
        self._pressed_l  = [False] * 5
        self._pressed_r  = [False] * 5
        self._prev_l     = [None]  * 5
        self._prev_r     = [None]  * 5
        self._cooldown   = [0]     * 10
        self._press_depth = [0.0]  * 10
        self._notes_played = 0
        self._last_note    = ""
 
    def _draw_piano(self, frame: np.ndarray):
        """
        Full piano UI from hybrid_test_2:
        white keys with press-depth animation + glow,
        black keys with glow, note labels.
        """
        all_pressed = self._pressed_l + self._pressed_r
        n_keys  = len(_ALL_NOTES)
        key_h   = 180
        start_y = self.H - key_h
        white_w = self.W // n_keys
 
        # dark panel background
        cv2.rectangle(frame, (0, start_y-20), (self.W, self.H), (30,30,40), -1)
 
        # ── white keys ────────────────────────────────────────────────────────
        for i in range(n_keys):
            x1, x2  = i * white_w, (i+1) * white_w
            pressed  = all_pressed[i]
 
            # animate press depth
            if pressed:
                self._press_depth[i] = min(15.0, self._press_depth[i] + 3)
            else:
                self._press_depth[i] = max(0.0,  self._press_depth[i] - 2)
            d = int(self._press_depth[i])
 
            color = (200, 255, 200) if pressed else (240, 240, 240)
            cv2.rectangle(frame, (x1, start_y+d), (x2, self.H+d), color, -1)
            cv2.rectangle(frame, (x1, start_y+d), (x2, self.H+d), (0,0,0),  2)
 
            if pressed:
                overlay = frame.copy()
                cv2.rectangle(overlay, (x1, start_y), (x2, self.H), (0,255,0), -1)
                cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
 
            cv2.putText(frame, _ALL_NOTES[i],
                        (x1+5, self.H-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)
 
        # ── black keys ────────────────────────────────────────────────────────
        black_w = int(white_w * 0.6)
        black_h = int(key_h   * 0.6)
 
        for i in _BLACK_PATTERN:
            if i >= n_keys - 1:
                continue
            x = int((i+1) * white_w - black_w // 2)
            pressed = all_pressed[i] if i < len(all_pressed) else False
            color   = (100, 100, 255) if pressed else (20, 20, 20)
            cv2.rectangle(frame,
                          (x,           start_y),
                          (x + black_w, start_y + black_h),
                          color, -1)
            if pressed:
                overlay = frame.copy()
                cv2.rectangle(overlay,
                              (x,           start_y),
                              (x + black_w, start_y + black_h),
                              (0, 0, 255), -1)
                cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
 
        # ── notes-played counter ──────────────────────────────────────────────
        cv2.putText(frame, f"Notes: {self._notes_played}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220,220,220), 2)
        if self._last_note:
            cv2.putText(frame, self._last_note,
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,200), 3)
 
 
# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE
# ══════════════════════════════════════════════════════════════════════════════
def _run_standalone():
    game = PianoGame(900, 600)
    game.reset()
 
    cap = cv2.VideoCapture(0)
    cap.set(3, 900); cap.set(4, 600)
 
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame  = cv2.flip(frame, 1)
        canvas, _ = game.update(frame, None)
        cv2.imshow("Ultra Piano AI", canvas)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
 
    game.stop()
    cap.release()
    cv2.destroyAllWindows()
 
 
if __name__ == "__main__":
    _run_standalone()
 