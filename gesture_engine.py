"""
gesture_engine.py
─────────────────
Launcher navigation gesture detector.
Owns one MediaPipe Hands instance (max_num_hands=1, nav only).
 
Gestures
────────
  SWIPE_LEFT   – index tip travels left  > SWIPE_THRESH px in SWIPE_WINDOW frames
  SWIPE_RIGHT  – index tip travels right > SWIPE_THRESH px in SWIPE_WINDOW frames
  OPEN_PALM    – all 4 fingers + thumb extended
  FIST         – all 4 fingers closed
  IDLE         – nothing clear
"""
 
import os
from collections import deque
 
import cv2
import mediapipe as mp
import numpy as np
 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
 
# ── tuning constants ──────────────────────────────────────────────────────────
SWIPE_THRESH   = 55    # px horizontal travel to count as swipe
SWIPE_WINDOW   = 3    # frames over which travel is measured
GESTURE_COOL   = 15 # frames lockout after any gesture fires
PALM_THRESH    = 3     # fingers that must be up to count as open palm
FIST_THRESH    = 4     # fingers that must be down to count as fist
 
# Gesture name constants
IDLE        = "IDLE"
SWIPE_LEFT  = "SWIPE_LEFT"
SWIPE_RIGHT = "SWIPE_RIGHT"
OPEN_PALM   = "OPEN_PALM"
FIST        = "FIST"
 
 
class GestureEngine:
    """
    Wraps MediaPipe for launcher navigation.
 
    Usage
    ─────
        engine = GestureEngine()
        ...
        gesture, tip_pos, landmarks = engine.process(frame)
        # gesture  : one of the constants above
        # tip_pos  : (x, y) of index fingertip, or None
        # landmarks: raw mediapipe NormalizedLandmarkList or None
    """
 
    def __init__(self, width: int = 1280, height: int = 720):
        self.W, self.H = width, height
        self._gesture_hist = deque(maxlen=5)
 
        self._mp_hands = mp.solutions.hands
        self._hands    = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        )
 
        # swipe tracking
        self._tip_history: deque = deque(maxlen=SWIPE_WINDOW)
 
        # cooldown counter – prevents double-firing
        self._cooldown: int = 0
 
        # last confirmed gesture (for external reading without re-processing)
        self.last_gesture: str = IDLE
        self.last_tip            = None
 
    # ─────────────────────────────────────────
    #  Public API
    # ─────────────────────────────────────────
 
    def process(self, frame: np.ndarray):
        """
        Process one BGR frame.
 
        Returns
        ───────
        (gesture, tip_pos, landmarks)
          gesture   : str constant (IDLE / SWIPE_LEFT / SWIPE_RIGHT /
                                    OPEN_PALM / FIST)
          tip_pos   : (x, y) index fingertip in frame pixels, or None
          landmarks : mediapipe NormalizedLandmarkList or None
                      (pass to game.update() so games can use them if needed)
        """
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)
 
        if self._cooldown > 0:
            self._cooldown -= 1
 
        if not results.multi_hand_landmarks:
            self._tip_history.clear()
            self.last_gesture = IDLE
            self.last_tip     = None
            return IDLE, None, None
 
        lm      = results.multi_hand_landmarks[0].landmark
        raw_x = int(lm[8].x * self.W)
        raw_y = int(lm[8].y * self.H)

        if not hasattr(self, "_sx"):
            self._sx, self._sy = raw_x, raw_y

        alpha = 0.6
        self._sx = int(alpha * raw_x + (1 - alpha) * self._sx)
        self._sy = int(alpha * raw_y + (1 - alpha) * self._sy)

        tip_pos = (self._sx, self._sy)
        self._tip_history.append(tip_pos)
        self.last_tip = tip_pos
 
        raw_gesture = self._classify(lm)

        # ✅ don't suppress real gestures
        if raw_gesture != IDLE:
            self._gesture_hist.clear()
            gesture = raw_gesture
        else:
            gesture = IDLE

        self.last_gesture = gesture
        return gesture, tip_pos, results.multi_hand_landmarks[0]
 
    def close(self):
        try:
            self._hands.close()
        except Exception:
            pass
 
    # ─────────────────────────────────────────
    #  Internal classification
    # ─────────────────────────────────────────
 
    def _classify(self, lm) -> str:
        """Classify the current hand pose into a gesture constant."""
 
        # ── finger state helpers ─────────────────────────────────────────────
        # index=1, middle=2, ring=3, pinky=4  (0=thumb)
        fingers_up = self._count_fingers_up(lm)
        thumb_up   = self._thumb_up(lm)
 
        # ── swipe (highest priority, checked first) ───────────────────────────
        if len(self._tip_history) == SWIPE_WINDOW and self._cooldown == 0:
            oldest = self._tip_history[0]
            newest = self._tip_history[-1]
            dx = newest[0] - oldest[0]
            dy = newest[1] - oldest[1]
 
            # horizontal motion must dominate
            if abs(dx) > abs(dy) * 1.5:
                if dx < -SWIPE_THRESH:
                    self._cooldown = GESTURE_COOL
                    self._tip_history.clear()
                    return SWIPE_LEFT
                if dx > SWIPE_THRESH:
                    self._cooldown = GESTURE_COOL
                    self._tip_history.clear()
                    return SWIPE_RIGHT
 
        if self._cooldown > 0:
            return IDLE
 
        # ── open palm ─────────────────────────────────────────────────────────
        if fingers_up >= 4 and thumb_up:
            self._cooldown = GESTURE_COOL
            return OPEN_PALM
 
        # ── fist ──────────────────────────────────────────────────────────────
        if fingers_up == 0 and not thumb_up:
            self._cooldown = GESTURE_COOL
            return FIST
 
        return IDLE
 
    @staticmethod
    def _count_fingers_up(lm) -> int:
        """Count how many of the 4 non-thumb fingers are extended."""
        tips = [8, 12, 16, 20]   # index, middle, ring, pinky tips
        pips = [6, 10, 14, 18]   # corresponding PIP joints
        return sum(1 for t, p in zip(tips, pips) if lm[t].y < lm[p].y)
 
    @staticmethod
    def _thumb_up(lm) -> bool:
        """Thumb is 'up' when tip is clearly above the IP joint."""
        return lm[4].y < lm[3].y