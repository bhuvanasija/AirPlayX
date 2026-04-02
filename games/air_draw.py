"""
air_draw.py
───────────
Neon Paint Canvas – launcher-compatible, fully optimised.
 
Key fixes vs previous version
──────────────────────────────
  • MOVE mode is now STICKY – once pinch grabs a stroke, you must fully
    open your hand (IDLE) before any other mode can activate.
    This prevents the "accidentally starts drawing while moving" bug.
  • Pinch detection uses a RATIO (tip dist / hand size) so it works
    at any distance from the camera.
  • Gesture classifier uses hysteresis: mode only changes after the new
    gesture holds for GESTURE_HOLD_FRAMES consecutive frames.
  • EMA alpha stays at 0.72 for a snappy cursor.
  • Duster spatially pre-filtered; centroids cached on stroke commit.
"""
 
import cv2
import mediapipe as mp
import numpy as np
import math
import os
 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
 
# ── standalone config ─────────────────────────────────────────────────────────
_STANDALONE_W, _STANDALONE_H = 1280, 720
 
# ── drawing config ────────────────────────────────────────────────────────────
COLORS       = [(255, 80, 80), (80, 80, 255), (80, 255, 120), (255, 255, 255)]
COLOR_NAMES  = ["Red", "Blue", "Green", "White"]
 
BRUSH_THICKNESS = 7
ERASER_SIZE     = 55
MIN_POINT_DIST  = 4
 
TIP_EMA_ALPHA = 0.72
 
# Pinch threshold as a RATIO of index-tip to thumb-tip distance
# divided by hand span (wrist to middle-mcp). Camera-distance invariant.
PINCH_RATIO_ENTER = 0.28    # enter MOVE when ratio < this
PINCH_RATIO_EXIT  = 0.38    # exit  MOVE when ratio > this (hysteresis gap)
 
# Frames a new gesture must hold before the mode switches
GESTURE_HOLD_FRAMES = 3
 
GRAB_RADIUS = 120
COLOR_COOLDOWN_FRAMES = 10
 
 
# ── helpers ───────────────────────────────────────────────────────────────────
def _dist(p1, p2) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])
 
 
def _polyline(img, points, color, thickness):
    if len(points) < 2:
        return
    pts = np.array(points, np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], False, color, thickness, cv2.LINE_AA)
 
 
# ══════════════════════════════════════════════════════════════════════════════
class AirDrawGame:
    NAME        = "Air Draw"
    GENRE       = "Creative"
    PREVIEW_GIF = "assets/previews/air_draw.gif"
 
    def __init__(self, width: int = 1280, height: int = 720):
        self.W = width
        self.H = height
        self._reset_state()
 
    # ── launcher API ──────────────────────────────────────────────────────────
 
    def reset(self):
        self._reset_state()
 
    def update(self, frame: np.ndarray, landmarks) -> tuple[np.ndarray, dict]:
        canvas = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        curr_color = COLORS[self.color_idx]
 
        if landmarks is not None:
            self._process_landmarks(landmarks.landmark, canvas, curr_color)
        else:
            if self.mode == "BRUSH" and len(self.current_stroke) > 1:
                self._commit_stroke(curr_color)
            self._reset_gesture_state()
 
        # draw committed strokes
        for col, pts, _ in self.strokes:
            _polyline(canvas, pts, col, BRUSH_THICKNESS)
 
        # draw in-progress stroke
        if self.current_stroke:
            _polyline(canvas, self.current_stroke, curr_color, BRUSH_THICKNESS)
 
        # selected-stroke glow
        if self.sel_idx is not None and self.mode == "MOVE":
            _, pts, _ = self.strokes[self.sel_idx]
            if pts:
                arr = np.array(pts, np.int32).reshape(-1, 1, 2)
                glow = np.zeros_like(canvas)
                cv2.polylines(glow, [arr], False,
                              (255, 255, 255), BRUSH_THICKNESS + 10, cv2.LINE_AA)
                glow = cv2.GaussianBlur(glow, (15, 15), 0)
                cv2.addWeighted(glow, 0.45, canvas, 1.0, 0, canvas)
 
        # cursor
        x, y = self.smooth_x, self.smooth_y
        cv2.circle(canvas, (x, y), 14, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (x, y),  6, curr_color,      -1, lineType=cv2.LINE_AA)
 
        self._draw_hud(canvas)
        return canvas, self.get_stats()
 
    def stop(self):
        self.current_stroke.clear()
        self.mode = "IDLE"
 
    def get_stats(self) -> dict:
        return {
            "Strokes": len(self.strokes),
            "Mode"   : self.mode,
            "Color"  : COLOR_NAMES[self.color_idx],
            "Score"  : len(self.strokes) * 10,
        }
 
    # ── state ─────────────────────────────────────────────────────────────────
 
    def _reset_state(self):
        self.strokes: list        = []   # each: [color, [pts], (cx,cy)]
        self.current_stroke: list = []
        self.color_idx: int       = 0
        self.color_cooldown: int  = 0
        self.smooth_x: int        = self.W // 2
        self.smooth_y: int        = self.H // 2
        self.mode: str            = "IDLE"
        self._pending_mode: str   = "IDLE"
        self._pending_count: int  = 0
        self.sel_idx: int | None  = None
        self.grab_offset          = (0, 0)
        self.original_pts: list   = []
        self._grabbing: bool      = False   # sticky-move lock
 
    def _reset_gesture_state(self):
        self.mode           = "IDLE"
        self._pending_mode  = "IDLE"
        self._pending_count = 0
        self.current_stroke.clear()
        if not self._grabbing:
            self.sel_idx      = None
            self.original_pts = []
 
    # ── landmark processing ───────────────────────────────────────────────────
 
    def _process_landmarks(self, lm, canvas, curr_color):
        itip = (int(lm[8].x * self.W), int(lm[8].y * self.H))
        ttip = (int(lm[4].x * self.W), int(lm[4].y * self.H))
 
        # EMA cursor
        a = TIP_EMA_ALPHA
        self.smooth_x = int(a * itip[0] + (1 - a) * self.smooth_x)
        self.smooth_y = int(a * itip[1] + (1 - a) * self.smooth_y)
        curr_pos = (self.smooth_x, self.smooth_y)
 
        # camera-invariant pinch ratio
        wrist   = (int(lm[0].x * self.W), int(lm[0].y * self.H))
        mid_mcp = (int(lm[9].x * self.W), int(lm[9].y * self.H))
        hand_span    = max(_dist(wrist, mid_mcp), 1.0)
        pinch_ratio  = _dist(itip, ttip) / hand_span
 
        index_up  = lm[8].y  < lm[6].y
        middle_up = lm[12].y < lm[10].y
        ring_down = lm[16].y > lm[14].y
 
        # ── classify raw gesture ──────────────────────────────────────────────
        # STICKY: while grabbing, ONLY release on wide-open pinch
        if self._grabbing:
            if pinch_ratio > PINCH_RATIO_EXIT:
                self._grabbing    = False
                self.sel_idx      = None
                self.original_pts = []
                raw_mode = "IDLE"
            else:
                raw_mode = "MOVE"   # locked – ignore all other fingers
        elif pinch_ratio < PINCH_RATIO_ENTER:
            raw_mode = "MOVE"
        elif index_up and middle_up and ring_down:
            raw_mode = "COLOR"
        elif index_up and not middle_up:
            raw_mode = "BRUSH"
        elif index_up and middle_up and not ring_down:
            raw_mode = "DUSTER"
        else:
            raw_mode = "IDLE"
 
        # ── hysteresis ────────────────────────────────────────────────────────
        if raw_mode == self._pending_mode:
            self._pending_count += 1
        else:
            self._pending_mode  = raw_mode
            self._pending_count = 1
 
        # MOVE bypasses hold requirement for instant grab feel
        if self._pending_count >= GESTURE_HOLD_FRAMES or raw_mode == "MOVE":
            new_mode = raw_mode
        else:
            new_mode = self.mode
 
        # ── mode transition ───────────────────────────────────────────────────
        if new_mode != self.mode:
            if self.mode == "BRUSH" and len(self.current_stroke) > 1:
                self._commit_stroke(curr_color)
            self.current_stroke.clear()
            if new_mode not in ("MOVE",):
                self.sel_idx      = None
                self.original_pts = []
            self.mode = new_mode
 
        # ── per-mode actions ──────────────────────────────────────────────────
        if self.mode == "BRUSH":
            if (not self.current_stroke
                    or _dist(self.current_stroke[-1], curr_pos) > MIN_POINT_DIST):
                self.current_stroke.append(curr_pos)
 
        elif self.mode == "MOVE":
            self._handle_move(curr_pos)
 
        elif self.mode == "DUSTER":
            self._handle_duster(canvas, curr_pos)
 
        elif self.mode == "COLOR":
            self.current_stroke.clear()
            if self.color_cooldown == 0:
                self.color_idx      = (self.color_idx + 1) % len(COLORS)
                self.color_cooldown = COLOR_COOLDOWN_FRAMES
 
        if self.color_cooldown > 0:
            self.color_cooldown -= 1
 
    # ── move ──────────────────────────────────────────────────────────────────
 
    def _handle_move(self, curr_pos):
        if self.sel_idx is None:
            best_idx, min_d = None, float("inf")
            for i, (_, pts, centroid) in enumerate(self.strokes):
                d = _dist(centroid, curr_pos)
                if d < min_d and d < GRAB_RADIUS:
                    min_d, best_idx = d, i
            self.sel_idx = best_idx
            if best_idx is not None:
                cx, cy = self.strokes[best_idx][2]
                self.grab_offset  = (cx - curr_pos[0], cy - curr_pos[1])
                self.original_pts = list(self.strokes[best_idx][1])
                self._grabbing    = True
 
        if self.sel_idx is not None and self.original_pts:
            target_x = curr_pos[0] + self.grab_offset[0]
            target_y = curr_pos[1] + self.grab_offset[1]
            ocx = sum(p[0] for p in self.original_pts) // len(self.original_pts)
            ocy = sum(p[1] for p in self.original_pts) // len(self.original_pts)
            dx  = target_x - ocx
            dy  = target_y - ocy
            moved = [(p[0] + dx, p[1] + dy) for p in self.original_pts]
            self.strokes[self.sel_idx][1] = moved
            self.strokes[self.sel_idx][2] = (ocx + dx, ocy + dy)
 
    # ── duster ────────────────────────────────────────────────────────────────
 
    def _handle_duster(self, canvas, curr_pos):
        ex, ey = curr_pos
        er = ERASER_SIZE
        cv2.circle(canvas, curr_pos, er, (60, 60, 60),    2, lineType=cv2.LINE_AA)
        cv2.circle(canvas, curr_pos,  4, (200, 200, 200), -1)
        surviving = []
        for stroke in self.strokes:
            _, pts, (cx, cy) = stroke
            if abs(cx - ex) > er + 60 or abs(cy - ey) > er + 60:
                surviving.append(stroke)
                continue
            if not any(abs(p[0]-ex) < er and abs(p[1]-ey) < er
                       and _dist(p, curr_pos) < er for p in pts):
                surviving.append(stroke)
        self.strokes = surviving
 
    # ── commit ────────────────────────────────────────────────────────────────
 
    def _commit_stroke(self, color):
        pts = self.current_stroke
        if len(pts) < 2:
            return
        cx = sum(p[0] for p in pts) // len(pts)
        cy = sum(p[1] for p in pts) // len(pts)
        self.strokes.append([color, list(pts), (cx, cy)])
        self.current_stroke.clear()
 
    # ── HUD ───────────────────────────────────────────────────────────────────
 
    def _draw_hud(self, frame):
        cv2.rectangle(frame, (0, 0), (self.W, 58), (15, 15, 15), -1)
        cv2.rectangle(frame, (0, 57), (self.W, 60), (60, 60, 60), -1)
 
        mode_color = (80, 255, 80) if self._grabbing else (210, 210, 210)
        cv2.putText(frame, f"MODE: {self.mode}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.82, mode_color, 2,
                    lineType=cv2.LINE_AA)
 
        col = COLORS[self.color_idx]
        cv2.circle(frame, (280, 30), 16, col, -1, lineType=cv2.LINE_AA)
        cv2.circle(frame, (280, 30), 16, (255, 255, 255), 1, lineType=cv2.LINE_AA)
 
        hint = ("GRABBING – open hand to release"
                if self._grabbing
                else "Index=Draw | Pinch=Move | V=Color | 2-Finger=Erase")
        cv2.putText(frame, hint, (320, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (150, 150, 150), 1,
                    lineType=cv2.LINE_AA)
 
 
# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE
# ══════════════════════════════════════════════════════════════════════════════
class _StandaloneRunner:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands    = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.8,
            min_tracking_confidence=0.8,
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.game    = AirDrawGame(_STANDALONE_W, _STANDALONE_H)
 
    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(3, _STANDALONE_W)
        cap.set(4, _STANDALONE_H)
 
        while cap.isOpened():
            ok, img = cap.read()
            if not ok:
                break
            img     = cv2.flip(img, 1)
            results = self.hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            lm      = (results.multi_hand_landmarks[0]
                       if results.multi_hand_landmarks else None)
 
            canvas, _ = self.game.update(img, lm)
            if lm:
                self.mp_draw.draw_landmarks(
                    canvas, lm, self.mp_hands.HAND_CONNECTIONS)
 
            cv2.imshow("Neon Canvas PRO", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('c'):
                self.game.strokes.clear()
 
        cap.release()
        cv2.destroyAllWindows()
 
 
if __name__ == "__main__":
    _StandaloneRunner().run()