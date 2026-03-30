import cv2
import mediapipe as mp
import numpy as np
import math
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ──────────────────────────────────────────────
#  STANDALONE CONFIG  (used only in __main__)
# ──────────────────────────────────────────────
_STANDALONE_W, _STANDALONE_H = 1280, 720

COLORS = [(255, 80, 80), (80, 80, 255), (80, 255, 120), (255, 255, 255)]
ALPHA = 0.25
ERASER_SIZE = 55


# ══════════════════════════════════════════════
#  GAME CLASS  ← launcher uses this
# ══════════════════════════════════════════════
class AirDrawGame:
    """
    Launcher-compatible wrapper for the Neon Paint Canvas game.

    Launcher contract
    ─────────────────
    __init__(width, height)
        Called once when the game is selected.
    reset()
        Called every time the game is (re-)launched from the menu.
        Must reset ALL mutable state so replaying works cleanly.
    update(frame, landmarks) -> (rendered_frame, stats_dict)
        Called every frame.
        • frame      – BGR ndarray (H×W×3) from the shared webcam, already flipped.
        • landmarks  – mediapipe NormalizedLandmarkList or None (from the shared
                       hand tracker running in the launcher).
        Returns:
        • rendered_frame – BGR ndarray the launcher will composite into the window.
        • stats_dict     – {"Score": int, "Strokes": int, "Color": str, "Mode": str}
                           shown in the background stats panel on the launcher menu.
    stop()
        Called when the player makes a fist to return to the menu.
        Release nothing here (webcam & mediapipe are owned by launcher).
    get_stats() -> dict
        Snapshot of current stats (used by launcher for the background panel).
    """

    # ── public name & preview tag (launcher uses these) ──────────────────────
    NAME        = "Air Draw"
    GENRE       = "Creative"
    PREVIEW_GIF = "assets/previews/air_draw.gif"   # provide this file yourself

    def __init__(self, width: int = 1280, height: int = 720):
        self.W = width
        self.H = height
        self._reset_state()

    # ─────────────────────────────────────────
    #  Launcher API
    # ─────────────────────────────────────────

    def reset(self):
        self.smooth_x = self.W // 2
        self.smooth_y = self.H // 2
        """Wipe canvas and all state – called each time game is launched."""
        self._reset_state()

    def update(self, frame: np.ndarray, landmarks) -> tuple[np.ndarray, dict]:
        """
        Process one frame.  landmarks is the raw mediapipe hand landmark object
        (results.multi_hand_landmarks[0]) or None.
        """
        # Air Draw always renders on a BLACK canvas, not the webcam feed.
        canvas = np.zeros((self.H, self.W, 3), dtype=np.uint8)

        curr_color = COLORS[self.color_idx]

        if landmarks is not None:
            lm = landmarks.landmark
            self._process_landmarks(lm, canvas, curr_color)
        else:
            # No hand detected – just hold current mode as IDLE
            self.mode = "IDLE"
            self.prev_mode = "IDLE"
            self.current_stroke = []

        # ── draw all committed strokes ──
        for col, pts in self.strokes:
            self._smooth_render(canvas, pts, col, 7)

        # ── draw stroke in progress ──
        if self.current_stroke:
            self._smooth_render(canvas, self.current_stroke, curr_color, 7)

        # ── cursor dot ──
        cv2.circle(canvas, (self.smooth_x, self.smooth_y), 14, (255,255,255), 2)
        cv2.circle(canvas, (self.smooth_x, self.smooth_y), 6, curr_color, -1)
        if self.mode == "DUSTER" and len(self.strokes) > 50:
            self.strokes.clear()

        # ── HUD ──
        self._draw_hud(canvas)

        stats = self.get_stats()
        return canvas, stats

    def stop(self):
        """Called when returning to launcher menu. Nothing to release here."""
        self.current_stroke = []
        self.mode = "IDLE"

    def get_stats(self) -> dict:
        color_names = ["Red", "Blue", "Green", "White"]
        return {
            "Strokes" : len(self.strokes),
            "Mode"    : self.mode,
            "Color"   : color_names[self.color_idx],
            "Score"   : len(self.strokes) * 10,   # trivial score – feel free to improve
        }

    # ─────────────────────────────────────────
    #  Internal helpers
    # ─────────────────────────────────────────

    def _reset_state(self):
        self.strokes: list       = []
        self.current_stroke: list = []
        self.color_idx: int      = 0
        self.color_cooldown: int = 0
        self.smooth_x: int       = 0
        self.smooth_y: int       = 0
        self.mode: str           = "IDLE"
        self.prev_mode: str      = "IDLE"
        self.selected_stroke     = None
        self.grab_offset         = (0, 0)
        self.original_pts        = None

    @staticmethod
    def _get_dist(p1, p2) -> float:
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def _process_landmarks(self, lm, canvas: np.ndarray, curr_color):
        """All the original gesture & drawing logic, now landmark-driven."""
        itip = (int(lm[8].x * self.W), int(lm[8].y * self.H))
        ttip = (int(lm[4].x * self.W), int(lm[4].y * self.H))

        self.smooth_x = int(ALPHA * itip[0] + (1 - ALPHA) * self.smooth_x)
        self.smooth_y = int(ALPHA * itip[1] + (1 - ALPHA) * self.smooth_y)
        curr_pos = (self.smooth_x, self.smooth_y)

        dist = self._get_dist(itip, ttip)

        index_up  = lm[8].y  < lm[6].y
        middle_up = lm[12].y < lm[10].y
        ring_down = lm[16].y > lm[14].y

        # ── gesture → mode ──
        if dist < 40:
            self.mode = "MOVE"
        elif index_up and middle_up and ring_down:
            self.mode = "COLOR"
        elif index_up and not middle_up:
            self.mode = "BRUSH"
        elif index_up and middle_up and not ring_down:
            self.mode = "DUSTER"
        else:
            self.mode = "IDLE"

        # ── mode transition ──
        if self.mode != self.prev_mode:
            if self.prev_mode == "BRUSH" and len(self.current_stroke) > 1:
                self.strokes.append([curr_color, self.current_stroke])
            self.current_stroke = []
            if self.mode != "MOVE":
                self.selected_stroke = None
                self.original_pts    = None

        self.prev_mode = self.mode

        # ── per-mode logic ──
        if self.mode == "MOVE":
            self.current_stroke = []
            if self.selected_stroke is None:
                best, min_d = None, 9999
                for s in self.strokes:
                    pts = s[1]
                    cx = sum(p[0] for p in pts) // len(pts)
                    cy = sum(p[1] for p in pts) // len(pts)
                    d  = self._get_dist((cx, cy), curr_pos)
                    if d < min_d and d < 120:
                        min_d, best = d, s
                self.selected_stroke = best
                if best:
                    self.original_pts = best[1].copy()
                    cx = sum(p[0] for p in best[1]) // len(best[1])
                    cy = sum(p[1] for p in best[1]) // len(best[1])
                    self.grab_offset = (cx - curr_pos[0], cy - curr_pos[1])

            if self.selected_stroke and self.original_pts:
                target_x = curr_pos[0] + self.grab_offset[0]
                target_y = curr_pos[1] + self.grab_offset[1]
                cx = sum(p[0] for p in self.original_pts) // len(self.original_pts)
                cy = sum(p[1] for p in self.original_pts) // len(self.original_pts)
                self.selected_stroke[1] = [
                    (int(p[0] + (target_x - cx)), int(p[1] + (target_y - cy)))
                    for p in self.original_pts
                ]

        elif self.mode == "BRUSH":
            if not self.current_stroke or self._get_dist(self.current_stroke[-1], curr_pos) > 2:
                self.current_stroke.append(curr_pos)

        elif self.mode == "DUSTER":
            overlay = canvas.copy()
            cv2.circle(overlay, curr_pos, ERASER_SIZE, (50, 50, 50), -1)
            cv2.addWeighted(overlay, 0.4, canvas, 0.6, 0, canvas)
            self.strokes = [
                [col, pts] for col, pts in self.strokes
                if not any(self._get_dist(p, curr_pos) < ERASER_SIZE for p in pts)
            ]

        elif self.mode == "COLOR":
            self.current_stroke = []
            if self.color_cooldown == 0:
                self.color_idx      = (self.color_idx + 1) % len(COLORS)
                self.color_cooldown = 15

        if self.color_cooldown > 0:
            self.color_cooldown -= 1

    def _smooth_render(self, img: np.ndarray, points: list, color, thickness: int):
        if len(points) < 2:
            return
        pts = np.array(points, np.int32).reshape((-1, 1, 2))
        if (self.mode == "MOVE"
                and self.selected_stroke is not None
                and points is self.selected_stroke[1]):
            for i in range(3):
                overlay = img.copy()
                cv2.polylines(overlay, [pts], False, (255, 255, 255),
                              thickness + i * 5, cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.2, img, 0.8, 0, img)
        cv2.polylines(img, [pts], False, color, thickness, cv2.LINE_AA)

    def _draw_hud(self, frame: np.ndarray):
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (self.W, 60), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        cv2.putText(frame, f"MODE: {self.mode}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        cv2.circle(frame, (250, 30), 15, COLORS[self.color_idx], -1)
        cv2.putText(frame,
                    "Index: Draw | Pinch: Move | V-Sign: Color | 2 Fingers: Erase | C: Clear",
                    (350, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)


# ══════════════════════════════════════════════
#  STANDALONE  (python air_draw.py)
# ══════════════════════════════════════════════
class _StandaloneRunner:
    """
    Thin shell that owns webcam + mediapipe and drives AirDrawGame directly.
    Identical behaviour to the original NeonPaintCanvas.run().
    """

    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands    = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.8,
            min_tracking_confidence=0.8,
        )
        self.mp_draw  = mp.solutions.drawing_utils
        self.game     = AirDrawGame(_STANDALONE_W, _STANDALONE_H)

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(3, _STANDALONE_W)
        cap.set(4, _STANDALONE_H)

        while cap.isOpened():
            success, img = cap.read()
            if not success:
                break

            img     = cv2.flip(img, 1)
            results = self.hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

            landmarks = (results.multi_hand_landmarks[0]
                         if results.multi_hand_landmarks else None)

            canvas, stats = self.game.update(img, landmarks)

            # draw skeleton on canvas (optional – looks cool)
            if landmarks:
                self.mp_draw.draw_landmarks(
                    canvas, landmarks, self.mp_hands.HAND_CONNECTIONS)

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