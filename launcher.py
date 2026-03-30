"""
launcher.py
───────────
CV Game Hub – main entry point.
 
Run:   python launcher.py
 
State machine
─────────────
  MENU       carousel visible, gestures navigate
  LAUNCHING  brief fade-in transition (0.4 s)
  IN_GAME    game runs each frame, fist returns to menu
 
Gesture → action
────────────────
  MENU state:
    SWIPE_LEFT   → scroll carousel left  (previous game)
    SWIPE_RIGHT  → scroll carousel right (next game)
    OPEN_PALM    → launch front card game
  IN_GAME state:
    FIST         → back to menu (calls game.stop())
 
Keyboard fallbacks (always active)
────────────────────────────────────
  LEFT / A  → scroll left
  RIGHT / D → scroll right
  ENTER     → launch
  ESC / Q   → quit
  R         → retry (forwarded to game.handle_key)
  1-4       → forwarded to game (mode switching etc.)
"""
 
import os
import sys
import time
 
import cv2
import numpy as np
 
# ── local modules ─────────────────────────────────────────────────────────────
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
 
from gesture_engine import (GestureEngine,
                             IDLE, SWIPE_LEFT, SWIPE_RIGHT,
                             OPEN_PALM, FIST)
from carousel       import Carousel
from game_registry  import REGISTRY, get_game, LAUNCHER_W, LAUNCHER_H
 
# ── launcher constants ────────────────────────────────────────────────────────
FPS            = 30
WINDOW_NAME    = "CV Game Hub"
LAUNCH_FADE_S  = 0.40    # transition duration in seconds
 
# State labels
_MENU      = "MENU"
_LAUNCHING = "LAUNCHING"
_IN_GAME   = "IN_GAME"
_EXITING   = "EXITING"
def fit_frame(frame, target_w, target_h):
    h, w = frame.shape[:2]

    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    # 🔥 pure black background (clean look)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)

    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2

    resized = cv2.convertScaleAbs(resized, alpha=1.2, beta=10)
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

    return canvas
 
# ═════════════════════════════════════════════════════════════════════════════
class Launcher:
    def __init__(self):
        # ── webcam ────────────────────────────────────────────────────────────
        self._cap = cv2.VideoCapture(0)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  LAUNCHER_W)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, LAUNCHER_H)
        self._cap.set(cv2.CAP_PROP_FPS, FPS)
        self._no_hand_start = None
        self._swipe_locked = False
        self._swipe_time = 0
 
        # ── gesture engine ────────────────────────────────────────────────────
        self._gesture = GestureEngine(LAUNCHER_W, LAUNCHER_H)
 
        # ── carousel ──────────────────────────────────────────────────────────
        self._carousel = Carousel(REGISTRY, LAUNCHER_W, LAUNCHER_H)
 
        # ── state ─────────────────────────────────────────────────────────────
        self._state          = _MENU
        self._active_game    = None   # current game instance
        self._active_idx     = 0      # registry index of active game
        self._launch_time    = 0.0    # when LAUNCHING started
        self._last_gesture   = IDLE
        self._exit_frames = 0
        self._last_tip       = None
        self._last_landmarks = None
        self._gesture_block_until = 0
        self._fist_start_time = None
        self._exit_time = 0
        self._exit_bg = None
 
        # ── window ────────────────────────────────────────────────────────────
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, LAUNCHER_W, LAUNCHER_H)
 
        print("[Launcher] ready.  Press ESC or Q to quit.")
 
    # ─────────────────────────────────────────
    #  Main loop
    # ─────────────────────────────────────────
 
    def run(self):
        try:
            while True:
                # 🔥 DO NOT read camera during EXITING (prevents flash)
                if self._state == _EXITING:
                    frame = self._exit_bg.copy()
                else:
                    ret, raw = self._cap.read()
                    if not ret:
                        print("[Launcher] webcam read failed – retrying …")
                        time.sleep(0.05)
                        continue
                    frame = cv2.flip(raw, 1)
 
                # ── gesture engine (always running) ───────────────────────────
                # 🔥 DISABLE gesture engine during EXITING
                if self._state == _EXITING:
                    gesture, tip, lm = IDLE, None, None
                else:
                    gesture, tip, lm = self._gesture.process(frame)
 
                # ── keyboard ──────────────────────────────────────────────────
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):   # ESC / Q
                    break
 
                # ── route by state ────────────────────────────────────────────
                if self._state == _MENU:
                    canvas = self._tick_menu(frame, gesture, tip, key)
 
                elif self._state == _LAUNCHING:
                    canvas = self._tick_launching(frame)
                
                elif self._state == _EXITING:
                    canvas = self._tick_exiting(frame)
 
                else:   # IN_GAME
                    canvas = self._tick_game(frame, gesture, tip, lm, key)
                self._last_frame = canvas.copy()
 
                cv2.imshow(WINDOW_NAME, canvas)
 
        finally:
            self._cleanup()
 
    # ─────────────────────────────────────────
    #  State ticks
    # ─────────────────────────────────────────
 
    def _tick_menu(self, frame: np.ndarray,
                   gesture: str, tip, key: int) -> np.ndarray:
        # ── gesture navigation ────────────────────────────────────────────────
        # ✅ trigger only on gesture change
        now = time.time()

        if gesture == SWIPE_LEFT and not self._swipe_locked:
            self._carousel.scroll_left()
            self._swipe_locked = True
            self._swipe_time = now

        elif gesture == SWIPE_RIGHT and not self._swipe_locked:
            self._carousel.scroll_right()
            self._swipe_locked = True
            self._swipe_time = now

# 🔓 unlock after delay (VERY IMPORTANT)
        if self._swipe_locked and (now - self._swipe_time > 0.2):
            self._swipe_locked = False
        elif gesture == OPEN_PALM:
                self._begin_launch(self._carousel.selected)
 
        # ── keyboard navigation ───────────────────────────────────────────────
        if key in (81, ord('a')):          # LEFT arrow or A
            self._carousel.scroll_left()
        elif key in (83, ord('d')):        # RIGHT arrow or D
            self._carousel.scroll_right()
        elif key in (13, ord('\r')):       # ENTER
            self._begin_launch(self._carousel.selected)
 
        # ── render ────────────────────────────────────────────────────────────
        # 🔥 clean background instead of camera
        canvas = np.zeros((LAUNCHER_H, LAUNCHER_W, 3), dtype=np.uint8)

        canvas = self._carousel.render(canvas, gesture, tip)
        self._last_gesture = gesture
        return canvas
 
    def _tick_launching(self, frame: np.ndarray) -> np.ndarray:
        """Brief animated fade from menu into the game."""
        elapsed = time.time() - self._launch_time
        t       = min(elapsed / LAUNCH_FADE_S, 1.0)
 
        # draw the selected game's card name centered as a loading cue
        canvas = self._launch_bg.copy()
        name    = REGISTRY[self._active_idx]["name"]
        color   = REGISTRY[self._active_idx]["color"]
 
        # dark overlay that fades out
        # 🔥 zoom + fade effect
        scale = 1.0 + (1 - t) * 0.2
        zoom = cv2.resize(canvas, None, fx=scale, fy=scale)

        h, w = zoom.shape[:2]
        x = (w - LAUNCHER_W) // 2
        y = (h - LAUNCHER_H) // 2
        canvas = zoom[y:y+LAUNCHER_H, x:x+LAUNCHER_W]
 
        # centered game name
        font  = cv2.FONT_HERSHEY_SIMPLEX
        scale = 1.8
        thick = 3
        (tw, th), _ = cv2.getTextSize(name, font, scale, thick)
        x = (LAUNCHER_W - tw) // 2
        y = (LAUNCHER_H + th) // 2
        # shadow
        cv2.putText(canvas, name, (x+2, y+2), font, scale, (0,0,0), thick+2)
        # colored text
        cv2.putText(canvas, name, (x, y),     font, scale, color,   thick)
 
        # loading bar at bottom
        bar_w = int(LAUNCHER_W * t)
        cv2.rectangle(canvas,
                      (0, LAUNCHER_H-8), (bar_w, LAUNCHER_H),
                      color, -1)
 
        if t >= 1.0:
            self._state = _IN_GAME
 
        return canvas
    
    def _tick_exiting(self, frame: np.ndarray) -> np.ndarray:
        elapsed = time.time() - self._exit_time
        t = min(elapsed / 0.4, 1.0)

    # 🔥 pure black background
        canvas = np.zeros((LAUNCHER_H, LAUNCHER_W, 3), dtype=np.uint8)

    # 🔥 fade last frame → black
        if self._exit_bg is not None:
            overlay = cv2.resize(self._exit_bg, (LAUNCHER_W, LAUNCHER_H))
            cv2.addWeighted(overlay, 1 - t, canvas, t, 0, canvas)

        if t >= 1.0:
            self._active_game = None
            self._state = _MENU

        return canvas

    def _tick_game(self, frame: np.ndarray,
                   gesture: str, tip, lm, key: int) -> np.ndarray:
        game = self._active_game
        if game is None:
            self._state = _MENU
            return frame
        

        # 🔥 TWO-HAND OPEN PALM EXIT (VERY RELIABLE)
        # 🔥 OPEN PALM HOLD (LONGER → no accidental exit)
        # 🔥 NO HAND = EXIT (MOST RELIABLE)
        if tip is None:
            if self._no_hand_start is None:
                self._no_hand_start = time.time()
            elif time.time() - self._no_hand_start > 0.8:
                self._return_to_menu()
                return frame
        else:
            self._no_hand_start = None
 
        # ── keyboard → quit ───────────────────────────────────────────────────
        if key in (27, ord('q')):
            self._return_to_menu()
            return frame
 
        # ── forward remaining keys to game ───────────────────────────────────
        if key != 255 and hasattr(game, "handle_key"):
            game.handle_key(key)
 
        # ── run game for one frame ────────────────────────────────────────────
        try:
            game_frame, stats = game.update(frame, lm)
        except Exception as e:
            print(f"[Launcher] game error: {e}")
            self._return_to_menu()
            return frame
 
        # ── update carousel stats (shown when we return to menu) ─────────────
        self._carousel.update_stats(
            REGISTRY[self._active_idx]["name"], stats)
 
        # ── composite: scale game output to launcher resolution ───────────────
        # ✅ no blur background — pure game
        # 🎯 black background + centered game
        h, w = game_frame.shape[:2]

        scale = min(LAUNCHER_W / w, LAUNCHER_H / h)
        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(game_frame, (new_w, new_h))

        canvas = np.zeros((LAUNCHER_H, LAUNCHER_W, 3), dtype=np.uint8)

        x_offset = (LAUNCHER_W - new_w) // 2
        y_offset = (LAUNCHER_H - new_h) // 2

        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

        self._last_gesture = gesture
 
        # ── in-game HUD strip ─────────────────────────────────────────────────
        ###self._draw_ingame_hud(canvas, gesture, stats)
 
        return canvas
 
    # ─────────────────────────────────────────
    #  Transition helpers
    # ─────────────────────────────────────────
 
    def _begin_launch(self, idx: int):
        """Start the LAUNCHING transition for game at registry[idx]."""
        game = get_game(idx)
        if game is None:
            print(f"[Launcher] could not load game #{idx}")
            return
 
        game.reset()
        self._active_game  = game
        self._active_idx   = idx
        self._launch_time  = time.time()
        # ✅ store last menu frame (no camera flash)
        self._launch_bg = self._last_frame.copy()
        self._state        = _LAUNCHING
        self._gesture_block_until = time.time() + 1.0
        self._fist_start_time = None
        self._fist_frames = 0
        print(f"[Launcher] launching: {REGISTRY[idx]['name']}")
 
    def _return_to_menu(self):
        """Stop the current game and return to MENU."""
        if self._active_game:
            try:
                self._active_game.stop()
            except Exception as e:
                print(f"[Launcher] stop() error: {e}")
        self._exit_time = time.time()
        self._exit_bg = self._last_frame.copy()  # freeze last game frame
        self._state = _EXITING
        print("[Launcher] returned to menu.")
 
    # ─────────────────────────────────────────
    #  In-game HUD
    # ─────────────────────────────────────────
 
    def _draw_ingame_hud(self, canvas: np.ndarray,
                         gesture: str, stats: dict):
        H, W = canvas.shape[:2]
 
        # ── thin bottom strip ─────────────────────────────────────────────────
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, H-44), (W, H), (10,10,10), -1)
        cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, canvas)
 
        # back hint (left)
        cv2.putText(canvas, "FIST  = Back to Menu",
                    (16, H-14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180,180,180), 1)
 
        # gesture name (right)
        g_color = (100,220,100) if gesture == FIST else (160,160,160)
        cv2.putText(canvas, gesture.replace("_"," "),
                    (W - 220, H-14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, g_color, 1)
 
        # ── mini stat badges top-right ────────────────────────────────────────
        if stats:
            x = W - 10
            y = 14
            for k, v in list(stats.items())[:3]:   # max 3 to avoid clutter
                label = f"{k}: {v}"
                (tw, _), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
                x = W - tw - 16
                bg = canvas.copy()
                cv2.rectangle(bg, (x-4, y-14), (W-8, y+4), (10,10,10), -1)
                cv2.addWeighted(bg, 0.50, canvas, 0.50, 0, canvas)
                cv2.putText(canvas, label, (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220,220,220), 1)
                y += 22
 
    # ─────────────────────────────────────────
    #  Cleanup
    # ─────────────────────────────────────────
 
    def _cleanup(self):
        print("[Launcher] shutting down …")
        if self._active_game:
            try: self._active_game.stop()
            except Exception: pass
        self._gesture.close()
        self._carousel.release()
        self._cap.release()
        cv2.destroyAllWindows()
 
 
# ═════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    Launcher().run()