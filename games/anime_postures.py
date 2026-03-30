"""
anime_postures.py  –  Launcher-compatible wrapper
──────────────────────────────────────────────────
Anime power effects driven by body pose + hand gestures.
 
Asset layout expected (same as original):
  pose_landmarker_heavy.task          ← in project root (or set MODEL_FILE below)
  assets/sound/charge.wav
  assets/sound/fire.wav
  assets/video/energy.mp4
  assets/video/kamehameha.mp4
  assets/video/naruto.mp4
  assets/video/sasuke.mp4
"""
 
import cv2
import math
import os
import random
import sys
 
import mediapipe as mp
import numpy as np
import pygame
 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
 
# ── pygame mixer: initialise ONCE at module level (safe to call repeatedly) ──
if not pygame.mixer.get_init():
    pygame.mixer.init()
 
# ── asset paths ──────────────────────────────────────────────────────────────
MODEL_FILE  = 'pose_landmarker_heavy.task'
SND_CHARGE  = 'assets/sound/charge.wav'
SND_FIRE    = 'assets/sound/fire.wav'
VID_ENERGY  = 'assets/video/energy.mp4'
VID_KAME    = 'assets/video/kamehameha.mp4'
VID_NARUTO  = 'assets/video/naruto.mp4'
VID_SASUKE  = 'assets/video/sasuke.mp4'
 
# ── mediapipe task API aliases ────────────────────────────────────────────────
BaseOptions         = mp.tasks.BaseOptions
PoseLandmarker      = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode   = mp.tasks.vision.RunningMode
 
 
# ─────────────────────────────────────────────────────────────────────────────
#  Helpers (module-level, stateless)
# ─────────────────────────────────────────────────────────────────────────────
 
def _load_sound(path: str, volume: float):
    """Load a pygame Sound or return None silently."""
    try:
        snd = pygame.mixer.Sound(path)
        snd.set_volume(volume)
        return snd
    except Exception as e:
        print(f"[AnimePostures] audio not found: {path} – {e}")
        return None
 
 
def _open_video(path: str):
    """Open an asset video cap or return None silently."""
    if not os.path.exists(path):
        print(f"[AnimePostures] video not found: {path}")
        return None
    return cv2.VideoCapture(path)
 
 
def _looped_frame(cap):
    """Read one frame, looping the video when it ends."""
    if cap is None or not cap.isOpened():
        return None
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
    return frame if ret else None
 
 
def _is_hand_open(hand_landmarks) -> bool:
    tips = [8, 12, 16, 20]
    base = hand_landmarks.landmark[0]
    count = sum(
        1 for t in tips
        if math.dist([hand_landmarks.landmark[t].x,
                      hand_landmarks.landmark[t].y],
                     [base.x, base.y]) > 0.22
    )
    return count >= 3
 
 
def _safe_overlay(bg, overlay_frame, x: int, y: int, size: int,
                  is_thunder: bool = False) -> np.ndarray:
    if overlay_frame is None or size <= 0:
        return bg
    h, w = bg.shape[:2]
    if is_thunder:
        size = int(size * random.uniform(1.1, 1.4))
        x   += random.randint(-15, 15)
        y   += random.randint(-15, 15)
 
    ov  = cv2.resize(overlay_frame, (size, size))
    y1, y2 = max(0, y - size // 2), min(h, y + size // 2)
    x1, x2 = max(0, x - size // 2), min(w, x + size // 2)
    ay1 = max(0, size // 2 - (y - y1));  ay2 = ay1 + (y2 - y1)
    ax1 = max(0, size // 2 - (x - x1)); ax2 = ax1 + (x2 - x1)
    if y2 > y1 and x2 > x1:
        roi  = bg[y1:y2, x1:x2]
        part = ov[ay1:ay2, ax1:ax2]
        if roi.shape == part.shape:
            bg[y1:y2, x1:x2] = cv2.add(roi, part)
    return bg
 
 
# ══════════════════════════════════════════════════════════════════════════════
#  GAME CLASS
# ══════════════════════════════════════════════════════════════════════════════
class AnimePosturesGame:
    """
    Launcher-compatible wrapper for the anime postures / power-charge game.
 
    Launcher contract
    ─────────────────
    __init__(width, height)
    reset()          – called every time the game is (re-)entered from the menu
    update(frame, landmarks) → (rendered_frame, stats_dict)
                     – frame is the shared webcam frame (BGR, already flipped)
                     – landmarks is IGNORED; this game runs its own pose+hands
    stop()           – called when the player fists back to the menu
    get_stats() → dict
    """
 
    NAME        = "Anime Powers"
    GENRE       = "Action"
    PREVIEW_GIF = "assets/previews/anime_postures.gif"
 
    def __init__(self, width: int = 1280, height: int = 720):
        self.W = width
        self.H = height
 
        # ── load pose model once ─────────────────────────────────────────────
        if not os.path.exists(MODEL_FILE):
            print(f"[AnimePostures] FATAL: {MODEL_FILE} not found in {os.getcwd()}")
            sys.exit(1)
 
        with open(MODEL_FILE, 'rb') as f:
            model_data = f.read()
 
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_data),
            running_mode=VisionRunningMode.VIDEO,
            min_pose_detection_confidence=0.5,
        )
        # PoseLandmarker must stay open for the lifetime of the game object.
        # We use it as a context manager internally – keep the handle alive.
        self._pose_ctx  = PoseLandmarker.create_from_options(options)
        self._pose      = self._pose_ctx   # same object; __enter__ not needed here
 
        # ── hands tracker (game-owned, separate from launcher nav tracker) ───
        mp_hands          = mp.solutions.hands
        self._hands       = mp_hands.Hands(
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        )
        self._mp_hands_mod = mp_hands   # kept for HAND_CONNECTIONS if needed
 
        # ── asset video caps ─────────────────────────────────────────────────
        self._cap_energy = _open_video(VID_ENERGY)
        self._cap_kame   = _open_video(VID_KAME)
        self._cap_naruto = _open_video(VID_NARUTO)
        self._cap_sasuke = _open_video(VID_SASUKE)
 
        # ── audio ─────────────────────────────────────────────────────────────
        self._snd_charge = _load_sound(SND_CHARGE, 0.6)
        self._snd_fire   = _load_sound(SND_FIRE,   0.9)
 
        # ── mutable state (also reset by reset()) ────────────────────────────
        # frame_idx MUST be monotonically increasing for VIDEO mode.
        # We never reset it to 0; reset() only resets gameplay state.
        self._frame_idx: int = 0
        self._reset_gameplay()
 
    # ─────────────────────────────────────────
    #  Launcher API
    # ─────────────────────────────────────────
 
    def reset(self):
        """Called each time the player enters this game from the menu."""
        self._stop_all_audio()
        self._reset_gameplay()
        # ⚠️  Do NOT reset _frame_idx here – VIDEO mode needs monotonic timestamps.
 
    def update(self, frame: np.ndarray, _landmarks) -> tuple[np.ndarray, dict]:
        """
        Process one webcam frame.
        `_landmarks` (from launcher nav tracker) is intentionally ignored –
        this game runs its own pose landmarker + hands tracker.
        """
        self._frame_idx += 1
        h, w = frame.shape[:2]
        display = frame.copy()
 
        # ── pose detection ────────────────────────────────────────────────────
        rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        pose_res  = self._pose.detect_for_video(mp_image, self._frame_idx * 33)
        hand_res  = self._hands.process(rgb)
 
        state = "IDLE"
        hx, hy = -1, -1
 
        if pose_res.pose_landmarks:
            lm     = pose_res.pose_landmarks[0]
            rw_x, rw_y = lm[16].x, lm[16].y
            lw_x, lw_y = lm[15].x, lm[15].y
            r_ext  = math.hypot(rw_x - lm[12].x, rw_y - lm[12].y)
            l_ext  = math.hypot(lw_x - lm[11].x, lw_y - lm[11].y)
            hx     = int(((rw_x + lw_x) / 2) * w)
            hy     = int(((rw_y + lw_y) / 2) * h)
            hand_dist = math.hypot(rw_x - lw_x, rw_y - lw_y)
 
            if (r_ext > 0.4 or l_ext > 0.4) and hand_dist < 0.2:
                state = "FIRING"
            elif hand_dist < 0.15:
                state = "CHARGING"
 
        # ── audio + charge logic ──────────────────────────────────────────────
        if state == "FIRING":
            self._charge_level = max(self._charge_level - 1, 70)
            if self._snd_fire and not self._playing_fire:
                if self._snd_charge: self._snd_charge.stop()
                self._snd_fire.play(-1)
                self._playing_fire   = True
                self._playing_charge = False
 
        elif state == "CHARGING":
            self._charge_level = min(self._charge_level + 5, 100)
            if self._snd_charge and not self._playing_charge:
                self._snd_charge.play(-1)
                self._playing_charge = True
            if self._playing_fire:
                if self._snd_fire: self._snd_fire.stop()
                self._playing_fire = False
 
        else:   # IDLE
            self._charge_level = max(self._charge_level - 8, 0)
            if self._charge_level == 0:
                self._smooth_hx, self._smooth_hy = -1, -1
                self._stop_all_audio()
 
        # ── smooth hand midpoint ──────────────────────────────────────────────
        if hx != -1:
            if self._smooth_hx == -1:
                self._smooth_hx, self._smooth_hy = hx, hy
            else:
                self._smooth_hx = int(0.5 * self._smooth_hx + 0.5 * hx)
                self._smooth_hy = int(0.5 * self._smooth_hy + 0.5 * hy)
 
        # ── render effects ────────────────────────────────────────────────────
        if self._charge_level > 0 and self._smooth_hx != -1:
            # screen tint
            tint    = np.full_like(display, (255, 80, 20), dtype=np.uint8)
            alpha   = self._charge_level / 400.0
            display = cv2.addWeighted(display, 1 - alpha, tint, alpha, 0)
 
            asset_cap = self._cap_kame if state == "FIRING" else self._cap_energy
            v = _looped_frame(asset_cap)
            if v is not None:
                if state == "FIRING":
                    bh   = int(h * 0.9)
                    bw   = int(bh * (v.shape[1] / v.shape[0]))
                    v_r  = cv2.resize(v, (bw, bh))
                    tx   = self._smooth_hx + (bw // 2) - 80
                    ty   = self._smooth_hy
                else:
                    size = int((h * 0.2) + (self._charge_level * 2.5))
                    v_r  = cv2.resize(v, (size, size))
                    tx, ty = self._smooth_hx, self._smooth_hy
 
                ew, eh = v_r.shape[1], v_r.shape[0]
                y1, y2 = max(0, ty - eh // 2), min(h, ty + eh // 2)
                x1, x2 = max(0, tx - ew // 2), min(w, tx + ew // 2)
                ay1 = max(0, (eh // 2) - (ty - y1))
                ay2 = ay1 + (y2 - y1)
                ax1 = max(0, (ew // 2) - (tx - x1))
                ax2 = ax1 + (x2 - x1)
                if y2 > y1 and x2 > x1:
                    roi  = display[y1:y2, x1:x2]
                    crop = v_r[ay1:ay2, ax1:ax2]
                    if roi.shape == crop.shape:
                        display[y1:y2, x1:x2] = cv2.add(roi, crop)
 
        elif hand_res.multi_hand_landmarks:
            for i, hand_lms in enumerate(hand_res.multi_hand_landmarks):
                label = hand_res.multi_handedness[i].classification[0].label
                cx    = int(hand_lms.landmark[9].x * w)
                cy    = int(hand_lms.landmark[9].y * h)
                p_dist = math.dist(
                    [hand_lms.landmark[0].x, hand_lms.landmark[0].y],
                    [hand_lms.landmark[9].x, hand_lms.landmark[9].y],
                )
                d_size = int(p_dist * 3500)
                if _is_hand_open(hand_lms):
                    v = _looped_frame(
                        self._cap_sasuke if label == 'Left' else self._cap_naruto
                    )
                    display = _safe_overlay(
                        display, v, cx, cy, d_size, is_thunder=(label == 'Left')
                    )
 
        # ── HUD ───────────────────────────────────────────────────────────────
        self._draw_hud(display, state)
 
        return display, self.get_stats()
 
    def stop(self):
        """Called when player returns to launcher menu."""
        self._stop_all_audio()
        self._reset_gameplay()
        # Keep pose, hands, and video caps alive for fast re-entry.
 
    def get_stats(self) -> dict:
        return {
            "State"  : self._state_label,
            "Charge" : f"{self._charge_level}%",
            "Score"  : self._charge_level * 10,
        }
 
    def __del__(self):
        """Best-effort cleanup when the object is garbage collected."""
        self._stop_all_audio()
        for cap in (self._cap_energy, self._cap_kame,
                    self._cap_naruto, self._cap_sasuke):
            if cap is not None:
                cap.release()
        try:
            self._hands.close()
        except Exception:
            pass
 
    # ─────────────────────────────────────────
    #  Internal helpers
    # ─────────────────────────────────────────
 
    def _reset_gameplay(self):
        """Reset only gameplay state – never resets _frame_idx."""
        self._charge_level  : int = 0
        self._smooth_hx     : int = -1
        self._smooth_hy     : int = -1
        self._playing_charge: bool = False
        self._playing_fire  : bool = False
        self._state_label   : str  = "IDLE"
 
    def _stop_all_audio(self):
        if self._snd_charge and self._playing_charge:
            self._snd_charge.stop()
        if self._snd_fire and self._playing_fire:
            self._snd_fire.stop()
        self._playing_charge = False
        self._playing_fire   = False
 
    def _draw_hud(self, frame: np.ndarray, state: str):
        self._state_label = state
        h, w = frame.shape[:2]
 
        # charge bar
        bar_w = int((self._charge_level / 100) * 300)
        cv2.rectangle(frame, (20, h - 40), (320, h - 15), (50, 50, 50), -1)
        color = (0, 200, 255) if state == "FIRING" else (0, 120, 255)
        cv2.rectangle(frame, (20, h - 40), (20 + bar_w, h - 15), color, -1)
        cv2.putText(frame, f"CHARGE: {self._charge_level}%",
                    (20, h - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)
 
        # state label top-left
        state_color = {
            "CHARGING": (0, 200, 100),
            "FIRING"  : (0, 80, 255),
            "IDLE"    : (180, 180, 180),
        }.get(state, (180, 180, 180))
        cv2.putText(frame, f"STATE: {state}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, state_color, 2)
 
        # hint
        cv2.putText(frame,
                    "Hands together: Charge | Arm out + close: Fire | Open hand: Effects",
                    (20, h - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)
 
 
# ══════════════════════════════════════════════════════════════════════════════
#  STANDALONE  (python anime_postures.py)
# ══════════════════════════════════════════════════════════════════════════════
def _run_standalone():
    game = AnimePosturesGame(1280, 720)
    game.reset()
 
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
 
    cv2.namedWindow('Anime Powers', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Anime Powers', 1000, 600)
 
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
 
        frame = cv2.flip(frame, 1)
        display, stats = game.update(frame, None)
 
        cv2.imshow('Anime Powers', display)
 
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            break
 
    game.stop()
    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.quit()
 
 
if __name__ == '__main__':
    _run_standalone()