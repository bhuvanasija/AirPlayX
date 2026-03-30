"""
play_notes.py  –  Piano sound player (support module)
───────────────────────────────────────────────────────
Used by piano.py and the desk-edge main.py.
 
Asset layout:
  assets/sound/piano/C4.mp3
  assets/sound/piano/D4.mp3
  … (one .mp3 per note name)
"""
 
import os
import pygame
 
if not pygame.mixer.get_init():
    pygame.mixer.init()
    pygame.mixer.set_num_channels(20)
 
 
class SoundPlayer:
    """
    Loads one pygame.mixer.Sound per note name and plays them on demand.
 
    Parameters
    ----------
    notes : list[str]
        Ordered list of note names, e.g. ['C4','D4','E4','F4','G4','A4',…]
        Index i corresponds to the i-th finger (thumb=0 … pinky=4, per hand).
    sound_dir : str
        Directory that contains <note>.mp3 files.
        Defaults to  assets/sound/piano  (relative to cwd).
    """
 
    def __init__(self, notes: list[str],
                 sound_dir: str = os.path.join("assets", "sound", "piano")):
        self.notes  = notes
        self.sounds: dict[str, pygame.mixer.Sound] = {}
 
        for note in notes:
            path = os.path.join(sound_dir, f"{note}.mp3")
            if os.path.exists(path):
                self.sounds[note] = pygame.mixer.Sound(path)
            else:
                print(f"[SoundPlayer] missing: {path}")
            # 🔊 Reduce volume to avoid distortion when multiple notes play
        for snd in self.sounds.values():
            snd.set_volume(0.6)
    def play_note(self, note: str):
        """Play a note by name (e.g. 'C4')."""
        snd = self.sounds.get(note)
        if snd:
            channel = pygame.mixer.find_channel(True)  # 🔥 FORCE free channel
            if channel:
                channel.play(snd)
 
    
 