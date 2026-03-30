"""
game_registry.py
────────────────
Central registry of all launcher games.
 
Each entry is a dict:
  {
    "name"        : str            display name on card
    "cls"         : type           the Game class (imported lazily-ish)
    "instance"    : object | None  created on first launch, kept alive
    "genre"       : str            shown as tag on card
    "image"       : str            path to .jpg or .png for background/card
    "color"       : (B, G, R)      card accent color
    "init_kwargs" : dict           passed to cls(**init_kwargs) at creation
  }
 
Usage
─────
  from game_registry import REGISTRY, get_game
 
  entry = REGISTRY[idx]
  game  = get_game(idx)          # lazy-creates instance if needed
  game.reset()                   # always call reset() before playing
"""
 
import os
import sys
 
# ── make sure games/ is on the path ──────────────────────────────────────────
_GAMES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "games")
if _GAMES_DIR not in sys.path:
    sys.path.insert(0, _GAMES_DIR)
 
# ── import all game classes ───────────────────────────────────────────────────
# Each import is wrapped so a broken game doesn't crash the whole launcher.
 
def _safe_import(module: str, cls: str):
    try:
        mod = __import__(module)
        return getattr(mod, cls)
    except Exception as e:
        print(f"[Registry] could not import {cls} from {module}: {e}")
        return None
 
 
AirDrawGame       = _safe_import("air_draw",       "AirDrawGame")
AnimePosturesGame = _safe_import("anime_postures",  "AnimePosturesGame")
AirPistolGame     = _safe_import("air_pistol",      "AirPistolGame")
BallsGame         = _safe_import("balls",           "BallsGame")
DrumsetGame       = _safe_import("drumset",         "DrumsetGame")
FruitNinjaGame    = _safe_import("fruit_ninja",     "FruitNinjaGame")
PuzzleGame        = _safe_import("puzzle",          "PuzzleGame")
PianoGame         = _safe_import("piano",           "PianoGame")
 
# ── launcher resolution (all games receive frames at this size) ───────────────
LAUNCHER_W = 1280
LAUNCHER_H = 720
 
# ── registry ──────────────────────────────────────────────────────────────────
# color = BGR card accent
REGISTRY = [
    {
        "name"       : "Air Draw",
        "cls"        : AirDrawGame,
        "instance"   : None,
        "genre"      : "Creative",
        "bg": "assets/images/air_draw_bg.png",
        "thumb": "assets/images/air_draw_thumb.png",
        "color"      : (255,  80,  80),   # blue-ish
        "init_kwargs": {"width": LAUNCHER_W, "height": LAUNCHER_H},
    },
    {
        "name"       : "Anime Powers",
        "cls"        : AnimePosturesGame,
        "instance"   : None,
        "genre"      : "Action",
        "bg": "assets/images/anime_postures_bg.png",
        "thumb": "assets/images/anime_postures_thumb.png",
        "color"      : (  0, 140, 255),   # orange
        "init_kwargs": {"width": LAUNCHER_W, "height": LAUNCHER_H},
    },
    {
        "name"       : "Air Pistol",
        "cls"        : AirPistolGame,
        "instance"   : None,
        "genre"      : "Shooter",
        "bg": "assets/images/air_pistol_bg.png",
        "thumb": "assets/images/air_pistol_thumb.png",
        "color"      : ( 40, 200,  40),   # green
        "init_kwargs": {"width": 640, "height": 480},
    },
    {
        "name"       : "Ball Catch",
        "cls"        : BallsGame,
        "instance"   : None,
        "genre"      : "Reflex",
        "bg": "assets/images/balls_bg.png",
        "thumb": "assets/images/balls_thumb.png",
        "color"      : (  0, 220, 255),   # yellow
        "init_kwargs": {"width": 640, "height": 480},
    },
    {
        "name"       : "Drum Kit",
        "cls"        : DrumsetGame,
        "instance"   : None,
        "genre"      : "Music",
        "bg": "assets/images/drumset_bg.png",
        "thumb": "assets/images/drumset_thumb.png",
        "color"      : (180,  60, 180),   # purple
        "init_kwargs": {"width": 640, "height": 480},
    },
    {
        "name"       : "Fruit Ninja",
        "cls"        : FruitNinjaGame,
        "instance"   : None,
        "genre"      : "Action",
        "bg": "assets/images/fruit_ninja_bg.png",
        "thumb": "assets/images/fruit_ninja_thumb.png",
        "color"      : (  0,  80, 220),   # red
        "init_kwargs": {"width": 640, "height": 480},
    },
    {
        "name"       : "Live Puzzle",
        "cls"        : PuzzleGame,
        "instance"   : None,
        "genre"      : "Puzzle",
        "bg": "assets/images/puzzle_bg.png",
        "thumb": "assets/images/puzzle_thumb.png",
        "color"      : ( 20, 200, 200),   # teal
        "init_kwargs": {"width": 640, "height": 480},
    },
    {
        "name"       : "Piano",
        "cls"        : PianoGame,
        "instance"   : None,
        "genre"      : "Music",
        "bg": "assets/images/piano_bg.png",
        "thumb": "assets/images/piano_thumb.png",
        "color"      : (120, 200, 255),   # gold
        "init_kwargs": {"width": 900, "height": 600},
    },
]
 
 
def get_game(idx: int):
    """
    Return the game instance at REGISTRY[idx].
    Creates it on first call (lazy instantiation).
    Returns None if the class failed to import.
    """
    entry = REGISTRY[idx]
    if entry["cls"] is None:
        print(f"[Registry] game '{entry['name']}' could not be loaded.")
        return None
 
    if entry["instance"] is None:
        print(f"[Registry] creating {entry['name']} …")
        try:
            entry["instance"] = entry["cls"](**entry["init_kwargs"])
        except Exception as e:
            print(f"[Registry] failed to instantiate {entry['name']}: {e}")
            return None
 
    return entry["instance"]
 
 
def total() -> int:
    return len(REGISTRY)
 