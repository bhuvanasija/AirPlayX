# 🚀 AirPlayX — Gesture Controlled Gaming System

<p align="center">
  <b>Play Games Without Touch — Just Move Your Hands ✋🎮</b><br>
  <i>Computer Vision powered interactive gaming experience</i>
</p>

---

## 🌟 Overview

**AirPlayX** is a cutting-edge **gesture-controlled gaming platform** built using Computer Vision.
It enables users to interact with multiple games using **real-time hand tracking**, eliminating the need for a mouse or keyboard.

---

## 🎥 Demo Video

<p align="center">
  <a href="https://youtu.be/Cq3-9NhCz-Y">
    <img src="https://img.youtube.com/vi/Cq3-9NhCz-Y/maxresdefault.jpg" width="700">
  </a>
</p>

Click the preview above to watch the full demo.

---

## 🎮 Games Included

*  Air Draw
*  Air Pistol
*  Virtual Piano
*  Fruit Ninja
*  Ball Game
*  Drumset
*  Live Puzzle Game
*  Cool Anime Posture

---

## ⚡ Core Features

*  Real-time hand tracking
*  Gesture-based controls
* Smooth swipe-based carousel navigation
*  Custom gesture engine (`gesture_engine.py`)
*  Modular game system (`game_registry.py`)
*  High score tracking
*  Calibration support (`desk_edge_calibration.json`)

---

##  Tech Stack

* Python
* OpenCV
* MediaPipe
* NumPy
* Pygame

---

##  Project Structure

```bash
AirPlayX/
│
├── launcher.py            # Launch system
├── carousel.py            # Game navigation UI
├── gesture_engine.py      # Gesture detection logic
├── game_registry.py       # Game manager
│
├── games/
│   ├── air_draw.py
│   ├── air_pistol.py
│   ├── fruit_ninja.py
|   |── main.py
│   ├── piano.py
│   ├── drumset.py
│   ├── balls.py
│   ├── puzzle.py
│   ├── anime_postures.py
│
├── assets/                # Images, sounds
├── highscore.txt
├── desk_edge_calibration.json
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/bhuvanasija/AirPlayX.git
cd AirPlayX
pip install -r requirements.txt
```

---

## ▶️ Run the Project

```bash
python launcher.py
```

---

## 🎮 Controls

| Gesture           | Action          |
| -----------       | --------------- |
| ✋ Move Hand      | Cursor          |
| 🤏 Show Palm      | Click           |
| 👉 Swipe          | Change game     |
| ✊ Remove Hands   | Exit            |

---

## 👨‍💻 Author

**Bhuvan Asija**

---

## ⭐ Support

Give a ⭐ if you like this project!
