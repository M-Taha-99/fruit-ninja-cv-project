# Webcam Fruit Ninja

A touchless take on the classic Fruit Ninja experience that turns any webcam into a slicing arena. MediaPipe tracks your index finger in real time, OpenCV renders transparent PNG sprites over the camera feed, and a lightweight physics loop powers the fruit throws, gravity, bombs, and combo system.

## Features
- **Hand tracking:** MediaPipe Hands follows your index finger tip with sub-pixel smoothing.
- **Arcade physics:** Fruit fire out of the bottom of the frame, peak near the top, then crash back down with gravity and dynamic spawn speeds.
- **High-fidelity sprites:** Procedurally shaded watermelons, bananas, apples, oranges, pineapples, hearts, splashes, and bombs regenerated automatically whenever art updates ship.
- **Stylized HUD + trail:** Wood-tone HUD blocks, glowing combo popups, and a golden blade trail mimic the original Fruit Ninja presentation.
- **Combos + bombs:** Chaining slices inside the combo window ramps multipliers while nicking a bomb ends the round immediately.
- **Quick controls:** `Q` quits, `R` restarts after a game over.

## Getting Started
1. **Create a virtual environment (recommended).**
   ```powershell
   py -3 -m venv .venv
   .venv\Scripts\activate
   ```
2. **Install dependencies.**
   ```powershell
   pip install -r requirements.txt
   ```
3. **Run the game.** Use module mode so the relative imports resolve:
   ```powershell
   python -m src.main
   ```

