# Eye-Controlled Mouse Project

This project allows you to control your mouse cursor using your eyes and head movement. It is designed to be accurate, stable, and efficient.

## Features
-   **Cursor Movement**: Move the mouse by looking at the screen.
-   **Clicking**:
    -   **Left Click**: Wink your **Left Eye**.
    -   **Right Click**: Wink your **Right Eye**.
-   **Scrolling**: Look **Up** or **Down** to scroll.
-   **Stability**: Uses "One Euro Filter" to prevent shaky cursor movement.
-   **Accuracy**: Uses "Quadratic Calibration" to map your eye movements precisely to your screen.

## Prerequisites
You need Python installed on your computer.

## Step 1: Install Dependencies
Open your terminal (Command Prompt or PowerShell) in this folder and run:

```powershell
pip install -r requirements.txt
```

This will install:
-   `opencv-python`: For webcam video.
-   `mediapipe`: For face and eye tracking.
-   `numpy`: For math calculations.
-   `pyautogui`: For controlling the mouse.

## Step 2: Run the Project
Run the script using Python:

```powershell
python eye_cursor_v3.py
```

## Step 3: Calibration (Important!)
When you run the script, a window will open. You must calibrate it for it to work correctly.

1.  **Look at the Yellow Dot**: A yellow dot will appear at the top-left of the window.
2.  **Press SPACE**: While looking at the dot, press the **Spacebar** on your keyboard.
3.  **Repeat**: The dot will move to the next position. Follow it with your eyes and press Spacebar each time.
    -   There are **9 points** in total.
    -   *Tip: Keep your head natural and steady. Don't move your head too much, just your eyes.*

## Step 4: Using the Mouse
After calibration, the "Tracking Active" message will appear.

-   **Move**: Look around the screen. The cursor will follow.
-   **Click**: Wink firmly (close one eye, keep the other open) to click.
-   **Scroll**: Look near the top edge of the screen to scroll UP, or the bottom edge to scroll DOWN.
-   **Quit**: Press **'q'** on your keyboard while the video window is active to stop.

## Troubleshooting
-   **Cursor is shaky**: The "One Euro Filter" is already enabled to help this. Ensure good lighting on your face.
-   **Clicks not working**: Make sure you are winking clearly (one eye closed, one open).
-   **Calibration failed**: If the cursor is way off, press 'q' to quit and restart the script to recalibrate.
