# Eye Cursor Pro (Stable) - User Guide

This guide explains how to use the **Stable** Eye Cursor Pro system.

## New Features
- **Deadzone Stability**: The cursor now "locks" in place when you are reading or looking at a button. No more jitter!
- **Smart Calibration**: The system waits for you to stop moving your head before recording data. This guarantees accuracy.
- **Smooth Scroll**: Scrolling is now gentler and easier to control.

## How to Run
1. Open a terminal in the folder containing `eye_cursor_pro.py`.
2. Run the command:
   ```bash
   python eye_cursor_pro.py
   ```

## Calibration (Crucial)
1.  **Blink Calibration**:
    -   **Open Eyes**: Look normally.
    -   **Close Eyes**: Squeeze them shut tightly.
2.  **Gaze Calibration**:
    -   Look at the green circle.
    -   **HOLD STILL**. The text will turn GREEN ("STABLE - HOLD...") when it's ready to capture.
    -   If the text is RED ("TOO SHAKY"), stop moving your head!

## Controls

### Movement
- **Move Cursor**: Look where you want to go.
- **Stop Cursor**: Just stare at the target. The "Deadzone" will lock it in place.

### Clicking (Short Blink)
- **Left Click**: Wink **Left** quickly (< 0.5s).
- **Right Click**: Wink **Right** quickly (< 0.5s).

### Scrolling (Long Hold)
- **Scroll UP**: Close **Left Eye** and **HOLD**.
- **Scroll DOWN**: Close **Right Eye** and **HOLD**.

## Troubleshooting
- **Calibration stuck on "TOO SHAKY"?**: Ensure you are in a well-lit room and sitting comfortably. Rest your head against the chair if needed.
- **Cursor feels "stuck"?**: That's the Deadzone working! Make a deliberate movement to break the lock.
