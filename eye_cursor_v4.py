import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
import math
from collections import deque

# Disable PyAutoGui fail-safe
pyautogui.FAILSAFE = False

# -----------------------------------------------------------------------------
# OneEuroFilter Implementation
# -----------------------------------------------------------------------------
class OneEuroFilter:
    def __init__(self, t0, x0, dx0=0.0, min_cutoff=0.001, beta=0.05, d_cutoff=1.0):
        self.t_prev = t0
        self.x_prev = float(x0)
        self.dx_prev = float(dx0)
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

    def smoothing_factor(self, t_e, cutoff):
        r = 2 * math.pi * cutoff * t_e
        return r / (r + 1)

    def exponential_smoothing(self, a, x, x_prev):
        return a * x + (1 - a) * x_prev

    def __call__(self, t, x):
        t_e = t - self.t_prev
        if t_e <= 0: return self.x_prev
        
        a_d = self.smoothing_factor(t_e, self.d_cutoff)
        dx = (x - self.x_prev) / t_e
        dx_hat = self.exponential_smoothing(a_d, dx, self.dx_prev)

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self.smoothing_factor(t_e, cutoff)
        x_hat = self.exponential_smoothing(a, x, self.x_prev)

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat

# -----------------------------------------------------------------------------
# EyeCursorV4 Class
# -----------------------------------------------------------------------------
class EyeCursorV4:
    def __init__(self):
        self.screen_w, self.screen_h = pyautogui.size()
        
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )

        # Filters - Tuned for higher stability (lower beta)
        # Reduced beta for smoother slow movements
        self.filter_x = OneEuroFilter(time.time(), self.screen_w/2, min_cutoff=0.01, beta=0.02)
        self.filter_y = OneEuroFilter(time.time(), self.screen_h/2, min_cutoff=0.01, beta=0.02)
        
        # Stability / Anchor System
        self.last_stable_x = self.screen_w/2
        self.last_stable_y = self.screen_h/2
        self.ANCHOR_DIST = 35.0 # Increased anchor distance
        self.is_anchored = True
        
        # Fixation Logic
        self.gaze_buffer = deque(maxlen=10)
        self.head_buffer = deque(maxlen=10)
        self.FIXATION_THRESHOLD = 0.005 # Std dev threshold for staring
        self.HEAD_MOVE_THRESHOLD = 0.005 # Threshold for head movement to break anchor
        
        # Speed/Gain
        self.SPEED_FACTOR_X = 1.5
        self.SPEED_FACTOR_Y = 1.7

        self.calibrated = False
        self.calibration_coeffs_x = None
        self.calibration_coeffs_y = None
        
        # Blink State
        self.left_state = 0
        self.right_state = 0
        self.left_close_time = 0
        self.right_close_time = 0
        
        # Consecutive Frame Check for Blinks
        self.l_closed_frames = 0
        self.r_closed_frames = 0
        self.FRAMES_TO_CONFIRM_CLOSE = 2
        
        # Click Logic
        self.CLICK_THRESHOLD = 0.35 
        self.SCROLL_THRESHOLD = 0.5 # Increased separation
        self.SCROLL_SPEED = 30
        
        # Calibration Data
        self.l_ear_open = 0.3
        self.l_ear_closed = 0.1
        self.r_ear_open = 0.3
        self.r_ear_closed = 0.1
        
        self.l_thresh = 0.2
        self.r_thresh = 0.2

        # Landmarks
        self.L_EYE = [33, 133, 159, 145]
        self.R_EYE = [263, 362, 386, 374]
        self.L_IRIS = [468]
        self.R_IRIS = [473]
        self.NOSE = 1
        
        self.debug_mode = False

    def _get_point(self, landmarks, idx, w, h):
        return np.array([landmarks[idx].x * w, landmarks[idx].y * h])

    def _calculate_ear(self, landmarks, eye_indices, w, h):
        outer = self._get_point(landmarks, eye_indices[0], w, h)
        inner = self._get_point(landmarks, eye_indices[1], w, h)
        top = self._get_point(landmarks, eye_indices[2], w, h)
        bottom = self._get_point(landmarks, eye_indices[3], w, h)
        horiz = np.linalg.norm(outer - inner)
        vert = np.linalg.norm(top - bottom)
        return vert / (horiz + 1e-6)

    def get_features(self, landmarks, w, h):
        # Head Pose
        nose = self._get_point(landmarks, self.NOSE, w, h)
        head_x = nose[0] / w
        head_y = nose[1] / h

        # Left Eye
        l_outer = self._get_point(landmarks, self.L_EYE[0], w, h)
        l_inner = self._get_point(landmarks, self.L_EYE[1], w, h)
        l_iris = self._get_point(landmarks, self.L_IRIS[0], w, h)
        l_width = np.linalg.norm(l_outer - l_inner)
        l_gaze_x = (l_iris[0] - l_outer[0]) / (l_width + 1e-6)
        
        l_top = self._get_point(landmarks, self.L_EYE[2], w, h)
        l_bottom = self._get_point(landmarks, self.L_EYE[3], w, h)
        l_height = np.linalg.norm(l_top - l_bottom)
        l_gaze_y = (l_iris[1] - l_top[1]) / (l_height + 1e-6)

        # Right Eye
        r_outer = self._get_point(landmarks, self.R_EYE[0], w, h)
        r_inner = self._get_point(landmarks, self.R_EYE[1], w, h)
        r_iris = self._get_point(landmarks, self.R_IRIS[0], w, h)
        r_width = np.linalg.norm(r_outer - r_inner)
        r_gaze_x = (r_iris[0] - r_outer[0]) / (r_width + 1e-6)

        r_top = self._get_point(landmarks, self.R_EYE[2], w, h)
        r_bottom = self._get_point(landmarks, self.R_EYE[3], w, h)
        r_height = np.linalg.norm(r_top - r_bottom)
        r_gaze_y = (r_iris[1] - r_top[1]) / (r_height + 1e-6)

        # Average Gaze
        gaze_x = (l_gaze_x + r_gaze_x) / 2.0
        gaze_y = (l_gaze_y + r_gaze_y) / 2.0

        l_ear = self._calculate_ear(landmarks, self.L_EYE, w, h)
        r_ear = self._calculate_ear(landmarks, self.R_EYE, w, h)

        return np.array([gaze_x, gaze_y, head_x, head_y]), l_ear, r_ear

    def calibrate_blinks(self, cap):
        print("Step 1: Blink Calibration")
        steps = [
            ("NEUTRAL (Eyes Open)", 3.0),
            ("LEFT CLOSED (Wink Left)", 3.0),
            ("RIGHT CLOSED (Wink Right)", 3.0),
            ("BOTH CLOSED (Tight Blink)", 3.0)
        ]
        
        data = []
        
        for msg, duration in steps:
            samples_l = []
            samples_r = []
            start_t = time.time()
            while time.time() - start_t < duration:
                ret, frame = cap.read()
                if not ret: break
                frame = cv2.flip(frame, 1)
                
                # Countdown
                remaining = int(duration - (time.time() - start_t))
                cv2.putText(frame, f"{msg}: {remaining}", (50, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.face_mesh.process(rgb)
                if results.multi_face_landmarks:
                    lm = results.multi_face_landmarks[0].landmark
                    _, l, r = self.get_features(lm, frame.shape[1], frame.shape[0])
                    samples_l.append(l)
                    samples_r.append(r)
                
                cv2.imshow("Calibration", frame)
                cv2.waitKey(1)
            
            avg_l = np.mean(samples_l) if samples_l else 0.0
            avg_r = np.mean(samples_r) if samples_r else 0.0
            data.append((avg_l, avg_r))
            print(f"  {msg} -> L={avg_l:.3f}, R={avg_r:.3f}")
            
            # Pause between steps
            time.sleep(0.5)

        # Unpack
        neutral_l, neutral_r = data[0]
        l_closed_l, _ = data[1] # Left EAR when Left Closed
        _, r_closed_r = data[2] # Right EAR when Right Closed
        
        # Set Thresholds
        # Threshold is midpoint between Neutral and Closed
        self.l_thresh = (neutral_l + l_closed_l) / 2.0
        self.r_thresh = (neutral_r + r_closed_r) / 2.0
        
        print(f"Blink Thresholds: L={self.l_thresh:.3f}, R={self.r_thresh:.3f}")
        return True

    def calibrate_gaze(self, cap):
        # 4x4 Grid for Maximum Accuracy (16 Points)
        points = []
        for y in np.linspace(0.05, 0.95, 4):
            for x in np.linspace(0.05, 0.95, 4):
                points.append((x, y))
        
        features_list = []
        targets_x_list = []
        targets_y_list = []

        for i, (px, py) in enumerate(points):
            target_x = int(px * self.screen_w)
            target_y = int(py * self.screen_h)
            
            feature_buffer = []
            stable_start_time = None
            CAPTURED = False
            
            while not CAPTURED:
                ret, frame = cap.read()
                if not ret: break
                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape
                
                display = np.zeros((self.screen_h, self.screen_w, 3), dtype=np.uint8)
                cv2.circle(display, (target_x, target_y), 25, (0, 255, 0), -1)
                
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.face_mesh.process(rgb)

                status_msg = f"Pt {i+1}/16: LOOK AT GREEN"
                color = (0, 255, 255)

                if results.multi_face_landmarks:
                    lm = results.multi_face_landmarks[0].landmark
                    feat, _, _ = self.get_features(lm, w, h)
                    
                    feature_buffer.append(feat)
                    if len(feature_buffer) > 15: feature_buffer.pop(0)
                    
                    if len(feature_buffer) == 15:
                        std_dev = np.std(feature_buffer, axis=0)
                        avg_std = np.mean(std_dev)
                        
                        if avg_std < 0.0035: # Very strict stability
                            status_msg = "STABLE..."
                            color = (0, 255, 0)
                            if stable_start_time is None:
                                stable_start_time = time.time()
                            elif time.time() - stable_start_time > 0.5:
                                avg_feat = np.mean(feature_buffer, axis=0)
                                gx, gy, hx, hy = avg_feat
                                # Quadratic + Cubic terms for better edge fitting? 
                                # Let's stick to Quadratic for robustness, maybe add interactions
                                poly_feat = [gx, gy, hx, hy, gx**2, gy**2, gx*gy, 1.0]
                                
                                features_list.append(poly_feat)
                                targets_x_list.append(target_x)
                                targets_y_list.append(target_y)
                                
                                CAPTURED = True
                                cv2.circle(display, (target_x, target_y), 35, (255, 255, 255), 5)
                                cv2.imshow("Calibration", display)
                                cv2.waitKey(200)
                        else:
                            status_msg = "HOLD STILL"
                            color = (0, 0, 255)
                            stable_start_time = None

                cv2.putText(display, status_msg, (target_x-100, target_y-50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.imshow("Calibration", display)
                if cv2.waitKey(1) == 27: return False

        X = np.array(features_list)
        Yx = np.array(targets_x_list)
        Yy = np.array(targets_y_list)

        try:
            lambda_reg = 0.001 # Lower regularization for tighter fit
            XTX = X.T @ X
            I = np.eye(XTX.shape[0])
            
            self.calibration_coeffs_x = np.linalg.inv(XTX + lambda_reg * I) @ X.T @ Yx
            self.calibration_coeffs_y = np.linalg.inv(XTX + lambda_reg * I) @ X.T @ Yy
            
            self.calibrated = True
            print("Calibration Computed.")
            return True
        except Exception as e:
            print(f"Calibration Failed: {e}")
            return False

    def run(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("No webcam found.")
            return

        cv2.namedWindow("Calibration", cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty("Calibration", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        
        if not self.calibrate_blinks(cap): return
        if not self.calibrate_gaze(cap): return
        
        cv2.destroyWindow("Calibration")

        print("Starting Cursor Control V4. Press 'q' to quit.")
        
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb)

            if results.multi_face_landmarks:
                lm = results.multi_face_landmarks[0].landmark
                feat, l_ear, r_ear = self.get_features(lm, w, h)
                
                # Update Buffers
                self.gaze_buffer.append(feat[:2]) # gaze_x, gaze_y
                self.head_buffer.append(feat[2:]) # head_x, head_y

                # --- 1. Cursor Movement (Anchor + Fixation System) ---
                # Only move if eyes are open
                if l_ear > self.l_thresh and r_ear > self.r_thresh:
                    gx, gy, hx, hy = feat
                    poly_feat = np.array([gx, gy, hx, hy, gx**2, gy**2, gx*gy, 1.0])
                    
                    raw_tx = np.dot(poly_feat, self.calibration_coeffs_x)
                    raw_ty = np.dot(poly_feat, self.calibration_coeffs_y)
                    
                    cx, cy = self.screen_w/2, self.screen_h/2
                    tx = cx + (raw_tx - cx) * self.SPEED_FACTOR_X
                    ty = cy + (raw_ty - cy) * self.SPEED_FACTOR_Y
                    
                    tx = max(0, min(self.screen_w, tx))
                    ty = max(0, min(self.screen_h, ty))

                    t = time.time()
                    sx = self.filter_x(t, tx)
                    sy = self.filter_y(t, ty)
                    
                    # Fixation / Staring Logic
                    is_staring = False
                    is_head_moving = False
                    
                    if len(self.gaze_buffer) >= 5:
                        gaze_std = np.std(self.gaze_buffer, axis=0)
                        if np.mean(gaze_std) < self.FIXATION_THRESHOLD:
                            is_staring = True
                            
                    if len(self.head_buffer) >= 5:
                        head_std = np.std(self.head_buffer, axis=0)
                        if np.mean(head_std) > self.HEAD_MOVE_THRESHOLD:
                            is_head_moving = True

                    # Anchor Logic
                    dist = math.hypot(sx - self.last_stable_x, sy - self.last_stable_y)
                    
                    if self.is_anchored:
                        # Break anchor if:
                        # 1. Moved far enough AND
                        # 2. NOT staring (eyes are moving) OR Head is moving intentionally
                        if dist > self.ANCHOR_DIST and (not is_staring or is_head_moving):
                            self.is_anchored = False
                            self.last_stable_x = sx
                            self.last_stable_y = sy
                            pyautogui.moveTo(sx, sy)
                    else:
                        # Moving freely
                        # Re-anchor if:
                        # 1. Movement is small OR
                        # 2. Staring detected (eyes fixed)
                        if dist < 10.0 or is_staring: 
                            self.is_anchored = True
                        else:
                            self.last_stable_x = sx
                            self.last_stable_y = sy
                            pyautogui.moveTo(sx, sy)
                else:
                    # Eyes closed -> Freeze (Anchor)
                    self.is_anchored = True

                # --- 2. Blink Logic (Independent Eyes + Consecutive Frames) ---
                status_text = ""
                
                # Left Eye
                if self.left_state == 0:
                    if l_ear < self.l_thresh:
                        self.l_closed_frames += 1
                        if self.l_closed_frames >= self.FRAMES_TO_CONFIRM_CLOSE:
                            self.left_state = 1
                            self.left_close_time = time.time()
                    else:
                        self.l_closed_frames = 0
                elif self.left_state == 1:
                    if l_ear > (self.l_thresh + 0.05): # Hysteresis
                        duration = time.time() - self.left_close_time
                        if duration < self.SCROLL_THRESHOLD:
                             # Single Click Only
                             pyautogui.click()
                             status_text = "LEFT CLICK"
                        self.left_state = 0
                        self.l_closed_frames = 0
                    elif time.time() - self.left_close_time > self.SCROLL_THRESHOLD:
                        self.left_state = 2
                elif self.left_state == 2:
                    if l_ear > (self.l_thresh + 0.05):
                        self.left_state = 0
                        self.l_closed_frames = 0
                    else:
                        pyautogui.scroll(self.SCROLL_SPEED)
                        status_text = "SCROLL UP"
                
                # Right Eye
                if self.right_state == 0:
                    if r_ear < self.r_thresh:
                        self.r_closed_frames += 1
                        if self.r_closed_frames >= self.FRAMES_TO_CONFIRM_CLOSE:
                            self.right_state = 1
                            self.right_close_time = time.time()
                    else:
                        self.r_closed_frames = 0
                elif self.right_state == 1:
                    if r_ear > (self.r_thresh + 0.05):
                        duration = time.time() - self.right_close_time
                        if duration < self.SCROLL_THRESHOLD:
                             # Right Click Only
                             pyautogui.click(button='right')
                             status_text = "RIGHT CLICK"
                        self.right_state = 0
                        self.r_closed_frames = 0
                    elif time.time() - self.right_close_time > self.SCROLL_THRESHOLD:
                        self.right_state = 2
                elif self.right_state == 2:
                    if r_ear > (self.r_thresh + 0.05):
                        self.right_state = 0
                        self.r_closed_frames = 0
                    else:
                        pyautogui.scroll(-self.SCROLL_SPEED)
                        status_text = "SCROLL DOWN"

                # Visual Feedback
                color = (0, 255, 0) if self.is_anchored else (0, 255, 255)
                cv2.circle(frame, (int(feat[0]*w + feat[2]*w), int(feat[1]*h + feat[3]*h)), 5, color, -1)
                
                if status_text:
                    cv2.putText(frame, status_text, (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                
                if self.debug_mode:
                     cv2.putText(frame, f"V4 | Anchor: {self.is_anchored}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

            cv2.imshow("Eye Cursor V4", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                self.debug_mode = not self.debug_mode

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    controller = EyeCursorV4()
    controller.run()
