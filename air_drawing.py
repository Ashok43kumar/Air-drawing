# air_drawing.py
"""
Air Drawing Canvas using MediaPipe + OpenCV
Features:
 - Draw with index finger (index up, middle down)
 - Selection mode (index+middle up): choose color / change brush size at top palette
 - Clear canvas: make a fist (no fingers up)
 - Save canvas: thumb + index up
Author: Gesture Gaming - Hackverse
"""

import cv2
import numpy as np
import mediapipe as mp
import time
import os

# ---------- Settings ----------
CAM_WIDTH, CAM_HEIGHT = 1280, 720
COLORS = [(255, 0, 255), (255, 0, 0), (0, 255, 0), (0, 0, 0), (0, 255, 255)]
COLOR_NAMES = ["Magenta", "Blue", "Green", "Eraser(Black)", "Yellow"]
BRUSH_SIZES = [5, 10, 20, 40]
PALETTE_HEIGHT = 80
SAVE_DIR = "drawings"
os.makedirs(SAVE_DIR, exist_ok=True)

# ---------- MediaPipe init ----------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

# ---------- helper functions ----------
TIP_IDS = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky

def fingers_up(hand_landmarks):
    """Return list of 5 ints: 1 if finger is up else 0. [thumb, index, middle, ring, pinky]"""
    lm = hand_landmarks.landmark
    fingers = [0]*5
    # Thumb: compare tip x to ip x depends on handness; use slope approx: tip.x < ip.x => thumb is open (for right hand)
    # We'll use a simple heuristic: compare tip and mcp for thumb by x coordinate
    if lm[TIP_IDS[0]].x < lm[TIP_IDS[0]-1].x:  # thumb tip < ip.x => extended (works for many cases)
        fingers[0] = 1
    # Other fingers: tip y < pip y => finger is up (y grows downwards)
    for i, tip_id in enumerate(TIP_IDS[1:], start=1):
        if lm[tip_id].y < lm[tip_id - 2].y:
            fingers[i] = 1
    return fingers

def draw_palette(img, current_color_idx, current_brush_idx):
    h, w = img.shape[:2]
    # Draw palette background
    cv2.rectangle(img, (0, 0), (w, PALETTE_HEIGHT), (50, 50, 50), -1)
    # Draw color boxes
    spacing = 20
    box_w = 120
    x = spacing
    for i, col in enumerate(COLORS):
        rect_tl = (x, 10)
        rect_br = (x + box_w, PALETTE_HEIGHT - 10)
        cv2.rectangle(img, rect_tl, rect_br, col, -1)
        # outline
        thickness = 4 if i == current_color_idx else 1
        cv2.rectangle(img, rect_tl, rect_br, (255,255,255), thickness)
        # name
        cv2.putText(img, COLOR_NAMES[i], (x+5, PALETTE_HEIGHT-18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        x += box_w + spacing
    # Brush size boxes
    x = w - (len(BRUSH_SIZES) * 60) - spacing
    for i, bs in enumerate(BRUSH_SIZES):
        cx = x + 30
        cy = PALETTE_HEIGHT//2
        cv2.circle(img, (cx, cy), bs, (255,255,255), -1 if i==current_brush_idx else 2)
        x += 60
    # instruction
    cv2.putText(img, "Index=Draw | Index+Middle=Select | Fist=Clear | Thumb+Index=Save", (10, PALETTE_HEIGHT+20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
    return img

def save_canvas(canvas):
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    filename = os.path.join(SAVE_DIR, f"drawing_{timestamp}.png")
    cv2.imwrite(filename, canvas)
    return filename

# ---------- Main ----------
cap = cv2.VideoCapture(0)
cap.set(3, CAM_WIDTH)
cap.set(4, CAM_HEIGHT)

canvas = np.zeros((CAM_HEIGHT, CAM_WIDTH, 3), dtype=np.uint8)
prev_x, prev_y = None, None
current_color_idx = 0
current_brush_idx = 1  # index in BRUSH_SIZES
last_save_time = 0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera not accessible")
            break
        frame = cv2.flip(frame, 1)  # mirror
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        # Draw the palette on the frame
        display = frame.copy()
        display = draw_palette(display, current_color_idx, current_brush_idx)

        if res.multi_hand_landmarks:
            hand_landmarks = res.multi_hand_landmarks[0]
            h, w = frame.shape[:2]
            # draw landmarks (optional, can be commented out)
            mp_drawing.draw_landmarks(display, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                                      mp_drawing.DrawingSpec(color=(80,80,80), thickness=1, circle_radius=2),
                                      mp_drawing.DrawingSpec(color=(80,80,80), thickness=1))
            lm = hand_landmarks.landmark
            # get index tip coords
            ix = int(lm[8].x * w)
            iy = int(lm[8].y * h)
            # get thumb tip coords
            tx = int(lm[4].x * w)
            ty = int(lm[4].y * h)

            finger_states = fingers_up(hand_landmarks)
            # finger_states: [thumb, index, middle, ring, pinky]

            # Modes:
            # Selection mode: index and middle up
            if finger_states[1] == 1 and finger_states[2] == 1:
                prev_x, prev_y = None, None
                # if index finger in palette region -> select color/brush
                if iy < PALETTE_HEIGHT:
                    # choose color by x position
                    spacing = 20
                    box_w = 120
                    x0 = spacing
                    for i in range(len(COLORS)):
                        if x0 < ix < x0 + box_w:
                            current_color_idx = i
                        x0 += box_w + spacing
                    # choose brush by right side
                    x_brush_start = w - (len(BRUSH_SIZES) * 60) - spacing
                    if ix > x_brush_start:
                        # map to brush boxes
                        rel = ix - x_brush_start
                        idx = rel // 60
                        if 0 <= idx < len(BRUSH_SIZES):
                            current_brush_idx = int(idx)
                # indicate selection circle
                cv2.circle(display, (ix, iy), 15, (255,255,255), 2)
                cv2.putText(display, "Selection Mode", (10, PALETTE_HEIGHT+45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220,220,220), 2)

            # Draw mode: index up, middle down
            elif finger_states[1] == 1 and finger_states[2] == 0:
                color = COLORS[current_color_idx]
                brush = BRUSH_SIZES[current_brush_idx]
                cv2.circle(display, (ix, iy), 8, color, -1)
                # draw on canvas
                if prev_x is None and prev_y is None:
                    prev_x, prev_y = ix, iy
                cv2.line(canvas, (prev_x, prev_y), (ix, iy), color, brush)
                prev_x, prev_y = ix, iy

            else:
                # no drawing - reset previous
                prev_x, prev_y = None, None

            # Clear canvas if fist (no fingers up)
            if sum(finger_states) == 0:
                # small delay visual
                overlay = display.copy()
                cv2.putText(overlay, "Clearing canvas...", (CAM_WIDTH//3, CAM_HEIGHT//2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
                cv2.addWeighted(overlay, 0.6, display, 0.4, 0, display)
                canvas = np.zeros((CAM_HEIGHT, CAM_WIDTH, 3), dtype=np.uint8)
                time.sleep(0.3)  # small pause to avoid instant repeated clear

            # Save canvas: thumb + index up
            if finger_states[0] == 1 and finger_states[1] == 1:
                # Debounce saving (once per 1.5s)
                now = time.time()
                if now - last_save_time > 1.5:
                    # Combine frame and canvas and save
                    # remove palette region from saving (optional) -> we save only the canvas content
                    save_name = save_canvas(canvas)
                    last_save_time = now
                    cv2.putText(display, f"Saved: {save_name}", (10, CAM_HEIGHT - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        # Combine display frame and canvas: overlay canvas on top of display
        # We want the drawing to appear on top and be semi-transparent: since canvas is black bg we can mask non-black
        mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(mask, 10, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)
        bg = cv2.bitwise_and(display, display, mask=mask_inv)
        fg = cv2.bitwise_and(canvas, canvas, mask=mask)
        out = cv2.add(bg, fg)

        # show
        cv2.imshow("Gesture Gaming - Air Drawing Canvas", out)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC to exit
            break
        elif key == ord('c'):  # manual clear
            canvas = np.zeros((CAM_HEIGHT, CAM_WIDTH, 3), dtype=np.uint8)

finally:
    cap.release()
    cv2.destroyAllWindows()
    hands.close()