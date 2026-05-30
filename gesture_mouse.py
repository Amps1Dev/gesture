import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pynput.mouse import Button, Controller
import numpy as np
import time
import os
import urllib.request
import subprocess

# ─────────────────────────────────────────
#  MODEL DOWNLOAD
# ─────────────────────────────────────────
model_path = "hand_landmarker.task"
if not os.path.exists(model_path):
    print("Downloading model (~9MB)...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, model_path)
    print("Done!")

# ─────────────────────────────────────────
#  SCREEN SIZE
# ─────────────────────────────────────────
def get_screen_size():
    try:
        out = subprocess.check_output(
            ['xrandr', '--current'], stderr=subprocess.DEVNULL
        ).decode()
        for line in out.splitlines():
            if '*' in line:
                parts = line.strip().split()[0].split('x')
                return int(parts[0]), int(parts[1])
    except:
        pass
    return 1920, 1080

SCREEN_W, SCREEN_H = get_screen_size()
print(f"Screen: {SCREEN_W}x{SCREEN_H}")

# ─────────────────────────────────────────
#  SETTINGS
# ─────────────────────────────────────────
CLICK_THRESHOLD   = 0.052   # Pinch distance to trigger click
CLICK_COOLDOWN    = 0.5     # Seconds between clicks
DRAG_HOLD_TIME    = 0.5     # Hold fist this long to start drag
ALPHA_FAST        = 0.65    # Smoothing when moving fast
ALPHA_SLOW        = 0.18    # Smoothing when moving slow
SPEED_THRESHOLD   = 14      # px/frame above this = fast movement
DEAD_ZONE         = 1.8     # Ignore movement below this (px)
SCROLL_SPEED      = 20      # Scroll sensitivity

# Mini window size (corner widget)
MINI_W, MINI_H = 220, 165

# ─────────────────────────────────────────
#  STATE
# ─────────────────────────────────────────
mouse             = Controller()
smooth_x          = float(SCREEN_W // 2)
smooth_y          = float(SCREEN_H // 2)
last_left_click   = 0
last_right_click  = 0
prev_left_pinch   = False
prev_right_pinch  = False
is_dragging       = False
drag_start_time   = 0
fist_start_time   = 0
prev_scroll_y     = None
current_gesture   = "NONE"

# ─────────────────────────────────────────
#  FINGER STATE DETECTION
# ─────────────────────────────────────────
# Landmark indices: tip, pip (one joint below tip)
TIPS = [8,  12, 16, 20]   # index, middle, ring, pinky tips
PIPS = [6,  10, 14, 18]   # their PIP joints

def get_fingers_up(hand):
    """
    Returns dict of which fingers are extended.
    Thumb uses x-axis comparison (moves sideways).
    Others use y-axis (tip above PIP = up).
    """
    # Thumb: tip.x < IP.x means extended (for right hand, mirrored)
    thumb = 1 if hand[4].x < hand[3].x else 0

    others = []
    for tip_idx, pip_idx in zip(TIPS, PIPS):
        others.append(1 if hand[tip_idx].y < hand[pip_idx].y else 0)

    return {
        'thumb':  thumb,
        'index':  others[0],
        'middle': others[1],
        'ring':   others[2],
        'pinky':  others[3],
    }

def detect_gesture(hand, fingers):
    """
    Classify current hand gesture.
    Returns a string label.
    """
    t = fingers['thumb']
    i = fingers['index']
    m = fingers['middle']
    r = fingers['ring']
    p = fingers['pinky']

    # Distances for pinch detection
    left_dist  = get_dist(hand[8], hand[4])   # index + thumb
    right_dist = get_dist(hand[12], hand[4])  # middle + thumb

    # Left click pinch
    if left_dist < CLICK_THRESHOLD:
        return "LEFT_PINCH"

    # Right click pinch
    if right_dist < CLICK_THRESHOLD:
        return "RIGHT_PINCH"

    # Fist — all fingers curled (drag)
    if i == 0 and m == 0 and r == 0 and p == 0:
        return "FIST"

    # Peace sign — index + middle up, others down (scroll)
    if i == 1 and m == 1 and r == 0 and p == 0:
        return "PEACE"

    # Pointing — only index up (move)
    if i == 1 and m == 0 and r == 0 and p == 0:
        return "POINT"

    # Open hand or unrecognized — still move
    return "OPEN"

def get_dist(lm1, lm2):
    return np.sqrt((lm1.x - lm2.x)**2 + (lm1.y - lm2.y)**2)

# ─────────────────────────────────────────
#  HAND CONNECTIONS (for drawing skeleton)
# ─────────────────────────────────────────
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]

GESTURE_COLORS = {
    "POINT":       (0, 255, 0),
    "LEFT_PINCH":  (0, 255, 100),
    "RIGHT_PINCH": (0, 100, 255),
    "PEACE":       (255, 255, 0),
    "FIST":        (0, 165, 255),
    "OPEN":        (200, 200, 200),
    "NONE":        (100, 100, 100),
}

# ─────────────────────────────────────────
#  MEDIAPIPE SETUP
# ─────────────────────────────────────────
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
    running_mode=vision.RunningMode.VIDEO
)
landmarker = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 60)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Position mini window top-right corner
cv2.namedWindow("Gesture Mouse", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Gesture Mouse", MINI_W, MINI_H)
cv2.moveWindow("Gesture Mouse", SCREEN_W - MINI_W - 10, 10)

print("=" * 42)
print("      Gesture Mouse — Running")
print("=" * 42)
print("  ☝️  Point (index up)    → Move")
print("  🤏 Index + Thumb        → Left Click")
print("  🤏 Middle + Thumb       → Right Click")
print("  ✌️  Peace sign          → Scroll")
print("  ✊ Fist                 → Drag & Drop")
print("  Q                      → Quit")
print("=" * 42)

# ─────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    now = time.time()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(mp_img, int(now * 1000))

    current_gesture = "NONE"

    if result.hand_landmarks:
        for hand in result.hand_landmarks:

            fingers = get_fingers_up(hand)
            gesture = detect_gesture(hand, fingers)
            current_gesture = gesture

            # ── Cursor position from index fingertip ──
            index = hand[8]
            raw_x = np.interp(index.x, [0.05, 0.95], [0, SCREEN_W])
            raw_y = np.interp(index.y, [0.05, 0.95], [0, SCREEN_H])

            # Dynamic smoothing
            speed = np.sqrt((raw_x - smooth_x)**2 + (raw_y - smooth_y)**2)
            alpha = ALPHA_FAST if speed > SPEED_THRESHOLD else ALPHA_SLOW
            new_x = smooth_x + alpha * (raw_x - smooth_x)
            new_y = smooth_y + alpha * (raw_y - smooth_y)

            # Dead zone
            if abs(new_x - smooth_x) > DEAD_ZONE or abs(new_y - smooth_y) > DEAD_ZONE:
                smooth_x, smooth_y = new_x, new_y

            # ─────────────────────────────
            #  GESTURE ACTIONS
            # ─────────────────────────────

            # POINT or OPEN → just move cursor
            if gesture in ("POINT", "OPEN"):
                if is_dragging:
                    mouse.release(Button.left)
                    is_dragging = False
                mouse.position = (int(smooth_x), int(smooth_y))

            # LEFT PINCH → left click
            elif gesture == "LEFT_PINCH":
                mouse.position = (int(smooth_x), int(smooth_y))
                if not prev_left_pinch and now - last_left_click > CLICK_COOLDOWN:
                    mouse.click(Button.left, 1)
                    last_left_click = now
                    print("LEFT CLICK")
                prev_left_pinch = True
            else:
                prev_left_pinch = False

            # RIGHT PINCH → right click
            if gesture == "RIGHT_PINCH":
                mouse.position = (int(smooth_x), int(smooth_y))
                if not prev_right_pinch and now - last_right_click > CLICK_COOLDOWN:
                    mouse.click(Button.right, 1)
                    last_right_click = now
                    print("RIGHT CLICK")
                prev_right_pinch = True
            else:
                prev_right_pinch = False

            # PEACE → scroll
            if gesture == "PEACE":
                middle = hand[12]
                if prev_scroll_y is not None:
                    delta = middle.y - prev_scroll_y
                    if abs(delta) > 0.003:
                        mouse.scroll(0, int(delta * -SCROLL_SPEED))
                prev_scroll_y = middle.y
            else:
                prev_scroll_y = None

            # FIST → drag & drop
            if gesture == "FIST":
                if not is_dragging:
                    if fist_start_time == 0:
                        fist_start_time = now
                    elif now - fist_start_time > DRAG_HOLD_TIME:
                        mouse.press(Button.left)
                        is_dragging = True
                        print("DRAG START")
                else:
                    mouse.position = (int(smooth_x), int(smooth_y))
            else:
                if is_dragging:
                    mouse.release(Button.left)
                    is_dragging = False
                    print("DROPPED")
                fist_start_time = 0

            # ── Draw skeleton on mini window ──
            mini = cv2.resize(frame, (MINI_W, MINI_H))
            mh, mw, _ = mini.shape
            color = GESTURE_COLORS.get(gesture, (200, 200, 200))

            for s, e in HAND_CONNECTIONS:
                x1 = int(hand[s].x * mw)
                y1 = int(hand[s].y * mh)
                x2 = int(hand[e].x * mw)
                y2 = int(hand[e].y * mh)
                cv2.line(mini, (x1, y1), (x2, y2), (180, 180, 180), 1)

            for lm in hand:
                cx, cy = int(lm.x * mw), int(lm.y * mh)
                cv2.circle(mini, (cx, cy), 2, color, -1)

            # Gesture label on mini window
            cv2.rectangle(mini, (0, mh - 22), (mw, mh), (0, 0, 0), -1)
            label = gesture.replace("_", " ")
            if is_dragging:
                label = "DRAGGING"
                color = (0, 165, 255)
            cv2.putText(mini, label, (6, mh - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            cv2.imshow("Gesture Mouse", mini)
    else:
        # No hand detected — show blank mini window
        blank = np.zeros((MINI_H, MINI_W, 3), dtype=np.uint8)
        cv2.putText(blank, "No hand detected", (10, MINI_H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1)
        cv2.imshow("Gesture Mouse", blank)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ── Cleanup ──
if is_dragging:
    mouse.release(Button.left)
cap.release()
cv2.destroyAllWindows()
landmarker.close()
print("Closed cleanly.")