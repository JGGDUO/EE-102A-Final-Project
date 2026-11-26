""" Current Controls:
    b / s / i   switch mode: Blur, Sharpen, Interpolate
    Left-click  on the left image sets the zoom center
    *These will be repalced by hardware
"""
import cv2
import numpy as np
from Functions import functions
import serial
import time

IMAGE_PATH = r"C:\Stanford Files\EE-102A-Final-Project\Test_Media\test_picture2.jpg"
ZOOM_MAX = functions.MAX_LVL
# Display sizes, changeable ny user
MAX_DISPLAY_W = 1920    
MAX_DISPLAY_H = 1080
WIN = "Test Bench"

# Image Set Up
img_arr = cv2.imread(IMAGE_PATH)
if img_arr is None:
    raise FileNotFoundError(IMAGE_PATH)
img_arr = img_arr.astype(np.float32) / 255.0
img_arr = functions.downsample(img_arr)
img_arr = np.clip(img_arr, 0, 1).astype(np.float32)

# Picture Dimensions
rows, cols, _ = img_arr.shape
side = np.sqrt(rows * cols)

# The image never changes, so its spectrum is computed once and reused by every blur/sharpen
f_img = functions.image_spectrum(img_arr)

# Sets up a version of the image appropiate to the display constraints set by user
scale = min(1.0, MAX_DISPLAY_W / (2 * cols), MAX_DISPLAY_H / rows)
disp_w, disp_h = int(cols * scale), int(rows * scale)
disp_im = functions.downsample(img_arr, Mode="Display", Dimension=(MAX_DISPLAY_W, MAX_DISPLAY_H))
disp_im = (np.clip(disp_im, 0, 1) * 255).astype(np.uint8)

# Keeps track of the mode and the cols
state = {"mode": "Blur", "x": cols // 2, "y": rows // 2}
cache = {"settings": None, "result": None} 


def compute(mode, lvl, zoom, cx, cy):
    # Runs the selected function at the original resolution
    if mode == "Blur":
        sigma = max(0.5, functions.BLUR_MAX_FRAC * (lvl / functions.MAX_LVL) * side)
        res = functions.transformed_image(functions.gaussian_kernel(sigma), img_arr, f_img)
        title = f"Blurry (level {lvl})"
    elif mode == "Sharpen":
        sigma = max(1.0, functions.SHARP_SIGMA_FRAC * side)
        res = functions.transformed_image(functions.sharpness_kernel(sigma, lvl), img_arr, f_img)
        title = f"Sharp (level {lvl})"
    else:
        res = functions.interpolation(img_arr, cx, cy, zoom)
        title = f"Interpolated {zoom}x"
        
    res = np.pad(res, ((0, rows - res.shape[0]), (0, cols - res.shape[1]), (0, 0)))
    # Sets up a version of the image appropiate to the display constraints set by user
    res = functions.downsample(res, Mode="Display", Dimension=(MAX_DISPLAY_W, MAX_DISPLAY_H))
    return (np.clip(res, 0, 1) * 255).astype(np.uint8), title


def draw():
    """Builds the side-by-side view, recomputing the filter only if a setting changed."""

    #NOTE These are the only three components that will change due to the addition of the serial
    lvl = cv2.getTrackbarPos("Level", WIN)
    zoom = cv2.getTrackbarPos("Zoom", WIN)
    mode = state["mode"]


    # The zoom center only matters for Interpolate, so clicking doesn't re-blur
    settings = (mode, lvl) if mode != "Interpolate" else (mode, zoom, state["x"], state["y"])
    if cache["settings"] != settings:
        cv2.setWindowTitle(WIN, f"{WIN} - computing...")
        cv2.waitKey(1)
        cache["result"] = compute(mode, lvl, zoom, state["x"], state["y"])
        cache["settings"] = settings
    res_disp, title = cache["result"]

    left = disp_im.copy()
    if mode == "Interpolate":
        # Outlines the zoomed region on the original image (same bounds as functions.interpolation)
        top, lft, win_r, win_c = functions.window_bounds(rows, cols, state["x"], state["y"], zoom)
        p1 = (int(lft * scale), int(top * scale))
        p2 = (int((lft + win_c) * scale), int((top + win_r) * scale))
        cv2.rectangle(left, p1, p2, (0, 0, 255), 2)

    right = res_disp.copy()
    label(left, "Original (click to set zoom center)")
    label(right, title)
    cv2.imshow(WIN, np.hstack([left, right]))
    cv2.setWindowTitle(WIN, f"{WIN} - [b]lur [s]harpen [i]nterpolate [q]uit")


def label(img, text):
    """Draws a title with a dark outline so it reads on any background."""
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


def on_mouse(event, x, y, flags, param):
    """Sets the zoom center (in full-resolution pixels) when the left image is clicked."""
    if event == cv2.EVENT_LBUTTONDOWN and x < disp_w:
        state["x"] = min(int(x / scale), cols - 1)
        state["y"] = min(int(y / scale), rows - 1)


with serial.Serial(port='COM3', baudrate=9600, timeout=1) as ser:

    # NOTE make a parsing algorithm for the input
    #NOTE Id

    # NOTE It might be worth keeping this and trying to sync it with serial console
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar("Level", WIN, 5, functions.MAX_LVL, lambda v: None)
    cv2.setTrackbarMin("Level", WIN, 1)
    cv2.createTrackbar("Zoom", WIN, 1, ZOOM_MAX, lambda v: None)
    cv2.setTrackbarMin("Zoom", WIN, 1)
    cv2.setMouseCallback(WIN, on_mouse)

    # NOTE Entirely depndent on the serial input

    keys = {ord("b"): "Blur", ord("s"): "Sharpen", ord("i"): "Interpolate"}
    while True:
        draw()
        #NOTE, this is the code that gets the keys
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in keys:
            state["mode"] = keys[key]

    cv2.destroyAllWindows()

    """
    Sample Serial code:
        time.sleep(2)  # Wait for microcontroller (e.g., Arduino) reset on connection

    # Writing data (must be encoded as bytes)
    ser.write(b'HELLO\n')

    # Reading a line of incoming data (until '\n' or timeout)
    raw_line = ser.readline()
    if raw_line:
        decoded_line = raw_line.decode('utf-8').strip()
        print("Received:", decoded_line)
    """
