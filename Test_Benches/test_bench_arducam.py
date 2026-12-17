""" Hardware Controls (10-byte packets from the STM32):
    Intensity button  steps up by 1 (wraps back to 1). What it changes depends on the mode:
                        Interpolate          -> Zoom factor
                        Blur / Sharpen / Edges -> Intensity of that filter
    Mode button       cycles Blur -> Sharpen -> Interpolate -> Edges
    Joystick          moves the zoom center (shown on the X / Y sliders)

    Zoom is kept when the mode changes, so Blur / Sharpen / Edges run on the zoomed-in image.
    q / Esc quits.
"""
import struct
import sys
from pathlib import Path
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[1]   # project folder, one level above Test_Benches
sys.path.insert(0, str(ROOT))                # lets Python find the Functions folder
from Functions import functions
import serial

PORT = "/dev/ttyACM0"      # change to your port
BAUD = 115200      # must match the STM32 setting

# Packet from the STM32: five 16-bit words, low byte first (10 bytes)
#   [sync 0xAA55][intensity button][mode button][x][y]
SYNC = 0xAA55
SYNC_BYTES = SYNC.to_bytes(2, "little")   # b"\x55\xAA", the order it arrives in
PKT_FMT = "<5H"                           # <: low byte first, 5H: five unsigned 16-bit values
PKT_LEN = struct.calcsize(PKT_FMT)        # = 10 bytes, always matches PKT_FMT
ADC_MAX = 4095

# Joystick tuning
JOY_CENTER = 2048      # ADC reading at rest
JOY_DEADZONE = 300     # ignore small wobble around the center
JOY_SPEED = 0.02       # fraction of the image the center moves per frame at full tilt


IMAGE_PATH = str(ROOT / "Test_Media" / "test_picture2.jpg")
INTENSITY_MAX = functions.MAX_LVL   # top of the Intensity range
ZOOM_MAX = functions.MAX_LVL        # top of the Zoom range (1 = no zoom)
# Display sizes, changeable ny user
MAX_DISPLAY_W = 1280    
MAX_DISPLAY_H = 720
WIN = "Test Bench"

# PiCamera Setup
from picamera2 import Picamera2, Preview
import time

picam2 = Picamera2()

config = picam2.create_video_configuration(
    main={"size": (640, 480), "format": "RGB888"},
    controls={"FrameRate": 24},  # Lock hardware capture to 24 Hz
)
picam2.configure(config)

picam2.start()
time.sleep(1)  # Wait for the camera to warm up

# Image Set Up
img_arr = picam2.capture_array("main")
if img_arr is None:
    raise FileNotFoundError(IMAGE_PATH)
img_arr = img_arr.astype(np.float32) / 255.0
img_arr = functions.downsample(img_arr)
img_arr = np.clip(img_arr, 0, 1).astype(np.float32)

# Picture Dimensions
rows, cols, _ = img_arr.shape
side = np.sqrt(rows * cols)

''' This is fine for static pictures not for arducam'''
# The image never changes, so its spectrum is computed once and reused by every blur/sharpen
f_img = functions.image_spectrum(img_arr)

# Sets up a version of the image appropiate to the display constraints set by user
scale = min(1.0, MAX_DISPLAY_W / (2 * cols), MAX_DISPLAY_H / rows)
disp_w, disp_h = int(cols * scale), int(rows * scale)
disp_im = functions.downsample(img_arr, Mode="Display", Dimension=(MAX_DISPLAY_W, MAX_DISPLAY_H))
disp_im = (np.clip(disp_im, 0, 1) * 255).astype(np.uint8)

# Keeps track of the mode and the cols
state = {"mode": "Blur", "x": cols // 2, "y": rows // 2, "intensity": 1, "zoom": 1,
         "joy": (JOY_CENTER, JOY_CENTER)}
cache: dict = {"settings": None, "result": None}


def compute(mode, intensity, zoom, cx, cy):
    """Zooms into (cx, cy) first, then runs the current filter on the zoomed image.
    Interpolate mode shows the zoom alone; the other modes filter on top of it."""
    # ---- Step 1: zoom (skipped at 1x) ----
    if zoom > 1:
        base = functions.interpolation(img_arr, cx, cy, zoom)
        base = np.pad(base, ((0, rows - base.shape[0]), (0, cols - base.shape[1]), (0, 0)))
        f_base = None      # new image, so its spectrum has to be recomputed
        title = f"Zoom {zoom}x"
    else:
        base = img_arr
        f_base = f_img     # unzoomed: reuse the spectrum computed at startup
        title = "No zoom"

    # ---- Step 2: filter the (possibly zoomed) image ----
    if mode == "Blur":
        sigma = max(0.5, functions.BLUR_MAX_FRAC * (intensity / functions.MAX_LVL) * side)
        res = functions.transformed_image(functions.gaussian_kernel(sigma), base, f_base)
        title += f", Blur {intensity}"
    elif mode == "Sharpen":
        sigma = max(1.0, functions.SHARP_SIGMA_FRAC * side)
        res = functions.transformed_image(functions.sharpness_kernel(sigma, intensity), base, f_base)
        title += f", Sharpen {intensity}"
    elif mode == "Edges":
        res = functions.edge_detect(base, intensity, f_base)
        title += f", Edges {intensity}"
    else:  # Interpolate: zoom only
        res = base

    res = np.pad(res, ((0, rows - res.shape[0]), (0, cols - res.shape[1]), (0, 0)))
    # Sets up a version of the image appropiate to the display constraints set by user
    res = functions.downsample(res, Mode="Display", Dimension=(MAX_DISPLAY_W, MAX_DISPLAY_H))
    return (np.clip(res, 0, 1) * 255).astype(np.uint8), title


def draw():
    """Builds the side-by-side view, recomputing the filter only if a setting changed."""
    intensity = state["intensity"]
    zoom = state["zoom"]
    mode = state["mode"]
    # The zoom center only matters when zoomed in, so moving the joystick at 1x doesn't recompute
    if zoom > 1:
        settings = (mode, intensity, zoom, state["x"], state["y"])
    else:
        settings = (mode, intensity, zoom)

    if cache["settings"] != settings:
        cv2.waitKey(1)
        cache["result"] = compute(mode, intensity, zoom, state["x"], state["y"])
        cache["settings"] = settings
    res_disp, title = cache["result"]

    left = disp_im.copy()
    if zoom > 1:
        # Outlines the zoomed region on the original image (same bounds as functions.interpolation)
        top, lft, win_r, win_c = functions.window_bounds(rows, cols, state["x"], state["y"], zoom)
        p1 = (int(lft * scale), int(top * scale))
        p2 = (int((lft + win_c) * scale), int((top + win_r) * scale))
        cv2.rectangle(left, p1, p2, (0, 0, 255), 2)

    right = res_disp.copy()
    label(left, "Original Image")
    label(right, title)
    cv2.imshow(WIN, np.hstack([left, right]))
    cv2.setWindowTitle(WIN, f"{WIN} - {mode} - [q]uit")


def label(img, text):
    """Draws a title with a dark outline so it reads on any background."""
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
# Display-only sliders: they show the hardware state and snap back if dragged
cv2.createTrackbar("Intensity", WIN, state["intensity"], INTENSITY_MAX, lambda v: None)
cv2.setTrackbarMin("Intensity", WIN, 1)
cv2.createTrackbar("Zoom", WIN, state["zoom"], ZOOM_MAX, lambda v: None)
cv2.setTrackbarMin("Zoom", WIN, 1)
cv2.createTrackbar("X", WIN, state["x"], cols - 1, lambda v: None)
cv2.createTrackbar("Y", WIN, state["y"], rows - 1, lambda v: None)

ser_in = serial.Serial(PORT, BAUD, timeout=0)   # non-blocking reads
ser_in.reset_input_buffer()              # drop any half-received junk
rx_buf = bytearray()

MODES = ["Blur", "Sharpen", "Interpolate", "Edges"]


def read_packets():
    """Reads all waiting bytes and returns every complete, valid packet as
    (intensity, mode, x, y). Resyncs on the 0xAA55 word if the stream gets out of step."""
    global rx_buf
    rx_buf += ser_in.read(ser_in.in_waiting or 1)
    packets = []
    while len(rx_buf) >= PKT_LEN:
        if rx_buf[:2] != SYNC_BYTES:
            del rx_buf[0]                      # not the start of a packet, skip a byte
            continue
        _, intensity, mode, x, y = struct.unpack_from(PKT_FMT, rx_buf)
        # Buttons are only ever 0/1 and readings are 12-bit, so anything else means misaligned
        if intensity > 1 or mode > 1 or max(x, y) > ADC_MAX:
            del rx_buf[0]
            continue
        packets.append((intensity, mode, x, y))
        del rx_buf[:PKT_LEN]
    return packets


def apply_packets(packets):
    """Updates the state from new packets: buttons from every packet, joystick from the newest."""
    for intensity_pressed, mode_pressed, _, _ in packets:
        if intensity_pressed:
            # Same button: sets the zoom in Interpolate mode, the filter strength otherwise
            if state["mode"] == "Interpolate":
                state["zoom"] = state["zoom"] + 1 if state["zoom"] < ZOOM_MAX else 1
            else:
                state["intensity"] = state["intensity"] + 1 if state["intensity"] < INTENSITY_MAX else 1
        if mode_pressed:
            state["mode"] = MODES[(MODES.index(state["mode"]) + 1) % len(MODES)]

    _, _, x, y = packets[-1]
    state["joy"] = (x, y)


def joy_step(raw, size):
    """Turns one joystick axis reading into how many pixels to move this frame."""
    off = raw - JOY_CENTER
    if abs(off) < JOY_DEADZONE:
        return 0
    return int(off / (ADC_MAX - JOY_CENTER) * JOY_SPEED * size)

def update_frame():
    """Capture new live image from the camera"""
    global img_arr, f_img, disp_im
    img_arr = picam2.capture_array("main")
    img_arr = img_arr.astype(np.float32) / 255.0
    img_arr = functions.downsample(img_arr)
    img_arr = np.clip(img_arr, 0, 1).astype(np.float32)
    f_img = functions.image_spectrum(img_arr)
    disp = functions.downsample(
        img_arr, Mode="Display", Dimension=(MAX_DISPLAY_W, MAX_DISPLAY_H)
    )
    disp_im = (np.clip(disp, 0, 1) * 255).astype(np.uint8)
    cache["settings"] = None

try:
    while True:
        packets = read_packets()
        if packets:
            apply_packets(packets)

        # Joystick moves the center a bit every frame while it's held off-center
        jx, jy = state["joy"]
        state["x"] = min(max(state["x"] + joy_step(jx, cols), 0), cols - 1)
        state["y"] = min(max(state["y"] + joy_step(jy, rows), 0), rows - 1)

        # Sliders are display-only: always snap them to the hardware state
        for name, val in (("Intensity", state["intensity"]), ("Zoom", state["zoom"]),
                          ("X", state["x"]), ("Y", state["y"])):
            if cv2.getTrackbarPos(name, WIN) != val:
                cv2.setTrackbarPos(name, WIN, val)

         # Capture new live Ima
        update_frame();

        draw()
        # Keyboard is only used to quit; all controls come from the hardware
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
finally:
    ser_in.close()
    picam2.stop()
    cv2.destroyAllWindows()
