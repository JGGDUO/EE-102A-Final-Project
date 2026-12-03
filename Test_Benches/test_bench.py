from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons
from matplotlib.patches import Rectangle
import sys

ROOT = Path(__file__).resolve().parents[1]   # project folder, one level above Test_Benches
sys.path.insert(0, str(ROOT))                # lets Python find the Functions folder
from Functions import functions

IMAGE_PATH = str(ROOT / "Test_Media" / "test_picture2.jpg")
TEST_DOWNSAMPLE = 1   # Shrinks the test image so interpolation fits in memory; 1 = full size
ZOOM_MAX = 10

# Test picture
img_arr = plt.imread(IMAGE_PATH).astype(float) / 255.0
img_arr = img_arr[::TEST_DOWNSAMPLE, ::TEST_DOWNSAMPLE]
rows, cols, _ = img_arr.shape
side = np.sqrt(rows * cols)

# Zoom center in original-image pixels, set by clicking on the left image
center = {"x": cols // 2, "y": rows // 2}

# ---- Layout ----
fig, (ax_orig, ax_res) = plt.subplots(1, 2, figsize=(12, 6))
fig.subplots_adjust(bottom=0.3)

ax_orig.imshow(img_arr)
ax_orig.set_title("Original Picture (click to set zoom center)")
zoom_box = Rectangle((0, 0), 0, 0, fill=False, edgecolor="red", linewidth=1.5, visible=False)
ax_orig.add_patch(zoom_box)

ax_mode = fig.add_axes([0.05, 0.05, 0.15, 0.18])
mode_buttons = RadioButtons(ax_mode, ("Blur", "Sharpen", "Interpolate"))

ax_level = fig.add_axes([0.32, 0.16, 0.5, 0.03])
level_slider = Slider(ax_level, "Level (blur/sharpen)", 1, 10, valinit=5, valstep=1)

ax_zoom = fig.add_axes([0.32, 0.09, 0.5, 0.03])
zoom_slider = Slider(ax_zoom, "Zoom (interpolate)", 2, ZOOM_MAX, valinit=2, valstep=1)


def render(_=None):
    """Recomputes the right-hand image from the current widget settings."""
    mode = mode_buttons.value_selected
    lvl = int(level_slider.val)
    zoom_box.set_visible(False)

    if mode == "Blur":
        # Sets the width of the distribution proportional to intensity
        sigma = max(0.5, functions.BLUR_MAX_FRAC * (lvl / 10) * side)
        kernel = functions.gaussian_kernel(sigma)
        res_picture = functions.transformed_image(kernel, img_arr)
        title = f"Blurry (level {lvl})"
    elif mode == "Sharpen":
        # Fixed width of the distribution
        sigma = max(1.0, functions.SHARP_SIGMA_FRAC * side)
        kernel = functions.sharpness_kernel(sigma, lvl)
        res_picture = functions.transformed_image(kernel, img_arr)
        title = f"Sharp (level {lvl})"
    else:
        zoom = int(zoom_slider.val)
        # Crops and interpolates only the window around the clicked center
        res_picture = functions.interpolation(img_arr, center["x"], center["y"], zoom)
        title = f"Interpolated {zoom}x"

        # Outlines the zoomed region on the original image (same clamping as zoom_i)
        win_rows, win_cols = rows / zoom, cols / zoom
        top = min(max(center["y"] - win_rows / 2, 0), rows - win_rows)
        left = min(max(center["x"] - win_cols / 2, 0), cols - win_cols)
        zoom_box.set_bounds(left - 0.5, top - 0.5, win_cols, win_rows)
        zoom_box.set_visible(True)

    ax_res.clear()
    ax_res.imshow(np.clip(res_picture, 0, 1))
    ax_res.set_title(title)
    fig.canvas.draw_idle()


def on_click(event):
    """Sets the zoom center when the left image is clicked."""
    toolbar = fig.canvas.toolbar
    if event.inaxes is not ax_orig or (toolbar is not None and toolbar.mode):
        return
    center["x"], center["y"] = int(round(event.xdata)), int(round(event.ydata))
    if mode_buttons.value_selected == "Interpolate":
        render()


mode_buttons.on_clicked(render)
level_slider.on_changed(render)
zoom_slider.on_changed(render)
fig.canvas.mpl_connect("button_press_event", on_click)

render()
plt.show()
