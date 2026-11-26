""" Design Notes:
    Using pyffw library for efficiency on 

    I do not like what sharpness looks like at the moment
"""

import numpy as np
import pyfftw
import pyfftw.interfaces.scipy_fft as fft

# ---- pyfftw setup ----
# The scipy_fft interface has the same functions as scipy.fft, so the code below is unchanged
pyfftw.interfaces.cache.enable()  # Reuses FFTW plans between calls of the same size

# ============================================================
# Constants
# ============================================================
# Blurring
BLUR_MAX_FRAC = 0.04      # Max blur sigma at level 10, as a fraction of image size
MAX_LVL = 20              # Max value on the slider
GAUSS_SPAN = 6            # Kernel covers ±3 sigma (99.7% of the Gaussian)
# Sharpening
SHARP_SIGMA_FRAC = 0.002  # Sharpen detail scale, as a fraction of image size
SHARP_GAIN_MAX = 2.0      # Max sharpen amount at level 10
# Downsampling
TARGET_PIXELS = 1_000_000  # Larger images are downsampled to about this many pixels for live feed


# ============================================================
# Blurring
# ============================================================
def gaussian_kernel(sigma):
    """Returns a square, normalized 2-D Gaussian kernel with spread sigma."""
    # Sets the kernel size: fixed for sharpening, scales with level for blurring
    size = int(GAUSS_SPAN * sigma) | 1
    k_cords = np.arange(size) - size // 2
    # Applies a Gaussian function with mu equal to zero
    g = np.exp(-k_cords**2 / (2 * sigma**2))
    g /= g.sum()
    # Returns a square grid of the normal (Gaussian) distribution
    return np.outer(g, g)


# ============================================================
# Sharpening
# ============================================================
def sharpness_kernel(sigma, intensity):
    """Returns an unsharp-mask kernel whose strength scales with intensity."""
    # Starts from a low-pass (Gaussian) filter
    kernel = gaussian_kernel(sigma)
    side, _ = kernel.shape
    # Sets a new center point, converting it to a sharpening filter
    amount = SHARP_GAIN_MAX * (intensity / MAX_LVL)
    kernel = -amount * kernel
    kernel[side // 2, side // 2] += 1 + amount
    return kernel


# ============================================================
# Interpolation
# ============================================================
def biliniar_kernel(func_d, scalar):
    """Returns a 2-D rect exactly scalar samples wide, centered at index (rows // 2, cols // 2)."""
    x_d, y_d = func_d.shape[:2]  # Colored pictures have a channel axis, so only the first two are used


    def rect_1d(n, scalar, right_closed=False):
        """1-D rect exactly scalar samples wide, centered at index n // 2, then shifted so the center is at index 0."""
        x = np.arange(n) - n // 2
        if right_closed:
            rect = np.where((-scalar / 2 < x) & (x <= scalar / 2), 1, 0)
        else:
            rect = np.where((-scalar / 2 <= x) & (x < scalar / 2), 1, 0)
        return fft.ifftshift(rect.astype(np.float32))

  # ---- Convolves two rects to create a triangle kernel for bilinear interpolation ----
    f_rows = fft.fft(rect_1d(x_d, scalar)) * fft.fft(rect_1d(x_d, scalar, right_closed=True))
    f_cols = fft.rfft(rect_1d(y_d, scalar)) * fft.rfft(rect_1d(y_d, scalar, right_closed=True))
    return np.outer(f_rows, f_cols) / (scalar**2)


def interpolation(i_arr, x_cord, y_cord, scalar):
    """Zooms into (x_cord, y_cord) by scalar using a rect * rect (triangle) kernel, i.e. bilinear interpolation."""
    rows, cols, channels = i_arr.shape

    # Add further change to reduce another 40%

    # ---- Crops the image around (x_cord, y_cord) before upsampling ----
    p_top, p_left, num_rows, num_cols = window_bounds(rows, cols, x_cord, y_cord, scalar)
    # Crops the window plus a 1-pixel margin, so its edge pixels have neighbors to blend with
    top, left = max(p_top - 1, 0), max(p_left - 1, 0)
    bottom, right = min(p_top + num_rows + 1, rows), min(p_left + num_cols + 1, cols)
    crop_im = i_arr[top:bottom, left:right]
    # At the image edge, repeats the edge pixel instead of wrapping around
    crop_im = np.pad(crop_im, ((0, p_top + num_rows + 1 - bottom), (0, p_left + num_cols + 1 - right), (0, 0)), mode="edge")

    # ---- Spectrum of the small crop (full fft2: tiling needs both halves of the columns) ----
    f_small = fft.fft2(crop_im.astype(np.float32), axes=(0, 1))

    # ---- Upsamples in frequency: inserting scalar - 1 zeros between pixels repeats the spectrum ----
    # X_up[k1, k2] = X[k1 mod c_rows, k2 mod c_cols], so the small spectrum is tiled instead of
    # taking the FFT of the large zero-filled image. Only the half that irfft2 needs is built.
    c_rows, c_cols = crop_im.shape[:2]
    up_rows, up_cols = c_rows * scalar, c_cols * scalar
    row_idx = np.arange(up_rows) % c_rows
    col_idx = np.arange(up_cols // 2 + 1) % c_cols
    f_i_arr = f_small[row_idx][:, col_idx]
    up_grid = np.empty((up_rows, up_cols), dtype=np.float32)  # rect_2d only reads its shape

    # pass in upgrid for image and scalar 
    f_k = biliniar_kernel(up_grid, scalar)

    # s= restores the exact size, since a half spectrum can't tell even from odd widths
    zoomed = fft.irfft2(f_k[:, :, None] * f_i_arr, s=(up_rows, up_cols), axes=(0, 1))
    # Removes the margin, leaving exactly the zoomed window
    r0, c0 = (p_top - top) * scalar, (p_left - left) * scalar
    return zoomed[r0:r0 + num_rows * scalar, c0:c0 + num_cols * scalar]


# ============================================================
# Downsampling
# ============================================================
def downsample(i_arr, Mode = "Normalize", Dimension = None):
    """Shrinks an image to about a megapixel ("Normalize"), or to fit two side by side inside Dimension = (width, height)."""
    rows, cols, _ = i_arr.shape
    if Mode == "Normalize":
        # Integer step between kept pixels; rounding gives the size closest to the target
        step = int(round(np.sqrt(rows * cols / TARGET_PIXELS)))
        if step <= 1:
            return i_arr
        # Low-pass filter: removes detail finer than the new pixel spacing (above the new Nyquist limit)
        sigma = step / 2
        softened_im = transformed_image(gaussian_kernel(sigma), i_arr)
        # Keeps every step-th pixel in each direction
        return softened_im[::step, ::step]
    else:
        # Meant for image display
        width, height = Dimension
        scale = min(1.0, width / (2 * cols), height / rows)
        if scale >= 1.0:
            return i_arr
        disp_w, disp_h = int(cols * scale), int(rows * scale)
        step = 1 / scale
        # Same anti-aliasing rule as above: removes detail above the new Nyquist limit
        sigma = step / 2
        softened_im = transformed_image(gaussian_kernel(sigma), i_arr)
        row_idx = np.minimum(((np.arange(disp_h) + 0.5) * rows / disp_h).astype(int), rows - 1)
        col_idx = np.minimum(((np.arange(disp_w) + 0.5) * cols / disp_w).astype(int), cols - 1)
        return softened_im[row_idx][:, col_idx]


# ============================================================
# Other functions
# ============================================================
def image_spectrum(i_arr):
    """Half spectrum of an RGB image (rfft2 over the two pixel axes), as used by transformed_image."""
    return fft.rfft2(i_arr.astype(np.float32, copy=False), axes=(0, 1))


def transformed_image(kernel, i_arr, f_img_arr=None):
    """Convolves an RGB image with a 2-D kernel using the FFT (used by blurring and sharpening).
    f_img_arr: optional precomputed image_spectrum(i_arr), reused when the same image is filtered repeatedly."""
    # Kernel and image dimensions
    i_rows, i_cols, _ = i_arr.shape
    k_rows, k_cols = kernel.shape
    # Adds zero padding to the kernel to match the image size
    p_kernel = np.zeros((i_rows, i_cols), dtype=np.float32)
    p_kernel[:k_rows, :k_cols] = kernel
    p_kernel = np.roll(p_kernel, (-(k_rows // 2), -(k_cols // 2)), axis=(0, 1))
    # Performs convolution by multiplying in the frequency domain (half spectra, real inputs)
    f_kernel = fft.rfft2(p_kernel)
    if f_img_arr is None:
        f_img_arr = image_spectrum(i_arr)
    res = f_img_arr * f_kernel[:, :, None]
    # Returns the image with the filter applied, at its exact original size
    return fft.irfft2(res, s=(i_rows, i_cols), axes=(0, 1))


def window_bounds(rows, cols, x_cord, y_cord, scalar):
    """Returns (top, left, win_rows, win_cols) for a window 1/scalar the size of a rows x cols image."""
    # Window size shrinks in proportion to the zoom factor, with 1 as the smallest possible size
    win_rows = max(1, rows // scalar)
    win_cols = max(1, cols // scalar)
    # Top-left corner, using the image edges as hard limits
    top = min(max(int(y_cord) - win_rows // 2, 0), rows - win_rows)
    left = min(max(int(x_cord) - win_cols // 2, 0), cols - win_cols)
    return top, left, win_rows, win_cols


def zoom_i(i_arr, x_cord, y_cord, scalar):
    """Returns a window of i_arr centered at (x_cord, y_cord), 1/scalar of its size per axis."""
    top, left, win_rows, win_cols = window_bounds(*i_arr.shape[:2], x_cord, y_cord, scalar)
    return i_arr[top:top + win_rows, left:left + win_cols]

