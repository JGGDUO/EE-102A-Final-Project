"""Image processing functions (blur, sharpen, interpolation, downsample) using pyfftw for the FFTs."""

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
BLUR_MAX_FRAC = 0.02      # Max blur sigma at level 10, as a fraction of image size
GAUSS_SPAN = 6            # Kernel covers ±3 sigma (99.7% of the Gaussian)
# Sharpening
SHARP_SIGMA_FRAC = 0.002  # Sharpen detail scale, as a fraction of image size
SHARP_GAIN_MAX = 2.0      # Max sharpen amount at level 10
# Downsampling
TARGET_PIXELS = 1_000_000  # Larger images are downsampled to about this many pixels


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
    amount = SHARP_GAIN_MAX * (intensity / 10)
    kernel = -amount * kernel
    kernel[side // 2, side // 2] += 1 + amount
    return kernel


# ============================================================
# Interpolation
# ============================================================
def rect_2d(func_d, scalar, right_closed=False):
    """Returns a 2-D rect exactly scalar samples wide, centered at index (rows // 2, cols // 2)."""
    x_d, y_d = func_d.shape[:2]  # Colored pictures have a channel axis, so only the first two are used

    # Integer pixel coordinates, with zero at the center index
    x_arr = np.arange(x_d) - x_d // 2
    y_arr = np.arange(y_d) - y_d // 2

    X, Y = np.meshgrid(y_arr, x_arr)  # Matches the picture's axes

    if right_closed:
        x_rect = np.where((-scalar / 2 < X) & (X <= scalar / 2), 1, 0)
        y_rect = np.where((-scalar / 2 < Y) & (Y <= scalar / 2), 1, 0)
    else:
        x_rect = np.where((-scalar / 2 <= X) & (X < scalar / 2), 1, 0)
        y_rect = np.where((-scalar / 2 <= Y) & (Y < scalar / 2), 1, 0)

    return x_rect * y_rect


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

    # ---- Convolves two rects to create a triangle kernel for bilinear interpolation ----
    f_k1 = fft.rfft2(fft.ifftshift(rect_2d(up_grid, scalar)).astype(np.float32))
    f_k2 = fft.rfft2(fft.ifftshift(rect_2d(up_grid, scalar, right_closed=True)).astype(np.float32))
    f_k = (f_k1 * f_k2) / (scalar**2)

    # s= restores the exact size, since a half spectrum can't tell even from odd widths
    zoomed = fft.irfft2(f_k[:, :, None] * f_i_arr, s=(up_rows, up_cols), axes=(0, 1))
    # Removes the margin, leaving exactly the zoomed window
    r0, c0 = (p_top - top) * scalar, (p_left - left) * scalar
    return zoomed[r0:r0 + num_rows * scalar, c0:c0 + num_cols * scalar]


# ============================================================
# Downsampling
# ============================================================
def downsample(i_arr, target_pixels=TARGET_PIXELS):
    """Shrinks an image by an integer step so it is about a megapizel big"""
    rows, cols, _ = i_arr.shape
    # Integer step between kept pixels; rounding gives the size closest to the target
    step = int(round(np.sqrt(rows * cols / target_pixels)))
    if step <= 1:
        return i_arr
    # Low-pass filter: removes detail finer than the new pixel spacing (above the new Nyquist limit)
    sigma = step / 2
    softened_im = transformed_image(gaussian_kernel(sigma), i_arr)
    # Keeps every step-th pixel in each direction
    return softened_im[::step, ::step]


# ============================================================
# Other functions
# ============================================================
def transformed_image(kernel, i_arr):
    """Convolves an RGB image with a 2-D kernel using the FFT (used by blurring and sharpening)."""
    # Kernel and image dimensions
    i_rows, i_cols, _ = i_arr.shape
    k_rows, k_cols = kernel.shape
    # Adds zero padding to the kernel to match the image size
    p_kernel = np.zeros((i_rows, i_cols), dtype=np.float32)
    p_kernel[:k_rows, :k_cols] = kernel
    p_kernel = np.roll(p_kernel, (-(k_rows // 2), -(k_cols // 2)), axis=(0, 1))
    # Performs convolution by multiplying in the frequency domain (half spectra, real inputs)
    f_kernel = fft.rfft2(p_kernel)
    f_img_arr = fft.rfft2(i_arr.astype(np.float32, copy=False), axes=(0, 1))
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

