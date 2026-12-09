import time
from typing import Any
import numpy as np

"""
The descriptor works as a translator between the raw pixels and the solver.
It takes the N = R x C cut out puzzle pieces and the estimated value for d^hat
and compresses all edge information to two compact cost matrices: C_H for horisontal
joints and C_V for vertical joints o the dimensions NxN.

Every value for C_H[i,j] >= 0 and C_V[i,j] >= 0 gives us an estimate of how badly bit i (to the left) and
bit j (to the right) fit together. 0 means they fit seamlessly and a high valueis an abrupt
edge.
"""

"""
How does the decriptor work? First we do a colour space transformation from sRGB
to CIELAB in "rgb_to_lab". We then extract the edge zones in "extract_edge_descriptors"
where we look at the edge profile B and the radient G. We do symmetrical extrapolation
over the gap d^hat in "_compute_pairwise_matrix". Lastly we build the cost matrices in
C_H and C_V in "build_cost_matrices".

"""




# D65 standard white point based on international standard for daylight for sRGB to CIE XYZ to CIELAB conversion
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)

# sRGB to CIE XYZ transformation matrix (D65)
_RGB_TO_XYZ_MATRIX = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """
    Convert an 8-bit sRGB image or patch array (..., 3) to CIELAB (L*, a*, b*).
    Parameters:
        rgb (np.ndarray): Image array of shape (..., 3) with values in [0, 255].
    Returns:
        np.ndarray: Float64 array of the same shape in CIELAB space.
    """
    srgb = np.asarray(rgb, dtype=np.float64) / 255.0

    # Due to image files saving light in image files non-linearly according to the sRGB-standard (IEC 61966-2-1)
    # Inverse sRGB companding (gamma expansion) to linear RGB
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        ((srgb + 0.055) / 1.055) ** 2.4,
    )

    # Linear RGB to CIE XYZ normalized by D65 reference white
    xyz = linear @ _RGB_TO_XYZ_MATRIX.T
    xyz_scaled = xyz / _D65_WHITE

    # Nonlinear perceptual compression f(t)
    delta = 6.0 / 29.0
    f_xyz = np.where(
        xyz_scaled > delta**3,
        np.cbrt(xyz_scaled),
        (xyz_scaled / (3.0 * delta**2)) + (4.0 / 29.0),
    )

    L = 116.0 * f_xyz[..., 1] - 16.0
    a = 500.0 * (f_xyz[..., 0] - f_xyz[..., 1])
    b = 200.0 * (f_xyz[..., 1] - f_xyz[..., 2])

    return np.stack([L, a, b], axis=-1)


def extract_edge_descriptors(patches: list[np.ndarray]) -> dict[str, np.ndarray]:
    """
    Convert all patches to CIELAB and extract stacked boundary profiles (B)
    and positive-axis local gradients (G) for all four edges.
    Parameters:
        patches (list[np.ndarray]): List of N RGB patches, each of shape (p_h, p_w, 3).
    Returns:
        dict[str, np.ndarray]: Dictionary with stacked arrays of shape (N, edge_len, 3):
            - "right_B", "right_G": shape (N, p_h, 3), derivative along +x
            - "left_B", "left_G": shape (N, p_h, 3), derivative along +x
            - "bottom_B", "bottom_G": shape (N, p_w, 3), derivative along +y
            - "top_B", "top_G": shape (N, p_w, 3), derivative along +y
    """
    if not patches:
        raise ValueError("The patch list cannot be empty.")

    # Stack all patches to (N, p_h, p_w, 3) and convert to CIELAB in one vectorized call
    stacked_rgb = np.stack(patches, axis=0)
    if stacked_rgb.ndim != 4 or stacked_rgb.shape[-1] != 3:
        raise ValueError("All patches must have shape (p_h, p_w, 3).")
    if stacked_rgb.shape[1] < 2 or stacked_rgb.shape[2] < 2:
        raise ValueError("Patches must be at least 2x2 pixels to compute gradients.")

    lab = rgb_to_lab(stacked_rgb)  # Shape: (N, p_h, p_w, 3)

    return {
        "right_B": lab[:, :, -1, :],
        "right_G": lab[:, :, -1, :] - lab[:, :, -2, :],
        "left_B": lab[:, :, 0, :],
        "left_G": lab[:, :, 1, :] - lab[:, :, 0, :],
        "bottom_B": lab[:, -1, :, :],
        "bottom_G": lab[:, -1, :, :] - lab[:, -2, :, :],
        "top_B": lab[:, 0, :, :],
        "top_G": lab[:, 1, :, :] - lab[:, 0, :, :],
    }


def _compute_pairwise_matrix(
    B_first: np.ndarray,
    G_first: np.ndarray,
    B_second: np.ndarray,
    G_second: np.ndarray,
    d_hat: int,
    alpha: float,
) -> np.ndarray:
    """
    Vectorized computation of the N x N compatibility cost matrix between
    all candidate pairs (i -> j) separated by d_hat missing pixels.
    """
    step = float(d_hat + 1)

    # Linear extrapolation forward from patch i and backward from patch j
    # Shape of each: (N, edge_len, 3)
    pred_second = B_first + step * G_first
    pred_first = B_second - step * G_second

    # Broadcast across all pairs (i, j): (N, 1, edge_len, 3) vs (1, N, edge_len, 3)
    err_forward = np.mean(
        np.abs(pred_second[:, None, :, :] - B_second[None, :, :, :]),
        axis=(2, 3),
    )
    err_backward = np.mean(
        np.abs(pred_first[None, :, :, :] - B_first[:, None, :, :]),
        axis=(2, 3),
    )
    grad_continuity = np.mean(
        np.abs(G_first[:, None, :, :] - G_second[None, :, :, :]),
        axis=(2, 3),
    )

    cost_matrix = 0.5 * (err_forward + err_backward) + alpha * grad_continuity

    # A patch cannot be placed adjacent to itself
    np.fill_diagonal(cost_matrix, np.inf)
    return cost_matrix


def build_cost_matrices(
    patches: list[np.ndarray],
    d_hat: int,
    alpha: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Build horizontal (C_H) and vertical (C_V) pairwise compatibility cost matrices.

    Conventions:
        - C_H[i, j]: cost of placing patch i immediately to the LEFT of patch j (i -> j).
        - C_V[i, j]: cost of placing patch i immediately ABOVE patch j (i down-arrow j).
        - Lower values indicate higher visual compatibility; diagonal entries are +inf.

    Parameters:
        patches (list[np.ndarray]): List of N extracted RGB patches (p_h, p_w, 3).
        d_hat (int): Estimated interleave width in {0, 1, 3, 5}.
        alpha (float): Weight for the gradient continuity term (default: 0.5).
    Returns:
        tuple[np.ndarray, np.ndarray, dict[str, Any]]: (C_H, C_V, diagnostics)
    """
    if d_hat < 0:
        raise ValueError(f"Estimated interleave d_hat must be >= 0, got {d_hat}.")
    if alpha < 0:
        raise ValueError(f"Gradient weight alpha must be >= 0, got {alpha}.")

    t0 = time.perf_counter()

    desc = extract_edge_descriptors(patches)

    # Horizontal seams: right edge of patch i meets left edge of patch j
    C_H = _compute_pairwise_matrix(
        B_first=desc["right_B"],
        G_first=desc["right_G"],
        B_second=desc["left_B"],
        G_second=desc["left_G"],
        d_hat=d_hat,
        alpha=alpha,
    )

    # Vertical seams: bottom edge of patch i meets top edge of patch j
    C_V = _compute_pairwise_matrix(
        B_first=desc["bottom_B"],
        G_first=desc["bottom_G"],
        B_second=desc["top_B"],
        G_second=desc["top_G"],
        d_hat=d_hat,
        alpha=alpha,
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    diagnostics = {
        "num_patches": len(patches),
        "d_used": d_hat,
        "alpha": alpha,
        "descriptor_and_cost_ms": round(elapsed_ms, 3),
    }

    return C_H, C_V, diagnostics