import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any
import numpy as np
from PIL import Image

# Support both `python -m assembler.main` and direct `python assembler/main.py`
try:
    from .descriptor import build_cost_matrices
    from .extractor import extract_patches
    from .solver import solve_puzzle
except ImportError:
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from descriptor import build_cost_matrices
    from extractor import extract_patches
    from solver import solve_puzzle


def render_reconstructed_mosaic(
    patches: list[np.ndarray],
    P_hat_1based: np.ndarray,
    H: int,
    W: int,
    d_hat: int,
) -> np.ndarray:
    """
    Reconstruct the H x W x 3 mosaic image by placing each patch into its
    assigned target cell while preserving the exact interleave geometry.
    """
    R, C = P_hat_1based.shape
    s_h = H // R
    s_w = W // C
    p_h = s_h - d_hat
    p_w = s_w - d_hat
    q = d_hat // 2

    reconstructed = np.zeros((H, W, 3), dtype=np.uint8)

    for r_t in range(R):
        for c_t in range(C):
            patch_id_0 = int(P_hat_1based[r_t, c_t]) - 1
            ys = r_t * s_h + q
            xs = c_t * s_w + q
            reconstructed[ys : ys + p_h, xs : xs + p_w, :] = patches[patch_id_0]

    return reconstructed


def assemble_puzzle(
    image: np.ndarray | str | Path,
    R: int,
    C: int,
    anchor_source: tuple[int, int],
    anchor_target: tuple[int, int],
    alpha: float = 0.5,
    refine_2opt: bool = True,
    output_dir: str | Path | None = None,
    case_name: str = "reconstructed",
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Main entry point for automatic jigsaw mosaic reconstruction.

    Parameters:
        image (np.ndarray | str | Path): 8-bit RGB scrambled image or path to image file.
        R (int): Number of grid rows (4 <= R <= 9).
        C (int): Number of grid columns (4 <= C <= 9).
        anchor_source (tuple[int, int]): 1-based (r_s, c_s) position in scrambled input.
        anchor_target (tuple[int, int]): 1-based (r_t, c_t) target position in output.
        alpha (float): Gradient continuity weight in compatibility cost (default: 0.5).
        refine_2opt (bool): Apply local 2-opt swap refinement after greedy growth (default: True).
        output_dir (str | Path | None): Optional directory to save PNG and JSON outputs.
        case_name (str): Base filename used when saving outputs.

    Returns:
        tuple[np.ndarray, dict[str, Any]]:
            - reconstructed_img: H x W x 3 uint8 RGB mosaic image.
            - result_payload: Dictionary containing P_hat (1-based), d_estimated,
              anchor metadata, stage timings, and diagnostics.
    """
    t_total_start = time.perf_counter()

    if not (4 <= R <= 9 and 4 <= C <= 9):
        raise ValueError(f"R and C must be between 4 and 9, got R={R}, C={C}.")

    if isinstance(image, (str, Path)):
        img_arr = np.asarray(Image.open(image).convert("RGB"), dtype=np.uint8)
    else:
        img_arr = np.asarray(image, dtype=np.uint8)

    if img_arr.ndim != 3 or img_arr.shape[2] != 3:
        raise ValueError("Input image must be an 8-bit RGB image with shape (H, W, 3).")

    H, W, _ = img_arr.shape

    # Stage 1: Blind interleave estimation and patch extraction
    patches, ext_diag = extract_patches(img_arr, R=R, C=C, d=None)
    d_hat = int(ext_diag["d_estimated"])

    # Stage 2: Perceptual CIELAB descriptor & pairwise compatibility matrices
    C_H, C_V, desc_diag = build_cost_matrices(patches, d_hat=d_hat, alpha=alpha)

    # Stage 3: Anchor-based Best-First Greedy Region Growing (+ optional 2-opt)
    P_hat, solve_diag = solve_puzzle(
        C_H=C_H,
        C_V=C_V,
        R=R,
        C=C,
        anchor_source=anchor_source,
        anchor_target=anchor_target,
        refine_2opt=refine_2opt,
    )

    # Stage 4: Render reconstructed H x W mosaic image
    t_render_start = time.perf_counter()
    reconstructed_img = render_reconstructed_mosaic(
        patches=patches,
        P_hat_1based=P_hat,
        H=H,
        W=W,
        d_hat=d_hat,
    )
    render_ms = (time.perf_counter() - t_render_start) * 1000.0
    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    result_payload: dict[str, Any] = {
        "R": R,
        "C": C,
        "image_shape": [H, W, 3],
        "d_estimated": d_hat,
        "anchor": {
            "source": [int(anchor_source[0]), int(anchor_source[1])],
            "target": [int(anchor_target[0]), int(anchor_target[1])],
        },
        "parameters": {
            "alpha": alpha,
            "refine_2opt": refine_2opt,
        },
        "P_hat": P_hat.tolist(),
        "timings_ms": {
            "extraction_ms": ext_diag["extraction_total_ms"],
            "descriptor_ms": desc_diag["descriptor_and_cost_ms"],
            "solver_ms": solve_diag["solver_ms"],
            "render_ms": round(render_ms, 3),
            "total_ms": round(total_ms, 3),
        },
        "diagnostics": {
            "extractor": ext_diag,
            "descriptor": desc_diag,
            "solver": solve_diag,
        },
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        Image.fromarray(reconstructed_img).save(out_path / f"{case_name}_reconstructed.png")
        with open(out_path / f"{case_name}_result.json", "w", encoding="utf-8") as f:
            json.dump(result_payload, f, indent=2)

    return reconstructed_img, result_payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automatic Jigsaw Patch Mosaic Assembler (IEE2714)."
    )
    parser.add_argument("--image", type=str, required=True, help="Path to scrambled RGB PNG image.")
    parser.add_argument("--R", type=int, required=True, help="Number of grid rows (4..9).")
    parser.add_argument("--C", type=int, required=True, help="Number of grid columns (4..9).")
    parser.add_argument(
        "--anchor-source",
        type=int,
        nargs=2,
        metavar=("R_S", "C_S"),
        required=True,
        help="1-based (r_s, c_s) coordinates of the anchor patch in the input grid.",
    )
    parser.add_argument(
        "--anchor-target",
        type=int,
        nargs=2,
        metavar=("R_T", "C_T"),
        required=True,
        help="1-based (r_t, c_t) true coordinates of the anchor patch in the output grid.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory where reconstructed image and JSON result will be saved (default: results).",
    )
    parser.add_argument(
        "--case-name",
        type=str,
        default=None,
        help="Output filename prefix (defaults to input image stem).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Gradient continuity weight in compatibility cost (default: 0.5).",
    )
    parser.add_argument(
        "--no-2opt",
        action="store_true",
        help="Disable local 2-opt pairwise swap refinement.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    case_name = args.case_name if args.case_name is not None else Path(args.image).stem

    _, payload = assemble_puzzle(
        image=args.image,
        R=args.R,
        C=args.C,
        anchor_source=(args.anchor_source[0], args.anchor_source[1]),
        anchor_target=(args.anchor_target[0], args.anchor_target[1]),
        alpha=args.alpha,
        refine_2opt=not args.no_2opt,
        output_dir=args.output_dir,
        case_name=case_name,
    )

    print(f"Reconstruction complete for '{case_name}' ({args.R}x{args.C}):")
    print(f"  Estimated interleave d_hat : {payload['d_estimated']}")
    print(f"  Total execution time       : {payload['timings_ms']['total_ms']:.2f} ms")
    print(f"  Saved outputs to           : {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()