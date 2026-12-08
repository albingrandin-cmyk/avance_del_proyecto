import argparse
import csv
import json
import sys
from pathlib import Path
import cv2
import numpy as np

# Ajout de la racine du projet au PYTHONPATH
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.evaluate import evaluate_batch, evaluate_case, load_ground_truth_matrix
from scripts.visualize import interpolate_interleave_borders


def generate_synthetic_images(raw_dir: Path) -> list[Path]:
    """Génère 3 images de test variées si data/raw/ est vide (dégradé, géométrique, texture)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    # 1. Dégradé lisse + cercles (test de continuité CIELAB)
    h, w = 512, 512
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img_grad = np.zeros((h, w, 3), dtype=np.uint8)
    img_grad[:, :, 0] = np.clip((x / w) * 220 + 20, 0, 255)
    img_grad[:, :, 1] = np.clip((y / h) * 200 + 30, 0, 255)
    img_grad[:, :, 2] = np.clip(((x + y) / (w + h)) * 240, 0, 255)
    cv2.circle(img_grad, (256, 256), 140, (40, 90, 230), -1)
    cv2.circle(img_grad, (160, 180), 65, (235, 210, 50), -1)
    p1 = raw_dir / "sample_gradient.png"
    cv2.imwrite(str(p1), img_grad)
    paths.append(p1)

    # 2. Motifs géométriques diagonaux (test des gradients directionnels)
    img_geom = np.full((h, w, 3), 240, dtype=np.uint8)
    for k in range(-h, w, 32):
        cv2.line(img_geom, (k, 0), (k + h, h), (30, 60, 180), 6)
        cv2.line(img_geom, (k + h, 0), (k, h), (180, 50, 40), 4)
    cv2.rectangle(img_geom, (110, 110), (400, 400), (20, 140, 90), 8)
    p2 = raw_dir / "sample_geometric.png"
    cv2.imwrite(str(p2), img_geom)
    paths.append(p2)

    # 3. Texture multi-fréquence (test de robustesse face au bruit haute fréquence)
    rng = np.random.default_rng(123)
    base = np.sin(x / 18.0) * np.cos(y / 18.0) * 80 + 128
    noise = rng.normal(0, 12, (h, w))
    img_tex = np.stack([
        np.clip(base + noise, 0, 255),
        np.clip(np.roll(base, 40, axis=1) + noise, 0, 255),
        np.clip(255 - base + noise, 0, 255),
    ], axis=-1).astype(np.uint8)
    p3 = raw_dir / "sample_texture.png"
    cv2.imwrite(str(p3), img_tex)
    paths.append(p3)

    return paths


def create_puzzle_case(
    img_path: Path, cases_dir: Path, R: int, C: int, d: int, seed: int = 42
) -> tuple[Path, Path]:
    """Crée un cas (image mélangée + JSON ground truth) compatible avec randomizer.py."""
    cases_dir.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Impossible de lire {img_path}")

    H_orig, W_orig, _ = img.shape
    s_h = H_orig // R
    s_w = W_orig // C
    H, W = R * s_h, C * s_w

    # Recadrage centré
    y_start = (H_orig - H) // 2
    x_start = (W_orig - W) // 2
    cropped = img[y_start : y_start + H, x_start : x_start + W]

    q = d // 2
    rem = d - q
    p_h = s_h - d
    p_w = s_w - d

    rng = np.random.default_rng(seed)
    perm = rng.permutation(R * C)  # perm[entrée] = position_originale (0-based)

    shuffled_img = np.zeros((H, W, 3), dtype=np.uint8)
    for in_idx, orig_idx in enumerate(perm):
        r_orig, c_orig = divmod(int(orig_idx), C)
        r_in, c_in = divmod(in_idx, C)

        patch = cropped[
            r_orig * s_h + q : (r_orig + 1) * s_h - rem,
            c_orig * s_w + q : (c_orig + 1) * s_w - rem,
        ]
        shuffled_img[
            r_in * s_h + q : (r_in + 1) * s_h - rem,
            c_in * s_w + q : (c_in + 1) * s_w - rem,
        ] = patch

    # Point d'ancrage fixe (pièce 0 -> sa position d'origine)
    orig_0 = int(perm[0])
    anchor = [[0, 0], [orig_0 // C, orig_0 % C]]

    stem = f"{img_path.stem}_{R}x{C}_d{d}"
    in_path = cases_dir / f"{stem}_in.png"
    gt_path = cases_dir / f"{stem}_gt.json"

    cv2.imwrite(str(in_path), shuffled_img)
    gt_payload = {
        "image_source": img_path.name,
        "R": R,
        "C": C,
        "d": d,
        "seed": seed,
        "patch_size": [p_h, p_w],
        "anchor": anchor,
        "perm": perm.tolist(),
    }
    gt_path.write_text(json.dumps(gt_payload, indent=2), encoding="utf-8")
    return in_path, gt_path


def mock_solve_puzzle(image: np.ndarray, R: int, C: int, anchor: tuple, gt_path: Path):
    """Solveur factice utilisé uniquement avec --mock avant la livraison d'Assembler/main.py."""
    P_gt, gt_data = load_ground_truth_matrix(gt_path)
    d_hat = int(gt_data["d"])
    H, W, _ = image.shape
    s_h, s_w = H // R, W // C

    reconstructed = np.zeros_like(image)
    for r in range(R):
        for c in range(C):
            in_idx = int(P_gt[r, c]) - 1
            r_in, c_in = divmod(in_idx, C)
            reconstructed[r * s_h : (r + 1) * s_h, c * s_w : (c + 1) * s_w] = image[
                r_in * s_h : (r_in + 1) * s_h, c_in * s_w : (c_in + 1) * s_w
            ]

    timings = {"extract_ms": 2.1, "desc_ms": 4.5, "solve_ms": 8.0, "total_ms": 14.6}
    return reconstructed, P_gt, d_hat, timings


def main():
    parser = argparse.ArgumentParser(description="Benchmark complet IEE2714")
    parser.add_argument("--raw-dir", type=Path, default=ROOT_DIR / "data" / "raw")
    parser.add_argument("--cases-dir", type=Path, default=ROOT_DIR / "data" / "cases")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "results")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.2, 0.5, 1.0])
    parser.add_argument("--grids", type=str, nargs="+", default=["4x4", "6x6", "9x9"])
    parser.add_argument("--ds", type=int, nargs="+", default=[0, 1, 3, 5])
    parser.add_argument("--mock", action="store_true", help="Teste le pipeline sans Assembler/main.py")
    args = parser.parse_args()

    if not args.mock:
        from Assembler.main import solve_puzzle  # Interface convenue avec Albin

    raw_images = sorted(
        [p for p in args.raw_dir.glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )
    if not raw_images:
        print("Aucune image trouvée dans data/raw/ -> génération de 3 images de test...")
        raw_images = generate_synthetic_images(args.raw_dir)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = args.out_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for img_path in raw_images:
        for grid_str in args.grids:
            R, C = map(int, grid_str.lower().split("x"))
            for d in args.ds:
                in_path, gt_path = create_puzzle_case(img_path, args.cases_dir, R, C, d)
                gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
                anchor = (tuple(gt_data["anchor"][0]), tuple(gt_data["anchor"][1]))
                img_in = cv2.imread(str(in_path))

                for alpha in args.alphas:
                    if args.mock:
                        rec_img, P_hat, d_hat, timings = mock_solve_puzzle(
                            img_in, R, C, anchor, gt_path
                        )
                    else:
                        rec_img, P_hat, d_hat, timings = solve_puzzle(
                            img_in, R, C, anchor, alpha=alpha
                        )

                    metrics = evaluate_case(P_hat, gt_path, d_hat=d_hat, timings=timings)
                    metrics["image"] = img_path.name
                    metrics["alpha"] = alpha
                    all_rows.append(metrics)

                    # Sauvegarde d'un exemple visuel interpolé pour alpha = 0.5
                    if np.isclose(alpha, 0.5):
                        smooth_img = interpolate_interleave_borders(rec_img, R, C, d_hat)
                        out_img_path = vis_dir / f"{img_path.stem}_{R}x{C}_d{d}_smooth.png"
                        cv2.imwrite(str(out_img_path), smooth_img)

    # Export CSV complet
    csv_path = args.out_dir / "benchmark_results.csv"
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)

    summary = evaluate_batch(all_rows)
    print("\n=== RÉSUMÉ GLOBAL DU BENCHMARK ===")
    print(json.dumps(summary, indent=2))
    print(f"Résultats détaillés enregistrés dans : {csv_path}")


if __name__ == "__main__":
    main()
