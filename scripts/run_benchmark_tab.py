import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Assembler.main import assemble_puzzle
from scripts.evaluate import evaluate_batch, evaluate_case
from scripts.randomizer import generate_puzzle
from scripts.visualize import interpolate_interleave_borders

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def generate_synthetic_images(raw_dir: Path) -> list[Path]:
    """Skapar 3 syntetiska basbilder (900x900 px) i RGB om data/raw/ är tom."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    H, W = 900, 900
    y, x = np.mgrid[0:H, 0:W]

    # 1. Mjuka färgtoningar
    grad = np.stack(
        [
            (255 * x / (W - 1)).astype(np.uint8),
            (255 * y / (H - 1)).astype(np.uint8),
            (128 + 110 * np.sin(x / 85.0) * np.cos(y / 85.0)).astype(np.uint8),
        ],
        axis=-1,
    )
    p1 = raw_dir / "sample_gradient.png"
    Image.fromarray(grad).save(p1)

    # 2. Geometriska former och diagonala ränder
    geom = grad.copy()
    ellipse = ((x - W * 0.5) / 260.0) ** 2 + ((y - H * 0.5) / 220.0) ** 2 < 1.0
    stripes = ((x + y) // 45) % 2 == 0
    geom[ellipse, 0] = 255 - geom[ellipse, 0]
    geom[stripes, 2] = np.clip(geom[stripes, 2].astype(int) + 60, 0, 255).astype(np.uint8)
    p2 = raw_dir / "sample_geometric.png"
    Image.fromarray(geom).save(p2)

    # 3. Högfrekvent textur med brus
    rng = np.random.default_rng(123)
    hf = np.stack(
        [
            np.clip(128 + 70 * np.sin(x / 11.0 + y / 17.0) + rng.normal(0, 20, (H, W)), 0, 255),
            np.clip(128 + 70 * np.cos(x / 19.0 - y / 13.0) + rng.normal(0, 20, (H, W)), 0, 255),
            np.clip(128 + 60 * np.sin((x - y) / 9.0) + rng.normal(0, 20, (H, W)), 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    p3 = raw_dir / "sample_texture.png"
    Image.fromarray(hf).save(p3)

    return [p1, p2, p3]


def _pick_arbitrary_anchor(
    perm: list[int], R: int, C: int, seed: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Väljer en deterministisk, godtycklig ankarcell (1-baserad) i rutnätet."""
    rng = np.random.default_rng(seed + 777)
    r_t = int(rng.integers(1, R + 1))
    c_t = int(rng.integers(1, C + 1))
    orig_anchor_0 = (r_t - 1) * C + (c_t - 1)
    src_anchor_0 = perm.index(orig_anchor_0)
    anchor_source = ((src_anchor_0 // C) + 1, (src_anchor_0 % C) + 1)
    return anchor_source, (r_t, c_t)


def print_latex_tables(rows: list[dict]) -> None:
    """Skriver ut färdigformaterade rader till Tabell 2, Tabell 3 och Avsnitt 7."""
    # Tabell 2: Kalibrering av alpha (körs på 6x6 för ren jämförelse)
    print("\n=== TABELL 2: Calibración de alpha (6x6, d in {0, 1, 3, 5}) ===")
    by_alpha = defaultdict(list)
    for r in rows:
        if r["R"] == 6 and r["C"] == 6:
            by_alpha[float(r["alpha"])].append(r)

    for alpha in sorted(by_alpha):
        g = by_alpha[alpha]
        a_pos = np.mean([x["A_pos"] for x in g])
        a_adj = np.mean([x["A_adj"] for x in g])
        perf = np.mean([x["perfect_reconstruction"] for x in g]) * 100.0
        print(f"${alpha:.1f}$ & ${a_pos:.3f}$ & ${a_adj:.3f}$ & ${perf:.1f}\\%$ \\\\")

    # Tabell 3: Huvudbenchmark med alpha = 0.5 över alla rutnät och d
    print("\n=== TABELL 3: Desempeño por grilla (alpha = 0.5, d in {0, 1, 3, 5}) ===")
    by_grid = defaultdict(list)
    for r in rows:
        if np.isclose(float(r["alpha"]), 0.5):
            by_grid[(int(r["R"]), int(r["C"]))].append(r)

    for R, C in sorted(by_grid):
        g = by_grid[(R, C)]
        d_acc = np.mean([x["d_correct"] for x in g]) * 100.0
        a_pos = np.mean([x["A_pos"] for x in g])
        a_adj = np.mean([x["A_adj"] for x in g])
        t_ms = np.mean([x["total_ms"] for x in g])
        print(
            f"${R} \\times {C}$ & $0, 1, 3, 5$ & ${d_acc:.1f}\\%$ & "
            f"${a_pos:.3f}$ & ${a_adj:.3f}$ & ${t_ms:.1f}$ \\\\"
        )

    # Extra uppdelning per d (alpha = 0.5) som underlag till Avsnitt 7
    print("\n=== UPPDELNING PER d (alpha = 0.5, för diskussionen i Avsnitt 7) ===")
    by_d = defaultdict(list)
    for r in rows:
        if np.isclose(float(r["alpha"]), 0.5):
            by_d[int(r["d_true"])].append(r)

    for d in sorted(by_d):
        g = by_d[d]
        a_pos = np.mean([x["A_pos"] for x in g])
        a_adj = np.mean([x["A_adj"] for x in g])
        perf = np.mean([x["perfect_reconstruction"] for x in g]) * 100.0
        print(f"d={d}: A_pos={a_pos:.3f}, A_adj={a_adj:.3f}, perfect={perf:.1f}% (n={len(g)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark för IEE2714 (RGB + randomizer.py)")
    parser.add_argument("--raw-dir", type=Path, default=ROOT_DIR / "data" / "raw")
    parser.add_argument("--cases-dir", type=Path, default=ROOT_DIR / "data" / "cases")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "results")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.2, 0.5, 1.0])
    parser.add_argument("--grids", type=str, nargs="+", default=["4x4", "6x6", "9x9"])
    parser.add_argument("--ds", type=int, nargs="+", default=[0, 1, 3, 5])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_images = sorted(
        p for p in args.raw_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS
    )
    if not raw_images:
        print("Inga bilder hittades i data/raw/ -> skapar 3 syntetiska testbilder (900x900 px)...")
        raw_images = generate_synthetic_images(args.raw_dir)

    in_dir = args.cases_dir / "input"
    gt_dir = args.cases_dir / "gt"
    vis_dir = args.out_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []

    for img_idx, img_path in enumerate(raw_images):
        for grid_str in args.grids:
            R, C = map(int, grid_str.lower().split("x"))
            for d_idx, d in enumerate(args.ds):
                case_seed = args.seed + img_idx * 100 + R * 10 + d_idx
                case_name = f"{img_path.stem}_{R}x{C}_d{d}"

                # 1. Generera pussel + isolerat facit via scripts/randomizer.py
                generate_puzzle(
                    image_path=str(img_path),
                    R=R,
                    C=C,
                    d=d,
                    seed=case_seed,
                    input_dir=str(in_dir),
                    gt_dir=str(gt_dir),
                    case_name=case_name,
                )

                in_path = in_dir / f"{case_name}.png"
                gt_path = gt_dir / f"{case_name}_gt.json"
                gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
                anchor_source, anchor_target = _pick_arbitrary_anchor(
                    gt_data["perm"], R, C, case_seed
                )

                # Kör alpha-svepet på 6x6 (Tabell 2) och alpha=0.5 på alla rutnät (Tabell 3)
                alphas_to_run = args.alphas if (R == 6 and C == 6) else [0.5]

                for alpha in alphas_to_run:
                    rec_img, payload = assemble_puzzle(
                        image=in_path,
                        R=R,
                        C=C,
                        anchor_source=anchor_source,
                        anchor_target=anchor_target,
                        alpha=alpha,
                        refine_2opt=True,
                        output_dir=None,
                    )

                    P_hat = np.asarray(payload["P_hat"], dtype=int)
                    d_hat = int(payload["d_estimated"])
                    metrics = evaluate_case(
                        P_hat=P_hat,
                        gt_json_path=gt_path,
                        d_hat=d_hat,
                        timings=payload["timings_ms"],
                    )
                    metrics["image"] = img_path.name
                    metrics["alpha"] = alpha
                    all_rows.append(metrics)

                    # Spara interpolerad visualisering för alpha = 0.5
                    if np.isclose(alpha, 0.5):
                        smooth_img = interpolate_interleave_borders(rec_img, R, C, d_hat)
                        out_img_path = vis_dir / f"{case_name}_smooth.png"
                        Image.fromarray(smooth_img).save(out_img_path)

    # Spara samtliga körningar i CSV
    csv_path = args.out_dir / "benchmark_results.csv"
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)

    print("\n=== SAMMANFATTNING (evaluate_batch) ===")
    print(json.dumps(evaluate_batch(all_rows), indent=2))
    print_latex_tables(all_rows)
    print(f"\nAlla resultat sparade i: {csv_path.resolve()}")


if __name__ == "__main__":
    main()