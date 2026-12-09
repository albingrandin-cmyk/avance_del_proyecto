# Automatic Image Jigsaw Puzzle Reconstruction with Unknown Interleave (IEE2714)

A deterministic, pure-NumPy pipeline for solving $R \times C$ image jigsaw puzzles separated by unknown black interleave bands of width $d \in \{0, 1, 3, 5\}$ pixels. Given only the scrambled 8-bit RGB mosaic, grid dimensions $(R, C)$, and a single anchor correspondence $(r_s, c_s) \to (r_t, c_t)$, the assembler blindly estimates $d$, reconstructs the global patch ordering, and optionally interpolates across the missing interleave seams.

## Key Features

- **Blind Interleave Estimation:** Detects $d \in \{0, 1, 3, 5\}$ without prior knowledge using global 2D boolean grid masks, preventing false positives caused by naturally dark regions inside the scene.
- **Perceptual CIELAB Edge Descriptor:** Converts sRGB patches to CIELAB (`float64`, IEC 61966-2-1 gamma expansion, D65 reference white) in a single vectorized NumPy pass, computing horizontal ($C_H$) and vertical ($C_V$) compatibility matrices via symmetric linear extrapolation across $d + 1$ pixels and gradient continuity.
- **Anchor-Guided Best-First Solver:** Reconstructs the $R \times C$ grid deterministically using Best-First Greedy Region Growing prioritized by mutually optimal pairs (*Best Buddies*), followed by optional local 2-opt pairwise swap refinement with the anchor strictly locked.
- **Visual Seam Interpolation:** Removes remaining black interleave bands via 1D linear interpolation along internal seams, 2D bilinear interpolation at $d \times d$ intersections, and outer border replication or cropping.
- **Strict Ground-Truth Isolation:** Puzzle generation, benchmarking, and evaluation (`scripts/`) are fully decoupled from inference (`Assembler/`), ensuring the assembler never accesses ground-truth files.

---

## Repository Structure

```text
.
├── Assembler/                     # Core blind reconstruction package
│   ├── extractor.py               # Blind interleave estimation (d_hat) and patch extraction
│   ├── descriptor.py              # Vectorized sRGB -> CIELAB conversion and C_H / C_V matrices
│   ├── solver.py                  # Best-First Greedy Region Growing + Best Buddies + 2-opt
│   └── main.py                    # Pipeline orchestration, mosaic rendering, and CLI entry point
├── scripts/                       # Data generation, benchmarking, evaluation, and post-processing
│   ├── randomizer.py              # Centered cropping, interleave insertion, and seeded shuffling
│   ├── evaluate.py                # Positional (A_pos), neighbor (A_adj), and d_hat accuracy metrics
│   ├── visualize.py               # 1D linear and 2D bilinear interleave border interpolation
│   └── run_benchmark_tab.py       # End-to-end benchmark runner (CSV export + LaTeX tables)
├── data/                          # Generated/raw benchmark inputs and ground truth (auto-created)
└── results/                       # Reconstructed mosaics, JSON payloads, CSVs, and visualizations
```

> **Note on folder naming:** `scripts/run_benchmark_tab.py` imports `from Assembler.main import assemble_puzzle`. Keep the capital `A` in `Assembler/` to ensure compatibility on case-sensitive filesystems (Linux/macOS).

---

## Requirements & Installation

- **Python:** 3.10 or higher
- **Dependencies:** `numpy`, `Pillow`

Install the required packages with:

```bash
pip install numpy pillow
```

---

## Usage

### 1. Reconstruct a Single Puzzle (CLI)

Run `Assembler/main.py` directly from the project root:

```bash
python Assembler/main.py \
  --image data/cases/input/sample_4x4_d3.png \
  --R 4 \
  --C 4 \
  --anchor-source 2 1 \
  --anchor-target 3 2 \
  --output-dir results \
  --case-name sample_4x4_d3 \
  --alpha 0.5
```

#### CLI Arguments

| Argument | Required | Default | Description |
| --- | :---: | :---: | --- |
| `--image` | Yes | — | Path to the scrambled 8-bit RGB image. |
| `--R` | Yes | — | Number of grid rows ($4 \le R \le 9$). |
| `--C` | Yes | — | Number of grid columns ($4 \le C \le 9$). |
| `--anchor-source R_S C_S` | Yes | — | 1-based `(r_s, c_s)` coordinates of the anchor patch in the scrambled input. |
| `--anchor-target R_T C_T` | Yes | — | 1-based `(r_t, c_t)` target coordinates of the anchor patch in the output grid. |
| `--output-dir` | No | `results` | Directory where `<case_name>_reconstructed.png` and `<case_name>_result.json` are saved. |
| `--case-name` | No | Input stem | Filename prefix for saved outputs. |
| `--alpha` | No | `0.5` | Weight of the gradient continuity term in the compatibility cost. |
| `--no-2opt` | No | `False` | Disable local 2-opt swap refinement after greedy growth. |

### 2. Run the Full Benchmark Suite

To reproduce the $\alpha$-calibration experiment ($6 \times 6$) and the full grid/interleave evaluation ($4 \times 4$, $6 \times 6$, $9 \times 9$ across $d \in \{0, 1, 3, 5\}$):

```bash
python scripts/run_benchmark_tab.py
```

If `data/raw/` is empty, the script automatically generates three $900 \times 900$ RGB synthetic test images (smooth gradient, geometric patterns, and high-frequency noisy texture). If you place custom photos in `data/raw/`, ensure their dimensions are between **650 and 2048 px** on both axes so all grid sizes from $4 \times 4$ to $9 \times 9$ satisfy the $[64, 512]$ px patch size constraint.

Optional flags for `scripts/run_benchmark_tab.py`:

```bash
python scripts/run_benchmark_tab.py \
  --raw-dir data/raw \
  --cases-dir data/cases \
  --out-dir results \
  --alphas 0.0 0.2 0.5 1.0 \
  --grids 4x4 6x6 9x9 \
  --ds 0 1 3 5 \
  --seed 42
```

Outputs saved:
- `results/benchmark_results.csv`: Per-case metrics and stage timings.
- `results/visualizations/*_smooth.png`: Interpolated reconstructions for $\alpha = 0.5$.
- Terminal summary and LaTeX-formatted rows for the report tables.

### 3. Python API Example

```python
import json
import numpy as np
from PIL import Image

from Assembler.main import assemble_puzzle
from scripts.evaluate import evaluate_case
from scripts.randomizer import generate_puzzle
from scripts.visualize import interpolate_interleave_borders

# 1. Generate a scrambled puzzle and isolated ground truth
generate_puzzle(
    image_path="data/raw/sample_geometric.png",
    R=4,
    C=5,
    d=3,
    seed=42,
    input_dir="data/cases/input",
    gt_dir="data/cases/gt",
    case_name="demo_4x5_d3",
)

# 2. Extract one 1-based anchor correspondence from ground truth
with open("data/cases/gt/demo_4x5_d3_gt.json", "r", encoding="utf-8") as f:
    gt = json.load(f)

anchor_target = (2, 3)  # 1-based (r_t, c_t)
orig_idx_0 = (anchor_target[0] - 1) * 5 + (anchor_target[1] - 1)
src_idx_0 = gt["perm"].index(orig_idx_0)
anchor_source = (src_idx_0 // 5 + 1, src_idx_0 % 5 + 1)

# 3. Run blind reconstruction
reconstructed_img, payload = assemble_puzzle(
    image="data/cases/input/demo_4x5_d3.png",
    R=4,
    C=5,
    anchor_source=anchor_source,
    anchor_target=anchor_target,
    alpha=0.5,
    refine_2opt=True,
    output_dir="results",
    case_name="demo_4x5_d3",
)

# 4. Interpolate interleave borders and evaluate accuracy
smooth_img = interpolate_interleave_borders(
    reconstructed_img, R=4, C=5, d_hat=payload["d_estimated"], outer_border_mode="replicate"
)
Image.fromarray(smooth_img).save("results/demo_4x5_d3_smooth.png")

metrics = evaluate_case(
    P_hat=np.asarray(payload["P_hat"], dtype=int),
    gt_json_path="data/cases/gt/demo_4x5_d3_gt.json",
    d_hat=payload["d_estimated"],
    timings=payload["timings_ms"],
)
print(metrics)
```

---

## Conventions & Constraints

- **Color Space:** All internal and external image arrays use **8-bit RGB** `(H, W, 3)`.
- **Grid & Patch Bounds:** $4 \le R, C \le 9$, interleave $d \in \{0, 1, 3, 5\}$, and usable patch dimensions $p_h, p_w \in [64, 512]$ pixels.
- **Interleave Geometry:** Each grid cell of size $s_h \times s_w$ contains $q = \lfloor d / 2 \rfloor$ zero pixels at the top/left and $d - q$ zero pixels at the bottom/right.
- **1-Based Indexing:** External anchor coordinates `(r_s, c_s)`, `(r_t, c_t)` and the output ordering matrix $\hat{P} \in \{1, \dots, RC\}^{R \times C}$ use 1-based row-major patch IDs: $k = (r_s - 1)C + c_s$.

---

## Benchmark Summary

Evaluated across 72 benchmark configurations (3 validation scenes $\times$ grids $\{4\times 4, 6\times 6, 9\times 9\}$ $\times$ interleaves $\{0, 1, 3, 5\}$):

### Gradient Weight Calibration ($\alpha$, $6 \times 6$ Grid)

| $\alpha$ | Mean $A_{\text{pos}}$ | Mean $A_{\text{adj}}$ | Perfect Rate ($A_{\text{pos}} = 1$) |
| :---: | :---: | :---: | :---: |
| `0.0` | `0.875` | `0.911` | `83.3%` |
| `0.2` | `0.928` | `0.946` | `91.7%` |
| **`0.5`** | **`0.935`** | **`0.943`** | **`91.7%`** |
| `1.0` | `0.894` | `0.918` | `83.3%` |

### Performance by Grid Size ($\alpha = 0.5$, $d \in \{0, 1, 3, 5\}$)

| Grid ($R \times C$) | $\hat{d}$ Accuracy | Mean $A_{\text{pos}}$ | Mean $A_{\text{adj}}$ | Mean Runtime (ms) |
| :---: | :---: | :---: | :---: | :---: |
| $4 \times 4$ | `100.0%` | `0.932` | `0.941` | `227.6` |
| $6 \times 6$ | `100.0%` | `0.935` | `0.943` | `249.8` |
| $9 \times 9$ | `100.0%` | `0.821` | `0.839` | `460.9` |

---

## Authors

- **Albin Grandin**
- **Constantin de Livois**

Course project for **IEE2714** (Image Processing / Fundamentos de Procesamiento de Imágenes).
