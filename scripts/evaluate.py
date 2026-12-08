import json
from pathlib import Path
import numpy as np


def load_ground_truth_matrix(gt_json_path: str | Path) -> tuple[np.ndarray, dict]:
    """Charge le *_gt.json du randomizer et construit P_GT en indexation 1-based (R, C)."""
    with open(gt_json_path, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    R = int(gt_data["R"])
    C = int(gt_data["C"])

    # Si P_GT est déjà présent dans le JSON, on l'utilise ; sinon on inverse perm (0-based -> 1-based)
    if "P_GT" in gt_data:
        P_gt = np.array(gt_data["P_GT"], dtype=int).reshape(R, C)
    else:
        perm = np.array(gt_data["perm"], dtype=int)  # perm[entrée] = position_originale
        inv_perm = np.argsort(perm) + 1             # inv_perm[position_originale] = entrée (1-based)
        P_gt = inv_perm.reshape(R, C)

    return P_gt, gt_data


def compute_positional_accuracy(P_hat: np.ndarray, P_gt: np.ndarray) -> float:
    """A_pos : proportion de pièces placées exactement à leur position d'origine."""
    if P_hat.shape != P_gt.shape:
        raise ValueError(f"Formes incompatibles : P_hat {P_hat.shape} vs P_gt {P_gt.shape}")
    return float(np.mean(P_hat == P_gt))


def compute_neighbor_accuracy(P_hat: np.ndarray, P_gt: np.ndarray) -> float:
    """A_adj : proportion de paires adjacentes (droite et bas) identiques à la vérité terrain."""
    R, C = P_gt.shape
    total_pairs = 0
    correct_pairs = 0

    # Paires horizontales (i, j) où j est immédiatement à droite de i
    if C > 1:
        gt_h = set(zip(P_gt[:, :-1].ravel(), P_gt[:, 1:].ravel()))
        hat_h = list(zip(P_hat[:, :-1].ravel(), P_hat[:, 1:].ravel()))
        correct_pairs += sum(pair in gt_h for pair in hat_h)
        total_pairs += len(hat_h)

    # Paires verticales (i, j) où j est immédiatement en dessous de i
    if R > 1:
        gt_v = set(zip(P_gt[:-1, :].ravel(), P_gt[1:, :].ravel()))
        hat_v = list(zip(P_hat[:-1, :].ravel(), P_hat[1:, :].ravel()))
        correct_pairs += sum(pair in gt_v for pair in hat_v)
        total_pairs += len(hat_v)

    return float(correct_pairs / total_pairs) if total_pairs > 0 else 1.0


def evaluate_case(
    P_hat: np.ndarray,
    gt_json_path: str | Path,
    d_hat: int | None = None,
    timings: dict | None = None,
) -> dict:
    """Évalue un cas individuel et retourne toutes les métriques du rapport."""
    P_gt, gt_data = load_ground_truth_matrix(gt_json_path)
    P_hat = np.asarray(P_hat, dtype=int)

    # Vérification stricte de permutation (tous les entiers de 1 à R*C présents une seule fois)
    N = P_gt.size
    expected_ids = np.arange(1, N + 1)
    is_valid_perm = np.array_equal(np.sort(P_hat.ravel()), expected_ids)

    a_pos = compute_positional_accuracy(P_hat, P_gt)
    a_adj = compute_neighbor_accuracy(P_hat, P_gt)
    is_perfect = bool(np.isclose(a_pos, 1.0))

    result = {
        "R": int(gt_data["R"]),
        "C": int(gt_data["C"]),
        "d_true": int(gt_data["d"]),
        "d_hat": int(d_hat) if d_hat is not None else None,
        "d_correct": (int(d_hat) == int(gt_data["d"])) if d_hat is not None else None,
        "valid_permutation": is_valid_perm,
        "A_pos": a_pos,
        "A_adj": a_adj,
        "perfect_reconstruction": is_perfect,
    }
    if timings:
        result.update(timings)
    return result


def evaluate_batch(results: list[dict]) -> dict:
    """Agrège les résultats sur tout le benchmark (moyennes et taux A_pos == 1)."""
    if not results:
        return {}
    return {
        "num_cases": len(results),
        "mean_A_pos": float(np.mean([r["A_pos"] for r in results])),
        "mean_A_adj": float(np.mean([r["A_adj"] for r in results])),
        "perfect_rate": float(np.mean([r["perfect_reconstruction"] for r in results])),
        "d_accuracy": float(
            np.mean([r["d_correct"] for r in results if r["d_correct"] is not None])
        ),
    }


if __name__ == "__main__":
    # Auto-test autonome sans dépendre d'Albin
    R, C, d = 4, 4, 5
    perm = np.random.default_rng(42).permutation(R * C)
    inv_perm = (np.argsort(perm) + 1).reshape(R, C)

    tmp_gt = Path("_tmp_test_gt.json")
    tmp_gt.write_text(json.dumps({"R": R, "C": C, "d": d, "perm": perm.tolist()}))

    # 1. Test reconstruction parfaite
    metrics_perfect = evaluate_case(inv_perm, tmp_gt, d_hat=5)
    print("Cas parfait :", metrics_perfect)

    # 2. Test avec 2 pièces inversées
    P_swapped = inv_perm.copy()
    P_swapped[0, 0], P_swapped[0, 1] = P_swapped[0, 1], P_swapped[0, 0]
    metrics_swap = evaluate_case(P_swapped, tmp_gt, d_hat=5)
    print("Cas 2 pièces inversées :", metrics_swap)

    tmp_gt.unlink()
