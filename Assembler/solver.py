import time
from typing import Any
import numpy as np

"""
The assembler receives the cost matrices (C_H and C_V), the grid measurements (R, C) and
the anchor point ((r_s, c_s) to (r_t, c_t)) and reconstructs the ordermatrix P^hat without
touching the image pixels again. The algorithm is a anchor focused Best-First Greedy Region Growing
combined with Best-Buddies and a locla 2-opt-after treatment. Deterministic and with low
time complexity O(N^2)
"""




def _compute_best_buddies(
    C_H: np.ndarray, C_V: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Identify mutually optimal neighbor pairs (Best Buddies) in horizontal
    and vertical directions.

    Returns:
        tuple[np.ndarray, np.ndarray]: Boolean matrices (bb_H, bb_V) of shape (N, N),
            where bb_H[i, j] is True iff j is i's best right neighbor AND i is j's
            best left neighbor (and similarly for bb_V top-to-bottom).
    """
    N = C_H.shape[0]
    idx = np.arange(N)

    # Horizontal Best Buddies: row-wise argmin (best right) & col-wise argmin (best left)
    best_right = np.argmin(C_H, axis=1)
    best_left = np.argmin(C_H, axis=0)
    is_finite_h = np.isfinite(C_H[idx, best_right])
    bb_H = np.zeros((N, N), dtype=bool)
    valid_h = (best_left[best_right] == idx) & is_finite_h
    bb_H[idx[valid_h], best_right[valid_h]] = True

    # Vertical Best Buddies: row-wise argmin (best bottom) & col-wise argmin (best top)
    best_bottom = np.argmin(C_V, axis=1)
    best_top = np.argmin(C_V, axis=0)
    is_finite_v = np.isfinite(C_V[idx, best_bottom])
    bb_V = np.zeros((N, N), dtype=bool)
    valid_v = (best_top[best_bottom] == idx) & is_finite_v
    bb_V[idx[valid_v], best_bottom[valid_v]] = True

    return bb_H, bb_V


def _total_grid_cost(
    grid: np.ndarray, C_H: np.ndarray, C_V: np.ndarray
) -> float:
    """Compute the sum of all horizontal and vertical seam costs in a filled grid."""
    h_cost = float(np.sum(C_H[grid[:, :-1], grid[:, 1:]]))
    v_cost = float(np.sum(C_V[grid[:-1, :], grid[1:, :]]))
    return h_cost + v_cost


def _refine_with_2opt(
    grid: np.ndarray,
    C_H: np.ndarray,
    C_V: np.ndarray,
    anchor_rc: tuple[int, int],
    max_passes: int = 10,
) -> tuple[np.ndarray, int]:
    """
    Local post-processing via deterministic pairwise swaps (2-opt) while keeping
    the anchor cell strictly fixed. Only accepts swaps that strictly decrease
    the total 2D seam cost.
    """
    R, C = grid.shape
    free_cells = [
        (r, c)
        for r in range(R)
        for c in range(C)
        if (r, c) != anchor_rc
    ]

    best_grid = grid.copy()
    best_cost = _total_grid_cost(best_grid, C_H, C_V)
    swaps_applied = 0

    for _ in range(max_passes):
        improved = False
        best_swap: tuple[tuple[int, int], tuple[int, int]] | None = None

        for i in range(len(free_cells)):
            r1, c1 = free_cells[i]
            for j in range(i + 1, len(free_cells)):
                r2, c2 = free_cells[j]

                # Swap patches temporarily and evaluate global 2D seam cost
                best_grid[r1, c1], best_grid[r2, c2] = (
                    best_grid[r2, c2],
                    best_grid[r1, c1],
                )
                cand_cost = _total_grid_cost(best_grid, C_H, C_V)
                best_grid[r1, c1], best_grid[r2, c2] = (
                    best_grid[r2, c2],
                    best_grid[r1, c1],
                )

                if cand_cost < best_cost - 1e-6:
                    best_cost = cand_cost
                    best_swap = ((r1, c1), (r2, c2))
                    improved = True

        if improved and best_swap is not None:
            (r1, c1), (r2, c2) = best_swap
            best_grid[r1, c1], best_grid[r2, c2] = (
                best_grid[r2, c2],
                best_grid[r1, c1],
            )
            swaps_applied += 1
        else:
            break

    return best_grid, swaps_applied


def solve_puzzle(
    C_H: np.ndarray,
    C_V: np.ndarray,
    R: int,
    C: int,
    anchor_source: tuple[int, int],
    anchor_target: tuple[int, int],
    refine_2opt: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Reconstruct the R x C patch ordering using anchor-initialized Best-First
    Greedy Region Growing with Best-Buddies prioritization.

    Indexing Convention:
        - Inputs anchor_source = (r_s, c_s) and anchor_target = (r_t, c_t) use
          1-based grid coordinates: r in {1..R}, c in {1..C}.
        - Output P_hat has shape (R, C) with 1-based patch identifiers:
          k = (r_s - 1) * C + c_s in {1..R*C}.

    Parameters:
        C_H (np.ndarray): Horizontal cost matrix of shape (N, N) where N = R * C.
        C_V (np.ndarray): Vertical cost matrix of shape (N, N) where N = R * C.
        R (int): Number of grid rows.
        C (int): Number of grid columns.
        anchor_source (tuple[int, int]): 1-based (r_s, c_s) position in scrambled grid.
        anchor_target (tuple[int, int]): 1-based (r_t, c_t) target position in output grid.
        refine_2opt (bool): Whether to apply local 2-opt swap refinement after growing.
    Returns:
        tuple[np.ndarray, dict[str, Any]]: (P_hat_1based, diagnostics)
    """
    t0 = time.perf_counter()
    N = R * C

    if C_H.shape != (N, N) or C_V.shape != (N, N):
        raise ValueError(
            f"Cost matrices must have shape ({N}, {N}), got {C_H.shape} and {C_V.shape}."
        )

    r_s, c_s = anchor_source
    r_t, c_t = anchor_target
    if not (1 <= r_s <= R and 1 <= c_s <= C):
        raise ValueError(f"anchor_source {anchor_source} is outside 1..{R} x 1..{C}.")
    if not (1 <= r_t <= R and 1 <= c_t <= C):
        raise ValueError(f"anchor_target {anchor_target} is outside 1..{R} x 1..{C}.")

    # Convert 1-based anchor coordinates to 0-based internal indices
    anchor_patch_0 = (r_s - 1) * C + (c_s - 1)
    rt_0, ct_0 = r_t - 1, c_t - 1

    bb_H, bb_V = _compute_best_buddies(C_H, C_V)

    # Initialize grid with -1 (unassigned) and lock the anchor patch
    grid = np.full((R, C), -1, dtype=int)
    grid[rt_0, ct_0] = anchor_patch_0

    unplaced = list(range(N))
    unplaced.remove(anchor_patch_0)

    # Frontier holds empty cells adjacent (4-connected) to at least one placed cell
    frontier: set[tuple[int, int]] = set()
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = rt_0 + dr, ct_0 + dc
        if 0 <= nr < R and 0 <= nc < C:
            frontier.add((nr, nc))

    best_buddy_placements = 0

    # Iteratively grow the reconstructed region one patch at a time
    while unplaced:
        unplaced_arr = np.array(unplaced, dtype=int)
        # Priority key: (-bb_count, avg_cost, r, c, u) -> lowest tuple wins
        best_key: tuple[int, float, int, int, int] | None = None
        best_choice: tuple[int, int, int] | None = None

        for r, c in sorted(frontier):
            num_neighbors = 0
            total_costs = np.zeros(len(unplaced_arr), dtype=np.float64)
            bb_counts = np.zeros(len(unplaced_arr), dtype=int)

            # 1. Placed neighbor to the LEFT (r, c - 1): v is left of candidate u
            if c > 0 and grid[r, c - 1] != -1:
                v = grid[r, c - 1]
                total_costs += C_H[v, unplaced_arr]
                bb_counts += bb_H[v, unplaced_arr]
                num_neighbors += 1

            # 2. Placed neighbor to the RIGHT (r, c + 1): candidate u is left of v
            if c + 1 < C and grid[r, c + 1] != -1:
                v = grid[r, c + 1]
                total_costs += C_H[unplaced_arr, v]
                bb_counts += bb_H[unplaced_arr, v]
                num_neighbors += 1

            # 3. Placed neighbor ABOVE (r - 1, c): v is above candidate u
            if r > 0 and grid[r - 1, c] != -1:
                v = grid[r - 1, c]
                total_costs += C_V[v, unplaced_arr]
                bb_counts += bb_V[v, unplaced_arr]
                num_neighbors += 1

            # 4. Placed neighbor BELOW (r + 1, c): candidate u is above v
            if r + 1 < R and grid[r + 1, c] != -1:
                v = grid[r + 1, c]
                total_costs += C_V[unplaced_arr, v]
                bb_counts += bb_V[unplaced_arr, v]
                num_neighbors += 1

            avg_costs = total_costs / max(num_neighbors, 1)

            # Find best candidate patch for cell (r, c)
            # Lexicographic sort: maximize bb_counts first, then minimize avg_costs
            best_idx = int(np.lexsort((avg_costs, -bb_counts))[0])
            cand_u = int(unplaced_arr[best_idx])
            cand_bb = int(bb_counts[best_idx])
            cand_cost = float(avg_costs[best_idx])

            key = (-cand_bb, cand_cost, r, c, cand_u)
            if best_key is None or key < best_key:
                best_key = key
                best_choice = (r, c, cand_u)

        assert best_choice is not None and best_key is not None
        r_star, c_star, u_star = best_choice
        if best_key[0] < 0:
            best_buddy_placements += 1

        grid[r_star, c_star] = u_star
        unplaced.remove(u_star)
        frontier.remove((r_star, c_star))

        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r_star + dr, c_star + dc
            if 0 <= nr < R and 0 <= nc < C and grid[nr, nc] == -1:
                frontier.add((nr, nc))

    swaps_applied = 0
    if refine_2opt:
        grid, swaps_applied = _refine_with_2opt(
            grid, C_H, C_V, anchor_rc=(rt_0, ct_0)
        )

    # Convert internal 0-based patch indices to 1-based P_hat matrix: k = (r_s - 1)*C + c_s
    P_hat_1based = grid + 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    diagnostics = {
        "solver_strategy": "best_first_greedy_region_growing",
        "refine_2opt": refine_2opt,
        "best_buddy_placements": best_buddy_placements,
        "two_opt_swaps": swaps_applied,
        "total_seam_cost": round(_total_grid_cost(grid, C_H, C_V), 4),
        "solver_ms": round(elapsed_ms, 3),
    }

    return P_hat_1based, diagnostics