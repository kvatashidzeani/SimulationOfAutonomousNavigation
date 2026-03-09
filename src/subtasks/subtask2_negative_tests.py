"""
Subtask 2 – Negative test cases
================================

This script demonstrates **situations where the swarm approach in
`subtask2.py` is fragile or misleading**, even though the code runs
successfully.

The focus is on:
    1. Dot ordering by image row (`y`) – breaks for non-vertical paths.
    2. Parameter sensitivity: dense traffic with too small `R_safe`
       leading to collisions despite repulsion.
    3. Numerical stability: explicit Euler with too large `dt` and
       aggressive gains causing poor behaviour.

Run from the `src/subtasks` directory, e.g.:

    python subtask2_negative_tests.py

Each test:
    - Saves one or more figures into the Subtask 2 `out/` directory.
    - Prints a short explanation to the console describing what fails
      and why.
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt

from subtask2 import Subtask2


def _base_out_dir() -> str:
    """Return the default base output directory defined by Subtask2.Config."""
    return Subtask2.Config().out_dir


# ─────────────────────────────────────────────────────────────────────────────
# Negative Test 1 – Non‑monotone vertical path (ordering by y fails)
# ─────────────────────────────────────────────────────────────────────────────
def test_non_monotone_vertical_ordering() -> None:
    """
    Test 1:
        The real path is U-shaped and not monotone in image-row (y).

    In `Subtask2._extract_blue_dots` the centroids are sorted purely by their
    y-coordinate (image row) and the code *assumes* this recovers the correct
    A→B order along the route.  That assumption fails when the route goes
    down and then back up again in the image.

    We construct a synthetic U-shaped route and compare the splines:
        - using the **true** dot order along the route, versus
        - using the **y-sorted** order as in the implementation.
    """
    print("\n=== Negative Test 1 – Non‑monotone vertical path (ordering by y fails) ===")

    # Ground-truth dot order along a U-shaped path:
    # goes down, then up again in the image.
    pts_true = np.array(
        [
            [100.0, 50.0],   # near A, high up
            [130.0, 90.0],
            [160.0, 130.0],  # bottom of the U
            [190.0, 90.0],
            [220.0, 50.0],   # near B, high up again
        ],
        dtype=float,
    )

    # What the current implementation effectively does:
    # it sorts by y (row) and assumes this is A→B.
    pts_sorted_by_y = pts_true[np.argsort(pts_true[:, 1])]

    cfg_tmp = Subtask2.Config()
    out_dir = os.path.join(_base_out_dir(), "part2_negative")
    os.makedirs(out_dir, exist_ok=True)

    runner = Subtask2(cfg_tmp)

    # Fit splines using the same routine as in Subtask2.
    tck_true = runner._fit_spline(pts_true)
    tck_y_sorted = runner._fit_spline(pts_sorted_by_y)

    path_true = runner._eval_spline(tck_true, 300)
    path_y_sorted = runner._eval_spline(tck_y_sorted, 300)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_title("Subtask 2 – Neg. Test 1: U-shaped route vs. y-sorted order")
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()  # match image convention (y increases downward)

    # Dots in true order (numbers indicate intended traversal)
    ax.plot(
        pts_true[:, 0],
        pts_true[:, 1],
        "o-",
        color="tab:green",
        label="True route order",
    )
    for i, (x, y) in enumerate(pts_true, start=1):
        ax.text(x + 2, y + 2, str(i), color="tab:green", fontsize=8)

    # Dots as used by the current approach (sorted by y)
    ax.plot(
        pts_sorted_by_y[:, 0],
        pts_sorted_by_y[:, 1],
        "s--",
        color="tab:red",
        label="Order used by current approach (sorted by y)",
    )
    for i, (x, y) in enumerate(pts_sorted_by_y, start=1):
        ax.text(x - 16, y - 4, str(i), color="tab:red", fontsize=8)

    # Spline curves
    ax.plot(
        path_true[:, 0],
        path_true[:, 1],
        color="lime",
        lw=2,
        label="Spline – correct order",
    )
    ax.plot(
        path_y_sorted[:, 0],
        path_y_sorted[:, 1],
        color="magenta",
        lw=2,
        alpha=0.8,
        label="Spline – y-sorted (WRONG)",
    )

    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, ls=":", alpha=0.5)

    out_path = os.path.join(out_dir, "part2_neg1_non_monotone_ordering.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    print("Explanation:")
    print("  - The true route is U-shaped (down then up again).")
    print("  - `_extract_blue_dots` sorts points only by y (image row) and")
    print("    assumes top-most = A and bottom-most = B.")
    print("  - For this U-shaped case, sorting by y changes the traversal order,")
    print("    producing a spline (magenta) that cuts across the U instead of")
    print("    following it (lime).  Both swarms would then follow this wrong")
    print("    centre-line in the full Subtask 2 simulation.")
    print(f"  - Figure saved to: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Negative Test 2 – Dense traffic + too small R_safe → collisions
# ─────────────────────────────────────────────────────────────────────────────
def test_dense_traffic_too_small_Rsafe() -> None:
    """
    Test 2:
        Overcrowded corridor with many robots and a safety radius R_safe
        that is only slightly larger than the physical collision radius
        (2 * robot_radius).  Repulsion then acts too late and collisions are
        likely.

    This is a **parameter-sensitivity negative test**:
        - The mathematical model itself is unchanged.
        - But with this configuration, the approach cannot prevent collisions,
          showing that the swarm behaviour is fragile with respect to R_safe
          and crowding.
    """
    print("\n=== Negative Test 2 – Dense traffic with too small R_safe ===")

    cfg = Subtask2.Config()
    base_out = _base_out_dir()
    cfg.out_dir = os.path.join(base_out, "part2_neg2_dense_small_Rsafe")
    os.makedirs(cfg.out_dir, exist_ok=True)

    # Many robots in both directions, tighter staggering along the path.
    cfg.n_robots_A = 10
    cfg.n_robots_B = 10
    cfg.start_spread = 0.05

    # Make safety radius only slightly larger than collision threshold.
    # Collision threshold is 2 * robot_radius.
    collision_thresh = 2.0 * cfg.robot_radius
    cfg.R_safe = collision_thresh * 1.1  # repulsion starts very late

    # Keep repulsion gain moderate so forces are not unrealistically huge.
    cfg.k_rep = 150000.0

    runner = Subtask2(cfg)
    result = runner.run()

    print("Explanation:")
    print(f"  - robot_radius      = {cfg.robot_radius:.1f} px "
          f"→ collision threshold = 2r = {collision_thresh:.1f} px")
    print(f"  - R_safe            = {cfg.R_safe:.1f} px (only ~10% above 2r).")
    print("  - With many robots and such a small R_safe, the repulsion force")
    print("    only activates when robots are almost touching, and due to the")
    print("    discrete Euler update this is too late to reliably avoid overlap.")
    print(f"  - In this test, `collision_events` = {result['collision_events']} "
          "shows how often the distance dropped below 2r.")
    print("  - Use the trajectory and min-distance plots in this folder to show")
    print("    visually that the current repulsion design is sensitive to R_safe.")


# ─────────────────────────────────────────────────────────────────────────────
# Negative Test 3 – Large dt + stiff gains → numerical issues
# ─────────────────────────────────────────────────────────────────────────────
def test_large_dt_unstable() -> None:
    """
    Test 3:
        Make the explicit Euler integrator much more aggressive (large dt)
        and stiffen the PD gains.  The continuous-time model might still be
        well-behaved, but the discrete-time simulation can show oscillations,
        near-collisions, and/or corridor violations due to numerical error.

    This highlights that the **validity of the results depends on the time
    step**, not just on the IVP model.
    """
    print("\n=== Negative Test 3 – Large dt and stiff gains (numerical stress) ===")

    cfg = Subtask2.Config()
    base_out = _base_out_dir()
    cfg.out_dir = os.path.join(base_out, "part2_neg3_large_dt_unstable")
    os.makedirs(cfg.out_dir, exist_ok=True)

    # Coarser time step and stronger PD tracking.
    cfg.dt = 0.05       # 5× larger step than baseline (0.01)
    cfg.kp = 70.0
    cfg.kd = 16.0

    # Reduce v_max slightly so saturation interacts with large steps.
    cfg.v_max = 45.0

    runner = Subtask2(cfg)
    result = runner.run()

    print("Explanation:")
    print(f"  - Time step dt      = {cfg.dt:.3f} s (vs. baseline 0.01 s).")
    print(f"  - Gains increased   : kp = {cfg.kp:.1f}, kd = {cfg.kd:.1f}.")
    print("  - With this coarse discretisation, the Euler integrator can")
    print("    overshoot, causing oscillatory or jerky robot motion.")
    print("  - Any increase in `collision_events` or `corridor_violations`")
    print("    compared to the baseline run can be partly attributed to the")
    print("    numerical scheme, not just the swarm model itself.")
    print("  - The generated plots in this folder (snapshot / trajectories /")
    print("    min distances) are useful illustrations for your report.")


def main() -> None:
    print("Running Subtask 2 negative test cases.")
    print(f"Base output directory: {_base_out_dir()}")

    test_non_monotone_vertical_ordering()
    test_dense_traffic_too_small_Rsafe()
    test_large_dt_unstable()

    print("\nAll Subtask 2 negative tests completed.")


if __name__ == "__main__":
    main()

