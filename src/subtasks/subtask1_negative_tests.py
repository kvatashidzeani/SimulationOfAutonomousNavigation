"""
Subtask 1 – Negative test cases
================================

This script demonstrates **situations where the approach in `subtask1.py`
is misleading or unsuitable**, even though the code runs without raising an
exception.

The focus is on:
    1. Blue-dot ordering by image row (`y`) failing for non‑vertical paths.
    2. Spline smoothing cutting corners and leaving the intended corridor.
    3. Velocity plots showing unsaturated speeds above `v_max`.

Run from the `src/subtasks` directory, e.g.:

    python subtask1_negative_tests.py

The script will:
    - Save illustrative figures into the same `out/` directory used by
      `subtask1.py`.
    - Print short explanations for each negative test to the console.
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt

import subtask1  # reuse the implementation under test


def _ensure_out_dir(cfg: subtask1.Config) -> None:
    os.makedirs(cfg.out_dir, exist_ok=True)


def test_non_monotone_vertical_ordering(cfg: subtask1.Config) -> None:
    """
    Test 1:
        The real path is U-shaped and not monotone in image-row (y).
        The approach in `extract_blue_dots` sorts all centroids by y and
        *assumes* this recovers the correct A→B order.

    We construct a synthetic U-shaped route where sorting by y scrambles the
    intended path order, then compare splines:
        - Ground-truth order along the route.
        - Order produced by sorting by y (the current approach).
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

    # Fit splines using the existing implementation.
    tck_true = subtask1.fit_spline(pts_true, cfg)
    tck_y_sorted = subtask1.fit_spline(pts_sorted_by_y, cfg)

    path_true = subtask1.eval_spline(tck_true, 300)
    path_y_sorted = subtask1.eval_spline(tck_y_sorted, 300)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_title("Negative Test 1 – U-shaped route vs. y-sorted order")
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

    out_path = os.path.join(cfg.out_dir, "neg1_non_monotone_ordering.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    print("Explanation:")
    print("  - The true route is U-shaped (down then up again).")
    print("  - `extract_blue_dots` sorts points only by y (image row) and")
    print("    assumes top-most is A and bottom-most is B.")
    print("  - For this U-shaped case, sorting by y changes the traversal order,")
    print("    producing a spline (magenta) that cuts across the U instead of")
    print("    following it (lime).")
    print(f"  - Figure saved to: {out_path}")


def test_spline_smoothing_cuts_corners(cfg: subtask1.Config) -> None:
    """
    Test 2:
        Spline smoothing (s > 0 in `fit_spline`) can cut corners and leave
        the corridor, even when all original blue dots lie safely inside
        the allowed region.

    We construct a piecewise-linear path that goes around a hypothetical
    obstacle (e.g. a building), fit:
        - A nearly-interpolatory spline (s ≈ 0).
        - A smoothed spline (s large, like in the current config).
    and show how the smoothed curve cuts across the inside of the corner.
    """
    print("\n=== Negative Test 2 – Spline smoothing cuts corners ===")

    # Waypoints that turn sharply around a "forbidden" square region.
    pts = np.array(
        [
            [50.0, 150.0],   # coming from the left
            [100.0, 150.0],  # before obstacle
            [100.0, 100.0],  # sharp 90° turn upwards
            [150.0, 100.0],  # after obstacle, going right
        ],
        dtype=float,
    )

    # First: almost no smoothing – follows dots closely.
    cfg_no_smooth = subtask1.Config()
    cfg_no_smooth.spline_smooth = 0.0

    # Second: smoothed spline, as in the implementation.
    cfg_smooth = subtask1.Config()
    cfg_smooth.spline_smooth = cfg.spline_smooth  # reuse given config value

    tck_no_smooth = subtask1.fit_spline(pts, cfg_no_smooth)
    tck_smooth = subtask1.fit_spline(pts, cfg_smooth)

    path_no_smooth = subtask1.eval_spline(tck_no_smooth, 300)
    path_smooth = subtask1.eval_spline(tck_smooth, 300)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_title("Negative Test 2 – Smoothing vs. sharp corner")
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()

    # Hypothetical forbidden region (e.g. a building) for explanation only.
    obstacle_x = [100.0, 140.0, 140.0, 100.0, 100.0]
    obstacle_y = [110.0, 110.0, 140.0, 140.0, 110.0]
    ax.fill(
        obstacle_x,
        obstacle_y,
        color="lightgray",
        alpha=0.7,
        label="Forbidden region (conceptual obstacle)",
    )

    # Original dots
    ax.plot(
        pts[:, 0],
        pts[:, 1],
        "ko-",
        label="Route dots (safe around obstacle)",
    )

    # Spline almost interpolating dots
    ax.plot(
        path_no_smooth[:, 0],
        path_no_smooth[:, 1],
        color="tab:green",
        lw=2,
        label="Spline (s ≈ 0, follows dots)",
    )

    # Smoothed spline
    ax.plot(
        path_smooth[:, 0],
        path_smooth[:, 1],
        color="tab:red",
        lw=2,
        alpha=0.9,
        label="Smoothed spline (current approach)",
    )

    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, ls=":", alpha=0.5)

    out_path = os.path.join(cfg.out_dir, "neg2_smoothing_cuts_corners.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    print("Explanation:")
    print("  - All route dots skirt around a forbidden square (grey).")
    print("  - With almost zero smoothing, the spline (green) stays outside")
    print("    the obstacle and matches the intended corridor.")
    print("  - With a large smoothing factor (red), the spline cuts across")
    print("    the inside of the corner, entering the forbidden region.")
    print("  - This demonstrates that the smoothing setting can make the")
    print("    planned path leave the safe corridor even though the raw dots")
    print("    themselves are all safe.")
    print(f"  - Figure saved to: {out_path}")


def test_velocity_plot_vs_cap(cfg: subtask1.Config) -> None:
    """
    Test 3:
        The position update uses a **saturated** velocity `v_eff`, but the
        recorded `velocities` array (and thus the speed plot) stores the
        *unsaturated* v. This can produce plots where speed > v_max even
        though the robot's actual motion was limited.

    We exaggerate the effect by:
        - Using a low v_max.
        - Using a relatively strong proportional gain.
    and then compare max(||v||) with v_max.
    """
    print("\n=== Negative Test 3 – Velocity plot misrepresents v_max cap ===")

    # Simple straight-line route.
    pts = np.array([[0.0, 0.0], [200.0, 0.0]], dtype=float)

    # Use a custom config with low v_max to emphasize saturation.
    cfg_fast = subtask1.Config()
    cfg_fast.v_max = 20.0
    cfg_fast.kp = 60.0
    cfg_fast.kd = 8.0
    cfg_fast.T_total = cfg.T_total
    cfg_fast.dt = cfg.dt

    tck = subtask1.fit_spline(pts, cfg_fast)
    positions, velocities = subtask1.simulate_robot(tck, x0=pts[0], cfg=cfg_fast)

    speeds = np.linalg.norm(velocities, axis=1)
    max_speed = float(speeds.max())

    out_path = os.path.join(cfg.out_dir, "neg3_speed_profile.png")
    subtask1.plot_speed_profile(positions, velocities, cfg_fast, out_path)

    print("Explanation:")
    print(f"  - We set v_max = {cfg_fast.v_max:.1f} px/s with an aggressive PD gain.")
    print(f"  - The stored maximum |v| is max_speed = {max_speed:.1f} px/s.")
    if max_speed > cfg_fast.v_max:
        print("  - max_speed > v_max, so the speed plot shows values above the cap,")
        print("    even though the integrator used a saturated velocity v_eff for")
        print("    position updates.")
        print("  - This means the speed profile figure can be misleading if it is")
        print("    interpreted as the *actual* speed obeying the physical cap.")
    else:
        print("  - In this particular configuration max_speed ≤ v_max, so the issue")
        print("    does not manifest strongly; try reducing v_max or increasing kp")
        print("    even more to force saturation.")
    print(f"  - Speed profile saved to: {out_path}")


def main() -> None:
    """
    Execute all negative test scenarios.
    """
    cfg = subtask1.Config()
    _ensure_out_dir(cfg)

    print("Running Subtask 1 negative test cases.")
    print(f"Output directory: {cfg.out_dir}")

    test_non_monotone_vertical_ordering(cfg)
    test_spline_smoothing_cuts_corners(cfg)
    test_velocity_plot_vs_cap(cfg)

    print("\nAll negative tests completed.")


if __name__ == "__main__":
    main()

