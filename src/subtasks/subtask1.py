"""
Subtask 1 – Follow a path in a constrained environment
=======================================================
Course : Numerical Programming (KIU, Fall 2025)
Problem: Extract path from A→B (blue Google-Maps dots), fit a spline,
         simulate one robot following it via an IVP (PD controller) with
         velocity saturation, and verify the robot never leaves the corridor.

Mathematical model
------------------
State: position x_i ∈ R², velocity v_i ∈ R²

Governing IVP  (from the project slides):
    ẋ_i = v_i · min(1, v_max / ‖v_i‖)
    v̇_i = (1/m) [ k_p (T_i(t) − x_i(t)) − k_d v_i(t) ]

where T_i(t) is the target point on the spline at time t (no other robots →
no repulsion term needed for sub-problem 1).

Numerical method
----------------
Explicit Euler with fixed step Δt=0.01 s.
The IVP is simple enough that Euler is stable with these gains & step size.

Corridor check
--------------
At every position x(t) we find the closest spline sample and check that
‖x(t) − center(s*)‖ ≤ (W/2 − r_robot)
"""

from __future__ import annotations

import os
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")          # non-interactive backend
import matplotlib.pyplot as plt
from scipy.interpolate import splprep, splev

# ──────────────────────────────────────────────────────────────
#  CONFIGURATION  (all physical/numerical parameters in one place)
# ──────────────────────────────────────────────────────────────

# Resolve project root automatically:
# This file lives at  <project_root>/src/subtasks/subtask1.py
# so project root is  two levels up from this file.
_THIS_FILE   = os.path.abspath(__file__)
_SRC_DIR     = os.path.dirname(_THIS_FILE)          # .../src/subtasks/
_SUBTASKS_DIR = os.path.dirname(_SRC_DIR)           # .../src/
_PROJECT_ROOT = os.path.dirname(_SUBTASKS_DIR)      # .../Retake/

class Config:
    # --- Input ---
    # Matches:  <project_root>/data/maps/map_snapshot.png
    map_image: str = os.path.join(_PROJECT_ROOT, "data", "maps", "map_snapshot.png")

    # --- Output ---
    # Matches:  <project_root>/out/
    out_dir: str = os.path.join(_PROJECT_ROOT, "out")

    # --- Dot extraction (HSV in OpenCV 0-179/0-255/0-255 scale) ---
    hsv_lo = (115, 180, 100)   # hue≈127 → deep blue/indigo
    hsv_hi = (140, 255, 255)
    min_dot_area: int = 20
    max_dot_area: int = 5000

    # --- Spline ---
    spline_smooth: float = 2.0     # scipy splprep smoothing factor
    spline_k: int = 3              # cubic spline
    spline_n_eval: int = 2000      # evaluation points

    # --- Corridor ---
    corridor_half_width: float = 40.0   # pixels (W/2)
    robot_radius: float = 8.0           # pixels

    # --- Robot / IVP ---
    mass: float = 1.0
    kp: float = 30.0        # proportional gain
    kd: float = 10.0        # derivative (damping) gain
    v_max: float = 80.0     # pixel/s  velocity cap
    dt: float = 0.01        # Euler time step (s)
    T_total: float = 20.0   # total simulation time (s)


# ──────────────────────────────────────────────────────────────
#  STEP 1 – Extract & order the blue route dots
# ──────────────────────────────────────────────────────────────
def extract_blue_dots(img_bgr: np.ndarray, cfg: Config) -> np.ndarray:
    """
    Detect the deep-blue navigation dots via HSV thresholding +
    connected-component analysis.  Returns (N,2) array of (x,y) centroids
    ordered from point A (top, red pin) to point B (bottom).
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lo  = np.array(cfg.hsv_lo, dtype=np.uint8)
    hi  = np.array(cfg.hsv_hi, dtype=np.uint8)
    mask = cv2.inRange(hsv, lo, hi)

    # Small morphological clean-up
    k = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)

    num, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    pts = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if cfg.min_dot_area < area < cfg.max_dot_area:
            pts.append(centroids[i].tolist())

    if len(pts) < 4:
        raise RuntimeError(
            f"Only {len(pts)} dots found. "
            "Check HSV thresholds or map image quality."
        )

    pts_arr = np.array(pts, dtype=float)

    # Order A→B: A is at the TOP of image (smallest y = red pin),
    # B is at the BOTTOM (largest y = student housing)
    pts_arr = pts_arr[np.argsort(pts_arr[:, 1])]
    return pts_arr


# ──────────────────────────────────────────────────────────────
#  STEP 2 – Fit a parametric cubic spline through the ordered dots
# ──────────────────────────────────────────────────────────────
def fit_spline(pts: np.ndarray, cfg: Config):
    """
    Fits a parametric B-spline r(u) = (x(u), y(u)), u ∈ [0,1].
    Arc-length parameterisation is used for a uniform distribution.
    Returns the tck tuple from scipy.interpolate.splprep.
    """
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    u = np.r_[0.0, np.cumsum(seg_lens)]
    u /= u[-1]                         # normalise to [0,1]

    k = min(cfg.spline_k, len(pts) - 1)
    tck, _ = splprep([pts[:, 0], pts[:, 1]], u=u, s=cfg.spline_smooth, k=k)
    return tck


def eval_spline(tck, n: int) -> np.ndarray:
    u = np.linspace(0.0, 1.0, n)
    x, y = splev(u, tck)
    return np.column_stack([x, y])


def spline_normals(tck, n: int):
    """Return (center, left_edge, right_edge) of the corridor."""
    u = np.linspace(0.0, 1.0, n)
    x, y   = splev(u, tck)
    dx, dy = splev(u, tck, der=1)
    tang_len = np.hypot(dx, dy)
    tang_len[tang_len < 1e-12] = 1.0          # avoid /0
    # unit left-normal: rotate tangent 90° CCW
    nx = -dy / tang_len
    ny =  dx / tang_len

    center = np.column_stack([x, y])
    left   = center + cfg_global.corridor_half_width * np.column_stack([nx, ny])
    right  = center - cfg_global.corridor_half_width * np.column_stack([nx, ny])
    return center, left, right


# ──────────────────────────────────────────────────────────────
#  STEP 3 – Robot IVP simulation (Explicit Euler)
# ──────────────────────────────────────────────────────────────
def target_on_spline(tck, t: float, T_total: float) -> np.ndarray:
    """Target T_i(t): uniformly sweeps the spline from u=0 to u=1."""
    u = float(np.clip(t / T_total, 0.0, 1.0))
    x, y = splev(u, tck)
    return np.array([x, y], dtype=float)


def simulate_robot(tck, x0: np.ndarray, cfg: Config):
    """
    Explicit Euler integration of:
        ẋ = v · min(1, v_max/‖v‖)
        v̇ = (1/m)[k_p(T(t)−x) − k_d v]

    Initial conditions: x(0)=x0, v(0)=[0,0]

    Returns
    -------
    positions  : (steps, 2)
    velocities : (steps, 2)
    """
    steps = int(cfg.T_total / cfg.dt)
    x = x0.copy().astype(float)
    v = np.zeros(2, dtype=float)

    positions  = np.empty((steps, 2), float)
    velocities = np.empty((steps, 2), float)

    for i in range(steps):
        t = i * cfg.dt
        T = target_on_spline(tck, t, cfg.T_total)

        # Acceleration (PD law, no collision terms for single robot)
        a = (cfg.kp * (T - x) - cfg.kd * v) / cfg.mass

        # Update velocity
        v = v + cfg.dt * a

        # Velocity saturation
        speed = float(np.linalg.norm(v))
        if speed > cfg.v_max:
            v_eff = v * (cfg.v_max / speed)
        else:
            v_eff = v

        # Update position
        x = x + cfg.dt * v_eff

        positions[i]  = x
        velocities[i] = v

    return positions, velocities


# ──────────────────────────────────────────────────────────────
#  STEP 4 – Corridor violation check
# ──────────────────────────────────────────────────────────────
def check_corridor_violations(positions: np.ndarray,
                               center: np.ndarray,
                               cfg: Config) -> np.ndarray:
    """
    Returns boolean mask of positions that violate the corridor.
    A robot at x violates if min_s ‖x − center(s)‖ > W/2 − r_robot.
    """
    max_dist = cfg.corridor_half_width - cfg.robot_radius
    # Vectorised: for each robot pos find distance to nearest spline sample
    # positions: (N,2), center: (M,2)
    violations = np.zeros(len(positions), dtype=bool)
    for k, p in enumerate(positions):
        dists = np.linalg.norm(center - p, axis=1)
        if dists.min() > max_dist:
            violations[k] = True
    return violations


# ──────────────────────────────────────────────────────────────
#  STEP 5 – Visualisation
# ──────────────────────────────────────────────────────────────
def plot_spline_and_corridor(img_rgb, pts, center, left, right, out_path):
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.imshow(img_rgb)
    ax.scatter(pts[:, 0], pts[:, 1], s=60, c='yellow', edgecolors='black',
               zorder=5, label=f'Route dots ({len(pts)})')
    ax.plot(left[:, 0],   left[:, 1],   'w--', lw=1.5, label='Corridor edge')
    ax.plot(right[:, 0],  right[:, 1],  'w--', lw=1.5)
    ax.plot(center[:, 0], center[:, 1], color='lime', lw=2.5, label='Spline centre')
    ax.scatter(*pts[0],  s=200, c='lime',   marker='*', zorder=6, label='A (start)')
    ax.scatter(*pts[-1], s=200, c='red',    marker='*', zorder=6, label='B (end)')
    ax.legend(loc='lower right', fontsize=8)
    ax.set_title('Subtask 1 – Extracted spline + corridor', fontsize=12)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_robot_trajectory(img_rgb, center, positions, violations, out_path):
    n_viol = int(violations.sum())
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.imshow(img_rgb)
    ax.plot(center[:, 0], center[:, 1], color='lime', lw=2, alpha=0.6,
            label='Spline centre')
    ax.plot(positions[:, 0], positions[:, 1], color='cyan', lw=2,
            label='Robot trajectory')
    # Mark start and end of trajectory
    ax.scatter(*positions[0],  s=150, c='cyan',  marker='o', zorder=6, label='Robot start')
    ax.scatter(*positions[-1], s=150, c='orange',marker='o', zorder=6, label='Robot end')
    if n_viol > 0:
        vp = positions[violations]
        ax.scatter(vp[:, 0], vp[:, 1], s=20, c='red', zorder=7,
                   label=f'Violations ({n_viol})')
    else:
        ax.set_title('✓ Zero corridor violations', color='green', fontsize=10, pad=2)
    ax.legend(loc='lower right', fontsize=8)
    ax.set_title(
        f'Subtask 1 – Robot tracking  |  violations: {n_viol}',
        fontsize=11
    )
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_speed_profile(positions, velocities, cfg: Config, out_path):
    t = np.arange(len(positions)) * cfg.dt
    speeds = np.linalg.norm(velocities, axis=1)
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)

    axes[0].plot(t, positions[:, 0], label='x (pixel col)')
    axes[0].plot(t, positions[:, 1], label='y (pixel row)')
    axes[0].set_ylabel('Position (px)')
    axes[0].legend(fontsize=8); axes[0].grid(True)

    axes[1].plot(t, velocities[:, 0], label='vx')
    axes[1].plot(t, velocities[:, 1], label='vy')
    axes[1].axhline( cfg.v_max, color='r', ls='--', lw=1, label='±v_max')
    axes[1].axhline(-cfg.v_max, color='r', ls='--', lw=1)
    axes[1].set_ylabel('Velocity (px/s)')
    axes[1].legend(fontsize=8); axes[1].grid(True)

    axes[2].plot(t, speeds, color='purple')
    axes[2].axhline(cfg.v_max, color='r', ls='--', lw=1, label='v_max')
    axes[2].set_ylabel('Speed (px/s)')
    axes[2].set_xlabel('Time (s)')
    axes[2].legend(fontsize=8); axes[2].grid(True)

    fig.suptitle('Subtask 1 – Robot kinematics profile', fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ──────────────────────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────────────────────
cfg_global: Config = None   # set in main so helpers can access it

def main():
    global cfg_global
    cfg = Config()
    cfg_global = cfg

    os.makedirs(cfg.out_dir, exist_ok=True)

    # ── 1. Load map ────────────────────────────────────────────
    img_bgr = cv2.imread(cfg.map_image)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read: {cfg.map_image}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    print(f"Map loaded: {img_bgr.shape[1]}×{img_bgr.shape[0]} px")

    # ── 2. Extract blue-dot centroids ──────────────────────────
    pts = extract_blue_dots(img_bgr, cfg)
    print(f"Dots detected & ordered: {len(pts)}")
    print(f"  A (start) = ({pts[0,0]:.1f}, {pts[0,1]:.1f})")
    print(f"  B (end)   = ({pts[-1,0]:.1f}, {pts[-1,1]:.1f})")

    # ── 3. Fit spline ──────────────────────────────────────────
    tck = fit_spline(pts, cfg)
    center, left, right = spline_normals(tck, cfg.spline_n_eval)
    print(f"Spline fitted: k={min(cfg.spline_k, len(pts)-1)}, "
          f"smooth={cfg.spline_smooth}, eval_pts={cfg.spline_n_eval}")

    # ── 4. Simulate robot ──────────────────────────────────────
    x0 = pts[0].copy()      # start at point A
    print(f"\nSimulating IVP  (Euler Δt={cfg.dt}s, T={cfg.T_total}s) …")
    positions, velocities = simulate_robot(tck, x0, cfg)
    max_speed = float(np.linalg.norm(velocities, axis=1).max())
    print(f"  Max speed reached: {max_speed:.1f} px/s  (cap = {cfg.v_max})")

    # ── 5. Corridor check ──────────────────────────────────────
    violations = check_corridor_violations(positions, center, cfg)
    n_viol = int(violations.sum())
    pct_viol = 100.0 * n_viol / len(positions)
    print(f"  Corridor violations: {n_viol}/{len(positions)} "
          f"({pct_viol:.2f}%) – "
          f"{'✓ PASS' if n_viol == 0 else '✗ FAIL'}")

    # ── 6. Save outputs ────────────────────────────────────────
    print("\nSaving outputs …")
    np.save(os.path.join(cfg.out_dir, "positions.npy"),  positions)
    np.save(os.path.join(cfg.out_dir, "velocities.npy"), velocities)
    np.save(os.path.join(cfg.out_dir, "spline_center.npy"), center)
    np.save(os.path.join(cfg.out_dir, "route_dots.npy"),    pts)

    plot_spline_and_corridor(
        img_rgb, pts, center, left, right,
        os.path.join(cfg.out_dir, "part1_spline_corridor.png")
    )
    plot_robot_trajectory(
        img_rgb, center, positions, violations,
        os.path.join(cfg.out_dir, "part1_robot_trajectory.png")
    )
    plot_speed_profile(
        positions, velocities, cfg,
        os.path.join(cfg.out_dir, "part1_kinematics.png")
    )

    print("\n=== Summary ===")
    print(f"  Route dots        : {len(pts)}")
    print(f"  Spline arc length : {np.sum(np.hypot(np.diff(center[:,0]), np.diff(center[:,1]))):.0f} px")
    print(f"  Corridor width    : {2*cfg.corridor_half_width:.0f} px  (robot r={cfg.robot_radius} px)")
    print(f"  IVP steps         : {len(positions)}")
    print(f"  Corridor violations: {n_viol}  →  {'PASS ✓' if n_viol==0 else 'FAIL ✗'}")
    print("Done.")


if __name__ == "__main__":
    main()