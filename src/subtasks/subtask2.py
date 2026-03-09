"""
Subtask 2 – Swarm of robots in a constrained path
==================================================

Problem
-------
Two swarms start simultaneously:
  • Swarm A  –  N_A robots start at point A, navigate to B
  • Swarm B  –  N_B robots start at point B, navigate to A
Both swarms travel inside the corridor WITHOUT collisions with each
other or with robots from the same swarm.

Mathematical model  (IVP from project slides, extended for N robots)
---------------------------------------------------------------------
State of robot i:   position xᵢ ∈ R²,  velocity vᵢ ∈ R²

    ẋᵢ = vᵢ · min(1,  v_max / ‖vᵢ‖)

    v̇ᵢ = (1/m) [ kp·(Tᵢ(t) − xᵢ)               ← path-following (PD)
                − kd·vᵢ                           ← damping
                + Σ_{j≠i} f_rep(xᵢ, xⱼ)          ← collision avoidance
                + f_wall(xᵢ)  ]                   ← corridor wall repulsion

Repulsive force (inverse-square, eq. 2 from slides):
    f_rep(xᵢ, xⱼ) = k_rep · (xᵢ−xⱼ) / ‖xᵢ−xⱼ‖³   if ‖xᵢ−xⱼ‖ < R_safe
                   = 0                               otherwise

Wall repulsion: each robot is pushed away from both corridor edges
by the same inverse-square law with a wall safety radius R_wall.

Target tracking:
  • Swarm A robot i gets a staggered start offset so robots don't
    all pile on the same spline point at t=0.
  • Tᵢ(t) moves along the spline from u=0 to u=1 (A→B)
  • Swarm B moves from u=1 to u=0 (B→A) – reversed spline parameter

Numerical method
----------------
Explicit Euler with fixed step Δt = 0.01 s.
All robot states are updated in one vectorised loop per timestep.

Collision check
---------------
A collision between robots i and j is recorded when ‖xᵢ−xⱼ‖ < 2·r_robot.
Corridor violation: same criterion as Subtask 1.

No extra input data needed – reuses the same map_snapshot.png
and the spline/corridor already computed in Subtask 1.
"""

from __future__ import annotations

import os
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.interpolate import splprep, splev

# ─────────────────────────────────────────────────────────────────────────────
#  PATH RESOLUTION  (same logic as subtask1.py)
#  File lives at  <project_root>/src/subtasks/subtask2.py
# ─────────────────────────────────────────────────────────────────────────────
_THIS_FILE    = os.path.abspath(__file__)
_SUBTASKS_DIR = os.path.dirname(_THIS_FILE)   # .../src/subtasks/
_SRC_DIR      = os.path.dirname(_SUBTASKS_DIR) # .../src/
_PROJECT_ROOT = os.path.dirname(_SRC_DIR)      # .../Retake/


# ─────────────────────────────────────────────────────────────────────────────
class Subtask2:
    """
    One-class runner for Part 2: counter-flowing swarms in a corridor.

    Usage
    -----
        runner = Subtask2()          # uses default Config
        results = runner.run()       # returns summary dict
    """

    # ── inner Config dataclass ────────────────────────────────────────────────
    class Config:
        # ---------- Input (reuse same map as subtask 1) ----------
        map_image: str = os.path.join(_PROJECT_ROOT, "data", "maps", "map_snapshot.png")

        # ---------- Output ----------
        out_dir: str = os.path.join(_PROJECT_ROOT, "out")

        # ---------- Dot extraction (same HSV as subtask 1) ----------
        hsv_lo: tuple = (115, 180, 100)
        hsv_hi: tuple = (140, 255, 255)
        min_dot_area: int = 20
        max_dot_area: int = 5000

        # ---------- Spline ----------
        spline_smooth: float = 2.0
        spline_k: int = 3
        spline_n_eval: int = 2000      # spline sample count (used for wall force)

        # ---------- Corridor ----------
        corridor_half_width: float = 40.0   # pixels  (W/2)
        robot_radius: float        = 5.0    # pixels (small enough for narrow path)

        # ---------- Swarm sizes ----------
        n_robots_A: int = 4   # robots going A → B
        n_robots_B: int = 4   # robots going B → A

        # ---------- IVP / dynamics ----------
        mass:    float = 1.0
        kp:      float = 38.0    # path-following proportional gain
        kd:      float = 14.0    # damping
        v_max:   float = 55.0    # px/s
        dt:      float = 0.01    # Euler step  (s)
        T_total: float = 28.0    # total sim time (s)

        # ---------- Collision avoidance ----------
        k_rep:  float = 300000.0  # robot–robot repulsion gain
        R_safe: float = 26.0      # robot–robot safety radius (px)

        # ---------- Wall avoidance ----------
        k_wall: float = 35000.0  # wall repulsion gain
        R_wall: float = 16.0     # distance from corridor edge that triggers wall force

        # ---------- Stagger ----------
        # Robots in same swarm start at slightly different spline offsets
        # so they don't all occupy the same pixel at t=0
        start_spread: float = 0.10   # fraction of spline length spread across swarm

        # ---------- Output options ----------
        save_animation: bool = False   # set True to save MP4 (slow, needs ffmpeg)
        anim_fps:       int  = 30
        anim_every:     int  = 5       # save every N-th timestep

    # ── constructor ───────────────────────────────────────────────────────────
    def __init__(self, cfg: "Subtask2.Config | None" = None):
        self.cfg = cfg or Subtask2.Config()
        os.makedirs(self.cfg.out_dir, exist_ok=True)

    # =========================================================================
    #  PUBLIC API
    # =========================================================================
    def run(self) -> dict:
        cfg = self.cfg

        # 1. Load map
        img_bgr = cv2.imread(cfg.map_image)
        if img_bgr is None:
            raise FileNotFoundError(
                f"Cannot read map: {cfg.map_image}\n"
                f"Make sure map_snapshot.png is at that path."
            )
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        print(f"[Part2] Map loaded: {img_bgr.shape[1]}×{img_bgr.shape[0]} px")

        # 2. Extract dots → spline → corridor
        pts            = self._extract_blue_dots(img_bgr)
        tck            = self._fit_spline(pts)
        center, left, right = self._compute_corridor(tck)
        print(f"[Part2] Dots: {len(pts)},  spline eval pts: {cfg.spline_n_eval}")

        # 3. Initialise robot states
        #    Swarm A: n_robots_A robots spread near u=0 (point A)
        #    Swarm B: n_robots_B robots spread near u=1 (point B)
        pos, vel, swarm_id = self._init_swarms(tck, center, left, right)
        N = len(pos)
        print(f"[Part2] Robots: {cfg.n_robots_A} (A→B) + {cfg.n_robots_B} (B→A) = {N} total")

        # 4. Simulate
        print(f"[Part2] Simulating {int(cfg.T_total/cfg.dt)} Euler steps …")
        history, collisions, corridor_viols = self._simulate(
            pos, vel, swarm_id, tck, center, left, right
        )
        # history shape: (steps, N, 2)

        n_col  = int(collisions.sum())
        n_viol = int(corridor_viols.sum())
        print(f"[Part2] Collision events   : {n_col}")
        print(f"[Part2] Corridor violations: {n_viol}")

        # 5. Save plots
        snap_path  = os.path.join(cfg.out_dir, "part2_swarm_snapshot.png")
        traj_path  = os.path.join(cfg.out_dir, "part2_trajectories.png")
        stats_path = os.path.join(cfg.out_dir, "part2_min_distances.png")

        self._plot_snapshot(img_rgb, center, left, right, history, swarm_id,
                            collisions, snap_path)
        self._plot_trajectories(img_rgb, center, left, right, history, swarm_id,
                                traj_path)
        self._plot_min_distances(history, swarm_id, stats_path)

        if cfg.save_animation:
            anim_path = os.path.join(cfg.out_dir, "part2_animation.mp4")
            self._save_animation(img_rgb, center, left, right,
                                 history, swarm_id, anim_path)

        return {
            "n_robots":             N,
            "n_robots_A":           cfg.n_robots_A,
            "n_robots_B":           cfg.n_robots_B,
            "steps":                history.shape[0],
            "collision_events":     n_col,
            "corridor_violations":  n_viol,
            "snapshot":             snap_path,
            "trajectories":         traj_path,
            "min_dist_plot":        stats_path,
        }

    # =========================================================================
    #  STEP 1 – dot extraction  (identical to subtask1)
    # =========================================================================
    def _extract_blue_dots(self, img_bgr: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        hsv  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        lo   = np.array(cfg.hsv_lo, dtype=np.uint8)
        hi   = np.array(cfg.hsv_hi, dtype=np.uint8)
        mask = cv2.inRange(hsv, lo, hi)

        k    = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)

        num, _, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        pts = [
            centroids[i].tolist()
            for i in range(1, num)
            if cfg.min_dot_area < int(stats[i, cv2.CC_STAT_AREA]) < cfg.max_dot_area
        ]
        if len(pts) < 4:
            raise RuntimeError(f"Only {len(pts)} dots found – check HSV thresholds.")

        pts_arr = np.array(pts, dtype=float)
        return pts_arr[np.argsort(pts_arr[:, 1])]   # top → bottom (A → B)

    # =========================================================================
    #  STEP 2 – spline fitting
    # =========================================================================
    def _fit_spline(self, pts: np.ndarray):
        cfg = self.cfg
        diffs    = np.diff(pts, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        u        = np.r_[0.0, np.cumsum(seg_lens)]
        u       /= u[-1]
        k        = min(cfg.spline_k, len(pts) - 1)
        tck, _   = splprep([pts[:, 0], pts[:, 1]], u=u,
                           s=cfg.spline_smooth, k=k)
        return tck

    def _eval_spline(self, tck, n: int) -> np.ndarray:
        u    = np.linspace(0.0, 1.0, n)
        x, y = splev(u, tck)
        return np.column_stack([x, y])

    # =========================================================================
    #  STEP 3 – corridor geometry
    # =========================================================================
    def _compute_corridor(self, tck):
        cfg = self.cfg
        n   = cfg.spline_n_eval
        u   = np.linspace(0.0, 1.0, n)

        x,  y  = splev(u, tck)
        dx, dy = splev(u, tck, der=1)

        tang_len = np.hypot(dx, dy)
        tang_len[tang_len < 1e-12] = 1.0

        nx = -dy / tang_len
        ny =  dx / tang_len

        center = np.column_stack([x, y])
        left   = center + cfg.corridor_half_width * np.column_stack([nx, ny])
        right  = center - cfg.corridor_half_width * np.column_stack([nx, ny])
        return center, left, right

    # =========================================================================
    #  STEP 4 – initialise swarms
    # =========================================================================
    def _init_swarms(self, tck, center, left, right):
        """
        Place robots in two lanes:
          • Swarm A (A→B): starts near u=0 spread in the LEFT lane
          • Swarm B (B→A): starts near u=1 spread in the RIGHT lane

        Using lanes means they pass each other without head-on collision.
        Each robot is offset slightly ACROSS the path (lane offset) and
        slightly ALONG the path (stagger) so they don't overlap at t=0.
        """
        cfg    = self.cfg
        nA     = cfg.n_robots_A
        nB     = cfg.n_robots_B
        spread = cfg.start_spread

        # Lane offset = ±(corridor_half_width/2)  in normal direction
        lane_frac = 0.45   # fraction of half-width for lane centre

        def place_swarm(n, u_start, u_dir, lane_sign):
            """
            n        : number of robots
            u_start  : spline parameter at spawn end (0 for A, 1 for B)
            u_dir    : +1 if going forward, -1 if going backward
            lane_sign: +1 = left lane, -1 = right lane
            """
            positions = np.zeros((n, 2), dtype=float)
            for i in range(n):
                # stagger along path
                u_i = float(np.clip(u_start + u_dir * i * spread / max(n - 1, 1),
                                    0.0, 1.0))
                cx, cy   = splev(u_i, tck)
                dxs, dys = splev(u_i, tck, der=1)
                tlen     = float(np.hypot(dxs, dys))
                if tlen < 1e-12:
                    tlen = 1.0
                # unit normal
                nxi = -dys / tlen
                nyi =  dxs / tlen
                # lane displacement
                offset = lane_sign * lane_frac * cfg.corridor_half_width
                positions[i, 0] = cx + offset * nxi
                positions[i, 1] = cy + offset * nyi
            return positions

        posA = place_swarm(nA, u_start=0.0, u_dir=+1, lane_sign=+1)
        posB = place_swarm(nB, u_start=1.0, u_dir=-1, lane_sign=-1)

        pos      = np.vstack([posA, posB])           # (N, 2)
        vel      = np.zeros_like(pos)                # (N, 2)
        swarm_id = np.array([0]*nA + [1]*nB, int)   # 0=A→B, 1=B→A

        return pos, vel, swarm_id

    # =========================================================================
    #  STEP 5 – target point on spline for each robot at time t
    # =========================================================================
    def _targets(self, swarm_id: np.ndarray, t: float, tck) -> np.ndarray:
        """
        Returns (N, 2) array of target positions.
        Swarm 0 (A→B): u sweeps 0 → 1
        Swarm 1 (B→A): u sweeps 1 → 0
        """
        cfg    = self.cfg
        frac   = float(np.clip(t / cfg.T_total, 0.0, 1.0))
        N      = len(swarm_id)
        T      = np.zeros((N, 2), dtype=float)

        for i in range(N):
            if swarm_id[i] == 0:
                u = frac                # A→B: 0 → 1
            else:
                u = 1.0 - frac         # B→A: 1 → 0
            xi, yi = splev(float(u), tck)
            T[i] = [xi, yi]
        return T

    # =========================================================================
    #  STEP 6 – robot–robot repulsion force
    # =========================================================================
    def _repulsion(self, pos: np.ndarray) -> np.ndarray:
        """
        Vectorised pairwise repulsion  f_rep(xᵢ, xⱼ)
        Returns force array  (N, 2).
        """
        cfg  = self.cfg
        N    = len(pos)
        F    = np.zeros((N, 2), dtype=float)

        # diff[i,j] = pos[i] - pos[j]
        diff = pos[:, None, :] - pos[None, :, :]          # (N,N,2)
        dist = np.linalg.norm(diff, axis=2)                # (N,N)
        np.fill_diagonal(dist, np.inf)                     # self-distance = ∞

        # mask: only pairs within R_safe
        mask = dist < cfg.R_safe                           # (N,N)

        # inverse-square magnitude: k_rep / dist^3  (direction = diff/dist)
        with np.errstate(divide='ignore', invalid='ignore'):
            mag = np.where(mask, cfg.k_rep / dist**3, 0.0)  # (N,N)

        # force on robot i = sum over j of mag[i,j]*diff[i,j]
        F = (mag[:, :, None] * diff).sum(axis=1)          # (N,2)
        return F

    # =========================================================================
    #  STEP 7 – wall repulsion force  (keeps robots inside corridor)
    # =========================================================================
    def _wall_force(self, pos: np.ndarray, center: np.ndarray) -> np.ndarray:
        """
        For each robot find nearest point on the spline centre-line.
        Compute signed distance to each corridor edge.
        Apply inverse-square repulsion if robot is within R_wall of an edge.
        """
        cfg  = self.cfg
        N    = len(pos)
        F    = np.zeros((N, 2), dtype=float)

        # Nearest centre-line point for each robot (brute force over samples)
        # pos: (N,2), center: (M,2)
        for i in range(N):
            dists_to_center = np.linalg.norm(center - pos[i], axis=1)
            idx             = int(np.argmin(dists_to_center))

            # Approximate normal direction at that spline sample
            if idx < len(center) - 1:
                tang = center[idx + 1] - center[idx]
            else:
                tang = center[idx] - center[idx - 1]
            tlen = float(np.linalg.norm(tang))
            if tlen < 1e-12:
                continue
            tang /= tlen
            normal = np.array([-tang[1], tang[0]], dtype=float)  # left normal

            # Signed distance along normal (positive = left side)
            signed_d = float(np.dot(pos[i] - center[idx], normal))

            # Distance to left wall = half_width - signed_d
            d_left  = cfg.corridor_half_width - signed_d
            # Distance to right wall = half_width + signed_d
            d_right = cfg.corridor_half_width + signed_d

            # Repulsion away from left wall (push in -normal direction)
            if 0 < d_left < cfg.R_wall:
                mag = cfg.k_wall / (d_left ** 2)
                F[i] -= mag * normal

            # Repulsion away from right wall (push in +normal direction)
            if 0 < d_right < cfg.R_wall:
                mag = cfg.k_wall / (d_right ** 2)
                F[i] += mag * normal

        return F

    # =========================================================================
    #  STEP 8 – main Euler simulation loop
    # =========================================================================
    def _simulate(self, pos0, vel0, swarm_id, tck, center, left, right):
        """
        Explicit Euler integration for all N robots simultaneously.

        Returns
        -------
        history   : (steps, N, 2)  – position at every timestep
        collisions: (steps,)       – number of colliding pairs at each step
        corr_viols: (steps,)       – number of corridor violations at each step
        """
        cfg   = self.cfg
        steps = int(cfg.T_total / cfg.dt)
        N     = len(pos0)

        pos = pos0.copy().astype(float)
        vel = vel0.copy().astype(float)

        history    = np.empty((steps, N, 2), dtype=float)
        collisions = np.zeros(steps, dtype=int)
        corr_viols = np.zeros(steps, dtype=int)

        max_dist_safe = cfg.corridor_half_width - cfg.robot_radius

        for step in range(steps):
            t = step * cfg.dt

            # ── Target positions ──────────────────────────────────────
            T = self._targets(swarm_id, t, tck)          # (N, 2)

            # ── Forces ───────────────────────────────────────────────
            F_track = cfg.kp * (T - pos) - cfg.kd * vel  # PD path-following
            F_rep   = self._repulsion(pos)                 # robot–robot
            F_wall  = self._wall_force(pos, center)        # corridor walls

            acc = (F_track + F_rep + F_wall) / cfg.mass   # (N, 2)

            # ── Euler update ─────────────────────────────────────────
            vel = vel + cfg.dt * acc

            # Velocity saturation (per-robot)
            speeds = np.linalg.norm(vel, axis=1, keepdims=True)  # (N,1)
            scale  = np.where(speeds > cfg.v_max, cfg.v_max / speeds, 1.0)
            vel_eff = vel * scale

            pos = pos + cfg.dt * vel_eff

            history[step] = pos

            # ── Collision detection ───────────────────────────────────
            diff_mat = pos[:, None, :] - pos[None, :, :]        # (N,N,2)
            dist_mat = np.linalg.norm(diff_mat, axis=2)          # (N,N)
            np.fill_diagonal(dist_mat, np.inf)
            n_col = int((dist_mat < 2.0 * cfg.robot_radius).sum() // 2)
            collisions[step] = n_col

            # ── Corridor violation ─────────────────────────────────────
            n_viol_step = 0
            for i in range(N):
                d = np.linalg.norm(center - pos[i], axis=1).min()
                if d > max_dist_safe:
                    n_viol_step += 1
            corr_viols[step] = n_viol_step

        return history, collisions, corr_viols

    # =========================================================================
    #  STEP 9 – minimum inter-robot distance over time  (for stats plot)
    # =========================================================================
    def _compute_min_distances(self, history: np.ndarray) -> np.ndarray:
        """Returns (steps,) array of minimum pairwise robot distance at each step."""
        steps, N, _ = history.shape
        min_dists   = np.empty(steps, dtype=float)
        for s in range(steps):
            pos  = history[s]                                    # (N,2)
            diff = pos[:, None, :] - pos[None, :, :]            # (N,N,2)
            dist = np.linalg.norm(diff, axis=2)                  # (N,N)
            np.fill_diagonal(dist, np.inf)
            min_dists[s] = float(dist.min())
        return min_dists

    # =========================================================================
    #  PLOTTING
    # =========================================================================
    def _plot_snapshot(self, img_rgb, center, left, right, history,
                       swarm_id, collisions, out_path):
        """Plot the final frame + full trajectories as light traces."""
        cfg      = self.cfg
        final    = history[-1]                 # (N, 2) last positions
        colors_A = ['#00CFFF', '#00AAFF', '#0088FF', '#0066FF', '#0044FF']
        colors_B = ['#FF6600', '#FF8800', '#FFAA00', '#FFCC00', '#FFEE00']

        fig, ax = plt.subplots(figsize=(8, 9))
        ax.imshow(img_rgb)
        ax.plot(left[:,0],   left[:,1],   'w--', lw=1.2, alpha=0.7)
        ax.plot(right[:,0],  right[:,1],  'w--', lw=1.2, alpha=0.7)
        ax.plot(center[:,0], center[:,1], color='lime', lw=1.5, alpha=0.4,
                label='Spline centre')

        nA = cfg.n_robots_A
        nB = cfg.n_robots_B

        # Light trajectory traces
        thin = max(1, len(history) // 200)   # plot every thin-th step
        for i in range(nA):
            c = colors_A[i % len(colors_A)]
            ax.plot(history[::thin, i, 0], history[::thin, i, 1],
                    color=c, lw=0.8, alpha=0.4)
        for i in range(nB):
            c = colors_B[i % len(colors_B)]
            ax.plot(history[::thin, nA+i, 0], history[::thin, nA+i, 1],
                    color=c, lw=0.8, alpha=0.4)

        # Final robot positions
        for i in range(nA):
            c = colors_A[i % len(colors_A)]
            ax.scatter(*final[i], s=120, color=c, edgecolors='white',
                       lw=1, zorder=8,
                       label=f'A→B robot {i+1}' if i == 0 else '')
        for i in range(nB):
            c = colors_B[i % len(colors_B)]
            ax.scatter(*final[nA+i], s=120, color=c, edgecolors='white',
                       lw=1, zorder=8,
                       label=f'B→A robot {i+1}' if i == 0 else '')

        # Start markers
        ax.scatter(*history[0, :nA, :].T, s=180, marker='^',
                   color='cyan', edgecolors='black', lw=1, zorder=9,
                   label='Start A (^)')
        ax.scatter(*history[0, nA:, :].T, s=180, marker='v',
                   color='orange', edgecolors='black', lw=1, zorder=9,
                   label='Start B (v)')

        total_col = int(collisions.sum())
        ax.set_title(
            f'Part 2 – Swarm navigation (final frame)\n'
            f'A→B: {nA} robots  |  B→A: {nB} robots  |  '
            f'collision steps: {total_col}',
            fontsize=10
        )
        ax.legend(loc='upper right', fontsize=7, ncol=2)
        ax.axis('off')
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        print(f"  Saved: {out_path}")

    def _plot_trajectories(self, img_rgb, center, left, right, history,
                           swarm_id, out_path):
        """Full trajectory plot: complete paths for every robot."""
        cfg = self.cfg
        nA  = cfg.n_robots_A
        nB  = cfg.n_robots_B

        fig, ax = plt.subplots(figsize=(8, 9))
        ax.imshow(img_rgb)
        ax.plot(left[:,0],   left[:,1],   'w--', lw=1.2, alpha=0.7,
                label='Corridor')
        ax.plot(right[:,0],  right[:,1],  'w--', lw=1.2, alpha=0.7)
        ax.plot(center[:,0], center[:,1], color='lime', lw=1.5, alpha=0.5,
                label='Spline')

        cmap_A = plt.cm.Blues
        cmap_B = plt.cm.Oranges

        for i in range(nA):
            c = cmap_A(0.4 + 0.5 * i / max(nA - 1, 1))
            ax.plot(history[:, i, 0], history[:, i, 1],
                    color=c, lw=1.5, alpha=0.9,
                    label=f'A→B r{i+1}')
            ax.scatter(*history[0, i],  s=80, color=c, marker='^',
                       edgecolors='k', lw=0.5, zorder=8)
            ax.scatter(*history[-1, i], s=80, color=c, marker='s',
                       edgecolors='k', lw=0.5, zorder=8)

        for i in range(nB):
            c = cmap_B(0.4 + 0.5 * i / max(nB - 1, 1))
            ax.plot(history[:, nA+i, 0], history[:, nA+i, 1],
                    color=c, lw=1.5, alpha=0.9,
                    label=f'B→A r{i+1}')
            ax.scatter(*history[0, nA+i],  s=80, color=c, marker='v',
                       edgecolors='k', lw=0.5, zorder=8)
            ax.scatter(*history[-1, nA+i], s=80, color=c, marker='s',
                       edgecolors='k', lw=0.5, zorder=8)

        ax.set_title('Part 2 – Complete trajectories (^ start, ■ end)',
                     fontsize=10)
        ax.legend(loc='upper right', fontsize=7, ncol=2)
        ax.axis('off')
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        print(f"  Saved: {out_path}")

    def _plot_min_distances(self, history, swarm_id, out_path):
        """Plot minimum inter-robot distance and collision threshold over time."""
        cfg        = self.cfg
        min_dists  = self._compute_min_distances(history)
        t          = np.arange(len(min_dists)) * cfg.dt

        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)

        axes[0].plot(t, min_dists, color='steelblue', lw=1.5,
                     label='Min inter-robot dist')
        axes[0].axhline(2 * cfg.robot_radius, color='red', ls='--', lw=1.5,
                        label=f'Collision threshold (2r={2*cfg.robot_radius:.0f}px)')
        axes[0].axhline(cfg.R_safe, color='orange', ls=':', lw=1.5,
                        label=f'R_safe ({cfg.R_safe:.0f}px)')
        axes[0].set_ylabel('Distance (px)')
        axes[0].legend(fontsize=8)
        axes[0].grid(True)
        axes[0].set_title('Part 2 – Minimum inter-robot distance over time')

        # Number of active collisions per step
        col_per_step = np.zeros(len(history), dtype=int)
        for s in range(len(history)):
            pos  = history[s]
            diff = pos[:, None, :] - pos[None, :, :]
            dist = np.linalg.norm(diff, axis=2)
            np.fill_diagonal(dist, np.inf)
            col_per_step[s] = int((dist < 2.0 * cfg.robot_radius).sum() // 2)

        axes[1].fill_between(t, col_per_step, color='red', alpha=0.4,
                             label='Colliding pairs')
        axes[1].set_ylabel('# Colliding pairs')
        axes[1].set_xlabel('Time (s)')
        axes[1].legend(fontsize=8)
        axes[1].grid(True)

        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"  Saved: {out_path}")

    def _save_animation(self, img_rgb, center, left, right,
                        history, swarm_id, out_path):
        """Save MP4 animation (requires ffmpeg installed)."""
        cfg  = self.cfg
        nA   = cfg.n_robots_A
        nB   = cfg.n_robots_B
        idx  = range(0, len(history), cfg.anim_every)

        fig, ax = plt.subplots(figsize=(6, 7))
        ax.imshow(img_rgb)
        ax.plot(left[:,0],  left[:,1],  'w--', lw=1)
        ax.plot(right[:,0], right[:,1], 'w--', lw=1)
        ax.plot(center[:,0],center[:,1],color='lime',lw=1,alpha=0.4)
        ax.axis('off')

        scat_A = ax.scatter([], [], s=100, c='cyan',   edgecolors='k', lw=0.5, zorder=8)
        scat_B = ax.scatter([], [], s=100, c='orange', edgecolors='k', lw=0.5, zorder=8)
        title  = ax.set_title('')

        def update(frame):
            s = idx[frame]
            scat_A.set_offsets(history[s, :nA, :])
            scat_B.set_offsets(history[s, nA:, :])
            title.set_text(f't = {s*cfg.dt:.1f}s')
            return scat_A, scat_B, title

        ani = animation.FuncAnimation(
            fig, update, frames=len(list(idx)), interval=1000/cfg.anim_fps,
            blit=True
        )
        writer = animation.FFMpegWriter(fps=cfg.anim_fps)
        ani.save(out_path, writer=writer)
        plt.close(fig)
        print(f"  Saved animation: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = Subtask2().run()
    print("\n=== Part 2 Summary ===")
    for k, v in result.items():
        print(f"  {k:<25}: {v}")