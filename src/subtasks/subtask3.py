"""
Subtask 3 – Navigation in a pedestrian flow
===========================================


Task
----
Given a **pedestrian flow video**, simulate one robot that safely navigates
through the pedestrians in at least two directions, and produce a visualisation
of the navigation.

Technical requirement – IVP
---------------------------
We use the same IVP structure as in the project slides:

    ẋᵢ = vᵢ · min(1, v_max / ‖vᵢ‖)

    v̇ᵢ = (1/m) [ k_p (Tᵢ(t) − xᵢ(t))
                  − k_d vᵢ(t)
                  + Σ f_rep(xᵢ(t), x_ped(t)) ] ,

where:
    • Tᵢ(t) is the target point along a straight line from start to goal.
    • f_rep is an inverse-square repulsive force from nearby pedestrians.

This implementation uses:
    • OpenCV's HOG-based people detector to get approximate pedestrian boxes.
    • Optical flow (Farneback) to estimate pedestrian motion per frame; mean flow
      in each detection box gives velocity (px/frame), drawn as arrows (optional).
    • A simple 2D potential-field model for the robot:
        - attraction towards a goal point,
        - inverse-square repulsion from nearby pedestrians,
        - explicit Euler integration with velocity saturation.
    • Two scenarios in one run:
        - Scenario 1: robot moves LEFT → RIGHT.
        - Scenario 2: robot moves RIGHT → LEFT.

Output
------
    • MP4 video with overlays saved in the `out/` directory:
          part3_pedestrian_navigation.mp4
      showing:
          - original pedestrians (green boxes),
          - robot 1 (blue) and robot 2 (red) with trails.
    • A small text summary printed to the console.

Usage
-----
    From the `src/subtasks` directory:

        python subtask3.py
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
#  PATH RESOLUTION  (same idea as subtask1/subtask2)
# ─────────────────────────────────────────────────────────────────────────────
_THIS_FILE = os.path.abspath(__file__)
_SUBTASKS_DIR = os.path.dirname(_THIS_FILE)     # .../src/subtasks/
_SRC_DIR = os.path.dirname(_SUBTASKS_DIR)       # .../src/
_PROJECT_ROOT = os.path.dirname(_SRC_DIR)       # .../Retake/


# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Config:
    # --- Input video ---
    # Default path assumes: <project_root>/data/video/pedestrian_walking.mp4
    # Adjust here if your file lives somewhere else.
    video_path: str = os.path.join(
        _PROJECT_ROOT, "data", "video", "pedestrian_walking.mp4"
    )

    # --- Output ---
    out_dir: str = os.path.join(_PROJECT_ROOT, "out")
    out_video: str = "part3_pedestrian_navigation.mp4"

    # --- Robot model (matches IVP structure) ---
    mass: float = 1.0
    k_goal: float = 8.0          # k_p  (attraction to target T(t))
    k_d: float = 4.0             # k_d  (damping)
    k_rep: float = 6000.0        # k_rep (pedestrian repulsion gain)
    R_safe: float = 60.0         # safety radius for repulsion (px)
    v_max: float = 120.0         # velocity cap (px/s)
    robot_radius: float = 18.0   # visual radius of robot (px)
    robot_clearance_radius: float = 24.0  # physical clearance radius vs pedestrians (px)
    ped_radius: float = 32.0     # approximate pedestrian radius used for clearance (px)

    # --- Drawing options ---
    trail_length: int = 60       # how many past positions to show as trail
    draw_every: int = 1          # draw every Nth frame (1 = all)

    # --- HOG people detector parameters ---
    hog_win_stride: tuple[int, int] = (8, 8)
    hog_padding: tuple[int, int] = (8, 8)
    hog_scale: float = 1.05

    # --- Live preview ---
    show_window: bool = True      # show frames in a window while processing

    # --- Stop / resume distances (for "waiting" behaviour) ---
    # If robot–pedestrian distance < stop_distance → robot stops and waits.
    # Once all pedestrians are farther than resume_distance → robot continues.
    stop_distance: float = 55.0    # px
    resume_distance: float = 75.0  # px (must be > stop_distance)

    # --- Optical flow (pedestrian motion) ---
    use_optical_flow: bool = True   # compute pedestrian velocity from optical flow
    draw_flow_arrows: bool = True   # draw velocity arrows on pedestrians
    flow_arrow_scale: float = 3.0  # scale factor for arrow length (px per 1 px/frame)
    # Farneback parameters (OpenCV)
    flow_pyr_scale: float = 0.5
    flow_levels: int = 3
    flow_winsize: int = 15
    flow_iterations: int = 3
    flow_poly_n: int = 5
    flow_poly_sigma: float = 1.2


# ─────────────────────────────────────────────────────────────────────────────
#  HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
def _init_hog_detector():
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return hog


def _detect_pedestrians(hog, frame_gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    Run HOG people detector on a single grayscale frame.
    Returns a list of bounding boxes (x, y, w, h).
    """
    rects, _ = hog.detectMultiScale(
        frame_gray,
        winStride=Config.hog_win_stride if isinstance(Config, type) else (8, 8),
        padding=Config.hog_padding if isinstance(Config, type) else (8, 8),
        scale=Config.hog_scale if isinstance(Config, type) else 1.05,
    )
    return rects


def _pedestrian_centres(rects) -> np.ndarray:
    """
    Convert list of (x, y, w, h) to array of centres (N, 2).
    """
    if len(rects) == 0:
        return np.empty((0, 2), dtype=float)
    centres = []
    for (x, y, w, h) in rects:
        cx = x + 0.5 * w
        cy = y + 0.5 * h
        centres.append((cx, cy))
    return np.asarray(centres, dtype=float)


def _compute_optical_flow(
    prev_gray: np.ndarray,
    gray: np.ndarray,
    cfg: Config,
) -> np.ndarray:
    """
    Dense optical flow between two consecutive frames (Farneback).
    Returns flow array of shape (H, W, 2) with (fx, fy) in pixels per frame.
    """
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        gray,
        None,
        cfg.flow_pyr_scale,
        cfg.flow_levels,
        cfg.flow_winsize,
        cfg.flow_iterations,
        cfg.flow_poly_n,
        cfg.flow_poly_sigma,
        0,
    )
    return flow


def _pedestrian_flows(flow: np.ndarray, rects) -> np.ndarray:
    """
    For each pedestrian bounding box, compute mean optical flow (velocity)
    inside that region. Returns (N, 2) array in pixels per frame.
    """
    if len(rects) == 0:
        return np.empty((0, 2), dtype=float)
    h, w = flow.shape[:2]
    velocities = []
    for (x, y, rw, rh) in rects:
        x0 = max(0, int(x))
        y0 = max(0, int(y))
        x1 = min(w, int(x + rw))
        y1 = min(h, int(y + rh))
        if x1 <= x0 or y1 <= y0:
            velocities.append([0.0, 0.0])
            continue
        # Mean flow in this rectangle (flow is (dx, dy) = (fx, fy) per pixel)
        region = flow[y0:y1, x0:x1]  # (H, W, 2)
        mean_fx = float(np.mean(region[:, :, 0]))
        mean_fy = float(np.mean(region[:, :, 1]))
        velocities.append([mean_fx, mean_fy])
    return np.asarray(velocities, dtype=float)


def _draw_flow_arrows(
    frame: np.ndarray,
    rects,
    ped_centres: np.ndarray,
    ped_flows: np.ndarray,
    scale: float,
    color: tuple[int, int, int] = (0, 255, 255),
    thickness: int = 2,
) -> None:
    """Draw an arrow from each pedestrian centre in the direction of motion."""
    if len(rects) == 0 or len(ped_flows) == 0:
        return
    for i, (cx, cy) in enumerate(ped_centres):
        fx, fy = ped_flows[i]
        dx = fx * scale
        dy = fy * scale
        # Skip tiny motions
        if abs(dx) < 0.5 and abs(dy) < 0.5:
            continue
        pt1 = (int(round(cx)), int(round(cy)))
        pt2 = (int(round(cx + dx)), int(round(cy + dy)))
        cv2.arrowedLine(
            frame, pt1, pt2, color, thickness,
            tipLength=0.25, line_type=cv2.LINE_AA,
        )


def _compute_robot_force(
    pos: np.ndarray,
    vel: np.ndarray,
    target: np.ndarray,
    ped_centres: np.ndarray,
    cfg: Config,
) -> np.ndarray:
    """
    Compute force on robot for the IVP:

        v̇ = (1/m) [ k_p (T(t) − x) − k_d v + Σ f_rep(x, x_ped) ] .

    We return the force term:

        F = k_p (T(t) − x) − k_d v + Σ f_rep(x, x_ped).

    where:
        T(t)   = `target`
        F_goal = k_goal * (T(t) − pos)
        F_rep  = sum over pedestrians of inverse-square repulsion
                 if distance < R_safe.
    """
    # Attraction towards goal
    F_goal = cfg.k_goal * (target - pos)

    # Damping
    F_damp = -cfg.k_d * vel

    # Repulsion from pedestrians
    F_rep = np.zeros(2, dtype=float)
    if len(ped_centres) > 0:
        diff = pos[None, :] - ped_centres  # (N_ped, 2)
        dist = np.linalg.norm(diff, axis=1)  # (N_ped,)
        mask = dist < cfg.R_safe
        if np.any(mask):
            diff_sel = diff[mask]
            dist_sel = dist[mask]
            # Avoid zero distance
            dist_sel[dist_sel < 1e-3] = 1e-3
            mag = cfg.k_rep / (dist_sel**3)  # inverse-square with direction
            F_rep = (mag[:, None] * diff_sel).sum(axis=0)

    return F_goal + F_damp + F_rep


def _draw_robot(
    frame: np.ndarray,
    pos: np.ndarray,
    color: tuple[int, int, int],
    radius: int,
    trail: list[np.ndarray],
):
    """Draw robot as a filled circle with trail."""
    x, y = int(pos[0]), int(pos[1])
    cv2.circle(frame, (x, y), radius, color, thickness=-1, lineType=cv2.LINE_AA)

    # Draw trail as fading small circles
    for i, p in enumerate(reversed(trail)):
        alpha = (i + 1) / (len(trail) + 1)
        r = max(2, int(radius * 0.4 * alpha))
        px, py = int(p[0]), int(p[1])
        cv2.circle(frame, (px, py), r, color, thickness=1, lineType=cv2.LINE_AA)


def _enforce_pedestrian_clearance(
    new_pos: np.ndarray,
    old_pos: np.ndarray,
    ped_centres: np.ndarray,
    cfg: Config,
) -> np.ndarray:
    """
    Ensure the robot does not cross through a pedestrian.

    We check the whole segment from old_pos to new_pos against discs
    around each pedestrian centre with radius (robot_radius + ped_radius).
    If the minimum distance from any pedestrian centre to that segment is
    below this threshold, we keep the old position instead (robot stops
    and waits behind the pedestrian).
    """
    if len(ped_centres) == 0:
        return new_pos

    seg = new_pos - old_pos
    seg_len2 = float(np.dot(seg, seg))
    min_allowed = cfg.robot_clearance_radius + cfg.ped_radius
    min_allowed2 = min_allowed * min_allowed

    for c in ped_centres:
        # Project pedestrian centre onto the segment old_pos→new_pos
        w = c - old_pos
        if seg_len2 < 1e-9:
            proj = old_pos
        else:
            t = float(np.dot(w, seg) / seg_len2)
            t = max(0.0, min(1.0, t))
            proj = old_pos + t * seg
        # Distance squared from centre to closest point on the segment
        d2 = float(np.dot(c - proj, c - proj))
        if d2 < min_allowed2:
            # Segment would intersect pedestrian disc → do not advance
            return old_pos.copy()

    return new_pos


def _avoid_rect_overlap(
    new_pos: np.ndarray,
    old_pos: np.ndarray,
    rects,
    cfg: Config,
) -> np.ndarray:
    """
    Extra geometric guard: prevent the robot disc from overlapping any
    pedestrian bounding box.

    We treat the robot as a circle of radius `robot_clearance_radius` and
    each pedestrian as an axis-aligned rectangle (x, y, w, h). If the circle
    at `new_pos` intersects any rectangle, we keep `old_pos` instead.
    """
    if len(rects) == 0:
        return new_pos

    rx, ry = float(new_pos[0]), float(new_pos[1])
    R = cfg.robot_clearance_radius
    R2 = R * R

    for (x, y, w, h) in rects:
        # Closest point on rectangle to the circle centre
        cx = min(max(rx, x), x + w)
        cy = min(max(ry, y), y + h)
        dx = rx - cx
        dy = ry - cy
        if dx * dx + dy * dy < R2:
            # Overlaps this rectangle → revert
            return old_pos.copy()

    return new_pos


def _ahead_distance(
    pos: np.ndarray,
    ped_centres: np.ndarray,
    direction: str,
    lateral_tol: float,
) -> float:
    """
    Compute distance to the nearest *ahead* pedestrian, i.e. one that lies
    roughly in front of the robot in its walking direction and within a
    lateral corridor of width `lateral_tol`.

    direction: 'up' (bottom→top) or 'down' (top→bottom)
    """
    if len(ped_centres) == 0:
        return np.inf

    x, y = float(pos[0]), float(pos[1])
    candidates: list[float] = []
    for (px, py) in ped_centres:
        # Only pedestrians roughly in the same lane (small x-offset)
        if abs(px - x) > lateral_tol:
            continue
        if direction == "up":
            # Robot moving up: only consider pedestrians above (smaller y)
            if py >= y:
                continue
        else:  # "down"
            # Robot moving down: only consider pedestrians below (larger y)
            if py <= y:
                continue
        candidates.append(float(np.hypot(px - x, py - y)))

    if not candidates:
        return np.inf
    return min(candidates)


def run_navigation(cfg: Config | None = None) -> dict:
    """
    Main entry point for Subtask 3.

    Returns a small dict with summary statistics.
    """
    cfg = cfg or Config()
    os.makedirs(cfg.out_dir, exist_ok=True)

    cap = cv2.VideoCapture(cfg.video_path)
    if not cap.isOpened():
        raise FileNotFoundError(
            f"Cannot open video: {cfg.video_path}\n"
            "Make sure the path is correct. Default assumes:\n"
            "  <project_root>/data/video/pedestrian_walking.mp4"
        )

    # Video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1e-3:
        fps = 30.0  # fallback
    dt = 1.0 / fps

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        # Fallback: assume 30 seconds if frame count is unknown
        T_total = 30.0
    else:
        T_total = frame_count * dt

    print(f"[Part3] Video loaded: {width}×{height} px @ {fps:.1f} fps, "
          f"{frame_count} frames (T_total ≈ {T_total:.1f}s)")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_path = os.path.join(cfg.out_dir, cfg.out_video)
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    hog = _init_hog_detector()

    # Robot initial positions and goals for the two directions.
    # We align with the dominant pedestrian flow (bottom → top) and
    # create two robots:
    #   • Robot 1 (blue)  : moves bottom → top  (same direction as flow)
    #   • Robot 2 (red)   : moves top → bottom  (against the flow)
    x_left = width * 0.35
    x_right = width * 0.65
    padding_y = int(0.08 * height)

    start1 = np.array([x_left, height - padding_y], dtype=float)   # bottom → top
    goal1 = np.array([x_left, padding_y], dtype=float)

    start2 = np.array([x_right, padding_y], dtype=float)           # top → bottom
    goal2 = np.array([x_right, height - padding_y], dtype=float)

    pos1 = start1.copy()
    pos2 = start2.copy()
    vel1 = np.zeros(2, dtype=float)
    vel2 = np.zeros(2, dtype=float)

    trail1: list[np.ndarray] = []
    trail2: list[np.ndarray] = []

    # For simple "safety" statistics
    min_dist1 = np.inf
    min_dist2 = np.inf

    # Flags to indicate robots are temporarily waiting behind pedestrians
    paused1 = False
    paused2 = False

    frame_idx = 0
    prev_gray: np.ndarray | None = None
    ped_flows: np.ndarray = np.empty((0, 2), dtype=float)  # (N, 2) px/frame

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # Run detection on grayscale frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects, _ = hog.detectMultiScale(
            gray,
            winStride=cfg.hog_win_stride,
            padding=cfg.hog_padding,
            scale=cfg.hog_scale,
        )
        ped_centers = _pedestrian_centres(rects)

        # Optical flow: pedestrian motion from previous frame to this frame
        if cfg.use_optical_flow and prev_gray is not None:
            flow = _compute_optical_flow(prev_gray, gray, cfg)
            ped_flows = _pedestrian_flows(flow, rects)  # (N, 2) in px/frame
        else:
            ped_flows = np.zeros((len(rects), 2), dtype=float)
        prev_gray = gray.copy()

        # --- Distance to *ahead* pedestrians (for stopping logic) ----------
        # We only stop the robot for pedestrians in front of it along the
        # walking direction and roughly in the same lane. This allows the
        # robot to continue once the person has passed or is far enough away.
        lateral_tol = cfg.robot_radius + cfg.ped_radius
        d1_curr = _ahead_distance(pos1, ped_centers, direction="up", lateral_tol=lateral_tol)
        d2_curr = _ahead_distance(pos2, ped_centers, direction="down", lateral_tol=lateral_tol)

        # Update pause flags with hysteresis to avoid flickering.
        if d1_curr < cfg.stop_distance:
            paused1 = True
        elif paused1 and d1_curr > cfg.resume_distance:
            paused1 = False

        if d2_curr < cfg.stop_distance:
            paused2 = True
        elif paused2 and d2_curr > cfg.resume_distance:
            paused2 = False

        # Current simulation time for IVP
        t = frame_idx * dt
        alpha = float(np.clip(t / T_total, 0.0, 1.0))

        # Targets T₁(t), T₂(t) moving linearly from start to goal
        T1 = start1 + alpha * (goal1 - start1)
        T2 = start2 + alpha * (goal2 - start2)

        # Compute forces for IVP
        F1 = _compute_robot_force(pos1, vel1, T1, ped_centers, cfg)
        F2 = _compute_robot_force(pos2, vel2, T2, ped_centers, cfg)

        # Acceleration
        a1 = F1 / cfg.mass
        a2 = F2 / cfg.mass

        # Explicit Euler update for velocity
        vel1 = vel1 + dt * a1
        vel2 = vel2 + dt * a2

        # If a robot is in "paused" state, we force its velocity to zero so it
        # stays still until pedestrians have moved away.
        if paused1:
            vel1[:] = 0.0
        if paused2:
            vel2[:] = 0.0

        # Velocity saturation applied in position equation:
        #   ẋ = v · min(1, v_max / ‖v‖)
        def _vel_eff(v: np.ndarray) -> np.ndarray:
            speed = float(np.linalg.norm(v))
            if speed < 1e-6:
                return v
            scale = min(1.0, cfg.v_max / speed)
            return v * scale

        vel1_eff = _vel_eff(vel1)
        vel2_eff = _vel_eff(vel2)

        # Previous positions (for clearance check)
        prev_pos1 = pos1.copy()
        prev_pos2 = pos2.copy()

        # Position update using saturated velocity
        pos1 = pos1 + dt * vel1_eff
        pos2 = pos2 + dt * vel2_eff

        # Keep robots inside image bounds
        pos1[0] = np.clip(pos1[0], cfg.robot_radius, width - cfg.robot_radius)
        pos1[1] = np.clip(pos1[1], cfg.robot_radius, height - cfg.robot_radius)
        pos2[0] = np.clip(pos2[0], cfg.robot_radius, width - cfg.robot_radius)
        pos2[1] = np.clip(pos2[1], cfg.robot_radius, height - cfg.robot_radius)

        # Enforce that robots do not cross through pedestrians:
        # 1) disc-based check vs pedestrian centres (IVP-style safety radius)
        # 2) rectangle-based check vs full bounding boxes (visual clearance)
        pos1 = _enforce_pedestrian_clearance(pos1, prev_pos1, ped_centers, cfg)
        pos2 = _enforce_pedestrian_clearance(pos2, prev_pos2, ped_centers, cfg)
        pos1 = _avoid_rect_overlap(pos1, prev_pos1, rects, cfg)
        pos2 = _avoid_rect_overlap(pos2, prev_pos2, rects, cfg)

        # Update trails
        trail1.append(pos1.copy())
        trail2.append(pos2.copy())
        if len(trail1) > cfg.trail_length:
            trail1.pop(0)
        if len(trail2) > cfg.trail_length:
            trail2.pop(0)

        # Update safety distances (based on actual positions after update)
        if len(ped_centers) > 0:
            d1 = float(np.linalg.norm(ped_centers - pos1, axis=1).min())
            d2 = float(np.linalg.norm(ped_centers - pos2, axis=1).min())
            min_dist1 = min(min_dist1, d1)
            min_dist2 = min(min_dist2, d2)

        # ── Drawing ───────────────────────────────────────────────────
        # Draw pedestrian detections
        for (x, y, w, h) in rects:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 220, 0), 2)
        # Pedestrian motion from optical flow (velocity arrows)
        if cfg.draw_flow_arrows and len(ped_flows) > 0 and len(ped_centers) > 0:
            _draw_flow_arrows(
                frame, rects, ped_centers, ped_flows,
                scale=cfg.flow_arrow_scale,
                color=(0, 255, 255),
                thickness=2,
            )

        # Draw robots and their trails
        _draw_robot(frame, pos1, color=(255, 0, 0), radius=int(cfg.robot_radius), trail=trail1)
        _draw_robot(frame, pos2, color=(0, 0, 255), radius=int(cfg.robot_radius), trail=trail2)

        # Status text
        cv2.putText(
            frame,
            "Robot1: Bottom -> Top (blue)    Robot2: Top -> Bottom (red)",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Write frame
        writer.write(frame)

        # Optional live preview window (press 'q' to quit early)
        if cfg.show_window:
            cv2.imshow("Subtask 3 – Pedestrian navigation", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

    cap.release()
    writer.release()
    if cfg.show_window:
        cv2.destroyAllWindows()

    print("\n[Part3] Navigation video saved to:")
    print(f"  {out_path}")
    print("\n[Part3] Simple safety statistics (min distance robot–pedestrian):")
    if np.isfinite(min_dist1):
        print(f"  Robot 1 (B→T): {min_dist1:.1f} px")
    else:
        print("  Robot 1 (B→T): no pedestrians detected nearby.")
    if np.isfinite(min_dist2):
        print(f"  Robot 2 (T→B): {min_dist2:.1f} px")
    else:
        print("  Robot 2 (T→B): no pedestrians detected nearby.")

    return {
        "out_video": out_path,
        "fps": fps,
        "width": width,
        "height": height,
        "min_dist_robot1": float(min_dist1) if np.isfinite(min_dist1) else None,
        "min_dist_robot2": float(min_dist2) if np.isfinite(min_dist2) else None,
    }


if __name__ == "__main__":
    run_navigation()

