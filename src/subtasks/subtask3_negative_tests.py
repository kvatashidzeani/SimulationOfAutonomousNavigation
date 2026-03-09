"""
Subtask 3 – Negative test cases
================================

This script demonstrates **situations where the pedestrian-navigation
approach in `subtask3.py` can give unsatisfactory or misleading results**,
even though the code runs without errors.

We focus on three aspects:

  1. **Detector failure / missing pedestrians**  
     If the people detector fails, the robots will not react and may drive
     straight through pedestrians.

  2. **Too small safety radii and weak repulsion**  
     If parameters are badly tuned, the "safety bubble" around pedestrians is
     too small and the robots approach uncomfortably close.

  3. **Over‑aggressive robot dynamics**  
     If the robot is allowed to move unrealistically fast, it can still clip
     pedestrians visually despite the IVP and repulsion structure being the
     same.

Each test:
    • Creates a custom `Config` for `subtask3.run_navigation`.
    • Saves an output video in a dedicated subfolder under `out/`.
    • Prints a short explanation of what goes wrong and why.

Run from the `src/subtasks` directory:

    python subtask3_negative_tests.py
"""

from __future__ import annotations

import os

from subtask3 import Config, run_navigation


def _base_out_dir() -> str:
    """Return the default output directory defined by Subtask 3."""
    return Config().out_dir


def _run_case(name: str, cfg: Config) -> dict:
    print("\n" + "=" * 78)
    print(f"Running Subtask 3 negative test: {name}")
    print("=" * 78)
    print(f"  Output directory: {cfg.out_dir}")
    result = run_navigation(cfg)
    print("\nSummary for this test:")
    print(f"  Video           : {result['out_video']}")
    print(f"  Resolution      : {result['width']}×{result['height']} @ {result['fps']:.1f} fps")
    print(f"  Min dist Robot1 : {result['min_dist_robot1']}")
    print(f"  Min dist Robot2 : {result['min_dist_robot2']}")
    return result


def test_detector_misses() -> None:
    """
    Test 1 – Detector misses many pedestrians.

    We deliberately make the HOG detector less sensitive by:
        - Increasing the scale step and window stride.
        - This causes fewer detections, especially for small / distant people.

    Consequence:
        - Robots do not "see" some pedestrians and therefore do not stop
          or repel from them, so they may cross through people.
        - This shows that the approach is only as good as the detector; if
          detection fails, safety cannot be guaranteed.
    """
    cfg = Config()
    base = _base_out_dir()
    cfg.out_dir = os.path.join(base, "part3_neg1_detector_miss")
    os.makedirs(cfg.out_dir, exist_ok=True)

    # Make detector less sensitive on purpose.
    cfg.hog_scale = 1.6
    cfg.hog_win_stride = (16, 16)
    cfg.hog_padding = (16, 16)

    # Keep safety parameters as in the main solution.
    _run_case("Detector too weak (missed pedestrians)", cfg)
    print(
        "\nExplanation:\n"
        "  - Due to the coarse HOG parameters, some pedestrians are not\n"
        "    detected at all or only sporadically.\n"
        "  - In those frames, the IVP has no repulsion term f_rep, so the\n"
        "    robot can move straight through people. This illustrates that\n"
        "    detection quality is a critical limitation of the approach."
    )


def test_small_safety_bubble() -> None:
    """
    Test 2 – Safety radii and repulsion are too small.

    We reduce:
        - `ped_radius` (approx. pedestrian size),
        - `stop_distance` and `resume_distance`,
        - and the repulsion gain `k_rep`.

    Consequence:
        - Robots only stop when they are already very close to a pedestrian,
          and the repulsive force is weak. In the video this looks like the
          robot getting uncomfortably close or slightly intersecting a person.
        - This shows that even with the same IVP structure, poor parameter
          choices lead to unsafe behaviour.
    """
    cfg = Config()
    base = _base_out_dir()
    cfg.out_dir = os.path.join(base, "part3_neg2_small_safety")
    os.makedirs(cfg.out_dir, exist_ok=True)

    # Shrink all safety-related distances.
    cfg.ped_radius = 12.0
    cfg.stop_distance = 35.0
    cfg.resume_distance = 45.0
    cfg.R_safe = 30.0
    cfg.k_rep = 1500.0

    _run_case("Too small safety bubble / weak repulsion", cfg)
    print(
        "\nExplanation:\n"
        "  - With these parameters the robot's 'personal space' is very\n"
        "    small, so it reacts late to pedestrians.\n"
        "  - As a result, the trajectory may visually clip or nearly clip\n"
        "    people, even though the mathematical IVP is unchanged.\n"
        "  - This demonstrates that safe navigation depends strongly on the\n"
        "    tuning of R_safe, ped_radius and k_rep."
    )


def test_over_aggressive_robot() -> None:
    """
    Test 3 – Over-aggressive robot dynamics.

    We exaggerate:
        - `k_goal` (attraction to the target),
        - `v_max` (velocity cap).

    Consequence:
        - The robot accelerates and moves much faster than pedestrians.\n"
        - Even with repulsion and stopping logic, it can reach people very\n"
        "  quickly, resulting in jerky motion or near-collisions.\n"
        "  This highlights the limitation that our simple explicit Euler\n"
        "  IVP with fixed gains may not be sufficient for very fast robots."
    """
    cfg = Config()
    base = _base_out_dir()
    cfg.out_dir = os.path.join(base, "part3_neg3_fast_robot")
    os.makedirs(cfg.out_dir, exist_ok=True)

    cfg.k_goal = 20.0
    cfg.v_max = 260.0

    _run_case("Over-aggressive robot dynamics", cfg)
    print(
        "\nExplanation:\n"
        "  - Here the robot is deliberately tuned to be much faster and\n"
        "    more eager to reach its goal than in the main solution.\n"
        "  - In the resulting video it can look unrealistically fast and\n"
        "    may approach pedestrians too quickly, stressing the limits of\n"
        "    the Euler solver and the simple PD + repulsion control law."
    )


def main() -> None:
    print("Running Subtask 3 negative test scenarios.")
    print(f"Base output directory: {_base_out_dir()}")

    test_detector_misses()
    test_small_safety_bubble()
    test_over_aggressive_robot()

    print("\nAll Subtask 3 negative tests completed.")


if __name__ == "__main__":
    main()

