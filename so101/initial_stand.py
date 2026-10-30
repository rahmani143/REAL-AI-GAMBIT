#!/usr/bin/env python3
"""
Move LeRobot Arm (SO-101 / SO-100) to Initial Config
---------------------------------------------------
Loads target joint angles from base_config_lerobot.js (initial_config),
smoothly glides the arm from its current position to the initial position,
and maintains torque indefinitely until terminated with Ctrl+C.

Usage:
  python3 so101/initial_stand.py --port /dev/ttyACM0
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------------
# LeRobot Class Loader
# ----------------------------------------------------------------------------
def load_robot_classes(robot_type: str):
    """Find the follower + config classes across LeRobot versions."""
    import importlib
    import pkgutil

    cls_name = "SO101Follower" if robot_type == "so101" else "SO100Follower"
    cfg_names = [cls_name + "Config", cls_name + "RobotConfig", "SOFollowerRobotConfig", "SOFollowerConfig"]
    module_candidates = [
        "lerobot.robots.so_follower",
        f"lerobot.robots.{robot_type}_follower",
        f"lerobot.common.robots.{robot_type}_follower",
        "lerobot.robots.so_follower.so_follower",
        f"lerobot.robots.{robot_type}_follower.{robot_type}_follower",
    ]

    for mod_name in module_candidates:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        Robot = getattr(mod, cls_name, None)
        Config = next((getattr(mod, c) for c in cfg_names if hasattr(mod, c)), None)
        if Robot and Config:
            print(f"Using {cls_name} from {mod_name}")
            return Robot, Config

    print("Could not locate the follower class. Robot modules found in your lerobot install:")
    for pkg_name in ("lerobot.robots", "lerobot.common.robots"):
        try:
            pkg = importlib.import_module(pkg_name)
        except ImportError:
            continue
        for m in pkgutil.iter_modules(pkg.__path__):
            print(f"  {pkg_name}.{m.name}")
    sys.exit("Please check your LeRobot installation.")


# ----------------------------------------------------------------------------
# Math & Motion Helpers
# ----------------------------------------------------------------------------
def smoothstep(s: float) -> float:
    """0..1 -> 0..1 with zero velocity at both ends (S-curve)."""
    s = min(max(s, 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


def read_joints(robot, motor_names: list[str], retries: int = 5, delay: float = 0.05) -> np.ndarray:
    """Read current joint positions with retry handling for bus settle timing."""
    last_err = None
    for attempt in range(retries):
        try:
            obs = robot.get_observation()
            return np.array([obs[f"{m}.pos"] for m in motor_names], dtype=float)
        except Exception as e:
            last_err = e
            time.sleep(delay)
    raise last_err


def send_joints(robot, motor_names: list[str], q: np.ndarray | list[float]):
    """Command target joint positions to robot."""
    robot.send_action({f"{m}.pos": float(v) for m, v in zip(motor_names, q)})


# ----------------------------------------------------------------------------
# JS / JSON Pose Parser
# ----------------------------------------------------------------------------
MOTOR_ALIASES = {
    "shoulder": "shoulder_pan",
    "shoulder_pan": "shoulder_pan",
    "pan": "shoulder_pan",
    "shoulder_lift": "shoulder_lift",
    "lift": "shoulder_lift",
    "elbow": "elbow_flex",
    "elbow_flex": "elbow_flex",
    "wrist": "wrist_flex",
    "wrist_flex": "wrist_flex",
    "wrist_roll": "wrist_roll",
    "roll": "wrist_roll",
    "gripper": "gripper",
}


def parse_js_objects(content: str) -> dict[str, dict[str, float]]:
    """Parse JavaScript variable declarations like `let name = { ... }` into dicts."""
    import re

    pattern = re.compile(r"(?:let|const|var)\s+([a-zA-Z0-9_$]+)\s*=\s*(\{[\s\S]*?\})")
    poses = {}
    for name, body in pattern.findall(content):
        # Extract "key": value or key: value
        kv_pairs = re.findall(r'["\']?([a-zA-Z0-9_]+)["\']?\s*:\s*([-+]?\d+(?:\.\d+)?)', body)
        if kv_pairs:
            poses[name] = {k: float(v) for k, v in kv_pairs}
    return poses


def load_pose_from_config(config_path: Path, pose_name: str | None = None) -> dict[str, float]:
    """
    Load joint positions from a .js or .json configuration file.
    Always uses 'initial_config' by default.
    """
    if not config_path.exists():
        sys.exit(f"Config file not found: {config_path}")

    ext = config_path.suffix.lower()
    raw_poses: dict[str, dict[str, float]] = {}

    if ext == ".js":
        content = config_path.read_text(encoding="utf-8")
        raw_poses = parse_js_objects(content)
        if not raw_poses:
            sys.exit(f"No valid JavaScript object declarations found in {config_path}")
    else:  # JSON
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            sys.exit(f"Expected JSON object in {config_path}, got {type(data).__name__}")
        is_nested = any(isinstance(v, dict) for v in data.values())
        if is_nested:
            raw_poses = {k: v for k, v in data.items() if isinstance(v, dict)}
        else:
            raw_poses = {"initial_config": data}

    available_poses = list(raw_poses.keys())

    # Resolve target pose: always use initial_config by default
    selected_name = None
    target_key = pose_name if pose_name else "initial_config"
    req = target_key.strip().lower()

    for name in available_poses:
        if name.lower() == req or req in name.lower():
            selected_name = name
            break

    if not selected_name:
        # Fallback to the first available object
        selected_name = available_poses[0]

    pose_dict = raw_poses[selected_name]
    print(f"Loaded '{selected_name}' from {config_path.name}")

    # Standardize motor names using aliases
    standardized = {}
    for key, val in pose_dict.items():
        if isinstance(val, (int, float)):
            canon = MOTOR_ALIASES.get(key.lower(), key)
            standardized[canon] = float(val)

    return standardized


# ----------------------------------------------------------------------------
# Main Script
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Move LeRobot arm to initial_config defined in JS / JSON.")
    ap.add_argument("--port", default="/dev/ttyACM0", help="Serial port (default: /dev/ttyACM0)")
    ap.add_argument(
        "--config",
        default="base_config_lerobot.js",
        help="Path to JS or JSON config file (default: base_config_lerobot.js)",
    )
    ap.add_argument(
        "--pose",
        default="initial_config",
        help=argparse.SUPPRESS,  # Hidden: always uses initial_config
    )
    ap.add_argument("--time", type=float, default=4.0, help="Transition time in seconds (default: 4.0s)")
    ap.add_argument("--hz", type=float, default=30.0, help="Control loop rate (default: 30.0 Hz)")
    ap.add_argument(
        "--max-step",
        type=float,
        default=10.0,
        help="Max permitted angle change in degrees per step (safety clamp, default: 10.0)",
    )
    ap.add_argument("--robot", default="so101", choices=["so101", "so100"], help="Robot model (default: so101)")
    ap.add_argument("--id", default="HAM_follower_001", help="Calibration ID (default: HAM_follower_001)")
    ap.add_argument("--urdf", default=None, help="Path to URDF (optional, accepted for compatibility)")
    ap.add_argument(
        "--calibrate",
        action="store_true",
        help="Run interactive calibration if needed",
    )
    args = ap.parse_args()

    # Locate config file (check current dir, parent dir, or absolute)
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        alt_path = Path(__file__).resolve().parent.parent / args.config
        if alt_path.is_file():
            cfg_path = alt_path

    target_pose_dict = load_pose_from_config(cfg_path, args.pose)

    Robot, Config = load_robot_classes(args.robot)

    cfg = Config(
        port=args.port,
        id=args.id,
        use_degrees=True,
        max_relative_target=15.0,
    )
    robot = Robot(cfg)

    # Check calibration
    calib_file = getattr(robot, "calibration_fpath", None)
    has_calib = calib_file.is_file() if (calib_file and hasattr(calib_file, "is_file")) else bool(getattr(robot, "calibration", None))
    if args.calibrate or not has_calib:
        print(f"\n[INFO] Starting calibration for robot '{args.id}'...")
        robot.connect(calibrate=True)
    else:
        robot.connect(calibrate=False)

    motor_names = list(robot.bus.motors.keys())
    print(f"Connected to motors: {motor_names}")

    # Allow serial bus and transceiver to settle
    time.sleep(0.1)

    # Build target vector matching robot's motor order
    target_q = []
    missing_motors = []
    for m in motor_names:
        if m in target_pose_dict:
            target_q.append(target_pose_dict[m])
        else:
            missing_motors.append(m)

    if missing_motors:
        sys.exit(f"Error: The following motors are missing in your JSON pose: {missing_motors}")

    target_q = np.array(target_q, dtype=float)

    try:
        # Read starting pose with retry
        q_start = read_joints(robot, motor_names)

        print("\n" + "=" * 65)
        print(" 🎯 Arm Initial Position Stand")
        print("=" * 65)
        print("Current angles: " + ", ".join(f"{n}={v:6.1f}°" for n, v in zip(motor_names, q_start)))
        print("Target  angles: " + ", ".join(f"{n}={v:6.1f}°" for n, v in zip(motor_names, target_q)))
        print("-" * 65)

        # Plan smooth trajectory from q_start to target_q
        n_steps = max(int(args.time * args.hz), 2)
        dt = 1.0 / args.hz

        trajectory = []
        for i in range(1, n_steps + 1):
            s = smoothstep(i / n_steps)
            q_interp = q_start + s * (target_q - q_start)
            trajectory.append(q_interp)

        # Validate step limits
        q_prev = q_start.copy()
        for i, q in enumerate(trajectory):
            diff = np.abs(q - q_prev)
            if np.any(diff > args.max_step):
                sys.exit(
                    f"Trajectory step {i} exceeds max step {args.max_step}°: max change = {np.max(diff):.2f}°"
                )
            q_prev = q

        input("Press ENTER to enable torque and move to initial position... ")

        print(f"\nMoving to initial position over {args.time:.1f}s...")
        for q in trajectory:
            t0 = time.perf_counter()
            send_joints(robot, motor_names, q)
            elapsed = time.perf_counter() - t0
            time.sleep(max(0.0, dt - elapsed))

        # Final target command
        send_joints(robot, motor_names, target_q)
        print("✅ Arm reached initial position!")
        print("-" * 65)
        print("🔒 Holding position with torque ON indefinitely.")
        print("   Press Ctrl+C to release torque and exit.\n")

        # Indefinite hold loop with live status monitor
        while True:
            q_now = read_joints(robot, motor_names)
            joints_str = " ".join(f"{n[:8]}={v:6.1f}°" for n, v in zip(motor_names, q_now))
            print(f"\r[HOLDING] {joints_str}   ", end="", flush=True)
            time.sleep(0.2)

    except KeyboardInterrupt:
        print("\n\nUser interrupted (Ctrl+C).")
    finally:
        print("Disabling torque and disconnecting (arm will go limp)...")
        try:
            robot.bus.disable_torque()
        except Exception:
            pass
        try:
            robot.disconnect()
        except Exception:
            pass
        print("Done. Goodbye!")


if __name__ == "__main__":
    main()
