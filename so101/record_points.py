#!/usr/bin/env python3
"""
Record Arm Waypoints / Coordinates to CSV (Diagnostic / Teach Mode)
-------------------------------------------------------------------
Puts the SO-101 / SO-100 follower arm in free-drive mode (torque OFF).
Displays real-time joint angles (and forward kinematics x, y, z if URDF is provided).
Allows you to move the arm by hand, enter a waypoint name, and save the coordinates
directly to data/points.csv.

Usage:
  # From project root:
  python3 so101/record_points.py --port /dev/ttyACM0
  python3 so101/record_points.py --port /dev/ttyACM0 --urdf so101/SO-ARM100/Simulation/SO101/so101_new_calib.urdf

  # From so101 directory:
  python3 record_points.py --port /dev/ttyACM0
"""

import argparse
import csv
import os
import select
import sys
import time
from pathlib import Path

import numpy as np

# Optional kinematics
try:
    from lerobot.model.kinematics import RobotKinematics
except ImportError:
    try:
        from lerobot.common.model.kinematics import RobotKinematics
    except ImportError:
        RobotKinematics = None


# ----------------------------------------------------------------------------
# Robot Loader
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

    sys.exit("Could not locate LeRobot follower robot classes.")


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


def resolve_csv_path(path_str: str) -> Path:
    """Locate or create points.csv whether running from root or so101/."""
    p = Path(path_str)
    if not p.is_absolute():
        # Check current working dir
        if not p.parent.exists():
            # Check parent directory (e.g. if running inside so101/)
            alt = Path("..") / p
            if alt.parent.exists():
                p = alt
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
    return p.resolve()


def ensure_csv_headers(csv_path: Path, fieldnames: list[str]):
    """Ensure the CSV exists and has proper headers without duplicates."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = True

    if csv_path.exists() and csv_path.stat().st_size > 0:
        with open(csv_path, "r", encoding="utf-8") as f:
            first_line = f.readline().strip()
            if first_line.startswith("name"):
                needs_header = False

    if needs_header:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(fieldnames)


# ----------------------------------------------------------------------------
# Main Program
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Record LeRobot joint waypoints into points.csv.")
    ap.add_argument("--port", default="/dev/ttyACM0", help="Serial port (default: /dev/ttyACM0)")
    ap.add_argument(
        "--csv",
        default="data/points.csv",
        help="Path to output CSV file (default: data/points.csv)",
    )
    ap.add_argument("--urdf", default=None, help="Optional path to URDF to show FK (x, y, z) live coordinates")
    ap.add_argument("--frame", default="gripper_frame_link", help="URDF end-effector frame (default: gripper_frame_link)")
    ap.add_argument("--robot", default="so101", choices=["so101", "so100"], help="Robot model (default: so101)")
    ap.add_argument("--id", default="HAM_follower_001", help="Calibration ID (default: HAM_follower_001)")
    args = ap.parse_args()

    csv_path = resolve_csv_path(args.csv)
    print(f"Target CSV file: {csv_path}")

    # Connect to robot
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
    if not has_calib:
        print(f"\n[INFO] Starting calibration for robot '{args.id}'...")
        robot.connect(calibrate=True)
    else:
        robot.connect(calibrate=False)

    motor_names = list(robot.bus.motors.keys())
    print(f"Connected to motors: {motor_names}")

    # CSV headers match exact motor names
    csv_fields = ["name"] + motor_names
    ensure_csv_headers(csv_path, csv_fields)

    # Optional kinematics
    kin = None
    if args.urdf and RobotKinematics is not None:
        urdf_p = Path(args.urdf).expanduser().resolve()
        if urdf_p.is_file():
            try:
                kin = RobotKinematics(
                    urdf_path=str(urdf_p),
                    target_frame_name=args.frame,
                    joint_names=motor_names,
                )
                print(f"Kinematics initialized with URDF: {urdf_p.name}")
            except Exception as e:
                print(f"Note: Could not initialize URDF kinematics ({e}). Showing joint angles only.")

    try:
        # Put robot in free-drive mode (torque off)
        robot.bus.disable_torque()
        time.sleep(0.1)

        print("\n" + "=" * 70)
        print(" 📍 LeRobot Waypoint Recorder (Diagnostic / Teach Mode)")
        print("=" * 70)
        print(" • Torque is OFF: Move the arm by hand to any desired position.")
        print(" • To save a point: Type the point name and press ENTER.")
        print("   (Or just press ENTER to be prompted for a name)")
        print(" • To exit: Type 'q', 'exit', or press Ctrl+C.")
        print("=" * 70 + "\n")

        point_counter = 1

        while True:
            # Live display loop using non-blocking stdin check
            while True:
                # Check if user typed anything or pressed enter
                rlist, _, _ = select.select([sys.stdin], [], [], 0.15)
                if rlist:
                    # Input is waiting!
                    break

                # Read current joints
                try:
                    q = read_joints(robot, motor_names)
                except Exception:
                    continue

                # Build live display string
                joints_disp = " ".join(f"{n[:8]}={v:6.1f}°" for n, v in zip(motor_names, q))
                if kin is not None:
                    try:
                        p = np.array(kin.forward_kinematics(q), dtype=float)[:3, 3]
                        fk_disp = f" | x={p[0]:.3f} y={p[1]:.3f} z={p[2]:.3f} m"
                    except Exception:
                        fk_disp = ""
                else:
                    fk_disp = ""

                print(f"\r[LIVE] {joints_disp}{fk_disp}  ", end="", flush=True)

            # Read the typed input
            user_line = sys.stdin.readline().strip()

            # Check exit commands
            if user_line.lower() in ("q", "quit", "exit"):
                print("\nExiting waypoint recorder.")
                break

            # Capture current joint values at this instant
            q_captured = read_joints(robot, motor_names)

            # Determine point name
            if user_line:
                name = user_line
            else:
                default_name = f"point_{point_counter}"
                prompt_name = input(f"\nCaptured! Enter point name [default: {default_name}]: ").strip()
                name = prompt_name if prompt_name else default_name

            # Format row
            row_data = [name] + [f"{float(v):.2f}" for v in q_captured]

            # Append to points.csv
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(row_data)

            # Clean output display
            print(f"\n✅ Saved '{name}' to {csv_path.name}:")
            saved_str = ", ".join(f"{m}={float(v):.1f}°" for m, v in zip(motor_names, q_captured))
            print(f"   {saved_str}\n")
            print("Move arm to next position (or type 'q' to quit)...")

            point_counter += 1

    except KeyboardInterrupt:
        print("\n\nInterrupted by user (Ctrl+C).")
    finally:
        print("Disabling torque and disconnecting...")
        try:
            robot.bus.disable_torque()
        except Exception:
            pass
        try:
            robot.disconnect()
        except Exception:
            pass
        print(f"All saved points are in: {csv_path}")
        print("Goodbye!")


if __name__ == "__main__":
    main()
