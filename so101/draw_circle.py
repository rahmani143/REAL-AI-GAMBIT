#!/usr/bin/env python3
"""
Draw a circle in mid-air with a calibrated LeRobot follower arm (SO-101 / SO-100).

Flow
----
1. Connect using the existing calibration (id = "HAM_follower_001").
2. Torque OFF -> you move the arm by hand to wherever you want.
3. Press ENTER -> the current end-effector position becomes the CENTRE of the circle.
4. The script pre-computes the whole trajectory (IK) and checks it is reachable/safe.
5. Torque ON -> arm glides from the centre to the circle edge, draws the circle in a
   horizontal plane (perpendicular to the robot base Z axis, constant Z), then
   returns to the centre.

Requirements
------------
- lerobot installed (pip install -e ".[feetech]" plus kinematics extra: pip install placo)
- The SO-101 URDF (and its meshes folder) from
  https://github.com/TheRobotStudio/SO-ARM100  ->  Simulation/SO101/so101_new_calib.urdf
  Pass its path with --urdf

Usage
-----
python draw_circle.py --port /dev/ttyACM0 --urdf ./SO101/so101_new_calib.urdf
python draw_circle.py --port COM3 --urdf C:\\path\\so101_new_calib.urdf --radius 0.03 --turns 2

KEEP YOUR HAND CLEAR and keep a finger near the power switch the first time.
Start with a small radius (e.g. 0.02 m).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# Imports that differ between lerobot versions
# ----------------------------------------------------------------------------
try:  # newer lerobot
    from lerobot.model.kinematics import RobotKinematics
except ImportError:  # older lerobot
    from lerobot.common.model.kinematics import RobotKinematics


def load_robot_classes(robot_type: str):
    """Find the follower + config classes across LeRobot versions."""
    import importlib
    import pkgutil

    cls_name = "SO101Follower" if robot_type == "so101" else "SO100Follower"
    cfg_names = [cls_name + "Config", cls_name + "RobotConfig", "SOFollowerRobotConfig", "SOFollowerConfig"]
    module_candidates = [
        "lerobot.robots.so_follower",                                   # newest layout
        f"lerobot.robots.{robot_type}_follower",                        # mid layout
        f"lerobot.common.robots.{robot_type}_follower",                 # older layout
        "lerobot.robots.so_follower.so_follower",
        f"lerobot.robots.{robot_type}_follower.{robot_type}_follower",
    ]
    for mod_name in module_candidates:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        Robot = getattr(mod, cls_name, None)
        Config = next((getattr(mod, n) for n in cfg_names if hasattr(mod, n)), None)
        if Robot is not None and Config is not None:
            print(f"Using {cls_name} from {mod_name}")
            return Robot, Config

    # nothing matched: show what this install actually has
    print("Could not locate the follower class. Robot modules found in your lerobot install:")
    for pkg_name in ("lerobot.robots", "lerobot.common.robots"):
        try:
            pkg = importlib.import_module(pkg_name)
        except ImportError:
            continue
        for m in pkgutil.iter_modules(pkg.__path__):
            print(f"  {pkg_name}.{m.name}")
    sys.exit("Tell me the module list above (and `pip show lerobot`) and I'll adapt the import.")


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def smoothstep(s: float) -> float:
    """0..1 -> 0..1 with zero velocity at both ends."""
    s = min(max(s, 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


def read_joints(robot, motor_names):
    obs = robot.get_observation()
    return np.array([obs[f"{m}.pos"] for m in motor_names], dtype=float)


def send_joints(robot, motor_names, q):
    robot.send_action({f"{m}.pos": float(v) for m, v in zip(motor_names, q)})


def build_trajectory(kin, q_start, center_pose, radius, turns, t_approach, t_circle, t_return, hz):
    """
    Returns (list of joint vectors, max position error in metres).
    Orientation is held at the orientation of the starting pose (a 5-DOF arm can't
    always keep it exactly, so the IK weights position far above orientation).
    """
    center = center_pose[:3, 3].copy()
    waypoints = []  # list of xyz

    def circle_pt(theta):
        return center + radius * np.array([np.cos(theta), np.sin(theta), 0.0])

    n_app = max(int(t_approach * hz), 2)
    n_cir = max(int(t_circle * hz), 2)
    n_ret = max(int(t_return * hz), 2)

    # center -> edge of circle (theta = 0)
    for i in range(1, n_app + 1):
        s = smoothstep(i / n_app)
        waypoints.append(center + s * (circle_pt(0.0) - center))
    # the circle itself (counter-clockwise seen from above, +Z)
    for i in range(1, n_cir + 1):
        s = smoothstep(i / n_cir)
        waypoints.append(circle_pt(2.0 * np.pi * turns * s))
    # edge -> center
    edge = circle_pt(2.0 * np.pi * turns)
    for i in range(1, n_ret + 1):
        s = smoothstep(i / n_ret)
        waypoints.append(edge + s * (center - edge))

    traj = []
    q_prev = q_start.copy()
    max_err = 0.0
    for p in waypoints:
        target = center_pose.copy()
        target[:3, 3] = p
        q = np.array(
            kin.inverse_kinematics(q_prev, target, position_weight=1.0, orientation_weight=0.01),
            dtype=float,
        )
        # verify what IK actually achieved
        achieved = kin.forward_kinematics(q)[:3, 3]
        max_err = max(max_err, float(np.linalg.norm(achieved - p)))
        traj.append(q)
        q_prev = q
    return traj, max_err


def resolve_urdf(path_str: str) -> str:
    """Return an absolute path to an existing .urdf file or exit with a helpful message."""
    p = Path(path_str).expanduser().resolve()
    if p.is_dir():
        found = sorted(p.glob("*.urdf"))
        if found:
            # prefer the calibrated SO-101 model if several are present
            p = next((f for f in found if "calib" in f.name), found[0])
    if not p.is_file():
        sys.exit(
            f"URDF not found: {p}\n"
            f"(current directory: {Path.cwd()})\n\n"
            "Get it with:\n"
            "  git clone https://github.com/TheRobotStudio/SO-ARM100.git\n"
            "and pass an absolute path, e.g.\n"
            "  --urdf /path/to/SO-ARM100/Simulation/SO101/so101_new_calib.urdf\n"
            "(keep the 'assets' folder next to the .urdf file)"
        )
    return str(p)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="Serial port, e.g. /dev/ttyACM0 or COM3")
    ap.add_argument("--urdf", required=True, help="Path to SO-101/SO-100 URDF")
    ap.add_argument("--robot", default="so101", choices=["so101", "so100"])
    ap.add_argument("--id", default="HAM_follower_001", help="Calibration id")
    ap.add_argument("--frame", default="gripper_frame_link", help="URDF end-effector frame")
    ap.add_argument("--radius", type=float, default=0.05, help="Circle radius in metres (default: 0.003m = 0.3cm)")
    ap.add_argument("--turns", type=float, default=1.0, help="Number of circles")
    ap.add_argument("--circle-time", type=float, default=6.0, help="Seconds for the circle(s)")
    ap.add_argument("--hz", type=float, default=30.0, help="Control rate")
    ap.add_argument("--max-step", type=float, default=10.0,
                    help="Abort if any joint jumps more than this many units between samples")
    ap.add_argument("--max-ik-error", type=float, default=0.05,
                    help="Abort if IK can't reach a waypoint within this many metres")
    ap.add_argument("--diagnose", action="store_true",
                    help="Torque off; print live joint angles and FK x/y/z so you can check the "
                         "kinematic model against the real arm (no motion is commanded)")
    args = ap.parse_args()

    urdf_path = resolve_urdf(args.urdf)   # fail early, before touching the robot
    print(f"Using URDF: {urdf_path}")

    Robot, Config = load_robot_classes(args.robot)

    cfg = Config(
        port=args.port,
        id=args.id,                 # -> loads the existing HAM_follower_001 calibration
        use_degrees=True,           # joint values in degrees (needed for the URDF kinematics)
        max_relative_target=15.0,   # extra safety clamp on per-command motion
    )
    robot = Robot(cfg)

    # calibrate=False -> use the stored calibration file, don't re-calibrate
    robot.connect(calibrate=False)
    motor_names = list(robot.bus.motors.keys())
    print(f"Connected. Motors: {motor_names}")

    kin = RobotKinematics(
        urdf_path=urdf_path,
        target_frame_name=args.frame,
        joint_names=motor_names,
    )

    try:
        # ---- 1. free-drive: torque off ---------------------------------------
        robot.bus.disable_torque()

        if args.diagnose:
            print("\nDIAGNOSE MODE: torque OFF, move the arm by hand. Ctrl+C to quit.")
            print("Compare x (forward from base axis), z (height above base plate) with a ruler.\n")
            while True:
                q = read_joints(robot, motor_names)
                p = np.array(kin.forward_kinematics(q), dtype=float)[:3, 3]
                joints = " ".join(f"{n[:8]}={v:7.1f}" for n, v in zip(motor_names, q))
                print(f"\r{joints} | x={p[0]:.3f} y={p[1]:.3f} z={p[2]:.3f} m   ", end="", flush=True)
                time.sleep(0.2)

        print("\nTorque is OFF. Move the arm by hand to where you want the circle's centre.")
        input("Press ENTER when positioned... ")

        # ---- 2. record the centre ---------------------------------------------
        q0 = read_joints(robot, motor_names)
        center_pose = np.array(kin.forward_kinematics(q0), dtype=float)
        c = center_pose[:3, 3]
        print("Joint readings: " + ", ".join(f"{n}={v:.1f}" for n, v in zip(motor_names, q0)))
        print(f"Centre (robot base frame): x={c[0]:.3f}  y={c[1]:.3f}  z={c[2]:.3f} m")

        # sanity checks on the kinematic model
        reach = float(np.hypot(c[0], c[1]))
        if reach > 0.42:
            print(f"WARNING: FK says the tip is {reach * 100:.0f} cm from the base axis, which is at/over "
                  "the SO-101's maximum reach. The URDF probably doesn't match your calibration/joint "
                  "convention. Run with --diagnose and compare to a ruler.")
        q_rt = np.array(kin.inverse_kinematics(q0, center_pose, position_weight=1.0,
                                               orientation_weight=0.01), dtype=float)
        rt_err = float(np.linalg.norm(kin.forward_kinematics(q_rt)[:3, 3] - c))
        rt_jump = float(np.abs(q_rt - q0).max())
        print(f"IK round-trip at the current pose: error={rt_err * 1000:.2f} mm, "
              f"max joint change={rt_jump:.2f} deg (both should be ~0)")
        if rt_err > 0.002 or rt_jump > 5:
            sys.exit("ABORT: IK can't even reproduce the current pose. The URDF joint limits/zero "
                     "offsets don't match your arm's readings (see --diagnose).")
        print(f"Circle: radius={args.radius * 100:.1f} cm, plane z={c[2]:.3f} m "
              f"(perpendicular to Z), turns={args.turns}")

        # ---- 3. precompute + validate the trajectory --------------------------
        print("Planning trajectory...")
        traj, max_err = build_trajectory(
            kin, q0, center_pose, args.radius, args.turns,
            t_approach=2.0, t_circle=args.circle_time, t_return=2.0, hz=args.hz,
        )

        # keep the gripper exactly where it was
        gi = motor_names.index("gripper")
        for q in traj:
            q[gi] = q0[gi]

        steps = np.abs(np.diff(np.vstack([q0] + traj), axis=0))
        max_jump = float(steps.max())
        print(f"Max IK position error: {max_err * 1000:.2f} mm | "
              f"max joint step: {max_jump:.2f} units/sample")

        if max_err > args.max_ik_error:
            sys.exit("ABORT: circle isn't reachable at this spot/radius. "
                     "Try a smaller radius or a more central, mid-height position.")
        if max_jump > args.max_step:
            sys.exit("ABORT: trajectory has a large joint jump (near a singularity / joint limit). "
                     "Try a different position or a smaller radius.")

        input("Plan OK. Keep clear of the arm. Press ENTER to enable torque and start... ")

        # ---- 4. torque on, holding the current pose (no jump) ----------------
        send_joints(robot, motor_names, q0)   # set goal = present position first
        robot.bus.enable_torque()
        time.sleep(0.3)

        # ---- 5. execute --------------------------------------------------------
        dt = 1.0 / args.hz
        t_next = time.perf_counter()
        for q in traj:
            send_joints(robot, motor_names, q)
            t_next += dt
            sleep = t_next - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)

        time.sleep(0.5)
        print("Done.")

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        # disconnect() turns torque off -> the arm will go limp, so support it
        print("Disabling torque and disconnecting (arm will go limp).")
        robot.disconnect()


if __name__ == "__main__":
    main()
