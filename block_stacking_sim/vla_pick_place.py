"""Collect and evaluate one language-conditioned SO-101 pick-and-place task."""
import argparse
import json
import time

import numpy as np

from env import CONTROL_HZ, JOINTS, RowEnv

TASK = "Pick up the yellow block and put it on the white square."
CAMERAS = {"observation.images.camera1": "topdown",
           "observation.images.camera2": "wrist"}


class PickPlaceEnv(RowEnv):
    """Use the existing contact physics and record observations before each action."""

    def __init__(self):
        self.record = None
        self.peak_height = 0.0
        super().__init__()

    @property
    def limits(self):
        return self.model.actuator_ctrlrange[self.act]

    def encode(self, joints):
        values = np.rad2deg(np.asarray(joints, dtype=np.float64))
        lo, hi = self.limits[-1]
        values[-1] = 100 * (joints[-1] - lo) / (hi - lo)
        return values.astype(np.float32)

    def decode(self, command):
        if command.shape != (len(JOINTS),) or not np.isfinite(command).all():
            raise ValueError(f"Invalid policy action: {command!r}")
        joints = np.deg2rad(command)
        lo, hi = self.limits[-1]
        joints[-1] = lo + command[-1] * (hi - lo) / 100
        return np.clip(joints, self.limits[:, 0], self.limits[:, 1])

    def observation(self):
        return {
            **{key: self.get_image(camera) for key, camera in CAMERAS.items()},
            "observation.state": self.encode(self.data.qpos[self.qadr]),
            "task": TASK,
        }

    def step(self, action, render=True):
        action = np.clip(action, self.limits[:, 0], self.limits[:, 1])
        if self.record is not None:
            self.record({**self.observation(), "action": self.encode(action)})
        result = super().step(action, render=render)
        self.peak_height = max(self.peak_height, float(self.block_positions()[3, 2]))
        return result

    def score(self, start_height):
        block = self.blocks[3]
        xyz = self.data.xpos[block]
        target = self.data.geom_xpos[self.sq]
        half = self.model.geom_size[self.sq]
        block_half_z = self.model.geom_size[self.model.body_geomadr[block], 2]
        lifted = self.peak_height > start_height + 0.015
        centered = np.all(np.abs(xyz[:2] - target[:2]) < 0.7 * half[:2])
        resting = (abs(xyz[2] - target[2] - half[2] - block_half_z) < 0.006
                   and np.linalg.norm(self.data.cvel[block, 3:]) < 0.015)
        return {"lifted": bool(lifted), "placed": bool(centered and resting),
                "success": bool(lifted and centered and resting)}


def expert_episode(env):
    from engine import StackEngine

    expert = StackEngine(env)
    scene = expert.look()
    candidates = [block for block in scene["blocks"] if block["color"] == "yellow"]
    if len(candidates) != 1 or scene["square"] is None:
        return
    block = candidates[0]
    expert.sq_xy = scene["square"]["xy"]
    held, height, _ = expert.grasp(block["xy"], block["yaw"], 0.0, 0.0)
    if held and expert.place(0, height):
        expert.settle(1.0)


def create_dataset(args):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = {key: {"dtype": "video", "shape": (480, 640, 3),
                      "names": ["height", "width", "channels"]} for key in CAMERAS}
    for key in ("observation.state", "action"):
        features[key] = {"dtype": "float32", "shape": (len(JOINTS),), "names": JOINTS}
    return LeRobotDataset.create(repo_id=args.repo_id, root=args.root, fps=CONTROL_HZ,
                                 robot_type="so101_sim", features=features,
                                 use_videos=True, image_writer_threads=2)


def run(args):
    env = PickPlaceEnv()
    dataset = policy = None
    results = []
    try:
        if args.mode == "collect":
            dataset = create_dataset(args)
        if args.mode == "evaluate":
            from vla_policy import VLAPolicy

            policy = VLAPolicy(args.checkpoint, args.device)
        for seed in range(args.seed, args.seed + args.episodes):
            env.reset(seed=seed, jitter=args.jitter)
            env.peak_height = start = float(env.block_positions()[3, 2])
            started = time.perf_counter()
            if policy is None:
                env.record = dataset.add_frame if dataset is not None else None
                expert_episode(env)
                env.record = None
            else:
                policy.reset()
                for _ in range(args.steps):
                    command = policy.action(env.observation())
                    env.step(env.decode(command), render=False)
                    if env.score(start)["success"]:
                        break
            outcome = env.score(start)
            if dataset is not None:
                if outcome["success"]:
                    dataset.save_episode()
                else:
                    dataset.clear_episode_buffer()
            result = dict(seed=seed, seconds=round(time.perf_counter() - started, 3), **outcome)
            results.append(result)
            print(json.dumps(result), flush=True)
    finally:
        try:
            if dataset is not None:
                dataset.finalize()
        finally:
            env.close()
    summary = {"mode": args.mode, "successes": sum(row["success"] for row in results),
               "episodes": results}
    print(json.dumps(summary), flush=True)
    return summary["successes"] > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("expert", "collect", "evaluate"))
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jitter", type=float, default=0.003, help="XY reset jitter in metres.")
    parser.add_argument("--repo-id", default="local/yellow-block")
    parser.add_argument("--root", default="block_stacking_sim/results/yellow-block")
    parser.add_argument("--checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=750)
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0 or args.steps < 1 or not np.isfinite(args.jitter) or args.jitter < 0:
        parser.error("Provide positive episode/step counts, a nonnegative seed and finite nonnegative jitter.")
    if args.mode == "evaluate" and not args.checkpoint:
        parser.error("evaluate requires a checkpoint fine-tuned on this task and action convention.")
    return 0 if run(args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
