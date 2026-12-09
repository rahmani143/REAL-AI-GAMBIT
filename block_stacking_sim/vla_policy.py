"""Load SmolVLA with the checkpoint's preprocessing and action denormalization."""
import numpy as np
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


class VLAPolicy:
    def __init__(self, checkpoint, device):
        self.policy = SmolVLAPolicy.from_pretrained(checkpoint).to(device).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config, checkpoint,
            preprocessor_overrides={"device_processor": {"device": device}},
        )

    def reset(self):
        self.policy.reset()

    @torch.inference_mode()
    def action(self, observation):
        batch = {}
        for key, value in observation.items():
            if key.startswith("observation.images.") and isinstance(value, np.ndarray):
                value = torch.from_numpy(value).permute(2, 0, 1).float() / 255
            elif isinstance(value, np.ndarray):
                value = torch.from_numpy(value)
            batch[key] = value
        action = self.postprocess(self.policy.select_action(self.preprocess(batch)))
        return action.squeeze(0).cpu().numpy()


def main():
    import argparse
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    parser = argparse.ArgumentParser(description="Run SmolVLA on one public recorded observation.")
    parser.add_argument("--checkpoint", default="lerobot/smolvla_base")
    parser.add_argument("--dataset", default="lerobot/svla_so101_pickplace")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    policy = VLAPolicy(args.checkpoint, args.device)
    sample = LeRobotDataset(args.dataset)[0]
    required = (*policy.policy.config.input_features, "task")
    missing = set(required) - sample.keys()
    if missing:
        parser.error(f"The checkpoint requires dataset fields: {sorted(missing)}")
    action = policy.action({key: sample[key] for key in required})
    if not np.isfinite(action).all():
        raise RuntimeError("Policy returned non-finite action values.")
    print(f"Instruction: {sample['task']}")
    print(f"Action shape: {action.shape}, values: {action.tolist()}")


if __name__ == "__main__":
    main()
