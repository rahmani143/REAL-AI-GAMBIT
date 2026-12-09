# SmolVLA with the simulated SO-101

The first task is moving the yellow block to the white target. The existing
RGB/IK stacking controller supplies demonstrations using MuJoCo contact
physics. SmolVLA receives only two camera views, joint state and the task
instruction. Ground truth is used for scoring.

## Set up on Windows

From the repository root, use a separate Python 3.12 environment. Install
FFmpeg for dataset video support if it is missing.

```powershell
py -3.12 -m venv .venv-vla
$python = ".\.venv-vla\Scripts\python.exe"
& $python -m pip install -r block_stacking_sim/requirements.txt "lerobot[smolvla]==0.7.0"
& $python block_stacking_sim/vla_policy.py --device cpu
& $python block_stacking_sim/vla_pick_place.py expert --episodes 3
```

The first check downloads the public sample dataset and base model and prints
the action for one observation. The second check verifies that the expert
can lift and place the block under contact physics. Run that check before
collecting a dataset.

The [SO-101 Tabletop MuJoCo model card](https://huggingface.co/lerobot/so101-tabletop-mujoco)
provides a separate EnvHub evaluation example. Use a checkpoint trained for
that task, and match the camera names and action convention.

## Collect, fine-tune and evaluate

```powershell
& $python block_stacking_sim/vla_pick_place.py collect --episodes 100 --seed 0
.\.venv-vla\Scripts\lerobot-train.exe --policy.path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false --dataset.repo_id=local/yellow-block --dataset.root=block_stacking_sim/results/yellow-block --output_dir=block_stacking_sim/results/smolvla-yellow --batch_size=4 --steps=10000
& $python block_stacking_sim/vla_pick_place.py evaluate --episodes 20 --seed 1000 --checkpoint block_stacking_sim/results/smolvla-yellow/checkpoints/last/pretrained_model --device cpu
```

Use a CUDA machine for the fine-tuning command and transfer the checkpoint
back for CPU evaluation. Collection writes only successful episodes. Use
another dataset root for a fresh collection. The episode report counts both
successful and failed attempts.

- State and action follow the repository SO-101 joint order. The first five
  values are degrees and the gripper value is scaled to 0–100 over the
  simulator actuator range. The convention is specific to this scene.
- RGB frames are 640 by 480. Camera 1 is overhead and camera 2 is mounted on
  the gripper. Both images and state are captured immediately before the
  recorded action. The dataset declares the scene's nominal 30 Hz rate.
- A successful rollout must lift the yellow block at least 15 mm above its
  reset height and leave it resting inside the target area. The report
  includes lift and placement separately and uses different reset seeds for
  training and evaluation.

This experiment exercises one instruction in the block simulator. A chess
controller can be evaluated once a policy supports its board observations,
joint convention and verified piece transfers.
