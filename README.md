# Drone in the wind

<img src="report_artifacts/policy_view.gif" width="448" alt="The trained policy flying past pillars, gates and moving balls, seen from the drone's camera">

*What the policy sees: a 64x64 camera image. A sharper recording is in [demo_ppo_wind.mp4](report_artifacts/demo_ppo_wind.mp4).*

A simulated drone flies down a cluttered corridor in gusty wind, using its front camera and its own state. The policy is PPO with a small vision transformer, trained in PyBullet. It sets three velocities: forward, sideways and up.

Reinforcement learning course project, IIIT Bangalore. Team: Vishal Reddy K, Harsha Vardhan, Vishal Sriram and Lohith Pasumarthi. The full report is [RL_PROJECT_REPORT.pdf](RL_PROJECT_REPORT.pdf).

## Results

| Policy | Test | Episodes | Reached the goal | Crashed |
|---|---|---:|---:|---:|
| PPO + ViT | 10 m corridor, as in training | 200 | 100% (95% CI 98.1 to 100) | 0% |
| PPO + ViT | **15 m corridor, longer than in training** | 100 | **19%** (12.5 to 27.8) | 81% |
| PPO, state only, no camera | 10 m corridor | 200 | 89% | 11% |
| PPO with a CNN instead of the ViT | 10 m corridor | 200 | 0% | 100% |

The policy is reliable on what it trained on and breaks when the corridor gets 5 m longer.

Without the goal bonus or the time penalty, the policy still reached the goal every time but took about 60 to 70% more steps. Those runs also trained for less: 0.5M steps, against 1.5M for the main policy.

## How far to trust this

- Everything is simulated. The drone is a simple sphere that follows velocity commands, not a full flight model.
- The state-only and CNN rows trained for 0.6M steps, not 1.5M, so part of the gap may be training time.
- DDPG and SAC scored 0%, but they had no camera and fewer training steps, so this isn't a fair comparison of algorithms.
- Some stress tests change less than their names say. `dense_clutter` is capped at the training density, so it gives the same numbers as the normal test. `turns` has no real bends. `narrow_corridor` also has lighter clutter and wind.
- The trained weights are too large for this repo, so you can't rerun the evaluation without training first.

Raw numbers: [all_runs_ci.csv](report_artifacts/all_runs_ci.csv) and [generalization_ci.csv](report_artifacts/generalization_ci.csv).

## How it works

![Network: image through a vision transformer, state through an MLP, then actor and critic heads](report_artifacts/figures/fig_architecture.png)

- **Wind** is an Ornstein-Uhlenbeck process, so gusts build up and fade instead of jumping around.
- **Curriculum:** six stages, from an empty corridor to full wind and moving obstacles.
- **Ablations:** eight, each with its own config in [drone_rl/configs/ablations/](drone_rl/configs/ablations/).

## Run it

```bash
pip install -r requirements.txt
python -m drone_rl.train --config drone_rl/configs/ppo_best.yaml
```

Then evaluate, with the checkpoint your run wrote under `runs/`:

```bash
python scripts/aggregate_all.py --episodes 200 --device cuda
python scripts/eval_generalization.py \
  --checkpoint runs/best_vit/ppo_seed0_t1p5m/checkpoints/checkpoint_1507328.pt \
  --config drone_rl/configs/ppo_best.yaml \
  --episodes 100 --device cuda --out report_artifacts/generalization.csv
python scripts/wilson_ci.py --in report_artifacts/generalization.csv --episodes 100 --out report_artifacts/generalization_ci.csv
```

## Layout

| Path | What it holds |
|---|---|
| `drone_nav_env/` | corridor, wind model and simulator environment |
| `drone_rl/` | PPO, DDPG, SAC and DQN, networks, configs, training loop |
| `scripts/` | evaluation, figures, demo rendering |
| `report_artifacts/` | result tables, figures, demo video, report source |
