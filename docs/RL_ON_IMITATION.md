# RL on top of the imitation policy

As of 2026-12-03. The imitation (behaviour-cloning) policy is in `policy/` (README section 6d).

## Starting point: the imitation policy

The policy learns the camera wearer's sword motion from 6 sparring takes (about 100 s of the wearer's sword). It is
scored by leaving each take out in turn and taking the median error of the predicted hilt / tip position.

| Ahead | Policy (hilt / tip) | Keep current velocity | Hold still |
|---|---|---|---|
| 17 ms | 0.23 / 0.96 cm | 0.10 / 0.81 cm | 0.62 / 2.48 cm |
| 100 ms | 2.4 / 10.1 cm | 1.6 / 8.2 cm | 3.1 / 10.1 cm |
| 200 ms | 5.9 / 23.3 cm | 4.9 / 22.2 cm | 6.1 / 18.7 cm |

It does not yet predict better than keeping the current velocity. In closed loop it moves at human-like speeds:
the tip's median speed is 0.8-1.4 m/s, against the human's 0.5-2.1 m/s. It is a starting prior, not a fencer.

## Candidate RL methods

| Method | How it uses the imitation policy | Needs | Fit here |
|---|---|---|---|
| Residual PPO | Keeps it fixed; RL learns a small, bounded correction | MuJoCo environment + a reward from the hit / parry detectors | First choice: stays human-like, safe to deploy |
| PPO with a penalty for leaving the demos (DAPG) | Fine-tunes the whole policy | Same environment | When the residual is too weak |
| RLPD / SAC with a demo buffer | Off-policy; half of each batch comes from the demos | Same environment, fewer simulator steps | Most sample-efficient |
| IQL (offline RL) | Learns from the logged data only, weighted by return | Hit / outcome labels on the dataset | No simulator, but the labels are few and low-confidence |
| AMP / GAIL | Adds a reward for looking like the demos, plus the task reward | Environment + more demos | Later, for style in self-play |

## Before any of these can start

- **Environment:** a MuJoCo training environment is not built yet. It needs:
  - both swords and both bodies;
  - the hit rules of `analysis/fight_keyframes.py` and the parry rule of `analysis/fight_parry.py` as the reward;
  - recorded opponents or copies of the imitation policy as opponents.
- **Hardware:** the RTX 3070 Ti and Intel Arc Pro B60 GPU box. MuJoCo rollouts are CPU-bound, and MJX (the GPU
  version of MuJoCo) runs on JAX with CUDA, so the 3070 Ti. The B60 runs PyTorch through XPU, and its 24 GB suit
  larger policies.
