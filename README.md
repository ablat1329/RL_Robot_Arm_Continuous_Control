# RL Robot Arm Continuous Control

Training a Franka Panda robot arm to solve **pick & place** (`PandaPickAndPlace-v3`, panda-gym) with **SAC + Hindsight Experience Replay (HER)** on sparse rewards.

- **Task:** pick up the cube and move it to a randomly sampled 3D target.
- **Algorithm:** Soft Actor-Critic (SAC) + `HerReplayBuffer` (`n_sampled_goal=4`, `goal_selection_strategy="future"`).
- **Reward:** sparse (`-1` per step not at the goal, `0` on success). Episode ends on success or after 50 steps.
- **Result (reference run, 4.5M steps):** deterministic evaluation success **~20% → ~100%** (reaches ~100% around 3.5M steps), mean eval reward **−50 → ~−7**, mean episode length **~50 → ~8.5 steps**, pick & place in **5–13 steps**.

| Success in 13 steps | Success in 10 steps |
|---|---|
| ![13 steps](docs/videos/success_13steps.gif) | ![10 steps](docs/videos/success_10steps.gif) |

| Rollout episode length | Rollout success rate |
|---|---|
| ![episode length](docs/screenshots/03_rollout_ep_len_mean_two_phase_vs_three_phase.png) | ![success rate](docs/screenshots/05_rollout_success_rate_two_phase_vs_three_phase.png) |

More curves in `docs/screenshots/`.

---

## Environment

Tested with **Python 3.12** on **Linux (WSL2 Ubuntu)**; CPU-only PyTorch is enough (the reference run trained on CPU). No GPU required.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Key pinned versions from the working environment (`requirements.txt`):

| Package | Version |
|---|---|
| `torch` (CPU wheel) | 2.5.1+cpu |
| `stable-baselines3` | 2.3.2 |
| `panda-gym` | 3.0.7 |
| `gymnasium` | 0.29.1 |
| `numpy` | 2.2.6 |
| `pybullet` | 3.2.7 |
| `scipy` | 1.14.1 |
| `imageio` | 2.35.1 |
| `tensorboard` | 2.18.0 |

`requirements.txt` already points pip at the PyTorch CPU wheel index. panda-gym's default `rgb_array` mode uses PyBullet's Tiny renderer (DIRECT), so training and GIF rendering work headless/offscreen without a display.

---

## Usage

```bash
# Train from scratch (3 phases: 500k + 1.5M + 3M = 5M steps, lr 1e-3 -> 8e-4 -> 3e-4)
python train_sac_her.py --fresh

# Explicit TensorBoard run base name (writes <name>_phase0_0, _phase1_0, _phase2_0; fails if they exist)
python train_sac_her.py --fresh --tb-name my_run

# Resume automatically from the latest checkpoint in models/ (default if one exists)
python train_sac_her.py

# Quick smoke test (~800 steps, no GIFs, writes to models_smoke/)
python train_sac_her.py --smoke

# Evaluate a model: 20 deterministic episodes + GIFs in best_model_videos/
python train_sac_her.py --eval-only
python train_sac_her.py --eval-only --model models/best_model.zip

# Debug rollouts: per-step distance/reward, GIFs in debug_renders/
python train_sac_her.py --debug-rollout --episodes 3
python train_sac_her.py --debug-rollout --stochastic

# TensorBoard
tensorboard --logdir tensorboard_logs
```

Flags: `--tb-name NAME`, `--no-early-stop`, `--no-gif`, `--device cpu|cuda`.

`--tb-name` sets the TensorBoard run base name. Each phase is written to its own run folder so TensorBoard shows a separate color per phase (same style as `SAC_phase_0_0` / `SAC_phase_1_0` / `SAC_phase_2_0`):

- `tensorboard_logs/<name>_phase0_0/`
- `tensorboard_logs/<name>_phase1_0/`
- `tensorboard_logs/<name>_phase2_0/`

If any matching folder already exists, the script exits with an error instead of writing into it. Without `--tb-name`, the base name `SAC_HER_<timestamp>` is generated and saved in `models/tb_run_name.txt`; resumes reuse that same base name. Timestep counts stay continuous across the three phase runs (`reset_num_timesteps=False`).

### View TensorBoard (logs included)

The repo includes the original TensorBoard event files in `tensorboard_logs/`:

| Folder | Run |
|---|---|
| `SAC_13/` | Two-phase run (500k + 4.5M) — best run |
| `SAC_phase_0_0/`, `SAC_phase_1_0/`, `SAC_phase_2_0/` | Three-phase run (500k / 1.5M / 3M) |

From the repo root:

```bash
# with the venv activated (tensorboard is in requirements.txt)
tensorboard --logdir tensorboard_logs --port 6006

# or without installing anything locally (uses uv)
uvx --python 3.12 tensorboard --logdir tensorboard_logs --port 6006
```

Then open <http://localhost:6006>, select the runs in the left panel (`SAC_13` and/or `SAC_phase_0_0`, `SAC_phase_1_0`, `SAC_phase_2_0`) and inspect `eval/success_rate`, `eval/mean_reward`, `rollout/ep_len_mean`, `rollout/ep_rew_mean`, `rollout/success_rate`. Set **Smoothing** to 0 for raw values.

### Training details

- Three phases with continuous timestep count (the faster three-phase recipe): 500k steps @ lr 1e-3 → 1.5M @ lr 8e-4 → 3M @ lr 3e-4 (5M total, matching the three-phase reference run).
- SAC: `net_arch=[256, 256, 256]`, 2 critics, `buffer_size=1,000,000`, `batch_size=256`, `tau=0.005`, `gamma=0.95`, `train_freq=(1, "episode")`, `gradient_steps=-1`, `learning_starts=1000`, `ent_coef="auto"`, seed 42.
- Evaluation every 25k steps: deterministic, 10 episodes with **fixed reset seeds** (`EVAL_SEED + episode`).
- Best model saved by `(success_rate, −mean_episode_length, mean_reward)`.
- Early stopping after 3 consecutive evals with success ≥ 95% (`--no-early-stop` to disable).
- Resume continues from the correct phase based on `model.num_timesteps`; note SB3 2.3.2 does not save the replay buffer, so resume keeps policy weights with a fresh buffer.

### Outputs

| Path | Content |
|---|---|
| `models/best_model.zip` | Best model |
| `models/sac_her_checkpoint_<steps>_steps.zip` | Checkpoints every 200k steps (for resume) |
| `models/sac_her_final.zip` | Final model after the full schedule |
| `models/early_stop_final.zip` | Model saved when early stopping triggers |
| `models/eval_history.csv` | Evaluation log (steps, reward, success rate, mean length, timestamp) |
| `renders/eval_<steps>_(SUCCESS\|FAIL)_<n>steps.gif` | Eval rollout GIFs |
| `tensorboard_logs/<name>_phase<idx>_0/` | TensorBoard event files, one run per phase (`<name>` = `SAC_HER_<timestamp>` or `--tb-name` value) |

### TensorBoard tags

| Tag | Meaning |
|---|---|
| `rollout/ep_len_mean` | Mean training episode length (50 = failed/timeout, ~8 = solved) |
| `rollout/ep_rew_mean` | Mean training episode reward (−50 = fail, ~−7 = success) |
| `rollout/success_rate` | Training rollout success fraction |
| `eval/mean_reward`, `eval/std_reward` | Deterministic eval reward (fixed-seed episodes) |
| `eval/success_rate` | Deterministic eval success fraction |
| `eval/mean_episode_length` | Deterministic eval episode length |
| `time/fps` | Training throughput |
| `train/actor_loss`, `train/critic_loss` | SAC losses |
| `train/ent_coef`, `train/ent_coef_loss` | Learned entropy temperature and its loss |
| `train/learning_rate` | Learning rate |

---

## Repository structure

```
train_sac_her.py               # cleaned trainer (recommended) + eval/debug CLIs
train_sac_her_two_phase.py     # original script that produced run SAC_13 (renamed only)
train_sac_her_three_phase.py   # original script that produced SAC_phase_0_0/1_0/2_0 (renamed only)
requirements.txt               # pinned working environment
tensorboard_logs/              # TensorBoard event files: SAC_13 + SAC_phase_0_0/1_0/2_0
docs/screenshots/              # TensorBoard crops: two-phase (SAC_13) vs three-phase overlay, with legend
docs/videos/                   # example successful rollouts
LICENSE, .gitignore, .python-version
```

The two original scripts are kept verbatim in code (only renamed) so the original runs can be traced and reproduced:

| | `train_sac_her_two_phase.py` | `train_sac_her_three_phase.py` |
|---|---|---|
| **Produced run(s)** | `SAC_13` (best run, ~100% eval success) | `SAC_phase_0_0`, `SAC_phase_1_0`, `SAC_phase_2_0` (manually stopped at ~3.8M once saturated near 100%) |
| **Phases / steps** | 2 phases: 500k + 4.5M = **5M** | 3 phases: 500k + 1.5M + 3M = **5M** |
| **Learning rate** | 1e-3 (both phases) | 1e-3 → 8e-4 → 3e-4 |
| **Evaluation** | Every 50k steps, 5 episodes | Every 25k steps, 10 episodes |
| **Checkpoint frequency** | Every 200k steps | Every 100k steps |
| **Timestep counter** | Reset per phase (SB3 default) | Continuous across phases (`reset_num_timesteps=False`) |
| **TensorBoard run name** | SB3 auto-name: `SAC_N` (`SAC_13` in the original run) | `tb_log_name=f"SAC_phase_{idx}"` → `SAC_phase_{idx}_0` |
| **Output directories** | `models/`, `renders/` | `models_continueTime/`, `renders/`, `tensorboard_logs/monitor/` |
| **Resume state** | `models/train_meta.json` | `models_continueTime/train_meta.json` |
| **Shared config** | Same SAC+HER hyperparameters (sparse reward, `HerReplayBuffer` `n_sampled_goal=4`, `"future"`, net `[256,256,256]`, `tau=0.005`, `gamma=0.95`, auto entropy) | Same |

Rerun naming differs between the two scripts (SB3 `configure_logger` / `get_latest_run_id`):

- `train_sac_her_two_phase.py`: `reset_num_timesteps=True` (SB3 default), so a rerun gets the next `SAC_N` id (e.g. `SAC_14`) and the original logs stay untouched.
- `train_sac_her_three_phase.py`: `reset_num_timesteps=False`, so SB3 **reuses the latest matching folder** (`SAC_phase_0_0`, `SAC_phase_1_0`, `SAC_phase_2_0`) and appends new event files there. Move/rename the old `tensorboard_logs/SAC_phase_*` folders first if you want a clean separation.

`train_sac_her.py` uses a timestamped base name (`SAC_HER_<timestamp>`) by default, or the explicit `--tb-name` value, and saves it in `models/tb_run_name.txt` so resumed runs continue the same phase folders. It refuses to start if any target phase folder already exists (fresh/runs with a new `--tb-name`).

## License

MIT — see `LICENSE`. Built with [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3), [panda-gym](https://github.com/qgallouedec/panda-gym) and [PyBullet](https://pybullet.org/).
