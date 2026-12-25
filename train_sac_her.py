#!/usr/bin/env python3
"""
SAC + HER training for PandaPickAndPlace-v3 (panda-gym).

The recipe is the one that produced the working SAC_13 run:
  - sparse rewards + Hindsight Experience Replay (HerReplayBuffer, n_sampled_goal=4, "future")
  - SAC with net_arch [256, 256, 256], tau=0.005, gamma=0.95
  - train_freq=(1, "episode"), gradient_steps=-1, learning_starts=1000
  - auto entropy coefficient
  - 3 phases: 500k steps @ lr 1e-3, 1.5M @ lr 8e-4, 3M @ lr 3e-4 (5M total, continuous timestep count)

Added engineering around the proven recipe:
  - resume from latest checkpoint in models/ (deterministic evaluation seeds)
  - robust phase scheduling derived from model.num_timesteps (no manual metadata needed)
  - periodic deterministic evaluation (fixed seeds) -> TensorBoard + CSV + best model
  - optional early stopping when success rate stays high
  - evaluation GIFs, debug rollouts, --eval-only / --debug-rollout CLI modes

Usage:
  python train_sac_her.py                         # train (resumes automatically if a checkpoint exists)
  python train_sac_her.py --fresh                 # ignore existing checkpoints, train from scratch
  python train_sac_her.py --smoke                 # tiny smoke test (~1k steps, no GIFs)
  python train_sac_her.py --eval-only             # evaluate best_model.zip (or latest/final)
  python train_sac_her.py --eval-only --model models/best_model.zip
  python train_sac_her.py --debug-rollout --episodes 3 --stochastic

TensorBoard:
  tensorboard --logdir tensorboard_logs
"""

import argparse
import csv
import glob
import os
import re
import sys
import time

import gymnasium as gym
import imageio
import numpy as np
import panda_gym  # noqa: F401  (registers Panda environments)
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
class Config:
    ENV_NAME = "PandaPickAndPlace-v3"
    REWARD_TYPE = "sparse"
    SEED = 42

    # Three-phase schedule (the faster recipe: LR decay across phases), 5M total.
    PHASES = [
        {"timesteps": 500_000, "n_sampled_goal": 4, "ent_coef": "auto", "learning_rate": 1e-3},
        {"timesteps": 1_500_000, "n_sampled_goal": 4, "ent_coef": "auto", "learning_rate": 8e-4},
        {"timesteps": 3_000_000, "n_sampled_goal": 4, "ent_coef": "auto", "learning_rate": 3e-4},
    ]

    # SAC / HER hyperparameters (from the working run)
    BUFFER_SIZE = 1_000_000
    BATCH_SIZE = 256
    TAU = 0.005
    GAMMA = 0.95
    TRAIN_FREQ = (1, "episode")
    GRADIENT_STEPS = -1
    POLICY_NET = [256, 256, 256]
    LEARNING_STARTS = 1000

    # Evaluation / checkpoints
    EVAL_FREQ = 25_000
    N_EVAL_EPISODES = 10
    EVAL_SEED = 12345
    CHECKPOINT_FREQ = 200_000
    SAVE_GIF = True

    # Early stopping
    EARLY_STOP_ENABLED = True
    EARLY_STOP_SUCCESS_RATE = 0.95
    EARLY_STOP_PATIENCE = 3

    # Paths
    MODEL_DIR = "models"
    RENDERS_DIR = "renders"
    LOG_DIR = "./tensorboard_logs/"
    TB_LOG_NAME = "SAC_HER"
    CSV_LOG = os.path.join(MODEL_DIR, "eval_history.csv")

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    PROGRESS_BAR = True


def apply_smoke_overrides(cfg):
    """Tiny fast run that exercises the whole loop without waiting hours."""
    cfg.PHASES = [
        {"timesteps": 400, "n_sampled_goal": 4, "ent_coef": "auto", "learning_rate": 1e-3},
        {"timesteps": 400, "n_sampled_goal": 4, "ent_coef": "auto", "learning_rate": 1e-3},
    ]
    cfg.BUFFER_SIZE = 5000
    cfg.LEARNING_STARTS = 100
    cfg.EVAL_FREQ = 300
    cfg.N_EVAL_EPISODES = 2
    cfg.CHECKPOINT_FREQ = 300
    cfg.SAVE_GIF = False
    cfg.EARLY_STOP_ENABLED = False
    cfg.PROGRESS_BAR = False
    cfg.MODEL_DIR = "models_smoke"
    cfg.RENDERS_DIR = "renders_smoke"
    cfg.CSV_LOG = os.path.join(cfg.MODEL_DIR, "eval_history.csv")
    return cfg


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------
def make_env(cfg, render_mode="rgb_array"):
    # panda-gym only supports render_mode "rgb_array" or "human" (default Tiny renderer
    # with rgb_array runs headless/offscreen, no display required).
    env = gym.make(cfg.ENV_NAME, reward_type=cfg.REWARD_TYPE, render_mode=render_mode)
    return Monitor(env)


# ---------------------------------------------------------------------------
# Evaluation (deterministic, fixed reset seeds so results are comparable)
# ---------------------------------------------------------------------------
def evaluate_model(model, eval_env, n_episodes, seed_base):
    rewards, lengths, successes = [], [], []
    for ep in range(n_episodes):
        obs, _ = eval_env.reset(seed=seed_base + ep)
        done = False
        ep_reward = 0.0
        steps = 0
        success = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env.step(action)
            ep_reward += float(reward)
            steps += 1
            if info.get("is_success", False):
                success = True
            done = terminated or truncated
        rewards.append(ep_reward)
        lengths.append(steps)
        successes.append(success)
    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "success_rate": float(np.mean(successes)),
        "mean_episode_length": float(np.mean(lengths)),
        "episode_rewards": rewards,
        "episode_lengths": lengths,
        "episode_successes": successes,
    }


def record_gif(model, eval_env, gif_path, seed=None, max_steps=400, fps=15):
    """Deterministic rollout recorded to an animated GIF (nice for READMEs)."""
    frames = []
    obs, _ = eval_env.reset(seed=seed)
    success = False
    steps = 0
    for _ in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        steps += 1
        if info.get("is_success", False):
            success = True
        frame = eval_env.render()
        if frame is not None:
            frames.append(frame)
        if terminated or truncated:
            break
    if not frames:
        print(f"[WARN] No frames captured for {gif_path}")
        return None
    pause = frames[-1].copy()
    frames.extend([pause] * fps)  # 1 second pause at the end
    status = "SUCCESS" if success else "FAIL"
    root, ext = os.path.splitext(gif_path)
    gif_path = f"{root}_{status}_{steps}steps{ext}"
    os.makedirs(os.path.dirname(gif_path) or ".", exist_ok=True)
    imageio.mimsave(gif_path, frames, fps=fps, loop=0)
    print(f"[INFO] Saved GIF: {gif_path}")
    return gif_path


# ---------------------------------------------------------------------------
# Callback: eval + CSV + TensorBoard + best model + optional early stop
# ---------------------------------------------------------------------------
class EvalAndSaveCallback(BaseCallback):
    def __init__(self, eval_env, cfg, verbose=1):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.cfg = cfg
        self.last_eval_step = 0
        self.success_streak = 0
        self.best_metric = None
        os.makedirs(cfg.MODEL_DIR, exist_ok=True)
        os.makedirs(cfg.RENDERS_DIR, exist_ok=True)
        self._init_csv()

    def _init_csv(self):
        path = self.cfg.CSV_LOG
        if os.path.exists(path) and os.path.getsize(path) > 0:
            # Restore the best-so-far metric so a resumed run does not overwrite
            # a better best_model.zip with a worse one.
            try:
                with open(path, newline="") as f:
                    rows = list(csv.DictReader(f))
                for row in rows:
                    key = (
                        float(row["success_rate"]),
                        -float(row["mean_episode_length"]),
                        float(row["mean_reward"]),
                    )
                    if self.best_metric is None or key > self.best_metric:
                        self.best_metric = key
            except Exception as exc:
                print(f"[WARN] Could not read existing eval CSV: {exc}")
        else:
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timesteps", "mean_reward", "std_reward",
                    "success_rate", "mean_episode_length", "timestamp",
                ])

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_eval_step < self.cfg.EVAL_FREQ:
            return True
        return self._run_eval()

    def _run_eval(self):
        self.last_eval_step = self.num_timesteps
        res = evaluate_model(
            self.model, self.eval_env,
            n_episodes=self.cfg.N_EVAL_EPISODES,
            seed_base=self.cfg.EVAL_SEED,
        )
        ts = self.num_timesteps
        print(
            f"\n[EVAL] step {ts:,}: mean_reward={res['mean_reward']:.3f} "
            f"± {res['std_reward']:.3f}, success_rate={res['success_rate'] * 100:.1f}%, "
            f"ep_len={res['mean_episode_length']:.1f}"
        )

        # TensorBoard
        self.logger.record("eval/mean_reward", res["mean_reward"])
        self.logger.record("eval/std_reward", res["std_reward"])
        self.logger.record("eval/success_rate", res["success_rate"])
        self.logger.record("eval/mean_episode_length", res["mean_episode_length"])
        self.logger.dump(ts)

        # CSV (open/close immediately -> safe on all filesystems)
        with open(self.cfg.CSV_LOG, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                ts, res["mean_reward"], res["std_reward"],
                res["success_rate"], res["mean_episode_length"], time.time(),
            ])

        # Best model: success rate first, then shorter successful episodes, then reward
        key = (res["success_rate"], -res["mean_episode_length"], res["mean_reward"])
        if self.best_metric is None or key > self.best_metric:
            self.best_metric = key
            best_path = os.path.join(self.cfg.MODEL_DIR, "best_model")
            self.model.save(best_path)
            print(f"[INFO] New best model saved: {best_path}.zip")

        # Early stopping
        if self.cfg.EARLY_STOP_ENABLED:
            if res["success_rate"] >= self.cfg.EARLY_STOP_SUCCESS_RATE:
                self.success_streak += 1
                print(
                    f"[EARLY-STOP] success_rate {res['success_rate'] * 100:.1f}% >= "
                    f"{self.cfg.EARLY_STOP_SUCCESS_RATE * 100:.1f}% "
                    f"(streak {self.success_streak}/{self.cfg.EARLY_STOP_PATIENCE})"
                )
                if self.success_streak >= self.cfg.EARLY_STOP_PATIENCE:
                    stop_path = os.path.join(self.cfg.MODEL_DIR, "early_stop_final")
                    self.model.save(stop_path)
                    print(f"[INFO] Early stopping triggered. Model saved: {stop_path}.zip")
                    return False
            else:
                self.success_streak = 0

        # GIF of one deterministic rollout
        if self.cfg.SAVE_GIF:
            gif_path = os.path.join(self.cfg.RENDERS_DIR, f"eval_{ts:08d}.gif")
            record_gif(self.model, self.eval_env, gif_path, seed=self.cfg.EVAL_SEED)

        return True


# ---------------------------------------------------------------------------
# Model / checkpoints
# ---------------------------------------------------------------------------
def build_model(cfg, env):
    return SAC(
        "MultiInputPolicy",
        env,
        learning_rate=cfg.PHASES[0]["learning_rate"],
        buffer_size=cfg.BUFFER_SIZE,
        batch_size=cfg.BATCH_SIZE,
        tau=cfg.TAU,
        gamma=cfg.GAMMA,
        train_freq=cfg.TRAIN_FREQ,
        gradient_steps=cfg.GRADIENT_STEPS,
        learning_starts=cfg.LEARNING_STARTS,
        ent_coef=cfg.PHASES[0]["ent_coef"],
        use_sde=False,
        policy_kwargs=dict(net_arch=cfg.POLICY_NET, n_critics=2),
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(
            n_sampled_goal=cfg.PHASES[0]["n_sampled_goal"],
            goal_selection_strategy="future",
        ),
        tensorboard_log=cfg.LOG_DIR,
        device=cfg.DEVICE,
        seed=cfg.SEED,
        verbose=1,
    )


def apply_phase_hparams(model, phase):
    lr = float(phase["learning_rate"])
    model.learning_rate = lr
    model.lr_schedule = lambda _: lr  # noqa: E731
    if hasattr(model, "policy") and hasattr(model.policy, "optimizer"):
        for group in model.policy.optimizer.param_groups:
            group["lr"] = lr
    if phase["ent_coef"] != "auto":
        model.ent_coef = phase["ent_coef"]
    if hasattr(model.replay_buffer, "n_sampled_goal"):
        model.replay_buffer.n_sampled_goal = phase["n_sampled_goal"]


def find_latest_checkpoint(model_dir, prefix="sac_her_checkpoint"):
    candidates = []
    for path in glob.glob(os.path.join(model_dir, f"{prefix}*_steps.zip")):
        match = re.search(r"_(\d+)_steps\.zip$", os.path.basename(path))
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        return None
    candidates.sort()
    return candidates[-1][1]


def find_model_to_load(cfg, specific_path=None):
    if specific_path:
        if not os.path.exists(specific_path):
            raise FileNotFoundError(f"Model not found: {specific_path}")
        return specific_path
    for name in ("best_model.zip", "early_stop_final.zip", "sac_her_final.zip"):
        path = os.path.join(cfg.MODEL_DIR, name)
        if os.path.exists(path):
            return path
    latest = find_latest_checkpoint(cfg.MODEL_DIR)
    if latest:
        return latest
    raise FileNotFoundError(f"No model found in '{cfg.MODEL_DIR}'. Train first or pass --model.")


def _existing_tb_folders(log_dir, log_name):
    """Folders matching SB3's get_latest_run_id(log_dir, log_name) pattern."""
    matches = []
    if not os.path.isdir(log_dir):
        return matches
    prefix = log_name + "_"
    for entry in os.listdir(log_dir):
        if entry.startswith(prefix) and entry[len(prefix):].isdigit():
            path = os.path.join(log_dir, entry)
            if os.path.isdir(path):
                matches.append(path)
    return sorted(matches)


def resolve_tb_log_name(cfg, fresh, tb_name=None):
    """Return the TensorBoard base run name (one run per phase: <name>_phase<idx>).

    - Explicit --tb-name NAME: use NAME, fail if any NAME_phase<i>_<n> folder exists.
    - Fresh run without --tb-name: NAME = SAC_HER_<timestamp>, fail if it exists.
    - Resume without --tb-name: reuse the name saved in models/tb_run_name.txt
      (continuing the same run is intentional on resume).
    """
    meta_path = os.path.join(cfg.MODEL_DIR, "tb_run_name.txt")

    # Resume: continue the previously saved run folder
    if tb_name is None and not fresh and os.path.exists(meta_path):
        with open(meta_path) as f:
            saved = f.read().strip()
        if saved:
            return saved

    if tb_name is not None:
        name = tb_name.strip()
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            raise ValueError(f"Invalid --tb-name: {tb_name!r} (use a plain folder name)")
    else:
        name = f"{cfg.TB_LOG_NAME}_{time.strftime('%Y%m%d_%H%M%S')}"

    # One TensorBoard run per phase (separate folders -> separate colors in TensorBoard,
    # like SAC_phase_0_0 / SAC_phase_1_0 / SAC_phase_2_0).
    existing = []
    for idx in range(len(cfg.PHASES)):
        existing.extend(_existing_tb_folders(cfg.LOG_DIR, f"{name}_phase{idx}"))
    if existing:
        raise FileExistsError(
            f"TensorBoard run folder(s) already exist for '{name}': "
            f"{', '.join(existing)}. Refusing to write into an existing folder; "
            "choose a different --tb-name or move/delete the old folder."
        )

    with open(meta_path, "w") as f:
        f.write(name)
    return name


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(cfg, fresh=False, tb_name=None):
    set_random_seed(cfg.SEED)
    os.makedirs(cfg.MODEL_DIR, exist_ok=True)
    os.makedirs(cfg.RENDERS_DIR, exist_ok=True)
    os.makedirs(cfg.LOG_DIR, exist_ok=True)
    tb_log_name = resolve_tb_log_name(cfg, fresh, tb_name)
    phase_runs = [f"{tb_log_name}_phase{idx}" for idx in range(len(cfg.PHASES))]
    print(f"[INFO] TensorBoard runs (one per phase): {', '.join(phase_runs)}")

    train_env = make_env(cfg, render_mode="rgb_array")
    eval_env = make_env(cfg, render_mode="rgb_array")
    train_env.reset(seed=cfg.SEED)

    try:
        model = None
        if not fresh:
            latest = find_latest_checkpoint(cfg.MODEL_DIR)
            if latest:
                print(f"[INFO] Resuming from latest checkpoint: {latest}")
                model = SAC.load(latest, env=train_env, device=cfg.DEVICE)
                # NOTE: SB3 does not save the replay buffer, so resumed runs start
                # with a fresh buffer (policy weights are kept).
                print(f"[INFO] Loaded model at timestep {model.num_timesteps:,}")

        if model is None:
            print("[INFO] Starting a new model from scratch")
            model = build_model(cfg, train_env)

        ends = []
        total = 0
        for phase in cfg.PHASES:
            total += int(phase["timesteps"])
            ends.append(total)
        schedule_complete_at = ends[-1]

        if model.num_timesteps >= schedule_complete_at:
            print(f"[INFO] Schedule already complete ({model.num_timesteps:,}/{schedule_complete_at:,} steps)")
            final_path = os.path.join(cfg.MODEL_DIR, "sac_her_final")
            model.save(final_path)
            return model, train_env, eval_env

        eval_cb = EvalAndSaveCallback(eval_env, cfg)
        eval_cb.last_eval_step = (model.num_timesteps // cfg.EVAL_FREQ) * cfg.EVAL_FREQ
        checkpoint_cb = CheckpointCallback(
            save_freq=cfg.CHECKPOINT_FREQ,
            save_path=cfg.MODEL_DIR,
            name_prefix="sac_her_checkpoint",
        )
        callbacks = [eval_cb, checkpoint_cb]

        start_phase = next(i for i, end in enumerate(ends) if end > model.num_timesteps)

        for idx in range(start_phase, len(cfg.PHASES)):
            phase = cfg.PHASES[idx]
            phase_end = ends[idx]
            if idx == start_phase:
                phase_steps = phase_end - model.num_timesteps
            else:
                phase_steps = int(phase["timesteps"])
            if phase_steps <= 0:
                continue

            apply_phase_hparams(model, phase)
            print(
                f"\n=== Phase {idx + 1}/{len(cfg.PHASES)}: "
                f"{phase_steps:,} steps -> timestep {phase_end:,}, "
                f"lr={phase['learning_rate']}, n_sampled_goal={phase['n_sampled_goal']}, "
                f"ent_coef={phase['ent_coef']} ==="
            )
            try:
                model.learn(
                    total_timesteps=phase_steps,
                    callback=callbacks,
                    log_interval=10,
                    tb_log_name=f"{tb_log_name}_phase{idx}",
                    reset_num_timesteps=False,
                    progress_bar=cfg.PROGRESS_BAR,
                )
            except KeyboardInterrupt:
                ts = model.num_timesteps
                stamp = time.strftime("%Y%m%d_%H%M%S")
                interrupted_path = os.path.join(
                    cfg.MODEL_DIR, f"interrupted_phase_{idx + 1}_{ts}_steps_{stamp}"
                )
                model.save(interrupted_path)
                print(f"\n[INFO] Interrupted at step {ts:,}. Saved: {interrupted_path}.zip")
                sys.exit(0)
            except Exception:
                ts = model.num_timesteps
                error_path = os.path.join(cfg.MODEL_DIR, f"error_phase_{idx + 1}_{ts}_steps")
                model.save(error_path)
                print(f"[ERROR] Saved model before re-raising: {error_path}.zip")
                raise

        final_path = os.path.join(cfg.MODEL_DIR, "sac_her_final")
        model.save(final_path)
        print(f"\n[INFO] Training complete. Final model saved: {final_path}.zip")

        # Final evaluation on more episodes
        final_res = evaluate_model(model, eval_env, n_episodes=20, seed_base=cfg.EVAL_SEED)
        print(
            f"[FINAL] mean_reward={final_res['mean_reward']:.3f} ± {final_res['std_reward']:.3f}, "
            f"success_rate={final_res['success_rate'] * 100:.1f}%, "
            f"mean_ep_len={final_res['mean_episode_length']:.1f}"
        )
        return model, train_env, eval_env
    finally:
        if cfg.__dict__.get("_close_envs", True):
            train_env.close()
            eval_env.close()


# ---------------------------------------------------------------------------
# Debug rollouts / evaluation mode
# ---------------------------------------------------------------------------
def debug_rollouts(model, env, n_episodes=3, save_dir="debug_renders", deterministic=True, seed_base=777):
    os.makedirs(save_dir, exist_ok=True)
    mode = "DETERMINISTIC" if deterministic else "STOCHASTIC"
    print(f"\n=== Debug rollouts ({mode}, {n_episodes} episodes) ===")
    successes = 0
    for ep in range(n_episodes):
        frames = []
        obs, _ = env.reset(seed=seed_base + ep)
        step = 0
        ep_reward = 0.0
        success = False
        while step < 500:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)
            frame = env.render()
            if frame is not None:
                frames.append(frame)
            if step % 10 == 0 and isinstance(obs, dict) and "achieved_goal" in obs:
                dist = float(np.linalg.norm(np.array(obs["achieved_goal"]) - np.array(obs["desired_goal"])))
                print(f"  ep {ep + 1} step {step:3d}: dist={dist:.4f} reward={reward:.2f}")
            if info.get("is_success", False):
                success = True
            step += 1
            if terminated or truncated:
                break
        successes += int(success)
        print(f"  Episode {ep + 1}: steps={step}, reward={ep_reward:.2f}, success={success}")
        if frames:
            pause = frames[-1].copy()
            frames.extend([pause] * 12)
            suffix = "det" if deterministic else "stoch"
            gif_path = os.path.join(
                save_dir, f"debug_ep{ep + 1:02d}_{suffix}_{'success' if success else 'fail'}.gif"
            )
            imageio.mimsave(gif_path, frames, fps=12, loop=0)
            print(f"  Saved GIF: {gif_path}")
    print(f"Success: {successes}/{n_episodes}")


def evaluate_cli(cfg, model_path=None):
    model_path = find_model_to_load(cfg, model_path)
    print(f"[INFO] Loading model: {model_path}")
    eval_env = make_env(cfg, render_mode="rgb_array")
    model = SAC.load(model_path, env=eval_env, device=cfg.DEVICE)

    res = evaluate_model(model, eval_env, n_episodes=20, seed_base=cfg.EVAL_SEED)
    print(
        f"\n[EVAL] mean_reward={res['mean_reward']:.3f} ± {res['std_reward']:.3f}, "
        f"success_rate={res['success_rate'] * 100:.1f}%, "
        f"mean_ep_len={res['mean_episode_length']:.1f}"
    )

    # Record 5 deterministic videos for inspection
    video_dir = "best_model_videos"
    os.makedirs(video_dir, exist_ok=True)
    for ep in range(5):
        record_gif(
            model, eval_env,
            os.path.join(video_dir, f"ep{ep + 1:02d}.gif"),
            seed=cfg.EVAL_SEED + ep,
        )
    debug_rollouts(model, eval_env, n_episodes=3, save_dir="debug_renders", deterministic=True)
    eval_env.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="SAC+HER for PandaPickAndPlace-v3")
    parser.add_argument("--fresh", action="store_true", help="Start from scratch, ignore existing checkpoints")
    parser.add_argument("--tb-name", type=str, default=None,
                        help="TensorBoard run folder name (writes to tensorboard_logs/<name>_0; "
                             "fails if that folder already exists). Default: SAC_HER_<timestamp>")
    parser.add_argument("--smoke", action="store_true", help="Tiny smoke-test run (~1k steps, no GIFs)")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate an existing model and exit")
    parser.add_argument("--debug-rollout", action="store_true", help="Run debug rollouts on an existing model")
    parser.add_argument("--model", type=str, default=None, help="Path to a model .zip (for --eval-only/--debug-rollout)")
    parser.add_argument("--episodes", type=int, default=3, help="Number of debug rollout episodes")
    parser.add_argument("--stochastic", action="store_true", help="Use stochastic actions in debug rollouts")
    parser.add_argument("--no-early-stop", action="store_true", help="Disable early stopping")
    parser.add_argument("--no-gif", action="store_true", help="Disable evaluation GIF saving")
    parser.add_argument("--device", type=str, default=None, help="cpu / cuda (default: auto)")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config
    if args.smoke:
        cfg = apply_smoke_overrides(Config)
    if args.no_early_stop:
        cfg.EARLY_STOP_ENABLED = False
    if args.no_gif:
        cfg.SAVE_GIF = False
    if args.device:
        cfg.DEVICE = args.device

    if args.eval_only:
        evaluate_cli(cfg, args.model)
        return

    if args.debug_rollout:
        model_path = find_model_to_load(cfg, args.model)
        print(f"[INFO] Loading model: {model_path}")
        eval_env = make_env(cfg, render_mode="rgb_array")
        model = SAC.load(model_path, env=eval_env, device=cfg.DEVICE)
        debug_rollouts(
            model, eval_env, n_episodes=args.episodes,
            save_dir="debug_renders", deterministic=not args.stochastic,
        )
        eval_env.close()
        return

    try:
        train(cfg, fresh=args.fresh, tb_name=args.tb_name)
    except (FileExistsError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
