import os
import time
import shutil
import gymnasium as gym
import ale_py
import torch
from stable_baselines3.common.vec_env import (
    SubprocVecEnv,
    DummyVecEnv,
    VecFrameStack,
    VecTransposeImage,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.callbacks import (
    EvalCallback,
    CheckpointCallback,
    CallbackList,
)
from sb3_contrib import RecurrentPPO

# --------------------------------------------------------------
# SYSTEM OPTIMIZATION
# --------------------------------------------------------------
torch.set_num_threads(3)
torch.set_num_interop_threads(1)

# --------------------------------------------------------------
# PATH SETUP
# --------------------------------------------------------------
base_log_dir = "logs"
os.makedirs(base_log_dir, exist_ok=True)

# Always create NEW run
run_id = int(time.time())
log_dir = f"{base_log_dir}/run_{run_id}/"
monitor_dir = f"{log_dir}/monitor/"
eval_dir = f"{log_dir}/eval/"
checkpoint_dir = f"{log_dir}/checkpoint/"
tensorboard_log = f"{log_dir}/tensorboard/"

SEED = 42

# --------------------------------------------------------------
# TRAINING PARAMETERS
# --------------------------------------------------------------
NUM_ENVS = 8
TOTAL_TIMESTEPS = 5_000_000
N_STEPS = 256
BATCH_SIZE = 512

# --------------------------------------------------------------
# FIND LATEST CHECKPOINT ACROSS ALL RUNS
# --------------------------------------------------------------
last_model_path = None

if os.path.exists(base_log_dir):
    all_checkpoints = []

    for run in os.listdir(base_log_dir):
        checkpoint_path = os.path.join(base_log_dir, run, "checkpoint")
        if os.path.exists(checkpoint_path):
            for f in os.listdir(checkpoint_path):
                if f.endswith(".zip"):
                    full_path = os.path.join(checkpoint_path, f)
                    all_checkpoints.append(full_path)

    if all_checkpoints:
        last_model_path = max(all_checkpoints, key=os.path.getmtime)

# --------------------------------------------------------------
# ENV CREATION
# --------------------------------------------------------------
def make_env(rank):
    def _init():
        env = gym.make("ALE/MsPacman-v5")
        env = Monitor(env, filename=f"{monitor_dir}/env_{rank}.csv")
        env = AtariWrapper(env, terminal_on_life_loss=False)
        env.reset(seed=SEED + rank)
        return env
    return _init

# --------------------------------------------------------------
# LR SCHEDULE
# --------------------------------------------------------------
initial_lr = 2.5e-4
final_lr = 1e-5

def linear_schedule(progress_remaining):
    return final_lr + (initial_lr - final_lr) * progress_remaining

# --------------------------------------------------------------
# MAIN
# --------------------------------------------------------------
if __name__ == "__main__":
    os.makedirs(monitor_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(tensorboard_log, exist_ok=True)

    print(f"🚀 Starting NEW run: run_{run_id}")
    print(f"Using {NUM_ENVS} environments")

    if last_model_path:
        print(f"Resuming from: {last_model_path}")
    else:
        print("No previous checkpoint found — starting fresh")

    # Save config
    with open(f"{log_dir}/config.txt", "w") as f:
        f.write(
            f"NUM_ENVS={NUM_ENVS}\n"
            f"TOTAL_TIMESTEPS={TOTAL_TIMESTEPS}\n"
            f"BATCH_SIZE={BATCH_SIZE}\n"
            f"N_STEPS={N_STEPS}\n"
            f"ROLLOUT_SIZE={NUM_ENVS * N_STEPS}\n"
            f"LR={initial_lr}->{final_lr}\n"
            f"algorithm=RecurrentPPO\n"
            f"policy=CnnLstmPolicy\n"
        )
        if last_model_path:
            f.write(f"resumed_from={last_model_path}\n")

    # -------------------------------
    # TRAIN ENV
    # -------------------------------
    env = SubprocVecEnv([make_env(i) for i in range(NUM_ENVS)])
    env = VecFrameStack(env, n_stack=4)
    env = VecTransposeImage(env)

    # -------------------------------
    # EVAL ENV
    # -------------------------------
    eval_env = DummyVecEnv([
        lambda: Monitor(
            AtariWrapper(gym.make("ALE/MsPacman-v5")),
            filename=f"{eval_dir}/eval.csv",
        )
    ])
    eval_env = VecFrameStack(eval_env, n_stack=4)
    eval_env = VecTransposeImage(eval_env)

    # -------------------------------
    # MODEL
    # -------------------------------
    policy_kwargs = dict(
        lstm_hidden_size=256,
        n_lstm_layers=1,
    )

    if last_model_path:
        model = RecurrentPPO.load(
            last_model_path,
            env=env,
            device="cpu"
        )
    else:
        model = RecurrentPPO(
            "CnnLstmPolicy",
            env,
            policy_kwargs=policy_kwargs,
            learning_rate=linear_schedule,
            n_steps=N_STEPS,
            batch_size=BATCH_SIZE,
            n_epochs=4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.1,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            verbose=1,
            device="cpu",
            tensorboard_log=tensorboard_log,
        )

    # -------------------------------
    # CALLBACKS
    # -------------------------------
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"{log_dir}/best_model",
        log_path=f"{log_dir}/evaluation",
        eval_freq=20_000,
        n_eval_episodes=5,
        deterministic=True,
    )

    checkpoint_cb = CheckpointCallback(
        save_freq=20_000,
        save_path=checkpoint_dir,
        name_prefix="recurrentppo_MsPacman",
    )

    callback = CallbackList([eval_callback, checkpoint_cb])

    # -------------------------------
    # TRAIN
    # -------------------------------
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        progress_bar=True,
        reset_num_timesteps=not bool(last_model_path),
        callback=callback,
    )

    # -------------------------------
    # SAVE FINAL MODEL + COPY TO CHECKPOINT
    # -------------------------------
    final_model_path = f"{log_dir}/final_model.zip"
    checkpoint_copy_path = f"{checkpoint_dir}/final_model.zip"

    model.save(final_model_path)

    # Copy into checkpoint directory so resume logic picks it up
    shutil.copy(final_model_path, checkpoint_copy_path)

    # Ensure it's the newest file (important!)
    os.utime(checkpoint_copy_path, None)

    print("Final model saved and added to checkpoint pool!")