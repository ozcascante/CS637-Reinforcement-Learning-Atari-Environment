import os
import time
import gymnasium as gym
import ale_py
import torch
import multiprocessing
import re

from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecMonitor, DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList

# -------------------------------
# CPU optimization
# -------------------------------
torch.set_num_threads(8)
torch.set_num_interop_threads(1)

# -------------------------------
# MATCH PPO EXACTLY
# -------------------------------

NUM_ENVS = 6
TOTAL_TIMESTEPS = 25_000_000

BUFFER_SIZE = 500_000
BATCH_SIZE = 64

TRAIN_FREQ = 4
GRADIENT_STEPS = 1

LEARNING_STARTS = 50_000
TARGET_UPDATE_INTERVAL = 10_000

initial_lr = 5e-5
final_lr = 1e-5

EXPLORATION_FRACTION = 0.2
EXPLORATION_FINAL_EPS = 0.02

SEED = 42
torch.manual_seed(SEED)


def linear_schedule(progress_remaining):
    return final_lr + (initial_lr - final_lr) * progress_remaining


# -------------------------------
# MAIN
# -------------------------------
def main():
    multiprocessing.freeze_support()

    log_dir = "logs"
    checkpoint_base = "./checkpoints/"

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(checkpoint_base, exist_ok=True)

    monitor_dir = os.path.join(log_dir, "monitor_dqn")
    os.makedirs(monitor_dir, exist_ok=True)

    run_id = str(int(time.time()))

    # -------------------------------
    # TENSORBOARD (SINGLE CONTINUOUS RUN)
    # -------------------------------
    tensorboard_log_dir = "./logs/tensorboard/dqn_spaceinvaders"
    os.makedirs(tensorboard_log_dir, exist_ok=True)

    # -------------------------------
    # ENVIRONMENT
    # -------------------------------
    def make_env(rank):
        def _init():
            env = gym.make("ALE/SpaceInvaders-v5", frameskip=1)

            monitor_file = os.path.join(monitor_dir, f"monitor_{rank}_{run_id}.csv")
            env = Monitor(env, filename=monitor_file)

            env = AtariWrapper(env)
            return env
        return _init

    env = SubprocVecEnv([make_env(i) for i in range(NUM_ENVS)], start_method="spawn")
    env = VecMonitor(env)
    env = VecFrameStack(env, n_stack=4)

    # -------------------------------
    # EVALUATION (MATCH PPO)
    # -------------------------------
    eval_dir = os.path.join(log_dir, "evaluation_dqn")
    best_model_dir = os.path.join(log_dir, "best_model_dqn")

    os.makedirs(eval_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)

    eval_csv = os.path.join(eval_dir, f"eval_monitor_{run_id}.csv")

    def make_eval_env():
        env = gym.make("ALE/SpaceInvaders-v5", frameskip=1)
        env = Monitor(env, filename=eval_csv)
        env = AtariWrapper(env)
        return env

    eval_env = DummyVecEnv([make_eval_env])
    eval_env = VecFrameStack(eval_env, n_stack=4)

    # -------------------------------
    # MODEL
    # -------------------------------
    model = DQN(
        "CnnPolicy",
        env,
        learning_rate=linear_schedule,
        buffer_size=BUFFER_SIZE,
        batch_size=BATCH_SIZE,
        train_freq=TRAIN_FREQ,
        gradient_steps=GRADIENT_STEPS,
        learning_starts=LEARNING_STARTS,
        target_update_interval=TARGET_UPDATE_INTERVAL,
        exploration_fraction=EXPLORATION_FRACTION,
        exploration_final_eps=EXPLORATION_FINAL_EPS,
        tensorboard_log=tensorboard_log_dir,
        verbose=1,
        device="cpu",
        seed=SEED
    )

    # -------------------------------
    # CALLBACKS (MATCH PPO)
    # -------------------------------
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=best_model_dir,
        log_path=eval_dir,
        eval_freq=12000,
        n_eval_episodes=5,
        deterministic=True
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=167000,
        save_path=os.path.join(checkpoint_base, f"dqn_spaceinvaders_{run_id}"),
        name_prefix="dqn_spaceinvaders",
        save_replay_buffer=True
    )

    callback = CallbackList([eval_callback, checkpoint_callback])

    # -------------------------------
    # TRAIN
    # -------------------------------
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        progress_bar=True,
        callback=callback,
        reset_num_timesteps=False
    )

    # -------------------------------
    # SAVE FINAL MODEL
    # -------------------------------
    final_path = os.path.join(
        checkpoint_base,
        f"dqn_spaceinvaders_final_{TOTAL_TIMESTEPS}_steps"
    )

    model.save(final_path)
    model.save_replay_buffer(f"{final_path}_replay_buffer")

    print("DQN training complete.")


if __name__ == "__main__":
    main()