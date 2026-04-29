import os
import time
import gymnasium as gym
import ale_py
import torch
import multiprocessing
import re

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecMonitor, DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList

# -------------------------------
# CPU optimization
# -------------------------------
torch.set_num_threads(12)
torch.set_num_interop_threads(2)

# -------------------------------
# Training parameters
# -------------------------------
NUM_ENVS = 12
TOTAL_TIMESTEPS = 5_000_000
N_STEPS = 128
BATCH_SIZE = 256
N_EPOCHS = 4

initial_lr = 2.5e-4
final_lr = 1e-5

SEED = 42
torch.manual_seed(SEED)

def linear_schedule(progress_remaining):
    return final_lr + (initial_lr - final_lr) * progress_remaining

def clip_schedule(progress_remaining):
    return 0.1 * progress_remaining

# -------------------------------
# Main function
# -------------------------------
def main():
    multiprocessing.freeze_support()

    # -------------------------------
    # Directories
    # -------------------------------
    log_dir = "logs"
    checkpoint_base = "./checkpoints/"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(checkpoint_base, exist_ok=True)
    monitor_dir = os.path.join(log_dir, "monitor")
    os.makedirs(monitor_dir, exist_ok=True)

    # -------------------------------
    # Find latest checkpoint
    # -------------------------------
    checkpoint_files = []

    for root, dirs, files in os.walk(checkpoint_base):
        for f in files:
            if f.endswith(".zip") and "steps" in f:
                full_path = os.path.join(root, f)

                # Extract number of steps from filename
                match = re.search(r"_(\d+)_steps", f)
                if match:
                    steps = int(match.group(1))
                    checkpoint_files.append((steps, full_path))

    # Sort by actual timestep
    checkpoint_files.sort(key=lambda x: x[0])

    last_model_path = checkpoint_files[-1][1] if checkpoint_files else None
    if last_model_path:
        print(f"Found checkpoint: {last_model_path}")
    else:
        print("No checkpoint found, starting fresh.")

    # checkpoint_files = []
    # for root, dirs, files in os.walk(checkpoint_base):
    #     for f in files:
    #         if f.endswith(".zip"):
    #             checkpoint_files.append(os.path.join(root, f))

    # checkpoint_files.sort()
    # last_model_path = checkpoint_files[-1] if checkpoint_files else None

    # if last_model_path:
    #     print(f"Found checkpoint: {last_model_path}")
    # else:
    #     print("No checkpoint found, starting fresh.")

    
    # Run ID
    run_id = str(int(time.time() * 1000))
    tensorboard_log_dir = f"./logs/tensorboard/run_{run_id}"
    os.makedirs(tensorboard_log_dir, exist_ok=True)

    # -------------------------------
    # Save config
    # -------------------------------
    config_path = os.path.join(log_dir, f"config_{run_id}.txt")
    with open(config_path, "w") as f:
        f.write(f"env: ALE/SpaceInvaders-v5\n")
        f.write(f"timesteps: {TOTAL_TIMESTEPS}\n")
        f.write(f"num_envs: {NUM_ENVS}\n")
        f.write(f"n_steps: {N_STEPS}\n")
        f.write(f"batch_size: {BATCH_SIZE}\n")
        f.write(f"n_epochs: {N_EPOCHS}\n")
        f.write(f"initial_lr: {initial_lr}\n")
        f.write(f"final_lr: {final_lr}\n")
        f.write(f"clip_range_initial: {clip_schedule(1.0)}\n")
        f.write(f"ent_coef: 0.005\n")
        f.write(f"gamma: 0.99\n")
        f.write(f"gae_lambda: 0.95\n")
        f.write(f"seed: {SEED}\n")
        f.write(f"resume_from: {last_model_path}\n")
    print(f"Config saved: {config_path}")

    # -------------------------------
    # Environment
    # -------------------------------
    def make_env(rank):
        def _init():
            env = gym.make("ALE/SpaceInvaders-v5")
            monitor_file = os.path.join(monitor_dir, f"monitor_{rank}_{run_id}.csv")
            env = Monitor(env, filename=monitor_file)
            env = AtariWrapper(env)
            return env
        return _init

    env = SubprocVecEnv([make_env(i) for i in range(NUM_ENVS)], start_method="spawn")
    env = VecMonitor(env)
    env = VecFrameStack(env, n_stack=4)

    # -------------------------------
    # Evaluation environment
    # -------------------------------
    eval_dir = os.path.join(log_dir, "evaluation", f"run_{run_id}")
    os.makedirs(eval_dir, exist_ok=True)
    best_model_dir = os.path.join(log_dir, "best_model", f"run_{run_id}")
    os.makedirs(best_model_dir, exist_ok=True)

    eval_csv_file = os.path.join(eval_dir, f"eval_monitor_{run_id}.csv")

    single_eval_env = gym.make("ALE/SpaceInvaders-v5")
    single_eval_env = Monitor(single_eval_env, filename=eval_csv_file)
    single_eval_env = AtariWrapper(single_eval_env)

    eval_env = DummyVecEnv([lambda: single_eval_env])
    eval_env = VecFrameStack(eval_env, n_stack=4)

    # -------------------------------
    # Model
    # -------------------------------
    if last_model_path and os.path.exists(last_model_path):
        print(f"Resuming from {last_model_path}")
        model = PPO.load(last_model_path, env=env, device="cpu", seed=SEED)
    else:
        print("Starting new training")
        model = PPO(
            "CnnPolicy",
            env,
            device="cpu",
            verbose=1,
            n_steps=N_STEPS,
            batch_size=BATCH_SIZE,
            n_epochs=N_EPOCHS,
            learning_rate=linear_schedule,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=clip_schedule,
            ent_coef=0.005,
            tensorboard_log=tensorboard_log_dir,
            seed=SEED
        )

    # -------------------------------
    # Evaluation callback (CLEAN)
    # -------------------------------
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=best_model_dir,
        log_path=eval_dir,
        eval_freq= 8000,
        n_eval_episodes=5,
        deterministic=True
    )

    # -------------------------------
    # Checkpoints
    # -------------------------------
    checkpoint_cb = CheckpointCallback(
        save_freq=15000,
        save_path=os.path.join(checkpoint_base, f"run_{run_id}"),
        name_prefix=f"ppo_space_invaders_{run_id}"
    )

    callback = CallbackList([eval_callback, checkpoint_cb])

    # -------------------------------
    # Train
    # -------------------------------
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        progress_bar=True,
        callback=callback,
        reset_num_timesteps=False
    )

    # -------------------------------
    # Final save
    # -------------------------------
    #final_model_file = f"ppo_space_invaders_{TOTAL_TIMESTEPS}_{run_id}"
    final_model_file = os.path.join(
        checkpoint_base,
        f"run_{run_id}",
        f"ppo_space_invaders_final_{run_id}_{TOTAL_TIMESTEPS}_steps"
    )
    model.save(final_model_file)

    print("Training completed and model saved!")

# -------------------------------
# Entry point
# -------------------------------
if __name__ == "__main__":
    main()
