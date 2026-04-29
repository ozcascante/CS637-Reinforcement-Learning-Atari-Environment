import os
import re
import gymnasium as gym
import ale_py
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.atari_wrappers import AtariWrapper

# -------------------------------
# Config
# -------------------------------
CHECKPOINT_DIR = "./checkpoints"
N_EPISODES = 5

# -------------------------------
# Find latest model (robust)
# -------------------------------
def find_latest_model():
    candidates = []

    for root, dirs, files in os.walk(CHECKPOINT_DIR):
        for f in files:
            if f.endswith(".zip"):
                full_path = os.path.join(root, f)

                # Priority 1: models with "_steps"
                match = re.search(r"_(\d+)_steps", f)
                if match:
                    steps = int(match.group(1))
                else:
                    # fallback: final model or unknown naming
                    steps = 0

                candidates.append((steps, full_path))

    if not candidates:
        return None

    # sort by steps
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


# -------------------------------
# Main
# -------------------------------
def main():

    model_path = find_latest_model()

    if model_path is None:
        print("No model found.")
        return

    print(f"Loading model: {model_path}")

    # -------------------------------
    # Environment (same as training)
    # -------------------------------
    env = gym.make("ALE/SpaceInvaders-v5", render_mode="human")
    env = Monitor(env)
    env = AtariWrapper(env)

    env = DummyVecEnv([lambda: env])
    env = VecFrameStack(env, n_stack=4)

    # -------------------------------
    # Load model
    # -------------------------------
    model = PPO.load(model_path, env=env, device="cpu")

    # -------------------------------
    # Run episodes
    # -------------------------------
    for ep in range(N_EPISODES):
        obs = env.reset()
        done = False
        total_reward = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)

            total_reward += reward[0]

        print(f"🎮 Episode {ep+1} reward: {total_reward}")

    env.close()


# -------------------------------
# Entry
# -------------------------------
if __name__ == "__main__":
    main()



# import gymnasium as gym
# import ale_py
# import torch

# from stable_baselines3 import DQN
# from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
# from stable_baselines3.common.monitor import Monitor
# from stable_baselines3.common.atari_wrappers import AtariWrapper

# # -------------------------------
# # Config
# # -------------------------------
# MODEL_PATH = "ppo_space_invaders_final_1775386328430_5000000_steps.zip"
# N_EPISODES = 5
# RENDER = True

# # -------------------------------
# # Create environment (MATCH TRAINING!)
# # -------------------------------
# def make_env():
#     env = gym.make("ALE/SpaceInvaders-v5", render_mode="human" if RENDER else None)
#     env = Monitor(env)
#     env = AtariWrapper(env)
#     return env

# env = DummyVecEnv([make_env])
# env = VecFrameStack(env, n_stack=4)

# # -------------------------------
# # Load model
# # -------------------------------
# model = PPO.load(MODEL_PATH, env=env, device="cpu")

# print("Model loaded!")

# # -------------------------------
# # Run episodes
# # -------------------------------
# for ep in range(N_EPISODES):
#     obs = env.reset()
#     done = False
#     total_reward = 0

#     while not done:
#         action, _ = model.predict(obs, deterministic=True)
#         obs, reward, done, info = env.step(action)
#         total_reward += reward[0]

#     print(f"Episode {ep + 1} reward: {total_reward}")

# env.close()