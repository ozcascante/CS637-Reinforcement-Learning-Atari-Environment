import gymnasium as gym
import ale_py
import torch

from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.atari_wrappers import AtariWrapper

# -------------------------------
# Config
# -------------------------------
MODEL_PATH ="checkpoints/dqn_breakout_final_5000000_steps.zip"
#MODEL_PATH ="logs/best_model_dqn/best_model.zip"
N_EPISODES = 50
RENDER = True

# -------------------------------
# Create environment (MATCH TRAINING!)
# -------------------------------
def make_env():
    env = gym.make("ALE/Breakout-v5", frameskip=1, render_mode="human" if RENDER else None)
    env = Monitor(env)
    env = AtariWrapper(env)
    return env

env = DummyVecEnv([make_env])
env = VecFrameStack(env, n_stack=4)

# -------------------------------
# Load model
# -------------------------------
model = DQN.load(MODEL_PATH, env=env, device="cpu")

print("Model loaded!")
print(f"Model:{MODEL_PATH}")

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

    print(f"Episode {ep + 1} reward: {total_reward}")

env.close()