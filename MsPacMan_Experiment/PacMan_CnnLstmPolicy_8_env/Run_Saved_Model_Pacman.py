import gymnasium as gym
import ale_py
import numpy as np

from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.atari_wrappers import AtariWrapper

# -------------------------------
# Load model
# -------------------------------
#model_path = "logs/run_1774791067/ppo_MsPacman_2000000_1775029623.zip"  # <-- change this
#model_path = "logs/run_1775521121/checkpoint/recurrentppo_MsPacman_8963584_steps.zip"  # <-- change this
#model_path = "logs/run_1775521121/checkpoint/recurrentppo_MsPacman_8963584_steps.zip"  # <-- change this
model_path = "logs/run_1775737937/best_model/best_model.zip"  # <-- change this
model = RecurrentPPO.load(model_path)

# -------------------------------
# Create environment (SAME as training)
# -------------------------------
def make_env():
    env = gym.make("ALE/MsPacman-v5", render_mode="human")  # IMPORTANT for rendering
    env = Monitor(env)
    env = AtariWrapper(env)
    return env

env = DummyVecEnv([make_env])
env = VecFrameStack(env, n_stack=4)
env = VecTransposeImage(env)

# -------------------------------
# Run episodes
# -------------------------------
NUM_EPISODES = 5

for ep in range(NUM_EPISODES):
    obs = env.reset()

    lstm_states = None
    episode_starts = np.ones((env.num_envs,), dtype=bool)

    done = False
    total_reward = 0

    while not done:
        action, lstm_states = model.predict(
            obs,
            state=lstm_states,
            episode_start=episode_starts,
            deterministic=True
        )

        obs, rewards, dones, infos = env.step(action)

        total_reward += rewards[0]
        done = dones[0]

        episode_starts = dones  # VERY IMPORTANT for LSTM

        env.render()

    print(f"Episode {ep+1} reward: {total_reward}")

env.close()