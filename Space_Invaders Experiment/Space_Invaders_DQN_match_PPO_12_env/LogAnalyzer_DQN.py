import os
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------
# Config
# -------------------------------
LOG_DIR = "logs"
MONITOR_DIR = os.path.join(LOG_DIR, "monitor_dqn")
EVAL_DIR = os.path.join(LOG_DIR, "evaluation_dqn")

SMOOTH_WINDOW = 20
GAME_NAME = "SpaceInvaders PPO"

# -------------------------------
# Helper functions
# -------------------------------
def smooth_series(series, window=SMOOTH_WINDOW):
    return series.rolling(window, min_periods=1).mean()

# -------------------------------
# Aggregate monitor logs across runs
# -------------------------------

def plot_monitor_logs_by_env_continuous():
    if not os.path.exists(MONITOR_DIR):
        print(f"Monitor directory {MONITOR_DIR} not found.")
        return

    env_data = {}

    # -------------------------------
    # Load all files
    # -------------------------------
    for f in os.listdir(MONITOR_DIR):
        if f.endswith(".csv"):
            parts = f.replace(".csv", "").split("_")

            # monitor_0_1775261339926.csv
            env_id = int(parts[1])
            run_id = parts[2]

            file_path = os.path.join(MONITOR_DIR, f)
            df = pd.read_csv(file_path, skiprows=1)

            df = df.rename(columns={
                "r": "episode_reward",
                "l": "episode_length",
                "t": "step"
            })

            df["env_id"] = env_id
            df["run_id"] = run_id

            if env_id not in env_data:
                env_data[env_id] = []

            env_data[env_id].append(df)

    # -------------------------------
    # Plot
    # -------------------------------
    plt.figure(figsize=(12,6))

    for env_id, dfs in env_data.items():

        # Sort runs by run_id (timestamp)
        dfs = sorted(dfs, key=lambda d: d["run_id"].iloc[0])

        cumulative_offset = 0
        merged_env_df = []

        for df in dfs:
            df = df.sort_values("step").copy()

            # Append by shifting steps
            df["step"] = df["step"] + cumulative_offset

            cumulative_offset = df["step"].max()

            merged_env_df.append(df)

        merged_env_df = pd.concat(merged_env_df)

        rewards = smooth_series(merged_env_df["episode_reward"])

        plt.plot(
            merged_env_df["step"],
            rewards,
            label=f"Env {env_id}"
        )

    plt.xlabel("Step")
    plt.ylabel("Smoothed Episode Reward")
    plt.title(f"{GAME_NAME} Monitor Rewards (Per Env Continuous Across Runs)")
    plt.legend()
    plt.grid(True)
    plt.show()

# -------------------------------
# Aggregate evaluation logs across runs
# -------------------------------
def aggregate_eval_logs(eval_dir=EVAL_DIR):
    all_runs = []
    if not os.path.exists(eval_dir):
        print(f"Evaluation directory {eval_dir} not found.")
        return all_runs

    for run_folder in os.listdir(eval_dir):
        run_path = os.path.join(eval_dir, run_folder)
        if os.path.isdir(run_path):
            for f in os.listdir(run_path):
                if f.startswith("eval_monitor") and f.endswith(".csv"):
                    file_path = os.path.join(run_path, f)
                    df = pd.read_csv(file_path, comment="#")
                    df = df.sort_values("t")
                    df["run_id"] = run_folder
                    df = df.rename(columns={"r": "episode_reward", "l": "episode_length", "t": "step"})
                    all_runs.append(df)
    return all_runs

def plot_eval_logs():
    all_runs = aggregate_eval_logs()
    if not all_runs:
        print("No evaluation logs found.")
        return

    # Sort runs
    all_runs = sorted(all_runs, key=lambda df: df["run_id"].iloc[0])

    cumulative_offset = 0
    merged_df = []

    for df in all_runs:
        df = df.copy()

        df["step"] = df["step"] + cumulative_offset
        cumulative_offset = df["step"].max()

        merged_df.append(df)

    merged_df = pd.concat(merged_df)

    rewards = smooth_series(merged_df["episode_reward"])

    plt.figure(figsize=(12,6))
    plt.plot(merged_df["step"], rewards, label="Combined Eval Runs")
    plt.xlabel("Step")
    plt.ylabel("Smoothed Evaluation Reward")
    plt.title(f"{GAME_NAME} Evaluation Rewards (Continuous Runs)")
    plt.legend()
    plt.grid(True)
    plt.show()

# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":
    plot_monitor_logs_by_env_continuous()
    plot_eval_logs()


# import os
# import pandas as pd
# import matplotlib.pyplot as plt

# # -------------------------------
# # Config
# # -------------------------------
# LOG_DIR = "logs"
# MONITOR_DIR = os.path.join(LOG_DIR, "monitor")
# EVAL_DIR = os.path.join(LOG_DIR, "evaluation")

# SMOOTH_WINDOW = 20
# GAME_NAME = "SpaceInvaders DQN"

# # -------------------------------
# # Helper functions
# # -------------------------------
# def smooth_series(series, window=SMOOTH_WINDOW):
#     return series.rolling(window, min_periods=1).mean()

# # -------------------------------
# # Aggregate monitor logs across runs
# # -------------------------------

# def plot_monitor_logs_by_env_continuous():
#     if not os.path.exists(MONITOR_DIR):
#         print(f"Monitor directory {MONITOR_DIR} not found.")
#         return

#     env_data = {}

#     # -------------------------------
#     # Load all files
#     # -------------------------------
#     for f in os.listdir(MONITOR_DIR):
#         if f.endswith(".csv"):
#             parts = f.replace(".csv", "").split("_")

#             # monitor_0_1775261339926.csv
#             env_id = int(parts[1])
#             run_id = parts[2]

#             file_path = os.path.join(MONITOR_DIR, f)
#             df = pd.read_csv(file_path, skiprows=1)

#             df = df.rename(columns={
#                 "r": "episode_reward",
#                 "l": "episode_length",
#                 "t": "step"
#             })

#             df["env_id"] = env_id
#             df["run_id"] = run_id

#             if env_id not in env_data:
#                 env_data[env_id] = []

#             env_data[env_id].append(df)

#     # -------------------------------
#     # Plot
#     # -------------------------------
#     plt.figure(figsize=(12,6))

#     for env_id, dfs in env_data.items():

#         # Sort runs by run_id (timestamp)
#         dfs = sorted(dfs, key=lambda d: d["run_id"].iloc[0])

#         cumulative_offset = 0
#         merged_env_df = []

#         for df in dfs:
#             df = df.sort_values("step").copy()

#             # Append by shifting steps
#             df["step"] = df["step"] + cumulative_offset

#             cumulative_offset = df["step"].max()

#             merged_env_df.append(df)

#         merged_env_df = pd.concat(merged_env_df)

#         rewards = smooth_series(merged_env_df["episode_reward"])

#         plt.plot(
#             merged_env_df["step"],
#             rewards,
#             label=f"Env {env_id}"
#         )

#     plt.xlabel("Step")
#     plt.ylabel("Smoothed Episode Reward")
#     plt.title(f"{GAME_NAME} Monitor Rewards (Per Env Continuous Across Runs)")
#     plt.legend()
#     plt.grid(True)
#     plt.show()

# # -------------------------------
# # Aggregate evaluation logs across runs
# # -------------------------------
# def aggregate_eval_logs(eval_dir=EVAL_DIR):
#     all_runs = []
#     if not os.path.exists(eval_dir):
#         print(f"Evaluation directory {eval_dir} not found.")
#         return all_runs

#     for run_folder in os.listdir(eval_dir):
#         run_path = os.path.join(eval_dir, run_folder)
#         if os.path.isdir(run_path):
#             for f in os.listdir(run_path):
#                 if f.startswith("eval_monitor") and f.endswith(".csv"):
#                     file_path = os.path.join(run_path, f)
#                     df = pd.read_csv(file_path, comment="#")
#                     df = df.sort_values("t")
#                     df["run_id"] = run_folder
#                     df = df.rename(columns={"r": "episode_reward", "l": "episode_length", "t": "step"})
#                     all_runs.append(df)
#     return all_runs

# def plot_eval_logs():
#     all_runs = aggregate_eval_logs()
#     if not all_runs:
#         print("No evaluation logs found.")
#         return

#     # Sort runs
#     all_runs = sorted(all_runs, key=lambda df: df["run_id"].iloc[0])

#     cumulative_offset = 0
#     merged_df = []

#     for df in all_runs:
#         df = df.copy()

#         df["step"] = df["step"] + cumulative_offset
#         cumulative_offset = df["step"].max()

#         merged_df.append(df)

#     merged_df = pd.concat(merged_df)

#     rewards = smooth_series(merged_df["episode_reward"])

#     plt.figure(figsize=(12,6))
#     plt.plot(merged_df["step"], rewards, label="Combined Eval Runs")
#     plt.xlabel("Step")
#     plt.ylabel("Smoothed Evaluation Reward")
#     plt.title(f"{GAME_NAME} Evaluation Rewards (Continuous Runs)")
#     plt.legend()
#     plt.grid(True)
#     plt.show()

# # -------------------------------
# # Main
# # -------------------------------
# if __name__ == "__main__":
#     plot_monitor_logs_by_env_continuous()
#     plot_eval_logs()
