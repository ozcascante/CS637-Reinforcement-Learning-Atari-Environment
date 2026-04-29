import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------
# CONFIG
# -------------------------------
LOG_ROOT = "logs"
SMOOTH_WINDOW = 50

# -------------------------------
# Helpers
# -------------------------------
def moving_average(series, window):
    return series.rolling(window=window, min_periods=1).mean()

# -------------------------------
# Load training logs (Monitor)
# -------------------------------
def load_training_logs(run_dir):
    monitor_path = os.path.join(run_dir, "monitor")
    files = glob.glob(os.path.join(monitor_path, "*.csv"))

    if len(files) == 0:
        raise ValueError(f"No monitor files found in {monitor_path}")

    dfs = []
    for f in files:
        df = pd.read_csv(f, skiprows=1)
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)

    # Sort by time
    df = df.sort_values("t")

    # Convert episode lengths → timesteps
    df["timesteps"] = df["l"].cumsum()

    return df


# -------------------------------
# Load evaluation logs
# -------------------------------
def load_eval_logs(run_dir):
    eval_path = os.path.join(run_dir, "eval")
    files = glob.glob(os.path.join(eval_path, "*.csv"))

    if len(files) == 0:
        return None

    dfs = []
    for f in files:
        df = pd.read_csv(f, skiprows=1)
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)
    return df


# -------------------------------
# Plot training curves
# -------------------------------
def plot_training(df, run_name):
    df["reward_smooth"] = moving_average(df["r"], SMOOTH_WINDOW)

    plt.figure()
    plt.plot(df["timesteps"], df["r"], alpha=0.3, label="Raw reward")
    plt.plot(df["timesteps"], df["reward_smooth"], label="Smoothed reward")
    plt.xlabel("Timesteps")
    plt.ylabel("Episode Reward")
    plt.title(f"Training Reward - {run_name}")
    plt.legend()
    plt.grid()
    plt.show()

    # Episode length
    plt.figure()
    plt.plot(df["timesteps"], df["l"])
    plt.xlabel("Timesteps")
    plt.ylabel("Episode Length")
    plt.title(f"Episode Length - {run_name}")
    plt.grid()
    plt.show()


# -------------------------------
# Plot evaluation curves
# -------------------------------
def plot_eval(df, run_name):
    if df is None:
        print("No evaluation logs found.")
        return

    plt.figure()
    plt.plot(df["t"], df["r"], marker="o")
    plt.xlabel("Timesteps")
    plt.ylabel("Evaluation Reward")
    plt.title(f"Evaluation Performance - {run_name}")
    plt.grid()
    plt.show()


# -------------------------------
# Find latest run automatically
# -------------------------------
def get_latest_run():
    runs = glob.glob(os.path.join(LOG_ROOT, "run_*"))

    if not runs:
        raise ValueError("No runs found in logs directory")

    runs.sort(key=os.path.getmtime)
    return runs[-1]


# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":
    run_dir = get_latest_run()
    run_name = os.path.basename(run_dir)

    print(f"Loading run: {run_name}")

    train_df = load_training_logs(run_dir)
    eval_df = load_eval_logs(run_dir)

    print(f"Loaded {len(train_df)} training episodes")

    plot_training(train_df, run_name)
    plot_eval(eval_df, run_name)