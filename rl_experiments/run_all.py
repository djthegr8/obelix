import subprocess
import os

EPISODES = 500
MAX_STEPS = 150
TRAIN_ENV_PY = "obelix_optim.py"
EVAL_ENV_PY = "obelix.py"

commands = [
    # 1. Train D3QN+Stack
    [
        "python", "rl_experiments/train_d3qn_stack.py",
        "--obelix_py", TRAIN_ENV_PY,
        "--out", "rl_experiments/weights_d3qn_stack.pth",
        "--episodes", str(EPISODES),
        "--eps_decay_steps", "150000",
        "--max_steps", str(MAX_STEPS)
    ],
    # 2. Train DRQN
    [
        "python", "rl_experiments/train_drqn.py",
        "--obelix_py", TRAIN_ENV_PY,
        "--out", "rl_experiments/weights_drqn.pth",
        "--episodes", str(EPISODES),
        "--eps_decay_eps", "400",
        "--max_steps", str(MAX_STEPS)
    ],
    # 3. Train PPO+GRU
    [
        "python", "rl_experiments/train_ppo_gru.py",
        "--obelix_py", TRAIN_ENV_PY,
        "--out", "rl_experiments/weights_ppo_gru.pth",
        "--episodes", str(EPISODES),
        "--max_steps", str(MAX_STEPS)
    ],
    # 4. Evaluate D3QN+Stack
    [
        "python", "evaluate_push.py",
        "--env_file", EVAL_ENV_PY,
        "--agent_file", "rl_experiments/agent_d3qn_stack.py",
        "--runs", "10",
        "--seed", "42",
        "--max_steps", str(MAX_STEPS),
        "--no-render"
    ],
    # 5. Evaluate DRQN
    [
        "python", "evaluate_push.py",
        "--env_file", EVAL_ENV_PY,
        "--agent_file", "rl_experiments/agent_drqn.py",
        "--runs", "10",
        "--seed", "42",
        "--max_steps", str(MAX_STEPS),
        "--no-render"
    ],
    # 6. Evaluate PPO+GRU
    [
        "python", "evaluate_push.py",
        "--env_file", EVAL_ENV_PY,
        "--agent_file", "rl_experiments/agent_ppo_gru.py",
        "--runs", "10",
        "--seed", "42",
        "--max_steps", str(MAX_STEPS),
        "--no-render"
    ]
]

def main():
    for cmd in commands:
        print(f"==================================================")
        print(f"Running: {' '.join(cmd)}")
        print(f"==================================================")
        subprocess.run(cmd, check=True)
        print("\n")

    print("All experiments finished successfully.")

if __name__ == "__main__":
    main()
