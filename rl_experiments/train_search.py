"""Train a dedicated 'Search' RL model.

Uses dense reward shaping (distance to box) so the RL model can actually learn
to navigate the POMDP towards the unobserved box. This model will be combined
with the 'Push' model in a hierarchical agent.

Example:
  python rl_experiments/train_search.py --obelix_py obelix_optim.py --out rl_experiments/weights_search.pth --episodes 500
"""

from __future__ import annotations
import argparse, random, time, os
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
OBS_DIM = 18

class DQN(nn.Module):
    def __init__(self, in_dim=OBS_DIM, n_actions=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, n_actions),
        )
    def forward(self, x):
        return self.net(x)

class Replay:
    def __init__(self, cap=50000, in_dim=OBS_DIM):
        self.cap = cap
        self.size = 0
        self.ptr = 0
        self.s = np.zeros((cap, in_dim), dtype=np.float32)
        self.a = np.zeros(cap, dtype=np.int64)
        self.r = np.zeros(cap, dtype=np.float32)
        self.s2 = np.zeros((cap, in_dim), dtype=np.float32)
        self.d = np.zeros(cap, dtype=np.float32)

    def add(self, s, a, r, s2, d):
        self.s[self.ptr] = s
        self.a[self.ptr] = a
        self.r[self.ptr] = r
        self.s2[self.ptr] = s2
        self.d[self.ptr] = d
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch):
        idx = np.random.randint(0, self.size, size=batch)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx]

    def __len__(self): return self.size

def import_obelix(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("obelix_env", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obelix_py", type=str, required=True)
    ap.add_argument("--out", type=str, default="rl_experiments/weights_search.pth")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--max_steps", type=int, default=300)
    ap.add_argument("--difficulty", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cpu")
    OBELIX = import_obelix(args.obelix_py)

    q = DQN().to(device)
    tgt = DQN().to(device)
    tgt.load_state_dict(q.state_dict())
    opt = optim.Adam(q.parameters(), lr=1e-3)
    replay = Replay()

    epsilon = 1.0
    eps_min = 0.05
    eps_decay = (1.0 - eps_min) / 100000.0
    gamma = 0.99
    batch = 128
    steps = 0

    best_avg = -1e9
    recent_returns = deque(maxlen=100)

    for ep in tqdm(range(args.episodes)):
        env = OBELIX(scaling_factor=5, arena_size=500, max_steps=args.max_steps, wall_obstacles=False, difficulty=args.difficulty, seed=ep)
        s = env.reset(seed=ep)
        ep_ret = 0.0
        
        # Dense reward tracker
        prev_dist = np.hypot(env.bot_center_x - env.box_center_x, env.bot_center_y - env.box_center_y)

        for _ in range(args.max_steps):
            if np.random.rand() < epsilon:
                a = np.random.randint(5)
            else:
                with torch.no_grad():
                    a = int(torch.argmax(q(torch.tensor(s, dtype=torch.float32).unsqueeze(0))).item())

            s2, env_r, done = env.step(ACTIONS[a], render=False)
            
            # Distance reward shaping
            current_dist = np.hypot(env.bot_center_x - env.box_center_x, env.bot_center_y - env.box_center_y)
            dist_reward = (prev_dist - current_dist) * 2.0  # Dense reward
            prev_dist = current_dist
            
            # Found box reward (IR sensor = attachment)
            if s2[16]:
                dist_reward += 100.0
                done = True
            # Also give small shaping reward for any sensor hit to guide it in
            elif np.any(s2[:16]):
                dist_reward += 2.0
                
            # Stuck penalty
            if s2[17]:
                dist_reward -= 50.0  # Punish getting stuck more softly
                done = True

            r = dist_reward
            ep_ret += float(env_r)  # Keep original true return for logging
            
            replay.add(s, a, r, s2, float(done))
            s = s2
            steps += 1
            epsilon = max(eps_min, epsilon - eps_decay)

            if len(replay) > 2000 and steps % 4 == 0:
                sb, ab, rb, s2b, db = replay.sample(batch)
                sb_t = torch.tensor(sb, dtype=torch.float32)
                ab_t = torch.tensor(ab, dtype=torch.int64).unsqueeze(1)
                rb_t = torch.tensor(rb, dtype=torch.float32)
                s2b_t = torch.tensor(s2b, dtype=torch.float32)
                db_t = torch.tensor(db, dtype=torch.float32)

                with torch.no_grad():
                    next_q = tgt(s2b_t).max(1)[0]
                    y = rb_t + gamma * (1 - db_t) * next_q

                pred = q(sb_t).gather(1, ab_t).squeeze(1)
                loss = nn.functional.mse_loss(pred, y)
                opt.zero_grad(); loss.backward(); opt.step()
                
                if steps % 1000 == 0:
                    tgt.load_state_dict(q.state_dict())

            if done: break

        recent_returns.append(ep_ret)
        avg100 = np.mean(recent_returns) if len(recent_returns) >= 10 else ep_ret
        if avg100 > best_avg and len(recent_returns) >= 10:
            best_avg = avg100
            torch.save(q.state_dict(), args.out.replace(".pth", "_best.pth"))

    torch.save(q.state_dict(), args.out)
    print(f"Saved {args.out}")

if __name__ == "__main__":
    main()
