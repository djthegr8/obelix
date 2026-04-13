"""D3QN with Frame Stacking (K=8) for end-to-end OBELIX.

Stacks the last K observations into a single flat vector, giving the
feedforward network temporal context without recurrence.

Example:
  python rl_experiments/train_d3qn_stack.py --obelix_py obelix.py --out rl_experiments/weights_d3qn_stack.pth --episodes 3000
"""

from __future__ import annotations
import argparse, random, time, os
from collections import deque
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
OBS_DIM = 18
STACK_K = 8
IN_DIM = OBS_DIM * STACK_K  # 144


# ── Network ─────────────────────────────────────────────────────────
class D3QN_Stack(nn.Module):
    """Dueling Double DQN with larger input for stacked observations."""
    def __init__(self, in_dim=IN_DIM, n_actions=5):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.val = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.adv = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_actions))

    def forward(self, x):
        h = self.shared(x)
        v = self.val(h)
        a = self.adv(h)
        return v + (a - a.mean(dim=1, keepdim=True))


# ── Observation stacker ──────────────────────────────────────────────
class ObsStack:
    def __init__(self, k=STACK_K):
        self.k = k
        self.buf = deque(maxlen=k)

    def reset(self, obs: np.ndarray) -> np.ndarray:
        self.buf.clear()
        for _ in range(self.k):
            self.buf.append(obs.copy())
        return self._flat()

    def push(self, obs: np.ndarray) -> np.ndarray:
        self.buf.append(obs.copy())
        return self._flat()

    def _flat(self) -> np.ndarray:
        return np.concatenate(list(self.buf)).astype(np.float32)


# ── SumTree + Prioritised Replay ────────────────────────────────────
class SumTree:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree_cap = 1
        self.depth = 0
        while self.tree_cap < capacity:
            self.tree_cap *= 2
            self.depth += 1
        self.tree = np.zeros(2 * self.tree_cap - 1, dtype=np.float64)
        self.write = 0
        self.n_entries = 0

    def total(self): return self.tree[0]

    def add(self, p):
        idx = self.write + self.tree_cap - 1
        change = p - self.tree[idx]
        self.tree[idx] = p
        c = idx
        for _ in range(self.depth):
            c = (c - 1) // 2
            self.tree[c] += change
        self.write = (self.write + 1) % self.capacity
        if self.n_entries < self.capacity:
            self.n_entries += 1

    def get_batch(self, s):
        idx = np.zeros(len(s), dtype=np.int32)
        for _ in range(self.depth):
            left = 2 * idx + 1
            lv = self.tree[left]
            go_right = s > lv
            s = s - go_right * lv
            idx = left + go_right
        return idx, self.tree[idx], idx - self.tree_cap + 1

    def update_batch(self, data_indices, priorities):
        u_idx, u_pos = np.unique(data_indices[::-1], return_index=True)
        ti = data_indices[::-1][u_pos] + self.tree_cap - 1
        up = priorities[::-1][u_pos]
        change = up - self.tree[ti]
        self.tree[ti] = up
        for _ in range(self.depth):
            ti = (ti - 1) // 2
            np.add.at(self.tree, ti, change)


class Replay:
    def __init__(self, cap=100_000, in_dim=IN_DIM):
        self.cap = cap
        self.size = 0
        self.states = np.zeros((cap, in_dim), dtype=np.float32)
        self.actions = np.zeros(cap, dtype=np.int64)
        self.rewards = np.zeros(cap, dtype=np.float32)
        self.next_states = np.zeros((cap, in_dim), dtype=np.float32)
        self.dones = np.zeros(cap, dtype=np.float32)
        self.tree = SumTree(cap)
        self.alpha, self.beta, self.beta_rate, self.max_P = 0.6, 0.1, 1e-2, 1.0

    def add(self, s, a, r, s2, done):
        i = self.tree.write
        self.states[i] = s
        self.actions[i] = a
        self.rewards[i] = r
        self.next_states[i] = s2
        self.dones[i] = done
        self.tree.add(self.max_P)
        self.size = self.tree.n_entries

    def sample(self, batch):
        self.beta = min(1.0, self.beta + self.beta_rate)
        seg = self.tree.total() / batch
        sv = np.random.uniform(0, seg, batch) + np.arange(batch) * seg
        sv = np.clip(sv, 0, self.tree.total() - 1e-6)
        idx, p, di = self.tree.get_batch(sv)
        w = ((self.size * p / self.tree.total()) ** (-self.beta))
        w /= w.max()
        return di, w.astype(np.float32), self.states[di], self.actions[di], self.rewards[di], self.next_states[di], self.dones[di]

    def update(self, indices, priorities):
        np_ = (np.abs(priorities) + 1e-5) ** self.alpha
        mx = np.max(np_)
        if mx > self.max_P: self.max_P = mx
        self.tree.update_batch(indices, np_)

    def __len__(self): return self.size


# ── Env loader ──────────────────────────────────────────────────────
def import_obelix(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("obelix_env", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX


# ── Main ────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obelix_py", type=str, required=True)
    ap.add_argument("--out", type=str, default="rl_experiments/weights_d3qn_stack.pth")
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--difficulty", type=int, default=0)
    ap.add_argument("--wall_obstacles", action="store_true")
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--train_freq", type=int, default=4)
    ap.add_argument("--replay_cap", type=int, default=100000)
    ap.add_argument("--warmup", type=int, default=5000)
    ap.add_argument("--eps_start", type=float, default=1.0)
    ap.add_argument("--eps_end", type=float, default=0.05)
    ap.add_argument("--eps_decay_steps", type=int, default=300000)
    ap.add_argument("--reward_scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda")
    OBELIX = import_obelix(args.obelix_py)

    q = D3QN_Stack().to(device)
    tgt = D3QN_Stack().to(device)
    tgt.load_state_dict(q.state_dict()); tgt.eval()
    opt = optim.Adam(q.parameters(), lr=args.lr)
    replay = Replay(args.replay_cap)
    stacker = ObsStack()
    steps = 0

    def eps(t):
        if t >= args.eps_decay_steps: return args.eps_end
        return args.eps_start + (t / args.eps_decay_steps) * (args.eps_end - args.eps_start)

    best_avg = -1e9
    recent_returns = deque(maxlen=100)

    for ep in tqdm(range(args.episodes)):
        env = OBELIX(scaling_factor=args.scaling_factor, arena_size=args.arena_size,
                     max_steps=args.max_steps, wall_obstacles=args.wall_obstacles,
                     difficulty=args.difficulty, box_speed=args.box_speed,
                     seed=args.seed + ep)
        raw_obs = env.reset(seed=args.seed + ep)
        s = stacker.reset(raw_obs)
        ep_ret = 0.0
        start_ep = time.time()

        for _ in range(args.max_steps):
            e = eps(steps)
            if np.random.rand() < e:
                a = np.random.randint(len(ACTIONS))
            else:
                with torch.no_grad():
                    qs = q(torch.as_tensor(s, dtype=torch.float32).unsqueeze(0))
                a = int(torch.argmax(qs).item())

            raw_obs2, r, done = env.step(ACTIONS[a], render=False)
            s2 = stacker.push(raw_obs2)
            ep_ret += float(r)
            
            shaped_r = -0.2
            if r > 0: shaped_r += float(r)
            else: shaped_r += float(r) / 5.0
            
            replay.add(s, a, float(shaped_r) / args.reward_scale, s2, float(done))
            s = s2
            steps += 1

            if len(replay) >= max(args.warmup, args.batch) and steps % args.train_freq == 0:
                di, w, sb, ab, rb, s2b, db = replay.sample(args.batch)
                sb_t = torch.as_tensor(sb, dtype=torch.float32, device=device)
                ab_t = torch.as_tensor(ab, dtype=torch.int64, device=device)
                rb_t = torch.as_tensor(rb, dtype=torch.float32, device=device)
                s2b_t = torch.as_tensor(s2b, dtype=torch.float32, device=device)
                db_t = torch.as_tensor(db, dtype=torch.float32, device=device)

                with torch.no_grad():
                    nq = q(s2b_t)
                    na = torch.argmax(nq, dim=1, keepdim=True)
                    nv = tgt(s2b_t).gather(1, na).squeeze(1)
                    y = rb_t + args.gamma * (1.0 - db_t) * nv

                pred = q(sb_t).gather(1, ab_t.unsqueeze(1)).squeeze(1)
                w_t = torch.as_tensor(w, dtype=torch.float32, device=device)
                loss = (w_t * nn.functional.smooth_l1_loss(pred, y, reduction="none")).mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), 5.0); opt.step()
                replay.update(di, (y - pred).detach().cpu().numpy())

                # Soft target update
                with torch.no_grad():
                    for p, tp in zip(q.parameters(), tgt.parameters()):
                        tp.data.lerp_(p.data, args.tau)

            if done:
                break

        recent_returns.append(ep_ret)
        avg100 = np.mean(recent_returns) if len(recent_returns) >= 10 else ep_ret

        if (ep + 1) % 50 == 0:
            elapsed = time.time() - start_ep
            print(f"Ep {ep+1}/{args.episodes} | return={ep_ret:.0f} | avg100={avg100:.0f} | "
                  f"eps={eps(steps):.3f} | replay={len(replay)} | {elapsed:.1f}s")

        # Save best model
        if avg100 > best_avg and len(recent_returns) >= 10:
            best_avg = avg100
            state = {k: v.cpu() for k, v in q.state_dict().items()}
            torch.save(state, args.out.replace(".pth", "_best.pth"))

    state = {k: v.cpu() for k, v in q.state_dict().items()}
    torch.save(state, args.out)
    print(f"Saved: {args.out} (best avg100={best_avg:.0f})")


if __name__ == "__main__":
    main()
