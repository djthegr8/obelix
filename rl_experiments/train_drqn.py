"""DRQN — Deep Recurrent Q-Network (GRU + Dueling) for end-to-end OBELIX.

Stores full episode trajectories and samples contiguous chunks for training
through the GRU, enabling temporal memory in this POMDP.

Example:
  python rl_experiments/train_drqn.py --obelix_py obelix.py --out rl_experiments/weights_drqn.pth --episodes 3000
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


# ── Network ─────────────────────────────────────────────────────────
class DRQN(nn.Module):
    """Dueling DQN with GRU core."""
    def __init__(self, obs_dim=OBS_DIM, hidden=64, n_actions=5):
        super().__init__()
        self.hidden_size = hidden
        self.embed = nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU())
        self.gru = nn.GRU(64, hidden, batch_first=True)
        self.val = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))
        self.adv = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, n_actions))

    def forward(self, x, h=None):
        """x: (B, T, obs_dim), h: (1, B, hidden) or None.
        Returns Q: (B, T, n_actions), h_out: (1, B, hidden)."""
        e = self.embed(x)          # (B, T, 64)
        o, h_out = self.gru(e, h)  # (B, T, hidden)
        v = self.val(o)
        a = self.adv(o)
        q = v + (a - a.mean(dim=-1, keepdim=True))
        return q, h_out

    def init_hidden(self, batch=1):
        return torch.zeros(1, batch, self.hidden_size)


# ── Episode Replay Buffer ──────────────────────────────────────────
class EpisodeReplay:
    """Stores complete episodes, samples random contiguous chunks."""
    def __init__(self, max_episodes=2000):
        self.max_episodes = max_episodes
        self.episodes = deque(maxlen=max_episodes)

    def add_episode(self, states, actions, rewards, dones):
        """states: list of np arrays, len=T+1; actions/rewards/dones: len=T."""
        self.episodes.append({
            "states": np.array(states, dtype=np.float32),
            "actions": np.array(actions, dtype=np.int64),
            "rewards": np.array(rewards, dtype=np.float32),
            "dones": np.array(dones, dtype=np.float32),
        })

    def sample(self, batch_size, chunk_len=32):
        """Sample batch_size chunks of length chunk_len."""
        s_batch, a_batch, r_batch, s2_batch, d_batch = [], [], [], [], []
        for _ in range(batch_size):
            ep = self.episodes[np.random.randint(len(self.episodes))]
            T = len(ep["actions"])
            if T <= chunk_len:
                start = 0
                cl = T
            else:
                start = np.random.randint(0, T - chunk_len)
                cl = chunk_len
            s_batch.append(ep["states"][start:start+cl])
            a_batch.append(ep["actions"][start:start+cl])
            r_batch.append(ep["rewards"][start:start+cl])
            s2_batch.append(ep["states"][start+1:start+cl+1])
            d_batch.append(ep["dones"][start:start+cl])

        # Pad to same length if needed
        max_len = max(s.shape[0] for s in s_batch)
        def pad(arrs, dim):
            result = np.zeros((len(arrs), max_len) + (dim,) if dim else (len(arrs), max_len), dtype=arrs[0].dtype)
            for i, a in enumerate(arrs):
                result[i, :a.shape[0]] = a
            return result

        sb = np.zeros((batch_size, max_len, OBS_DIM), dtype=np.float32)
        ab = np.zeros((batch_size, max_len), dtype=np.int64)
        rb = np.zeros((batch_size, max_len), dtype=np.float32)
        s2b = np.zeros((batch_size, max_len, OBS_DIM), dtype=np.float32)
        db = np.ones((batch_size, max_len), dtype=np.float32)  # pad with done=True
        mask = np.zeros((batch_size, max_len), dtype=np.float32)

        for i in range(batch_size):
            l = s_batch[i].shape[0]
            sb[i, :l] = s_batch[i]
            ab[i, :l] = a_batch[i]
            rb[i, :l] = r_batch[i]
            s2b[i, :l] = s2_batch[i]
            db[i, :l] = d_batch[i]
            mask[i, :l] = 1.0

        return sb, ab, rb, s2b, db, mask

    def __len__(self):
        return len(self.episodes)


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
    ap.add_argument("--out", type=str, default="rl_experiments/weights_drqn.pth")
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--difficulty", type=int, default=0)
    ap.add_argument("--wall_obstacles", action="store_true")
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--chunk_len", type=int, default=32)
    ap.add_argument("--train_every", type=int, default=5, help="Train every N episodes")
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--replay_episodes", type=int, default=2000)
    ap.add_argument("--warmup_episodes", type=int, default=50)
    ap.add_argument("--eps_start", type=float, default=1.0)
    ap.add_argument("--eps_end", type=float, default=0.05)
    ap.add_argument("--eps_decay_eps", type=int, default=2000, help="Episodes to decay epsilon over")
    ap.add_argument("--reward_scale", type=float, default=1.0)
    ap.add_argument("--n_trains", type=int, default=4, help="Training iterations per train episode")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cpu")
    OBELIX = import_obelix(args.obelix_py)

    q = DRQN().to(device)
    tgt = DRQN().to(device)
    tgt.load_state_dict(q.state_dict()); tgt.eval()
    opt = optim.Adam(q.parameters(), lr=args.lr)
    replay = EpisodeReplay(args.replay_episodes)

    def eps_by_ep(ep):
        if ep >= args.eps_decay_eps: return args.eps_end
        return args.eps_start + (ep / args.eps_decay_eps) * (args.eps_end - args.eps_start)

    best_avg = -1e9
    recent_returns = deque(maxlen=100)

    for ep in tqdm(range(args.episodes)):
        env = OBELIX(scaling_factor=args.scaling_factor, arena_size=args.arena_size,
                     max_steps=args.max_steps, wall_obstacles=args.wall_obstacles,
                     difficulty=args.difficulty, box_speed=args.box_speed,
                     seed=args.seed + ep)
        obs = env.reset(seed=args.seed + ep)
        epsilon = eps_by_ep(ep)

        ep_states, ep_actions, ep_rewards, ep_dones = [obs.copy()], [], [], []
        ep_ret = 0.0
        h = q.init_hidden(1).to(device)
        start = time.time()

        for _ in range(args.max_steps):
            if np.random.rand() < epsilon:
                a = np.random.randint(len(ACTIONS))
            else:
                with torch.no_grad():
                    x = torch.as_tensor(obs, dtype=torch.float32).view(1, 1, -1)
                    qv, h = q(x, h)
                a = int(torch.argmax(qv[:, -1, :]).item())

            obs2, r, done = env.step(ACTIONS[a], render=False)
            ep_ret += float(r)
            
            shaped_r = -10.0
            if obs2[16] == 1: shaped_r += 4.0
            elif np.any(obs2[8:16] == 1): shaped_r += 3.0
            elif np.any(obs2[0:8] == 1): shaped_r += 2.0
            if obs2[17] == 1: shaped_r -= 10.0
            if r > 0: shaped_r += float(r)

            ep_states.append(obs2.copy())
            ep_actions.append(a)
            ep_rewards.append(float(shaped_r) / args.reward_scale)
            ep_dones.append(float(done))
            obs = obs2

            if done:
                break

        replay.add_episode(ep_states, ep_actions, ep_rewards, ep_dones)
        recent_returns.append(ep_ret)

        # Train
        if len(replay) >= args.warmup_episodes and (ep + 1) % args.train_every == 0:
            for _ in range(args.n_trains):
                sb, ab, rb, s2b, db, mask = replay.sample(args.batch, args.chunk_len)
                sb_t = torch.as_tensor(sb, device=device)
                ab_t = torch.as_tensor(ab, device=device)
                rb_t = torch.as_tensor(rb, device=device)
                s2b_t = torch.as_tensor(s2b, device=device)
                db_t = torch.as_tensor(db, device=device)
                mask_t = torch.as_tensor(mask, device=device)

                h0 = q.init_hidden(args.batch).to(device)

                # Double DQN
                with torch.no_grad():
                    next_q, _ = q(s2b_t, h0)
                    next_a = torch.argmax(next_q, dim=-1, keepdim=True)
                    next_tgt_q, _ = tgt(s2b_t, h0)
                    next_val = next_tgt_q.gather(-1, next_a).squeeze(-1)
                    y = rb_t + args.gamma * (1.0 - db_t) * next_val

                q_vals, _ = q(sb_t, h0)
                pred = q_vals.gather(-1, ab_t.unsqueeze(-1)).squeeze(-1)

                td = (pred - y) * mask_t
                loss = (td ** 2).sum() / mask_t.sum()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), 5.0); opt.step()

                # Soft target update
                with torch.no_grad():
                    for p, tp in zip(q.parameters(), tgt.parameters()):
                        tp.data.lerp_(p.data, args.tau)

        avg100 = np.mean(recent_returns) if len(recent_returns) >= 10 else ep_ret
        if avg100 > best_avg and len(recent_returns) >= 10:
            best_avg = avg100
            torch.save({k: v.cpu() for k, v in q.state_dict().items()},
                       args.out.replace(".pth", "_best.pth"))

        if (ep + 1) % 50 == 0:
            print(f"Ep {ep+1}/{args.episodes} | return={ep_ret:.0f} | avg100={avg100:.0f} | "
                  f"eps={epsilon:.3f} | buf={len(replay)} | {time.time()-start:.1f}s")

    torch.save({k: v.cpu() for k, v in q.state_dict().items()}, args.out)
    print(f"Saved: {args.out} (best avg100={best_avg:.0f})")


if __name__ == "__main__":
    main()
