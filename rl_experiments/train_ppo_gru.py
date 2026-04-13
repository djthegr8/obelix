"""PPO with GRU actor-critic for end-to-end OBELIX.

On-policy: collects rollouts episode by episode, then does PPO updates
with GAE. GRU provides memory for the POMDP.

Example:
  python rl_experiments/train_ppo_gru.py --obelix_py obelix.py --out rl_experiments/weights_ppo_gru.pth --episodes 3000
"""

from __future__ import annotations
import argparse, random, time, os
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from tqdm import tqdm

ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
OBS_DIM = 18
N_ACTIONS = 5


# ── Actor-Critic with GRU ──────────────────────────────────────────
class ActorCriticGRU(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, hidden=64, n_actions=N_ACTIONS):
        super().__init__()
        self.hidden_size = hidden
        self.embed = nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU())
        self.gru = nn.GRU(64, hidden, batch_first=True)
        self.policy_head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, n_actions))
        self.value_head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, h=None):
        """x: (B, T, obs_dim). Returns logits (B,T,A), values (B,T,1), h_out."""
        e = self.embed(x)
        o, h_out = self.gru(e, h)
        logits = self.policy_head(o)
        values = self.value_head(o)
        return logits, values, h_out

    def init_hidden(self, batch=1):
        return torch.zeros(1, batch, self.hidden_size)

    def get_action(self, obs, h):
        """Single step: obs (obs_dim,), h (1,1,H). Returns action, log_prob, value, h_out."""
        x = obs.unsqueeze(0).unsqueeze(0)  # (1,1,D)
        logits, values, h_out = self.forward(x, h)
        dist = Categorical(logits=logits[:, -1, :])
        action = dist.sample()
        return action.item(), dist.log_prob(action).item(), values[:, -1, 0].item(), h_out


# ── Rollout buffer ─────────────────────────────────────────────────
class RolloutBuffer:
    def __init__(self):
        self.episodes = []

    def clear(self):
        self.episodes = []

    def add_episode(self, obs, actions, rewards, log_probs, values, dones):
        self.episodes.append({
            "obs": np.array(obs, dtype=np.float32),
            "actions": np.array(actions, dtype=np.int64),
            "rewards": np.array(rewards, dtype=np.float32),
            "log_probs": np.array(log_probs, dtype=np.float32),
            "values": np.array(values, dtype=np.float32),
            "dones": np.array(dones, dtype=np.float32),
        })

    def compute_gae(self, gamma, lam):
        """Compute advantages and returns for all episodes."""
        all_obs, all_actions, all_log_probs, all_advantages, all_returns = [], [], [], [], []
        for ep in self.episodes:
            T = len(ep["actions"])
            advantages = np.zeros(T, dtype=np.float32)
            last_gae = 0.0
            for t in reversed(range(T)):
                if t == T - 1:
                    next_value = 0.0  # Terminal or truncated
                else:
                    next_value = ep["values"][t + 1]
                delta = ep["rewards"][t] + gamma * next_value * (1.0 - ep["dones"][t]) - ep["values"][t]
                last_gae = delta + gamma * lam * (1.0 - ep["dones"][t]) * last_gae
                advantages[t] = last_gae
            returns = advantages + ep["values"]
            all_obs.append(ep["obs"])
            all_actions.append(ep["actions"])
            all_log_probs.append(ep["log_probs"])
            all_advantages.append(advantages)
            all_returns.append(returns)

        return (np.concatenate(all_obs), np.concatenate(all_actions),
                np.concatenate(all_log_probs), np.concatenate(all_advantages),
                np.concatenate(all_returns))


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
    ap.add_argument("--out", type=str, default="rl_experiments/weights_ppo_gru.pth")
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--difficulty", type=int, default=0)
    ap.add_argument("--wall_obstacles", action="store_true")
    ap.add_argument("--box_speed", type=int, default=2)
    ap.add_argument("--scaling_factor", type=int, default=5)
    ap.add_argument("--arena_size", type=int, default=500)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae_lambda", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--clip_eps", type=float, default=0.2)
    ap.add_argument("--entropy_coeff", type=float, default=0.01)
    ap.add_argument("--vf_coeff", type=float, default=0.5)
    ap.add_argument("--ppo_epochs", type=int, default=4)
    ap.add_argument("--mini_batch_size", type=int, default=512)
    ap.add_argument("--rollout_episodes", type=int, default=10, help="Episodes per PPO update")
    ap.add_argument("--reward_scale", type=float, default=50.0)
    ap.add_argument("--max_grad_norm", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cpu")
    OBELIX = import_obelix(args.obelix_py)

    model = ActorCriticGRU().to(device)
    opt = optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    buffer = RolloutBuffer()

    best_avg = -1e9
    recent_returns = deque(maxlen=100)
    total_ep = 0

    n_updates = args.episodes // args.rollout_episodes

    for update in tqdm(range(n_updates)):
        buffer.clear()
        update_returns = []

        for _ in range(args.rollout_episodes):
            env = OBELIX(scaling_factor=args.scaling_factor, arena_size=args.arena_size,
                         max_steps=args.max_steps, wall_obstacles=args.wall_obstacles,
                         difficulty=args.difficulty, box_speed=args.box_speed,
                         seed=args.seed + total_ep)
            raw_obs = env.reset(seed=args.seed + total_ep)
            total_ep += 1

            obs_list, act_list, rew_list, lp_list, val_list, done_list = [], [], [], [], [], []
            h = model.init_hidden(1).to(device)
            ep_ret = 0.0

            for _ in range(args.max_steps):
                obs_t = torch.as_tensor(raw_obs, dtype=torch.float32)
                with torch.no_grad():
                    a, lp, v, h = model.get_action(obs_t, h)

                raw_obs2, r, done = env.step(ACTIONS[a], render=False)
                ep_ret += float(r)
                shaped_r = -0.1
                if r > 0: shaped_r += float(r)
                else: shaped_r += float(r) / 5.0

                r_scaled = float(shaped_r) / 10.0

                obs_list.append(raw_obs.copy())
                act_list.append(a)
                rew_list.append(r_scaled)
                lp_list.append(lp)
                val_list.append(v)
                done_list.append(float(done))

                raw_obs = raw_obs2
                if done:
                    break

            buffer.add_episode(obs_list, act_list, rew_list, lp_list, val_list, done_list)
            recent_returns.append(ep_ret)
            update_returns.append(ep_ret)

        # Compute GAE
        all_obs, all_actions, all_old_lp, all_adv, all_ret = buffer.compute_gae(args.gamma, args.gae_lambda)

        # Normalize advantages
        all_adv = (all_adv - all_adv.mean()) / (all_adv.std() + 1e-8)

        # Convert to tensors
        obs_t = torch.as_tensor(all_obs, device=device)
        act_t = torch.as_tensor(all_actions, device=device)
        old_lp_t = torch.as_tensor(all_old_lp, device=device)
        adv_t = torch.as_tensor(all_adv, device=device)
        ret_t = torch.as_tensor(all_ret, device=device)

        N = len(all_obs)

        # PPO update (flat, not recurrent through GRU for simplicity — use single-step)
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(N)
            for start in range(0, N, args.mini_batch_size):
                end = min(start + args.mini_batch_size, N)
                idx = perm[start:end]

                mb_obs = obs_t[idx].unsqueeze(1)  # (B, 1, D) for single-step GRU
                mb_act = act_t[idx]
                mb_old_lp = old_lp_t[idx]
                mb_adv = adv_t[idx]
                mb_ret = ret_t[idx]

                h0 = model.init_hidden(len(idx)).to(device)
                logits, values, _ = model(mb_obs, h0)
                logits = logits.squeeze(1)  # (B, A)
                values = values.squeeze(1).squeeze(-1)  # (B,)

                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(mb_act)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_lp - mb_old_lp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1 - args.clip_eps, 1 + args.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.functional.mse_loss(values, mb_ret)

                loss = policy_loss + args.vf_coeff * value_loss - args.entropy_coeff * entropy

                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                opt.step()

        avg100 = np.mean(recent_returns) if len(recent_returns) >= 10 else np.mean(update_returns)
        if avg100 > best_avg and len(recent_returns) >= 10:
            best_avg = avg100
            torch.save({k: v.cpu() for k, v in model.state_dict().items()},
                       args.out.replace(".pth", "_best.pth"))

        if (update + 1) % 10 == 0:
            print(f"Update {update+1}/{n_updates} (ep {total_ep}) | "
                  f"batch_avg={np.mean(update_returns):.0f} | avg100={avg100:.0f} | best={best_avg:.0f}")

    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, args.out)
    print(f"Saved: {args.out} (best avg100={best_avg:.0f})")


if __name__ == "__main__":
    main()
