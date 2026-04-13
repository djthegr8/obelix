"""PPO with Recurrent GRU actor-critic for end-to-end OBELIX.

On-policy: collects rollouts episode by episode, then does PPO updates
with GAE. This version properly maintains the GRU memory state during
updates instead of breaking trajectories into single flat steps.

Example:
  python rl_experiments/train_ppo_gru_recurrent.py --obelix_py obelix.py --out rl_experiments/weights_ppo_gru_rec.pth --episodes 3000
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
class RecurrentRolloutBuffer:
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

    def get_padded_data(self, gamma, lam):
        """Compute advantages and return padded sequences for recurrent update."""
        all_obs, all_actions, all_old_lp, all_adv, all_ret, all_masks = [], [], [], [], [], []
        max_len = max([len(ep["actions"]) for ep in self.episodes]) if self.episodes else 0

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

            pad_len = max_len - T
            obs = np.pad(ep["obs"], ((0, pad_len), (0, 0)), 'constant')
            actions = np.pad(ep["actions"], (0, pad_len), 'constant')
            lps = np.pad(ep["log_probs"], (0, pad_len), 'constant')
            adv = np.pad(advantages, (0, pad_len), 'constant')
            ret = np.pad(returns, (0, pad_len), 'constant')
            mask = np.pad(np.ones(T, dtype=np.float32), (0, pad_len), 'constant')

            all_obs.append(obs)
            all_actions.append(actions)
            all_old_lp.append(lps)
            all_adv.append(adv)
            all_ret.append(ret)
            all_masks.append(mask)

        return (np.array(all_obs), np.array(all_actions),
                np.array(all_old_lp), np.array(all_adv),
                np.array(all_ret), np.array(all_masks))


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
    ap.add_argument("--out", type=str, default="rl_experiments/weights_ppo_gru_rec.pth")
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
    ap.add_argument("--clip_eps", type=float, default=0.3)
    ap.add_argument("--entropy_coeff", type=float, default=0.1)
    ap.add_argument("--vf_coeff", type=float, default=0.5)
    ap.add_argument("--ppo_epochs", type=int, default=4)
    ap.add_argument("--ep_batch_size", type=int, default=2, help="Number of episodes per mini-batch for sequence training")
    ap.add_argument("--rollout_episodes", type=int, default=10, help="Episodes per PPO update")
    ap.add_argument("--max_grad_norm", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cpu")
    OBELIX = import_obelix(args.obelix_py)

    model = ActorCriticGRU().to(device)
    # load from path
    sd = torch.load("./rl_experiments/weights_ppo_gru_rec.pth", map_location="cpu")
    model.load_state_dict(sd, strict=True)
    opt = optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    buffer = RecurrentRolloutBuffer()

    best_avg = -1e9
    recent_returns = deque(maxlen=5000)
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
                shaped_r = -20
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

        # Compute GAE and get padded sequence tensors
        all_obs, all_actions, all_old_lp, all_adv, all_ret, all_masks = buffer.get_padded_data(args.gamma, args.gae_lambda)

        # Convert to tensors
        obs_t = torch.as_tensor(all_obs, device=device)       # (N_ep, Seq, ObsDim)
        act_t = torch.as_tensor(all_actions, device=device)   # (N_ep, Seq)
        old_lp_t = torch.as_tensor(all_old_lp, device=device) # (N_ep, Seq)
        adv_t = torch.as_tensor(all_adv, device=device)       # (N_ep, Seq)
        ret_t = torch.as_tensor(all_ret, device=device)       # (N_ep, Seq)
        mask_t = torch.as_tensor(all_masks, device=device)    # (N_ep, Seq)

        # Normalize advantages over VALID (unmasked) steps only
        flat_adv = adv_t[mask_t == 1]
        adv_t = (adv_t - flat_adv.mean()) / (flat_adv.std() + 1e-8)

        N_ep = len(all_obs)

        # Proper Recurrent PPO update (Batched across episodes, forward over full sequences)
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(N_ep)
            for start in range(0, N_ep, args.ep_batch_size):
                end = min(start + args.ep_batch_size, N_ep)
                idx = perm[start:end]

                mb_obs = obs_t[idx]
                mb_act = act_t[idx]
                mb_old_lp = old_lp_t[idx]
                mb_adv = adv_t[idx]
                mb_ret = ret_t[idx]
                mb_mask = mask_t[idx]

                # Initialize hidden state at the BEGINNING of the episode chunks
                h0 = model.init_hidden(len(idx)).to(device)
                
                # Pass full sequence through model
                logits, values, _ = model(mb_obs, h0)
                logits = logits  # (B, Seq, A)
                values = values.squeeze(-1)  # (B, Seq)

                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(mb_act)
                entropy = dist.entropy()

                ratio = torch.exp(new_lp - mb_old_lp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1 - args.clip_eps, 1 + args.clip_eps) * mb_adv
                
                # Calculate raw losses
                policy_loss_raw = -torch.min(surr1, surr2)
                value_loss_raw = nn.functional.mse_loss(values, mb_ret, reduction='none')

                # Mask out padding to compute actual losses
                active_steps = mb_mask.sum()
                policy_loss = (policy_loss_raw * mb_mask).sum() / active_steps
                value_loss = (value_loss_raw * mb_mask).sum() / active_steps
                entropy_loss = (entropy * mb_mask).sum() / active_steps

                loss = policy_loss + args.vf_coeff * value_loss - args.entropy_coeff * entropy_loss

                opt.zero_grad()
                loss.backward()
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
