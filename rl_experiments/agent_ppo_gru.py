"""Evaluation agent for PPO+GRU.

Loads weights from weights_ppo_gru_best.pth (or weights_ppo_gru.pth)
next to this file. Maintains GRU hidden state across steps.
"""

from __future__ import annotations
from typing import List, Optional
import os
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

ACTIONS: List[str] = ["L45", "L22", "FW", "R22", "R45"]
OBS_DIM = 18
N_ACTIONS = 5


class ActorCriticGRU(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, hidden=64, n_actions=N_ACTIONS):
        super().__init__()
        self.hidden_size = hidden
        self.embed = nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU())
        self.gru = nn.GRU(64, hidden, batch_first=True)
        self.policy_head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, n_actions))
        self.value_head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, h=None):
        e = self.embed(x)
        o, h_out = self.gru(e, h)
        logits = self.policy_head(o)
        values = self.value_head(o)
        return logits, values, h_out

    def init_hidden(self, batch=1):
        return torch.zeros(1, batch, self.hidden_size)


_model: Optional[ActorCriticGRU] = None
_hidden: Optional[torch.Tensor] = None
_step_count: int = 0


def _load_once():
    global _model
    if _model is not None:
        return
    here = os.path.dirname(__file__)
    for name in ["wpgrufix.pth"]:
        wpath = os.path.join(here, name)
        if os.path.exists(wpath):
            break
    else:
        raise FileNotFoundError("No PPO+GRU weights found next to agent_ppo_gru.py")
    m = ActorCriticGRU()
    sd = torch.load(wpath, map_location="cpu")
    m.load_state_dict(sd, strict=True)
    m.eval()
    _model = m


@torch.no_grad()
def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _hidden, _step_count
    _load_once()

    if _step_count == 0 or _hidden is None:
        _hidden = _model.init_hidden(1)

    x = torch.as_tensor(obs, dtype=torch.float32).view(1, 1, -1)
    logits, _, _hidden = _model(x, _hidden)
    # Greedy for evaluation
    a = int(torch.argmax(logits[:, -1, :]).item())
    _step_count += 1

    return ACTIONS[a]


def reset_agent():
    """Call between episodes if using this agent in a custom eval loop."""
    global _hidden, _step_count
    _hidden = None
    _step_count = 0
