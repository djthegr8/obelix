"""Evaluation agent for DRQN (GRU-based recurrent Q-network).

Loads weights from weights_drqn_best.pth (or weights_drqn.pth) next to this file.
Maintains GRU hidden state across steps within an episode.
"""

from __future__ import annotations
from typing import List, Optional
import os
import numpy as np
import torch
import torch.nn as nn

ACTIONS: List[str] = ["L45", "L22", "FW", "R22", "R45"]
OBS_DIM = 18


class DRQN(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, hidden=64, n_actions=5):
        super().__init__()
        self.hidden_size = hidden
        self.embed = nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU())
        self.gru = nn.GRU(64, hidden, batch_first=True)
        self.val = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))
        self.adv = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, n_actions))

    def forward(self, x, h=None):
        e = self.embed(x)
        o, h_out = self.gru(e, h)
        v = self.val(o)
        a = self.adv(o)
        q = v + (a - a.mean(dim=-1, keepdim=True))
        return q, h_out

    def init_hidden(self, batch=1):
        return torch.zeros(1, batch, self.hidden_size)


_model: Optional[DRQN] = None
_hidden: Optional[torch.Tensor] = None
_step_count: int = 0


def _load_once():
    global _model
    if _model is not None:
        return
    here = os.path.dirname(__file__)
    for name in ["weights_drqn_shaping_proper.pth"]:
        wpath = os.path.join(here, name)
        if os.path.exists(wpath):
            break
    else:
        raise FileNotFoundError("No DRQN weights found next to agent_drqn.py")
    m = DRQN()
    sd = torch.load(wpath, map_location="cpu")
    m.load_state_dict(sd, strict=True)
    m.eval()
    _model = m


@torch.no_grad()
def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _hidden, _step_count
    _load_once()

    # Reset hidden state at the start of each episode
    if _step_count == 0 or _hidden is None:
        _hidden = _model.init_hidden(1)

    x = torch.as_tensor(obs, dtype=torch.float32).view(1, 1, -1)
    qv, _hidden = _model(x, _hidden)
    a = int(torch.argmax(qv[:, -1, :]).item())
    _step_count += 1

    return ACTIONS[a]


def reset_agent():
    """Call between episodes if using this agent in a custom eval loop."""
    global _hidden, _step_count
    _hidden = None
    _step_count = 0
