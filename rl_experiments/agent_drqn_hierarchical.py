"""Hierarchical agent using DRQN for Box Approach + Push, and Heuristic for Blind Search.

Loads weights from weights_drqn_shaping_proper.pth next to this file.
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

# Search State
search_state = "FORWARD"
turn_timer = 0
turn_dir = "L45"

_last_action: Optional[int] = None
_repeat_count: int = 0
_MAX_REPEAT = 2
_CLOSE_Q_DELTA = 0.05

def _load_once():
    global _model
    if _model is not None:
        return
    here = os.path.dirname(__file__)
    wpath = os.path.join(here, "weights_drqn_shaping_proper.pth")
    if not os.path.exists(wpath):
        raise FileNotFoundError(f"Weights not found at {wpath}")
    m = DRQN()
    sd = torch.load(wpath, map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    m.load_state_dict(sd, strict=True)
    m.eval()
    _model = m

def reset_agent():
    """Call between episodes."""
    global _hidden, _step_count, search_state, turn_timer, _last_action, _repeat_count
    _hidden = None
    _step_count = 0
    search_state = "FORWARD"
    turn_timer = 0
    _last_action = None
    _repeat_count = 0

@torch.no_grad()
def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _hidden, _step_count, search_state, turn_timer, turn_dir, _last_action, _repeat_count
    _load_once()

    if _step_count == 0 or _hidden is None:
        _hidden = _model.init_hidden(1)
    x = torch.as_tensor(obs, dtype=torch.float32).view(1, 1, -1)
    qv, _hidden = _model(x, _hidden)
    q = qv[:, -1, :].squeeze(0).cpu().numpy()
    _step_count += 1

    stuck = obs[17] > 0
    is_attached = obs[16] > 0
    box_visible = np.any(obs[:16] > 0)
    # drqn doesnt get unstuck properly
    if stuck:
        if search_state not in ["TURN", "ESCAPE_FW"]:
            search_state = "TURN"
            if is_attached or box_visible:
                turn_timer = 1 
                turn_dir = rng.choice(["L22", "R22"])
            else:
                turn_timer = rng.integers(3, 8)
                turn_dir = rng.choice(["L45", "R45"])
            
    if search_state == "TURN":
        turn_timer -= 1
        if turn_timer <= 0:
            search_state = "ESCAPE_FW"
        return turn_dir
        
    if search_state == "ESCAPE_FW":
        search_state = "FORWARD"
        return "FW"

    # Use drqn here
    if np.any(obs[:16] > 0) or is_attached:
        best = int(np.argmax(q))
        
        if _last_action is not None:
            order = np.argsort(-q)
            best_q, second_q = float(q[order[0]]), float(q[order[1]])
            if (best_q - second_q) < _CLOSE_Q_DELTA:
                if _repeat_count < _MAX_REPEAT:
                    best = _last_action
                    _repeat_count += 1
                else:
                    _repeat_count = 0
            else:
                _repeat_count = 0

        _last_action = best
        return ACTIONS[best]

    _last_action = None
    return "FW"
