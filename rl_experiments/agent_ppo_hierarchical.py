from __future__ import annotations
import os
import numpy as np
import torch
import torch.nn as nn
from typing import List, Optional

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
_last_rng = None

search_state = "FORWARD"
turn_timer = 0
turn_dir = "L45"

def _load_once():
    global _model
    if _model is not None:
        return
    here = os.path.dirname(__file__)
    for name in ["ppo_trained.pth"]:
        wpath = os.path.join(here, name)
        if os.path.exists(wpath):
            m = ActorCriticGRU()
            sd = torch.load(wpath, map_location="cpu")
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            m.load_state_dict(sd, strict=False)
            m.eval()
            _model = m
            return
    raise FileNotFoundError("No PPO GRU weights found")

@torch.no_grad()
def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _model, _hidden, search_state, turn_timer, turn_dir, _last_rng

    _load_once()
    
    if id(rng) != id(_last_rng):
        reset_agent()
    _last_rng = rng

    if _hidden is None:
        _hidden = _model.init_hidden(1).to(torch.device("cpu"))
        
    stuck = obs[17] > 0
    blind = not np.any(obs[:17] > 0)

    obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    logits, _, _hidden = _model(obs_t, _hidden)

    if stuck and search_state not in ["TURN", "ESCAPE_FW"]:
        search_state = "TURN"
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

    if blind:
        return "FW"
        
    action_idx = int(torch.argmax(logits[0, -1, :]).item())
    return ACTIONS[action_idx]

def reset_agent():
    global search_state, turn_timer, _hidden, _last_rng
    search_state = "FORWARD"
    turn_timer = 0
    _hidden = None
    _last_rng = None