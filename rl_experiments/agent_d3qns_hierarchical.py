"""Hierarchical agent using D3QN with frame stacking (K=8).

Uses a stuck override and heuristic blind movement (forward),
otherwise relies on the ML policy.
"""

from __future__ import annotations
from typing import List, Optional
from collections import deque
import os
import numpy as np
import torch
import torch.nn as nn

ACTIONS: List[str] = ["L45", "L22", "FW", "R22", "R45"]
OBS_DIM = 18
STACK_K = 8
IN_DIM = OBS_DIM * STACK_K

class D3QN_Stack(nn.Module):
    def __init__(self, in_dim=IN_DIM, n_actions=5):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
        )
        self.val = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.adv = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_actions))

    def forward(self, x):
        h = self.shared(x)
        v = self.val(h)
        a = self.adv(h)
        return v + (a - a.mean(dim=1, keepdim=True))

_model: Optional[D3QN_Stack] = None
_stack: Optional[deque] = None
_is_first: bool = True

search_state = "FORWARD"
turn_timer = 0
turn_dir = "L45"

def _load_once():
    global _model
    if _model is not None:
        return
    here = os.path.dirname(__file__)
    for name in ["difficult_d3qn_stack_best.pth"]:
        wpath = os.path.join(here, name)
        if os.path.exists(wpath):
            m = D3QN_Stack()
            sd = torch.load(wpath, map_location="cpu")
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            m.load_state_dict(sd, strict=True)
            m.eval()
            _model = m
            return
    raise FileNotFoundError("No D3QN stack weights found next to this agent.")

def _get_stacked(obs: np.ndarray) -> np.ndarray:
    global _stack, _is_first
    if _stack is None or _is_first:
        _stack = deque(maxlen=STACK_K)
        for _ in range(STACK_K):
            _stack.append(obs.copy())
        _is_first = False
    else:
        _stack.append(obs.copy())
    return np.concatenate(list(_stack)).astype(np.float32)

@torch.no_grad()
def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _is_first, search_state, turn_timer, turn_dir
    _load_once()
    
    stuck = obs[17] > 0
    blind = not np.any(obs[:17] > 0)  # sonars (0-15) and IR (16) are clear

    # 1. Stuck Override (Turn and Escape sequence to avoid permanent lock)
    if stuck and search_state not in ["TURN", "ESCAPE_FW"]:
        search_state = "TURN"
        turn_timer = rng.integers(3, 8)
        turn_dir = rng.choice(["L45", "R45"])
            
    if search_state == "TURN":
        turn_timer -= 1
        if turn_timer <= 0:
            search_state = "ESCAPE_FW"
        _get_stacked(obs)  # Keep feeding stack so ML model maintains context
        return turn_dir
        
    if search_state == "ESCAPE_FW":
        search_state = "FORWARD"
        _get_stacked(obs)
        return "FW"

    # 2. Blind Heuristic (Just drive forward if there is nothing to see)
    if blind:
        _get_stacked(obs)
        return "FW"
        
    # 3. ML Policy Evaluation
    s = _get_stacked(obs)
    x = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
    q = _model(x).squeeze(0).cpu().numpy()
    return ACTIONS[int(np.argmax(q))]

def reset_agent():
    """Call between episodes if using this agent in a custom eval loop."""
    global _is_first, _stack, search_state, turn_timer
    _is_first = True
    _stack = None
    search_state = "FORWARD"
    turn_timer = 0
