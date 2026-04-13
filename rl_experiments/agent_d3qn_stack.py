"""Evaluation agent for D3QN with frame stacking (K=8).

Loads weights from weights_d3qn_stack_best.pth (or weights_d3qn_stack.pth)
next to this file.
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
_last_rng = None
def _load_once():
    global _model
    if _model is not None:
        return
    here = os.path.dirname(__file__)
    for name in ["simpler_d3qn_stack_best.pth"]:
        wpath = os.path.join(here, name)
        if os.path.exists(wpath):
            break
    else:
        raise FileNotFoundError("No D3QN stack weights found next to agent_d3qn_stack.py")
    m = D3QN_Stack()
    sd = torch.load(wpath, map_location="cpu")
    m.load_state_dict(sd, strict=True)
    m.eval()
    _model = m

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
    global _is_first, _last_rng
    _load_once()
    # Detect episode reset: if all sensors are 0 and stuck=0, likely a fresh reset
    # More robust: track the call count
    if (id(rng) != id(_last_rng)):
        reset_agent()
    _last_rng = rng
    s = _get_stacked(obs)
    x = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
    q = _model(x).squeeze(0).cpu().numpy()
    return ACTIONS[int(np.argmax(q))]


def reset_agent():
    """Call between episodes if using this agent in a custom eval loop."""
    global _is_first, _stack
    _is_first = True
    _stack = None
