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

# Trackers (SLAM-Lite)
_rel_x = 0.0
_rel_y = 0.0
_rel_theta = 0.0
_last_executed_action = None
_box_x = None
_box_y = None
_sweep_dir = "R45"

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
    global _rel_x, _rel_y, _rel_theta, _last_executed_action, _box_x, _box_y, _sweep_dir
    _hidden = None
    _step_count = 0
    search_state = "FORWARD"
    turn_timer = 0
    _last_action = None
    _repeat_count = 0
    _rel_x, _rel_y, _rel_theta = 0.0, 0.0, 0.0
    _last_executed_action = None
    _box_x, _box_y = None, None
    _sweep_dir = "R45"

@torch.no_grad()
def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _hidden, _step_count, search_state, turn_timer, turn_dir, _last_action, _repeat_count
    global _rel_x, _rel_y, _rel_theta, _last_executed_action, _box_x, _box_y, _sweep_dir
    _load_once()

    stuck = obs[17] > 0
    is_attached = obs[16] > 0
    box_visible = np.any(obs[:16] > 0)

    # 1. Integrate Dead-Reckoning
    if _last_executed_action is not None:
        if _last_executed_action == "L45": _rel_theta -= 45
        elif _last_executed_action == "L22": _rel_theta -= 22
        elif _last_executed_action == "R22": _rel_theta += 22
        elif _last_executed_action == "R45": _rel_theta += 45
        _rel_theta %= 360
        
        # If not stuck, we moved forward
        if not stuck:
            _rel_x += 5.0 * np.cos(np.deg2rad(_rel_theta))
            _rel_y += 5.0 * np.sin(np.deg2rad(_rel_theta))

    # 2. Update Box Memory
    if box_visible:
        angles = [-112, -68, -45, -22, 22, 45, 68, 112]
        best_angle = None
        dist = 0.0
        for i in range(8):
            if obs[i] > 0:
                best_angle = angles[i]
                dist = 30.0
                break
            elif obs[i+8] > 0:
                best_angle = angles[i]
                dist = 15.0
                break
        
        if best_angle is not None:
            abs_angle = _rel_theta + best_angle
            _box_x = _rel_x + dist * np.cos(np.deg2rad(abs_angle))
            _box_y = _rel_y + dist * np.sin(np.deg2rad(abs_angle))
    
    # Clear box memory if attached, so we don't accidentally drive back to old coords later
    if is_attached:
        _box_x, _box_y = None, None

    # Reset hidden state at the start of each episode
    if _step_count == 0 or _hidden is None:
        _hidden = _model.init_hidden(1)

    x = torch.as_tensor(obs, dtype=torch.float32).view(1, 1, -1)
    qv, _hidden = _model(x, _hidden)
    q = qv[:, -1, :].squeeze(0).cpu().numpy()
    _step_count += 1

    # 3. STUCK OVERRIDE (Context-Aware & Systematic)
    if stuck:
        if search_state not in ["TURN", "ESCAPE_FW"]:
            search_state = "TURN"
            if is_attached or box_visible:
                # Gentle pivot
                turn_timer = 1 
                turn_dir = rng.choice(["L22", "R22"])
            else:
                # Systematic Sweep (135 degrees) instead of random bounce
                turn_timer = 3
                turn_dir = _sweep_dir
                _sweep_dir = "L45" if _sweep_dir == "R45" else "R45"
            
    if search_state == "TURN":
        turn_timer -= 1
        if turn_timer <= 0:
            search_state = "ESCAPE_FW"
        _last_executed_action = turn_dir
        return turn_dir
        
    if search_state == "ESCAPE_FW":
        search_state = "FORWARD"
        _last_executed_action = "FW"
        return "FW"

    # 4. DRQN PHASE (If box is visible or attached)
    if box_visible or is_attached:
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
        action = ACTIONS[best]
        _last_executed_action = action
        return action

    # 5. BOX MEMORY RECOVERY (Box completely out of sight, but we remember it)
    if _box_x is not None:
        dx = _box_x - _rel_x
        dy = _box_y - _rel_y
        dist = np.hypot(dx, dy)
        
        if dist < 10.0:
            # We reached the visual memory, but it's not here
            _box_x, _box_y = None, None
        else:
            target_angle = np.rad2deg(np.arctan2(dy, dx))
            angle_diff = (target_angle - _rel_theta + 180) % 360 - 180
            
            if abs(angle_diff) < 11: action = "FW"
            elif angle_diff < -22: action = "L45"
            elif angle_diff < -11: action = "L22"
            elif angle_diff > 22: action = "R45"
            else: action = "R22"
            
            _last_executed_action = action
            return action

    # 6. BLIND SYSTEMATIC SEARCH PHASE (FORWARD until wall-bounce)
    _last_action = None
    _last_executed_action = "FW"
    return "FW"
