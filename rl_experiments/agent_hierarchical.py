from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import os
from typing import List

ACTIONS: List[str] = ["L45", "L22", "FW", "R22", "R45"]

# ── Push Model ─────────────────────────────────────────────────────
class PushD3QN(nn.Module):
    def __init__(self, in_dim=18, n_actions=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, n_actions+1),
        )
    def forward(self, x):
        out = self.net(x)
        v, adv = out[:, :1], out[:, 1:]
        return v + (adv - adv.mean(dim=1, keepdim=True))

__push_model = None

# Search state
search_state = "FORWARD"
turn_timer = 0
turn_dir = "L45"
ppo = False
_last_action: Optional[int] = None
_repeat_count: int = 0

_MAX_REPEAT = 2
_CLOSE_Q_DELTA = 0.05

def load_models():
    global __push_model
    if __push_model is not None:
        return
        
    here = os.path.dirname(__file__) # Go up to CS780-OBELIX
    device = torch.device("cpu")
    
    pm = PushD3QN().to(device)
    # Use weights_push_nowall.pth from the root directory
    w_push = os.path.join(here, "weights_push_nowall.pth")
    if os.path.exists(w_push):
        sd = torch.load(w_push, map_location=device)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        pm.load_state_dict(sd, strict=True)
    pm.eval()
    __push_model = pm

def reset_agent():
    global search_state, turn_timer, ppo, _last_action, _repeat_count
    search_state = "FORWARD"
    turn_timer = 0
    ppo = False
    _last_action = None
    _repeat_count = 0

@torch.no_grad()
def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global search_state, turn_timer, turn_dir, ppo, _last_action, _repeat_count
    load_models()
    
    # MASTER OVERRIDE: Prevent the Push model or Search model from getting permanently stuck
    stuck = obs[17] > 0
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
        
    # 1. RL PUSH PHASE (Only when attached firmly - IR sensor)
    if obs[16] > 0:
        print("PUSH_PHASE")
        if not ppo:
            ppo = True
            return "FW"
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        q = __push_model(x).squeeze(0).cpu().numpy()
        best = int(np.argmax(q))
        # return ACTIONS[int(torch.argmax(qs).item())]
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
    else:
        ppo = False
    # 2. APPROACH PHASE (Box is visible on sonars, but not attached)
    if np.any(obs[:16] > 0):
        print("APPROACH_PHASE")
        if (rng.random() < 0.2):
            return "FW"
        # Indices 0..3 (Far Left) and 8..11 (Near Left)
        left_visible = np.any(obs[0:4] > 0) or np.any(obs[8:12] > 0)
        # Indices 4..7 (Far Right) and 12..15 (Near Right)
        right_visible = np.any(obs[4:8] > 0) or np.any(obs[12:16] > 0)
        
        if left_visible and not right_visible:
            return "L22"  # Gentle steer left
        elif right_visible and not left_visible:
            return "R22"  # Gentle steer right
        else:
            return "FW"   # Target is ahead, drive straight
            
    # 3. HEURISTIC SEARCH PHASE (Blind)
    return "FW"
