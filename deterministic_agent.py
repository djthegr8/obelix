# --- AI DISCLOSURE ---
# Used AI/LLM for most of this code. 
# Gave the algorithm to the LLM, and asked it to write the code.
# Since its a basic algorithm with no RL, thought I could let AI do it.
# ----------------------

import numpy as np
from typing import List

ACTIONS: List[str] = ["L45", "L22", "FW", "R22", "R45"]

# Internal state to track oscillation when attached to the box
_wobble_step = 0

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _wobble_step

    ir_sensor = obs[16]
    stuck_flag = obs[17]

    # --- STATE 1: BOX IS ATTACHED ---
    if ir_sensor == 1:

        _wobble_step = (_wobble_step + 1) % 4
        # I'm using the "hack"
        if _wobble_step == 0:
            return "L22"  # Turn Left
        elif _wobble_step == 1:
            return "R22"   # Push it along that angle
        elif _wobble_step == 2:
            return "L22"  # Sweep hard to the Right
        else: # _wobble_step == 3
            return "R22"   # Push it along the new angle

    # --- STATE 2: GETTING UNSTUCK ---
    if stuck_flag == 1:
        # We hit a wall and don't have the box yet. Spin to clear.
        return "L45"

    # --- STATE 3: SEARCHING & APPROACHING ---
    # Prioritize sensors from front to sides to align straight to the object
    
    # Dead Ahead: Just go forward
    if obs[6] == 1 or obs[8] == 1:
        return "FW"
        
    # Slightly Left: Rotate a bit left
    if obs[4] == 1 or obs[2] == 1:
        return "L22"
        
    # Slightly Right: Rotate a bit right
    if obs[10] == 1 or obs[12] == 1:
        return "R22"
        
    # Far Left: Rotate hard left
    if obs[0] == 1:
        return "L45"
        
    # Far Right: Rotate hard right
    if obs[14] == 1:
        return "R45"

    # --- STATE 4: NO BOX SEEN ---
    # Spin in a wide circle to scan the entire room until a sensor pings
    return "L22"