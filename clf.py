from state import State
import numpy as np

def clf(x: State, desired_vel):
    v_e = x.v_e
    V = (v_e - desired_vel)**2 # eq:clfcandidate
    dV_dx = np.array([2.0 * (v_e - desired_vel), 0.0, 0.0])
    return V, dV_dx