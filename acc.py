from params import R, ROLLING_RESISTANCE, AIR_DRAG, G, FRICTION, P_MAX 
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from controller import controller
from state import State

def closed_loop_dynamics(t, x: State, a_l, tc) :
    u = controller(x, a_l, tc)
    f_x = f_x(x, a_l, tc)
    g_x = g_x(tc)

    return f_x + (g_x * u) # eq:castate

def sim():
    print(f"acc sim {R}")
    # TODO: include similar sim to Ames where v_l is changing over time

if __name__ == "__main__":
    sim()