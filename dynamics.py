import truck
import numpy as np

def f_x(x, a_l, tc):
    v_e = x.v_e
    v_l = x.v_l

    F_r = truck.force_resistance(tc, v_e)
    m_eff = truck.m_eff(tc)

    return np.ndarray([-F_r/m_eff, a_l, (v_l - v_e)])

def g_x(tc):
    m_eff = truck.m_eff(tc)

    return np.ndarray([1/m_eff, 0.0, 0.0])
    