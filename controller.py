import truck
import qp
import numpy as np
from state import State

def controller(x: State, a_l, b_l_max, tau_d, desired_vel, clf_gain, clf_relax_weight, zcbf_gain, tc):
    m_eff = truck.m_eff(tc)

    H, F, A, b, h_F, h, u_min, u_max = qp.qp_matrices(x, a_l, b_l_max, tau_d, desired_vel, clf_gain, clf_relax_weight, zcbf_gain, tc)
    z, status = qp.solve_qp(H, F, A, b, [m_eff, 1.0])
    if z is None:
        raise RuntimeError(f"QP solve failed: {status}; state={x}")

    u, delta = z
    cbf_margin = np.min((b - A @ z)[1:-3])
    return u, delta, h_F, h, cbf_margin, u_min, u_max
