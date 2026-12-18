import truck
import qp
import numpy as np
from state import State
from zcbf import following_distance_barrier
import dynamics

def acc_controller(x: State, a_l, b_l_max, tau_d, desired_vel, clf_gain, clf_relax_weight, zcbf_gain, tc):
    m_eff = truck.m_eff(tc)

    H, F, A, b, h_F, h, u_min, u_max = qp.qp_matrices(x, a_l, b_l_max, tau_d, desired_vel, clf_gain, clf_relax_weight, zcbf_gain, tc)
    z, status = qp.solve_qp(H, F, A, b, [m_eff, 1.0])
    if z is None:
        raise RuntimeError(f"QP solve failed: {status}; state={x}")

    u, delta = z
    cbf_margin = np.min((b - A @ z)[1:-3])
    return u, delta, h_F, h, cbf_margin, u_min, u_max

def recovery_controller(x: State, a_l, b_l_max, tau_d, desired_vel, clf_gain, zcbf_gain, tc):
    u_min = -truck.force_brake_max(tc)
    u_max = truck.force_drive_max(x.v_e)
    h_F, h, grads = following_distance_barrier(x, tc, b_l_max, tau_d)

    f_x = dynamics.f_x(x, a_l, tc)
    g_x = dynamics.g_x(tc)
    dx = f_x + g_x * u_min # eq:recoverycontroller
    
    dhF_dx = np.array([-tau_d, 0.0, 1.0]) - grads
    cbf_margin = np.min(dhF_dx @ dx + zcbf_gain * h_F)
    error = x.v_e - desired_vel
    delta = max(0.0, 2 * error * dx[0] + clf_gain * error**2) # eq:clfrelaxed
    return u_min, delta, h_F, h, cbf_margin, u_min, u_max