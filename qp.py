from state import State
from clf import clf
import zcbf
import truck
import dynamics
import numpy as np
import osqp
from scipy import sparse

def qp_matrices(x: State, a_l, b_l_max, tau_d, desired_vel, clf_gain, clf_relax_weight, zcbf_gain, tc):
    v_e = x.v_e

    F_r = truck.force_resistance(tc, v_e)
    F_brake_max = truck.force_brake_max(tc)
    F_drive_max = truck.force_drive_max(v_e)
    m_eff = truck.m_eff(tc)

    f_x = dynamics.f_x(x, a_l, tc)
    g_x = dynamics.g_x(tc)

    # clf (soft constraints)
    V, dV_dx = clf(x, desired_vel)
    Lf_V = dV_dx @ f_x
    Lg_V = dV_dx @ g_x
    A_clf = np.array([Lg_V, -1.0]) # eq:aclf
    b_clf = -Lf_V - clf_gain * V # eq:bclf

    # cbf (hard constraints)
    h_F, h, grads = zcbf.following_distance_barrier(x, tc, b_l_max, tau_d)
    dh_dx = np.array([-tau_d, 0.0, 1.0])
    dhF_dx = dh_dx - grads
    Lf_hF = dhF_dx @ f_x # eq:Lfhfx
    Lg_hF = dhF_dx @ g_x # eq:Lghfx
    A_fcbf = np.column_stack((-Lg_hF, np.zeros(len(Lg_hF)))) # eq:afcbf
    b_fcbf = Lf_hF + zcbf_gain * h_F # eq:bfcbf

    u_min = -F_brake_max # eq:controlbounds
    u_max = F_drive_max # eq:controlbounds
    A_fc = np.array([[1.0, 0.0], [-1.0, 0.0]]) # eq:afc
    b_fc = np.array([F_drive_max, F_brake_max]) # eq:bfc
    A_delta = np.array([0.0, -1.0]) # relaxation param

    # eq:qp
    A = np.vstack((A_clf, A_fcbf, A_fc, A_delta))
    b = np.concatenate(([b_clf], b_fcbf, b_fc, [0.0]))
    H = 2.0 * np.array([[1.0 / m_eff**2, 0.0], [0.0, clf_relax_weight]]) # eq:qphxfx
    F = -2.0 * np.array([F_r / m_eff**2, 0.0]) # eq:qphxfx
    return H, F, A, b, h_F, h, u_min, u_max

def solve_qp(H, F, A, b, scale):
    # from example https://osqp.org/wasm/
    S = np.diag(scale)
    P = sparse.csc_matrix(S.T @ H @ S)
    q = S.T @ F
    A_scaled = A @ S
    l = np.full(len(b), -np.inf)

    row_scale = np.maximum(np.max(np.abs(A_scaled), axis=1), 1.0)
    A_scaled = sparse.csc_matrix(A_scaled / row_scale[:, None])
    b_scaled = b / row_scale

    prob = osqp.OSQP()
    prob.setup(P, q, A_scaled, l, b_scaled, verbose=False, eps_abs=1e-8, eps_rel=1e-8, max_iter=150000, polishing=False)
    res = prob.solve()

    solved = res.info.status == "solved"
    if not solved:
        return None, res.info.status
    z = S @ res.x
    if not np.all(np.isfinite(z)):
        return None, "nonfinite sol"
    return z, "solved"
