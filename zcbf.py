import numpy as np
import truck

def stopping_distance_reduction(v_e, v_l, b_e, b_l_max):
    T_e = v_e / b_e # eq:te
    T_l = v_l / b_l_max # eq:tl

    cases = []

    # rel dist stays 0 (t = 0)
    cases.append((0.0, np.zeros(3)))

    # lead vehicle stopped - eq:delta1max
    d1_dist = (v_e**2 / (2*b_e)) - (v_l**2 / (2*b_l_max))
    d1_grad = np.array([v_e / b_e, -v_l / b_l_max, 0.0])
    cases.append((d1_dist, d1_grad))

    # ego braking more than lead - eq:delta2max
    if b_e > b_l_max:
        t = (v_e - v_l) / (b_e - b_l_max)
        if t > 0 and t < min(T_e, T_l):
            d2_dist = (v_e - v_l)**2 / (2*(b_e - b_l_max))
            d2_grad = np.array([(v_e - v_l) / (b_e - b_l_max), -(v_e - v_l) / (b_e - b_l_max), 0.0])
            cases.append((d2_dist, d2_grad))

    max_dist = max(dist for dist, _ in cases)

    # ties
    res = np.unique(np.stack([grad for dist, grad in cases if max_dist == dist]), axis=0)
    return max_dist, res

def following_distance_barrier(x, tc, b_l_max, tau_d):
    v_e = x.v_e
    v_l = x.v_l
    D = x.D

    b_e = truck.b_e(tc)

    max_dist, grads = stopping_distance_reduction(v_e, v_l, b_e, b_l_max)
    h = D - tau_d * v_e # eq:candidatezcbf
    h_F = h - max_dist # eq:hFx
    return h_F, h, grads 

