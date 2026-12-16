import truck

def controller(x, a_l, tc):
    v_e, v_l, D = x

    m_eff = truck.m_eff(tc)
    F_r = truck.force_resistance(tc)

    a_min = -(truck.force_brake_max(tc) - F_r) / m_eff
    a_max = (truck.force_drive_max(tc) - F_r) / m_eff

    # TODO: finish