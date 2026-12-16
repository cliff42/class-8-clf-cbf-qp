from params import R, ROLLING_RESISTANCE, AIR_DRAG, G, FRICTION, P_MAX, MASS_TRACTOR, MASS_LOAD, MASS_TRAILER
from enum import Enum

class TruckConfig(Enum):
    BOBTAIL = 0
    EMPTY_TRAILER = 1
    LOADED_TRAILER = 2

def force_resistance(tc, v_e):
    match tc:
        case TruckConfig.BOBTAIL:
            return (MASS_TRACTOR * G * ROLLING_RESISTANCE) + AIR_DRAG * v_e**2
        case TruckConfig.EMPTY_TRAILER:
            return ((MASS_TRACTOR + MASS_TRAILER)* G * ROLLING_RESISTANCE) + AIR_DRAG * v_e**2
        case TruckConfig.LOADED_TRAILER:
            return ((MASS_TRACTOR + MASS_TRAILER + MASS_LOAD) * G * ROLLING_RESISTANCE) + AIR_DRAG * v_e**2
        case _:
            return 0

def m_eff(tc):
    match tc:
        case TruckConfig.BOBTAIL:
            return 9157
        case TruckConfig.EMPTY_TRAILER:
            return 15283
        case TruckConfig.LOADED_TRAILER:
            return 36283
        case _:
            return 0

def force_brake_max(tc):
    match tc:
        case TruckConfig.BOBTAIL:
            return 53000
        case TruckConfig.EMPTY_TRAILER:
            return 88000
        case TruckConfig.LOADED_TRAILER:
            return 174000
        case _:
            return 0

def b_e(tc):
    return force_brake_max(tc) / m_eff(tc)

def force_drive_max(v_e):
    return P_MAX / v_e