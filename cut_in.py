import acc
import dynamics
from controller import acc_controller, recovery_controller
from params import B_L_MAX, TAU_D, DESIRED_VEL, CLF_GAIN, CLF_DELTA_WEIGHT, ZCBF_GAIN, INITIAL_V_L, INITIAL_D, DT, MAX_STEP, RTOL, ATOL
from scenario import Scenario
from state import State
from truck import TruckConfig
from zcbf import following_distance_barrier
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

def controller(x_curr, a_l, tc, desired_vel, mode):
    x = State(x_curr[0], x_curr[1], x_curr[2])
    if mode == "acc":
        return acc_controller(x, a_l, B_L_MAX, TAU_D, desired_vel,
                              CLF_GAIN, CLF_DELTA_WEIGHT, ZCBF_GAIN, tc)
    return recovery_controller(x, a_l, B_L_MAX, TAU_D, desired_vel,
                               CLF_GAIN, ZCBF_GAIN, tc)

def closed_loop_dynamics(_t, x_curr, a_l, tc, desired_vel, mode):
    x = State(*x_curr)
    u = controller(x_curr, a_l, tc, desired_vel, mode)[0]
    f_x = dynamics.f_x(x, a_l, tc)
    g_x = dynamics.g_x(tc)
    return f_x + g_x * u

def simulate(tc, scenario):
    desired_vel = DESIRED_VEL if scenario.desired_vel is None else scenario.desired_vel
    initial_lead_speed = INITIAL_V_L if scenario.initial_lead_speed is None else scenario.initial_lead_speed

    # pre cut-in we start at the same general acc scenario
    x_curr = np.array([desired_vel, initial_lead_speed, INITIAL_D])
    solution = solve_ivp(acc.closed_loop_dynamics, (0.0, scenario.cut_in_time), x_curr, args=(0.0, tc, desired_vel), dense_output=True, max_step=MAX_STEP, rtol=RTOL, atol=ATOL)
    if not solution.success:
        raise RuntimeError(solution.message)
    
    t = np.unique(np.concatenate((np.arange(0.0, scenario.cut_in_time, DT), [scenario.cut_in_time])))
    x_hist = solution.sol(t).T
    z = np.array([controller(state, 0.0, tc, desired_vel, "acc") for state in x_hist])

    sections = [(t, x_hist, z, "acc")]
    x_curr = solution.y[:, -1].copy()

    # overwrite the results with cut-in jump
    x_curr[1] = scenario.cut_in_speed
    x_curr[2] = scenario.cut_in_gap

    hF_tc_plus = following_distance_barrier(State(x_curr[0], x_curr[1], x_curr[2]), tc, B_L_MAX, TAU_D)[0] # eq:hFxtcplus
    mode = "acc" if hF_tc_plus >= 0 else "brake" # eq:recoverycontroller
    outcome = "preserved" if mode == "acc" else "not_recovered"

    def contact(_t, x_curr, _a_l, tc, _desired_vel, _mode):
        return x_curr[2] # when D = 0
    contact.terminal = True

    def recovered(_t, x_curr, _a_l, tc, _desired_vel, _mode):
        return following_distance_barrier(State(x_curr[0], x_curr[1], x_curr[2]), tc, B_L_MAX, TAU_D)[0] # when h_F >= 0
    recovered.terminal = True
    recovered.direction = 1

    # after cut-in
    recovery_time = None
    time = scenario.cut_in_time
    for start, end, a_l in scenario.segments:
        while time < end:
            events = [contact]
            if mode == "brake":
                events.append(recovered)

            solution = solve_ivp(closed_loop_dynamics, (time, end), x_curr, args=(a_l, tc, desired_vel, mode), dense_output=True, max_step=MAX_STEP, rtol=RTOL, atol=ATOL, events=events)
            if not solution.success:
                raise RuntimeError(solution.message)
            
            stop_time = solution.t[-1]
            t = np.unique(np.concatenate((np.arange(time, stop_time, DT), [stop_time])))
            x_hist = solution.sol(t).T

            z = np.array([controller(state, a_l, tc, desired_vel, mode) for state in x_hist])
            sections.append((t, x_hist, z, mode))
            time = stop_time
            x_curr = solution.y[:, -1]

            if len(solution.t_events[0]) > 0:
                outcome = "contact"
                break
            if mode == "brake" and len(solution.t_events[1]) > 0:
                mode = "acc"
                outcome = "recovered"
                recovery_time = time
            else:
                break
        if outcome == "contact":
            break

    return sections, outcome, recovery_time

def plot(tc, scenario, result, output_path):
    sections, outcome, recovery_time = result
    t = np.concatenate([section[0] for section in sections])
    x = np.concatenate([section[1] for section in sections])
    z = np.concatenate([section[2] for section in sections])
    desired_vel = DESIRED_VEL if scenario.desired_vel is None else scenario.desired_vel

    fig, axs = plt.subplots(4, 1, figsize=(8, 9), sharex=True, constrained_layout=True)
    # desired speed
    axs[0].plot(t, x[:, 0], label="ego")
    axs[0].plot(t, x[:, 1], label="lead vehicle")
    axs[0].axhline(desired_vel, linestyle="--", label="desired")
    axs[0].set_ylabel("Speed (m/s)")

    # distance
    axs[1].plot(t, x[:, 2], label="actual D")
    axs[1].plot(t, x[:, 2] - z[:, 2], "--", label="required force-constrained gap")
    axs[1].set_ylabel("Distance (m)")

    # h_F (safety margins)
    axs[2].plot(t, z[:, 2], label="$h_F$")
    axs[2].plot(t, z[:, 3], "--", label="$h$")
    axs[2].axhline(0, linestyle=":", label="boundary")
    axs[2].set_ylabel("Safety margin (m)")

    # input force
    axs[3].plot(t, z[:, 0] / 1000, label="input (wheel) force")
    axs[3].plot(t, z[:, 5] / 1000, "--", label="braking limit")
    axs[3].plot(t, z[:, 6] / 1000, ":", label="drive limit")
    axs[3].set_ylabel("Force (kN)")
    axs[3].set_xlabel("Time (s)")

    for ax in axs:
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        
    status = outcome
    if outcome == "recovered":
        duration = recovery_time - scenario.cut_in_time
        status = f"recovered in {duration:.2f} s"

    fig.suptitle(
        f"{tc.name.replace('_', ' ').title()} truck — {scenario.name}\n"
        f"{status}"
    )
    fig.savefig(output_path)
    plt.close(fig)

def sim():
    scenarios = [
        Scenario("preserved", ((0.0, 40.0, 0.0),), desired_vel=22.0, cut_in_time=8.0, cut_in_speed=20.0, cut_in_gap=70.0),
        Scenario("comparison", ((0.0, 40.0, 0.0),), desired_vel=22.0, cut_in_time=8.0, cut_in_speed=20.0, cut_in_gap=60.0),
        Scenario("recovery", ((0.0, 40.0, 0.0),), desired_vel=22.0, cut_in_time=8.0, cut_in_speed=20.0, cut_in_gap=40.0),
        Scenario("short_gap_braking", ((0.0, 8.0, 0.0), (8.0, 10.5, -7.0), (10.5, 40.0, 0.0)), desired_vel=22.0, cut_in_time=8.0, cut_in_speed=20.0, cut_in_gap=12.0),
    ]
    configurations = [
        TruckConfig.BOBTAIL,
        TruckConfig.EMPTY_TRAILER,
        TruckConfig.LOADED_TRAILER,
    ]
    output = Path("results/cut_in")
    output.mkdir(parents=True, exist_ok=True)
    for s in scenarios:
        for tc in configurations:
            print(f"running {tc.name}: {s.name}...")
            res = simulate(tc, s)
            path = output / f"{tc.name.lower()}_{s.name}.png"
            plot(tc, s, res, path)
            print(f"saved {path}")

if __name__ == "__main__":
    sim()
