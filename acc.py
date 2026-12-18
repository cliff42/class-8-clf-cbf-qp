from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
import dynamics
from controller import acc_controller
from params import B_L_MAX, TAU_D, DESIRED_VEL, CLF_GAIN, CLF_DELTA_WEIGHT, ZCBF_GAIN, INITIAL_V_E, INITIAL_V_L, INITIAL_D, DT, MAX_STEP, RTOL, ATOL
from scenario import Scenario
from state import State
from truck import TruckConfig

def closed_loop_dynamics(_t, x_curr, a_l, tc, desired_vel):
    x = State(x_curr[0], x_curr[1], x_curr[2])
    u = acc_controller(x, a_l, B_L_MAX, TAU_D, desired_vel, CLF_GAIN, CLF_DELTA_WEIGHT, ZCBF_GAIN, tc)[0]

    f_x = dynamics.f_x(x, a_l, tc)
    g_x = dynamics.g_x(tc)
    return f_x + g_x * u

def simulate(tc, scenario):
    desired_vel = DESIRED_VEL if scenario.desired_vel is None else scenario.desired_vel
    initial_lead_speed = INITIAL_V_L if scenario.initial_lead_speed is None else scenario.initial_lead_speed

    x_0 = np.array([INITIAL_V_E, initial_lead_speed, INITIAL_D]) # initial state
    x_curr = x_0.copy()

    boundaries = [start for start, _, _ in scenario.segments] + [scenario.duration]
    t = np.unique(np.concatenate([np.arange(0.0, scenario.duration, DT), boundaries]))
    x_hist = np.empty((len(t), 3))

    for start, end, a_l in scenario.segments:
        solution = solve_ivp(closed_loop_dynamics, (start, end), x_curr, args=(a_l, tc, desired_vel), dense_output=True, max_step=MAX_STEP, rtol=RTOL, atol=ATOL)
        if not solution.success:
            raise RuntimeError(solution.message)
        
        selected = (t >= start) & (t <= end)
        x_hist[selected] = solution.sol(t[selected]).T
        
        x_curr = solution.y[:, -1]

    z = np.array([acc_controller(State(state[0], state[1], state[2]), scenario.lead_acceleration(time), B_L_MAX, TAU_D, desired_vel, CLF_GAIN, CLF_DELTA_WEIGHT, ZCBF_GAIN, tc)for time, state in zip(t, x_hist)])
    return t, x_hist, z

def plot(tc, scenario, result, output_path):
    t, x, z = result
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
        
    fig.suptitle(f"{tc.name.replace('_', ' ').title()} truck — {scenario.name} ACC")
    fig.savefig(output_path)
    plt.close(fig)

def sim():
    scenarios = [
        Scenario("nominal", ((0.0, 50.0, 0.0),), initial_lead_speed=INITIAL_V_L),
        Scenario("braking", ((0.0, 8.0, 0.0), (8.0, 10.0, -B_L_MAX), (10.0, 50.0, 0.0),), initial_lead_speed=INITIAL_V_L),
        Scenario("varying_speed",
            # speeds from Ames
            ((0.0, 10.0, 0.0), (10.0, 20.0, 1.2),
            (20.0, 30.0, 0.0), (30.0, 40.0, 0.5),
            (40.0, 50.0, 0.0), (50.0, 60.0, -1.0),
            (60.0, 100.0, 0.0),),
            initial_lead_speed=10.0, desired_vel=22.0,
        )
    ]
    configurations = [
        TruckConfig.BOBTAIL,
        TruckConfig.EMPTY_TRAILER,
        TruckConfig.LOADED_TRAILER,
    ]
    output = Path("results/acc")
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