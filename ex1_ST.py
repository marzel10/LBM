# Iso-thermal 1D shock tube 
import os

import numpy as np
from LBM_BGK import LBM1D

class ShockTube1D(LBM1D):
    def __init__(self, dt, dr, rho_L, rho_R, L, viscosity):
        super().__init__(dt, dr, L, viscosity)
        self.rho_L = rho_L
        self.rho_R = rho_R

    def initial_conditions(self, lattice):
        rho = np.zeros_like(lattice, dtype=np.float64)
        u = np.zeros_like(lattice, dtype=np.float64)

        # Left state
        rho[lattice < self.L/2] = self.rho_L
        # Right state
        rho[lattice >= self.L/2] = self.rho_R

        return rho, u

    def boundary_conditions(self, f, f_post):
        # Bounce-back boundary conditions
        f[0, 2] = f[0, 0]  # Left boundary
        f[-1, 0] = f[-1, 2]  # Right boundary
        return f

    def compute_exact_solution(self, x: np.ndarray, t: float):
        rho_m = 1.2245327198503737
        u_m = self.c_s * np.log(self.rho_L/rho_m)
        s = 1.1065860652702866 * self.c_s

        rho = np.zeros_like(x, dtype=np.float64)
        u = np.zeros_like(x, dtype=np.float64)

        if t == 0:
            rho[x < self.L/2] = self.rho_L
            rho[x >= self.L/2] = self.rho_R
            return rho, u

        xi = (x-self.L/2)/t
        # Left state
        rho[xi < -self.c_s] = self.rho_L
        u[xi < -self.c_s] = 0.0

        # Rarefaction fan
        interval = (xi >= -self.c_s) & (xi < u_m - self.c_s)
        rho[interval] = self.rho_L * np.exp(-(xi[interval]/self.c_s+1))
        u[interval] = xi[interval] + self.c_s

        # Middle state
        rho[(u_m-self.c_s<=xi) & (xi<s)] = rho_m
        u[(u_m-self.c_s<=xi) & (xi<s)] = u_m

        # Right state
        rho[xi >= s] = self.rho_R
        u[xi >= s] = 0.0

        return rho, u

    def on_start(self, lattice, rho, u, f):
        super().on_start(lattice, rho, u, f)
        self.shock_positions = [self.compute_shock_position(rho, lattice)]
        self.rho_m = [rho[self.L/2 <= lattice][0]]  # Density at the middle of the domain

    def on_step(self, step, lattice, rho, u, f):
        super().on_step(step, lattice, rho, u, f)
        self.shock_positions.append(self.compute_shock_position(rho, lattice))
        self.rho_m.append(rho[self.L/2 <= lattice][0])

    def compute_shock_position(self, rho, x):
        # find where the shock is (it goes to the right so only x>L/2 are taken into account)
        rho_right = rho[x > self.L/2]
        x_right = x[x > self.L/2]
        shock_index = np.argmax(np.abs(np.gradient(rho_right)))
        shock_position = x_right[shock_index]
        return shock_position

    def find_speed_of_sound(self, num_steps, t_min=100, t_max=600):
        # find the slope avoiding initial transients and the last few points where the shock is hitting the boundary
        times = np.arange(0, num_steps + 1) * self.dt
        mask = (times >= t_min) & (times <= t_max)
        shock_positions = np.array(self.shock_positions)[mask]
        u_s = np.polyfit(times[mask], shock_positions, 1)[0]
        c_s = u_s * np.sqrt(self.rho_R / np.mean(np.array(self.rho_m)[mask]))
        return c_s

# Defining the domain and constants 
dr = 1 
dt = 1
viscosity = 1e-5 #0.06
rho_L = 1.5
rho_R = 1.0

L = 800 * dr


FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ex1_fig")



def plot_results(sim, save=False, file_name="end_state.pdf"):
    import matplotlib.pyplot as plt

    x = sim.discretize_domain()
    t = sim.history["step"][-1]          # on_step runs after the step

    rho, u = sim.history["rho"][-1], sim.history["u"][-1]
    rho_ex, u_ex = sim.compute_exact_solution(x, t * sim.dt)
    times = np.arange(len(sim.shock_positions)) * sim.dt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    panels = [
        (x, rho, rho_ex, "Density", "Position", "ρ"),
        (x, u, u_ex, "Velocity", "Position", "u"),
    ]
    for ax, (xs, sim_val, exact, title, xl, yl) in zip(axes, panels):
        ax.plot(xs, sim_val, ".", ms=2, label="LBM")
        ax.plot(xs, exact, "r-", lw=1, label="Exact")
        ax.set(title=title, xlabel=xl, ylabel=yl)
        ax.legend()

    axes[2].plot(times, sim.shock_positions)
    axes[2].set(title="Shock position", xlabel="Time", ylabel="Position")

    fig.tight_layout()

    if save:
        plt.savefig(file_name)
        print(f"Plot saved as {file_name}")
    else:
        plt.show()
    return fig

def plot_density(sim, save=False, file_name="density.pdf"):
    import matplotlib.pyplot as plt

    x = sim.discretize_domain()
    t = sim.history["step"][-1]          # on_step runs after the step

    rho, u = sim.history["rho"][-1], sim.history["u"][-1]
    rho_ex, u_ex = sim.compute_exact_solution(x, t * sim.dt)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, rho, ".", ms=2, label="LBM")
    ax.plot(x, rho_ex, "r-", lw=1, label="Exact")
    ax.set(title="Density", xlabel="Position", ylabel="ρ")
    ax.legend()

    fig.tight_layout()

    if save:
        plt.savefig(file_name)
        print(f"Plot saved as {file_name}")
    else:
        plt.show()
    return fig

def main_shock_tube(order: int, num_steps=600, save=False, file_name="end_state.pdf"):
    sim = ShockTube1D(dt, dr, rho_L, rho_R, L, viscosity)
    sim.simulate(num_steps, order=order, every=1)

    v_sound = sim.find_speed_of_sound(num_steps)
    print(f"Speed of sound: {v_sound:.4f} (expected {sim.c_s:.4f} -> relative error {abs(v_sound-sim.c_s)/sim.c_s:.4f})")

    plot_density(sim, save, file_name=file_name.replace(".pdf", "_density.pdf"))
    plot_results(sim, save, file_name=file_name)
   
    return sim

def animate_shock_tube(sim, interval=10, save=False, file_name="shock.gif"):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    x = sim.discretize_domain()
    h = sim.history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    lbm_rho, = ax1.plot(x, h["rho"][0], ".", ms=2, label="LBM")
    ex_rho,  = ax1.plot(x, h["rho"][0], "r-", lw=1, label="Exact")
    lbm_u,   = ax2.plot(x, h["u"][0], ".", ms=2, label="LBM")
    ex_u,    = ax2.plot(x, h["u"][0], "r-", lw=1, label="Exact")
    ax1.set(title="Density", xlabel="Position", ylim=(0.9, 1.6)); ax1.legend()
    ax2.set(title="Velocity", xlabel="Position", ylim=(-0.1, 0.3)); ax2.legend()
    time_text = ax1.text(0.02, 0.95, "", transform=ax1.transAxes)

    def update(i):
        t = h["step"][i] * sim.dt
        rho_ex, u_ex = sim.compute_exact_solution(x, t)
        lbm_rho.set_ydata(h["rho"][i]); ex_rho.set_ydata(rho_ex)
        lbm_u.set_ydata(h["u"][i]);     ex_u.set_ydata(u_ex)
        time_text.set_text(f"t = {t:.0f}")
        return lbm_rho, ex_rho, lbm_u, ex_u, time_text

    anim = FuncAnimation(fig, update, frames=len(h["step"]), interval=interval, blit=True)
    fig.tight_layout()

    if save: 
        anim.save(file_name, writer="pillow", fps=30)
        print(f"Animation saved as {file_name}")

    return anim


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    for order in [1, 2]:
        if viscosity > 1e-2:
            file_name = f"{FIG_DIR}/shock_order{order}_viscous.gif"
        else:
            file_name = f"{FIG_DIR}/shock_order{order}_inviscid.gif"
        sim = main_shock_tube(order, num_steps=400, save=True, file_name=file_name.replace(".gif", ".pdf"))
        #animate_shock_tube(sim, interval=10, save=True, file_name=file_name)



    # First order solution eliminates the advection term in NS equations therefore the flow does not carry the momentum of the gas
    # Advection term speeds the shock up because it also moves with the flow 
    # with low viscosity beta is approx 1 and the populations are just mirrorer around the equilibrium, the energy is not dissipated
    # near the shock you see fresh, concentrated oscillations, and far behind it you see old, spread-out ones
    # https://claude.ai/share/640dc0ac-170d-4e5e-8bbc-60aa5599c435
    
    '''

    Speed of sound: 0.5773 units per time step
    Expected speed of sound: 0.5774 units per time step
    Difference: 0.0001 units per time step
    Speed of sound: 0.5164 units per time step
    Expected speed of sound: 0.5774 units per time step
    Difference: 0.0610 units per time step

    '''



    