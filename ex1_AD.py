import os

import numpy as np
from LBM_BGK import LBM1D

class AdvectionDiffusion1D(LBM1D):
    periodic = True  # Set periodic boundary condtions (LBM_BKG default anyway)
    def __init__(self, dt, dr, L, viscosity, rho_0, d_rho, sigma, x_0, u_0):
        super().__init__(dt, dr, L, viscosity)
        self.rho_0 = rho_0
        self.d_rho = d_rho
        self.sigma = sigma
        self.x_0 = x_0
        self.u_0 = u_0
        self.periodic = True  # Set periodic boundary condtions (LBM_BKG default anyway)

    def initial_conditions(self, lattice):
        rho = np.ones_like(lattice) * self.rho_0
        u = np.ones_like(lattice) * self.u_0

        # Adding a Gaussian perturbation to the density
        rho += self.d_rho * np.exp(-((lattice-self.x_0)/self.sigma)**2)

        return rho, u

    def compute_exact_solution(self, x: np.ndarray, t: float):
        rho = self.rho_0 * np.ones_like(x) + self.d_rho * self.sigma / np.sqrt(self.sigma**2 + 4 * self.viscosity * t) * np.exp(-((x-self.x_0-self.u_0*t)**2)/(self.sigma**2 + 4 * self.viscosity * t))
        u = self.u_0 * np.ones_like(x)
        return rho, u

    def exact_peak(self, t: float):
        return self.rho_0 + self.d_rho * self.sigma / np.sqrt(self.sigma**2 + 4 * self.viscosity * t)

    def on_start(self, lattice, rho, u, f):
        super().on_start(lattice, rho, u, f)

        self.exact_peak_values = [self.exact_peak(0)]
        self.peak_values = [np.max(rho)]


    def on_step(self, step, lattice, rho, u, f):
        super().on_step(step, lattice, rho, u, f)
        t = (step + 1) * self.dt
        self.exact_peak_values.append(self.exact_peak(t))
        self.peak_values.append(np.max(rho))

    def compute_macroscopic_variables(self, f):
        rho = np.sum(f, axis=-1)
        u = self.u_0 * np.ones_like(rho)
        return rho, u
    
# Constants 
rho_0 = 1.0
d_rho = 0.5
sigma = 1 
x_0 = 250 
u_0 = 0.1 
v = 0.05
dt = 1 
dr = 1 
L = 500



FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ex1_fig")

def plot_results(sim, save=False, file_name="end_state.pdf"):
    import matplotlib.pyplot as plt

    x = sim.discretize_domain()
    t_end = sim.history["step"][-1] * sim.dt
    exact_rho, exact_u = sim.compute_exact_solution(x, t_end)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(x, sim.history["rho"][-1], label='LBM')
    plt.plot(x, exact_rho, 'r--', label='Exact Solution')
    plt.xlabel('Position')
    plt.ylabel('Density')  
    plt.title(f'Density at t={t_end}')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(np.arange(0, t_end + sim.dt, sim.dt), sim.peak_values, label='LBM Peak')
    plt.plot(np.arange(0, t_end + sim.dt, sim.dt), sim.exact_peak_values, 'r--', label='Exact Peak')
    plt.xlabel('Time')
    plt.ylabel('Peak Density')
    plt.title('Peak Density Over Time')
    plt.legend()
    
    plt.tight_layout()
    if save:
        plt.savefig(file_name)
        print(f"Plot saved as {file_name}")
    else:
        plt.show()


def main_advection_diffusion(order: int, num_steps=1000, save=False, file_name="advection_diffusion.gif"):
    sim = AdvectionDiffusion1D(dt, dr, L, v, rho_0, d_rho, sigma, x_0, u_0)
    sim.simulate(num_steps, order=order, every=1)

    plot_results(sim, save, file_name=file_name.replace(".gif", ".pdf"))
    return sim

def animate_advection_diffusion(sim, interval=50, save=False, file_name="advection_diffusion.gif"):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    x = sim.discretize_domain()
    fig, ax = plt.subplots(figsize=(10, 5))
    line, = ax.plot(x, sim.history["rho"][0], label='LBM')
    exact_line, = ax.plot(x, sim.compute_exact_solution(x, 0)[0], 'r--', label='Exact Solution')
    ax.set_ylim(0.9 * (sim.rho_0 - sim.d_rho), 1.1 * (sim.rho_0 + sim.d_rho))
    ax.set_xlabel('Position')
    ax.set_ylabel('Density')
    ax.set_title('Advection-Diffusion Simulation')
    ax.legend()

    def update(frame):
        t = frame * sim.dt
        rho = sim.history["rho"][frame]
        exact_rho, _ = sim.compute_exact_solution(x, t)
        line.set_ydata(rho)
        exact_line.set_ydata(exact_rho)
        ax.set_title(f'Advection-Diffusion Simulation at t={t}')
        return line, exact_line

    ani = FuncAnimation(fig, update, frames=len(sim.history["rho"]), interval=interval, blit=True)
    
    if save:
        ani.save(file_name, writer="pillow", fps=1000 // interval)
        print(f"Animation saved as {file_name}")




if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    num_steps = 100
    order = 1
    steps_per_frame = 10

    suffix = "" if u_0 <= 0.1 else "_HS"

    for order in [1, 2]:
        sim = main_advection_diffusion(order, num_steps, save=True, file_name=f"{FIG_DIR}/ex1_advection_diffusion_order_{order}{suffix}.pdf")

        #animate_advection_diffusion(sim, interval=50, save=True, file_name=f"{FIG_DIR}/ex1_advection_diffusion_order_{order}.gif")
    