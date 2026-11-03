import os 
import numpy as np 

from LBM_BGK import LBM2D

class TaylorGreenVortex2D(LBM2D):
    def __init__(self, dt, dr, L, rho_0, u_0, P_0, Reynolds):
        viscosity = u_0 * L / Reynolds
        super().__init__(dt, dr, L, viscosity)
        self.L_box = L
        self.rho_0 = rho_0
        self.u_0 = u_0
        self.P_0 = P_0
        self.Reynolds = Reynolds
        self.periodic = True  # Set periodic boundary conditions (LBM_BGK default anyway)


    def initial_conditions(self, lattice):
        x = lattice[0]
        y = lattice[1]
        

        u = np.zeros((x.shape +(2,)))
        u[..., 0] = -self.u_0 * np.sin(2 * np.pi * y / self.L_box) * np.cos(2 * np.pi * x / self.L_box)
        u[..., 1] = self.u_0 * np.sin(2 * np.pi * x / self.L_box) * np.cos(2 * np.pi * y / self.L_box)
        P = self.P_0 - 0.25 * self.rho_0 * self.u_0**2 * (np.cos(4 * np.pi * x / self.L_box) + np.cos(4 * np.pi * y / self.L_box))
        rho = 3 * P # ideal gas assumption with cs = 1/sqrt(3)
        
        return rho, u

    def non_dimensionalize(self, rho, u, P):
        rho_nd = rho / self.rho_0
        u_nd = u / self.u_0
        P_nd = P / (self.u_0**2*self.rho_0)
        return rho_nd, u_nd, P_nd

    def exact_solution(self, lattice, t_prime):
        rho_init, u_init = self.initial_conditions(lattice)
        _, u_init_nd, P_init_nd = self.non_dimensionalize(rho_init, u_init, rho_init / 3)
        P0_nd = self.P_0 / (self.rho_0 * self.u_0**2)

        u = u_init_nd * np.exp(-8 * np.pi**2 * t_prime / self.Reynolds)
        P = P0_nd + (P_init_nd - P0_nd) * np.exp(-16 * np.pi**2 * t_prime / self.Reynolds)
        return u, P





def plot_solution(sim, t_prime, save=False, file_name="end_state.png"):
    import matplotlib.pyplot as plt

    lattice = sim.discretize_domain()
    u, P = sim.exact_solution(lattice, t_prime)
    rho_sim, u_sim = sim.history["rho"][-1], sim.history["u"][-1]          # (Nx, Ny), (Nx, Ny, 2)
    _, u_sim, P_sim = sim.non_dimensionalize(rho_sim, u_sim, rho_sim / 3)

    # Fields are (Nx, Ny) with axis 0 = x; imshow/streamplot expect [y, x], hence the .T below
    x = np.arange(u_sim.shape[0])
    y = np.arange(u_sim.shape[1])

    # Shared colour scales so the same colour means the same value in both rows
    P_lim = (min(P_sim.min(), P.min()), max(P_sim.max(), P.max()))
    u_mag_sim = np.linalg.norm(u_sim, axis=-1)
    u_mag_exact = np.linalg.norm(u, axis=-1)
    u_lim = (min(u_mag_sim.min(), u_mag_exact.min()), max(u_mag_sim.max(), u_mag_exact.max()))

    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    rows = [(u_sim, u_mag_sim, P_sim, "LBM"), (u, u_mag_exact, P, "Exact")]
    for row, (u_field, u_mag, P_field, label) in enumerate(rows):
        im = axs[row, 0].imshow(P_field.T, origin="lower", cmap="viridis", vmin=P_lim[0], vmax=P_lim[1])
        axs[row, 0].set_title(f"{label} pressure P'")
        fig.colorbar(im, ax=axs[row, 0])

        sp = axs[row, 1].streamplot(x, y, u_field[..., 0].T, u_field[..., 1].T, color=u_mag.T,
                                    cmap="viridis", norm=plt.Normalize(*u_lim), density=1.5)
        axs[row, 1].set_title(f"{label} velocity |u'|")
        fig.colorbar(sp.lines, ax=axs[row, 1])

    for ax in axs.flat:
        ax.set_aspect("equal")
        ax.set(xlabel="x", ylabel="y")

    fig.suptitle(f"t' = {t_prime:.2f}")
    fig.tight_layout()
    if save:
        fig.savefig(file_name)
        print(f"Plot saved as {file_name} in {os.getcwd()}")
    else:
        plt.show()

def main_taylor_green_vortex(order: int, t_target, L, save=False, file_name="end_state.png"):
    dt = 1
    dr = 1
    rho_0 = 1
    P_0 = rho_0/3
    sim = TaylorGreenVortex2D(dt, dr, L, rho_0, U_0, P_0, Re)
    t_real = t_target * L / U_0
    num_steps = int(t_real / dt)
    print(f"Simulating Taylor-Green vortex for {num_steps} steps (t'={t_target})")
    sim.simulate(num_steps, order=order, every=1)


    plot_solution(sim, t_target, save=save, file_name=file_name)
    return sim

def animate_taylor_green_vortex(order: int, t_target, interval=50, frame_step=20, save=False, file_name="taylor_green_vortex.gif"):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    t_real = t_target * L[0] / U_0
    num_steps = int(t_real / dt)

    sim = TaylorGreenVortex2D(dt, dr, L[0], rho_0, U_0, P_0, Re)
    sim.simulate(num_steps, order=order, every=1)

    lattice = sim.discretize_domain()
    u_exact, P_exact = sim.exact_solution(lattice, 0)

    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    im_P = axs[0].imshow(P_exact.T, origin="lower", cmap="viridis")
    axs[0].set_title("Pressure P'")
    fig.colorbar(im_P, ax=axs[0])

    # Fixed colour scale: the colorbar is created once, so every frame must use the same norm
    u_norm = plt.Normalize(0, np.linalg.norm(u_exact, axis=-1).max())
    sp = axs[1].streamplot(np.arange(u_exact.shape[0]), np.arange(u_exact.shape[1]),
                           u_exact[..., 0].T, u_exact[..., 1].T,
                           color=np.linalg.norm(u_exact, axis=-1).T,
                           cmap="viridis", norm=u_norm, density=1.5)
    axs[1].set_title("Velocity |u'|")
    fig.colorbar(sp.lines, ax=axs[1])

    for ax in axs.flat:
        ax.set_aspect("equal")
        ax.set(xlabel="x", ylabel="y")

    def update(frame):
        nonlocal sp  # sp is reassigned below, so it must refer to the outer variable
        t_prime = sim.history["step"][frame] * dt * U_0 / sim.L_box
        rho_sim = sim.history["rho"][frame]
        _, u_sim, P_sim = sim.non_dimensionalize(rho_sim, sim.history["u"][frame], rho_sim / 3)

        im_P.set_data(P_sim.T)
        # Remove the previous streamlines and their arrowheads (arrows are separate patches)
        sp.lines.remove()
        for patch in list(axs[1].patches):
            patch.remove()
        sp = axs[1].streamplot(np.arange(u_sim.shape[0]), np.arange(u_sim.shape[1]),
                               u_sim[..., 0].T, u_sim[..., 1].T,
                               color=np.linalg.norm(u_sim, axis=-1).T,
                               cmap="viridis", norm=u_norm, density=1.5)
        axs[0].set_title(f"Pressure P', t'={t_prime:.2f}")
        axs[1].set_title(f"Velocity |u'|, t'={t_prime:.2f}")
        return im_P, sp.lines

    ani = FuncAnimation(fig, update, frames=range(0, len(sim.history["step"]), frame_step),
                        interval=interval, blit=False)
    if save:
        ani.save(file_name, writer="pillow", fps=1000 // interval)
        print(f"Animation saved as {file_name} in {os.getcwd()}")

def interpolate_periodic(u, p, dr):
    '''Bilinear interpolation of a node field u (Nx, Ny, 2) at positions p (N, 2), periodic in both directions.'''
    Nx, Ny = u.shape[:2]
    s = p / dr                                   # position in grid-index units
    i0 = np.floor(s[:, 0]).astype(int)
    j0 = np.floor(s[:, 1]).astype(int)
    fx = (s[:, 0] - i0)[:, None]                 # fractional distance to the next node
    fy = (s[:, 1] - j0)[:, None]
    i0, j0 = i0 % Nx, j0 % Ny
    i1, j1 = (i0 + 1) % Nx, (j0 + 1) % Ny
    return ((1 - fx) * (1 - fy) * u[i0, j0] + fx * (1 - fy) * u[i1, j0]
            + (1 - fx) * fy * u[i0, j1] + fx * fy * u[i1, j1])

def animate_particles(sim, n_particles=2000, frame_step=5, interval=30, save=False, file_name="particles.gif", seed=0):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    L_box = sim.L_box
    rng = np.random.default_rng(seed)
    p = rng.uniform(0, L_box, size=(n_particles, 2))

    # Colour by starting vortex cell; cell boundaries at L/4 and 3L/4 (zero normal velocity there)
    cell_x = (((p[:, 0] - L_box / 4) % L_box) // (L_box / 2)).astype(int)
    cell_y = (((p[:, 1] - L_box / 4) % L_box) // (L_box / 2)).astype(int)
    colors = plt.cm.tab10(2 * cell_x + cell_y)

    # Advect with the stored LBM velocity (explicit Euler, one LBM step per update)
    positions = [p.copy()]
    for k in range(len(sim.history["step"]) - 1):
        p = (p + interpolate_periodic(sim.history["u"][k], p, sim.dr) * sim.dt) % L_box
        if (k + 1) % frame_step == 0:
            positions.append(p.copy())

    fig, ax = plt.subplots(figsize=(6, 6))
    scat = ax.scatter(positions[0][:, 0], positions[0][:, 1], c=colors, s=4)
    for line in (L_box / 4, 3 * L_box / 4):      # separatrices between the vortex cells
        ax.axvline(line, color="grey", ls="--", lw=0.8)
        ax.axhline(line, color="grey", ls="--", lw=0.8)
    ax.set(xlim=(0, L_box), ylim=(0, L_box), xlabel="x", ylabel="y")
    ax.set_aspect("equal")

    def update(frame):
        scat.set_offsets(positions[frame])
        t_prime = frame * frame_step * sim.dt * sim.u_0 / L_box
        ax.set_title(f"Particles in Taylor-Green vortex, t'={t_prime:.2f}")
        return (scat,)

    ani = FuncAnimation(fig, update, frames=len(positions), interval=interval, blit=False)
    if save:
        ani.save(file_name, writer="pillow", fps=1000 // interval)
        print(f"Animation saved as {file_name} in {os.getcwd()}")
    else:
        plt.show()
    return ani


def compute_error(sim, t_prime):
    lattice = sim.discretize_domain()
    u_exact, P_exact = sim.exact_solution(lattice, t_prime)
    rho_sim, u_sim = sim.history["rho"][-1], sim.history["u"][-1]
    _, u_sim, P_sim = sim.non_dimensionalize(rho_sim, u_sim, rho_sim / 3)

    error_u = np.linalg.norm(u_sim - u_exact) / np.linalg.norm(u_exact)
    error_P = np.linalg.norm(P_sim - P_exact) / np.linalg.norm(P_exact)
    return error_u, error_P


if __name__ == "__main__":
    
    Lengths = np.array([64, 96, 128])
    U_0 = 0.1
    Re = 100 
    order = 2 
    t_target = 2.5
    animate = False

    for L in Lengths:
        sim = main_taylor_green_vortex(order, t_target, L, save=False, file_name="end_state.png")
        v = U_0 * L / Re
        if L == 64 and animate:
            animate_particles(sim, save=True, file_name="particles.gif")
            animate_taylor_green_vortex(order, t_target, save=True, file_name="taylor_green_vortex.gif")