import os
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt

from LBM_BGK import LBM2D

# Fixed for the whole exercise (lattice units)
DT = 1
DR = 1
RHO_0 = 1.0
P_0 = RHO_0 / 3  # ideal gas with cs^2 = 1/3


@dataclass(frozen=True)
class RunConfig:
    L: int = 64
    order: int = 2
    t_target: float = 2.5
    U_0: Optional[float] = 0.1
    viscosity: Optional[float] = None
    reynolds: float = 100

    def __post_init__(self):
        if self.U_0 is None and self.viscosity is None:
            raise ValueError("RunConfig needs U_0 or viscosity.")

        if self.U_0 is not None and self.viscosity is not None:
            # Check that the provided U_0 and viscosity are consistent with the Reynolds number
            expected_reynolds = self.U_0 * self.L / self.viscosity
            if not np.isclose(expected_reynolds, self.reynolds):
                raise ValueError(f"Provided U_0 and viscosity are inconsistent with Reynolds number: "
                                 f"expected {expected_reynolds}, got {self.reynolds}")

    @property
    def u_0(self):
        """Velocity scale, derived from viscosity if U_0 is not given."""
        if self.U_0 is not None:
            return self.U_0
        return self.viscosity * self.reynolds / self.L

    @property
    def num_steps(self):
        return int(self.t_target * self.L / self.u_0 / DT)


class TaylorGreenVortex2D(LBM2D):
    
    periodic = True  # Set periodic boundary conditions (LBM_BGK default anyway)

    def __init__(self, dt, dr, L, rho_0, P_0, Reynolds, u_0=None, viscosity=None):
        if u_0 is None and viscosity is None:
            raise ValueError("Either u_0 or viscosity must be provided.")
        elif u_0 is None:
            u_0 = viscosity * Reynolds / L
        elif viscosity is None:
            viscosity = u_0 * L / Reynolds
            print(f"Derived viscosity from U_0 and Reynolds: {viscosity}")
        super().__init__(dt, dr, L, L, viscosity)
        self.L_box = L
        self.rho_0 = rho_0
        self.u_0 = u_0
        self.P_0 = P_0
        self.Reynolds = Reynolds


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

    # --- Plot hooks used by LBM2D.animate_flow_fields / animate_particles ---
    def plot_fields(self, frame):
        rho = self.history["rho"][frame]
        _, u_nd, P_nd = self.non_dimensionalize(rho, self.history["u"][frame], rho / 3)
        return P_nd, u_nd

    def time_label(self, frame):
        t_prime = self.history["step"][frame] * self.dt * self.u_0 / self.L_box
        return f"t'={t_prime:.2f}"

    def particle_colors(self, p):
        # Colour by starting vortex cell; cell boundaries at L/4 and 3L/4 (zero normal velocity there)
        cell_x = (((p[:, 0] - self.L_box / 4) % self.L_box) // (self.L_box / 2)).astype(int)
        cell_y = (((p[:, 1] - self.L_box / 4) % self.L_box) // (self.L_box / 2)).astype(int)
        return plt.cm.tab10(2 * cell_x + cell_y)

    def decorate_particle_axes(self, ax):
        for line in (self.L_box / 4, 3 * self.L_box / 4):  # separatrices between the vortex cells
            ax.axvline(line, color="grey", ls="--", lw=0.8)
            ax.axhline(line, color="grey", ls="--", lw=0.8)



def plot_solution(sim, t_prime, save=False, file_name="end_state.pdf", show=False):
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
        if show:
            plt.show()
        else:
            plt.close(fig)

def main_taylor_green_vortex(cfg: RunConfig, save=False, file_name="end_state.pdf", show=False):
    sim = TaylorGreenVortex2D(DT, DR, cfg.L, RHO_0, P_0, cfg.reynolds,
                              u_0=cfg.U_0, viscosity=cfg.viscosity)
    print(f"Simulating Taylor-Green vortex for {cfg.num_steps} steps (t'={cfg.t_target}, L={cfg.L})")
    sim.simulate(cfg.num_steps, order=cfg.order, every=1)

    plot_solution(sim, cfg.t_target, save=save, file_name=file_name, show=show)
    return sim



def compute_error(sim, t_prime):
    lattice = sim.discretize_domain()
    u_exact, P_exact = sim.exact_solution(lattice, t_prime)
    rho_sim, u_sim = sim.history["rho"][-1], sim.history["u"][-1]
    _, u_sim, P_sim = sim.non_dimensionalize(rho_sim, u_sim, rho_sim / 3)

    error_u = np.linalg.norm(u_sim - u_exact) / np.linalg.norm(u_exact)
    error_P = np.linalg.norm(P_sim - P_exact) / np.linalg.norm(P_exact)
    return error_u, error_P


if __name__ == "__main__":
    
    Lengths = np.array([32, 64, 80, 96, 100, 128])
    U = np.array([0.3, 0.1, 0.01])
    cfg = RunConfig()
    animate = False
    plot_show = False 

    errors = np.zeros((len(U)+1, len(Lengths), 2)) # for velocity and viscosity contrained sim 

    for j, u in enumerate(U):
        for i, L in enumerate(Lengths):
            cfg_L = replace(cfg, L=int(L), U_0=u)
            sim = main_taylor_green_vortex(cfg_L, save=False, file_name="end_state.pdf", show=plot_show)
            errors[j][i] = compute_error(sim, cfg_L.t_target)
            if L == 64 and animate:
                sim.animate_particles(save=True, file_name="particles.gif")
                sim.animate_flow_fields(save=True, file_name="taylor_green_vortex.gif")

    x = np.log(sim.dr/Lengths)
    y = np.log(errors[:-1, :, 0])
    slopes = np.polyfit(x, y.T, 1)[0]  # slope for each U_0

    # Set viscosity constant and let U_0 vary 
    for i, L in enumerate(Lengths):
        viscosity = 0.064
        cfg_L = replace(cfg, L=int(L), viscosity=viscosity, U_0=None)
        sim = main_taylor_green_vortex(cfg_L, save=False, file_name="end_state_v.pdf", show=plot_show)
        errors[-1][i] = compute_error(sim, cfg_L.t_target)
        if L == 64 and animate:
            sim.animate_particles(save=True, file_name="particles_v.gif")
            sim.animate_flow_fields(save=True, file_name="taylor_green_vortex_v.gif")

    y_v = np.log(errors[-1,:, 0])

    slope_y_v = np.polyfit(x, y_v, 1)[0]

    # save the errors for later analysis
    np.save("taylor_green_vortex_errors.npy", errors)

    plt.figure()
    for i, u in enumerate(U):
        plt.plot(x, y[i], "o-", label=f"U_0 = {U[i]} constant (slope: {slopes[i]:.2f})")
    plt.plot(x, y_v, "x-", label=f"Viscosity constant (slope: {slope_y_v:.2f})")
    plt.xlabel("log(dr/L)")
    plt.ylabel("log(error)")
    plt.title("Convergence of LBM for Taylor-Green Vortex")
    plt.legend()
    plt.savefig("convergence_TG.pdf")
    plt.show()



# For increasing viscosity:
# Ma stays constant so error due to the compressibility stays consstant
# with increasing L disretization error should decrease 
# relaxation term decrease 

# For constant viscosity: 
# velocity drops as L increase so compressibility error term decreases and disretization error decreases as well.


'''
Relaxation constant can be intepreted as the mean free path: how far the population will travel bfore it relaxes to equilibrium. 
Therefore simulating flows with high beta (or low viscosity) willl create rarefied condtions (high Knudsen number) and the LBM will not be valid anymore. 
IT IS NOT CLEAR FOR ME WHY LBM IS VALID ONLY FOR LOW KNUDSEN NUMBER.
Relaxation is how BKG model approximates the collision term in the Boltzmann equation.
''' 


