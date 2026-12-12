import os
import numpy as np
from LBM_BGK import LBM2D

DT = float(1.0)
DR = float(1.0)
RHO_0 = float(1.0)
TPRIME = float(5.0)

class PeriodicShearFlow(LBM2D):
    
    periodic = True  # Set periodic boundary conditions (LBM_BGK default anyway)

    def __init__(self, dt, dr, L, viscosity, U_0, P_0):
        super().__init__(dt, dr, L, viscosity)
        self.thickness = 80 
        self.amplitude = 0.05
        self.U_0 = U_0
        self.P_0 = P_0
        


    def initial_conditions(self, lattice):
        x, y = lattice  # meshgrid returns a list [X, Y], each of shape (L, L)

        u_x = self.U_0 * np.tanh(self.thickness * (0.25 - np.abs(y/self.L - 0.5))) # shape (L, L)
        u_y = self.U_0 * self.amplitude * np.sin(2 * np.pi * (x/self.L + 0.25)) # shape (L, L)
        u = np.stack((u_x, u_y), axis=-1)  # shape (L, L, 2)

        rho = np.ones_like(x, dtype=np.float64) * self.P_0 * 3 

        return rho, u

    def kinetic_energy(self, rho, u):
        KE = np.sum(rho * (u[..., 0]**2 + u[..., 1]**2)) 

        return KE

    def on_start(self, lattice, rho, u, f):
        super().on_start(lattice, rho, u, f)
        self.kinetic_energy_history = [self.kinetic_energy(rho, u)]

    def on_step(self, step, lattice, rho, u, f):
        super().on_step(step, lattice, rho, u, f)
        ke = self.kinetic_energy(rho, u)
        self.kinetic_energy_history.append(ke)
        # Stop if KE is NaN/inf or has grown far above its initial value (simulation blew up)
        if not np.isfinite(ke) or ke > 10 * self.kinetic_energy_history[0]:
            return True
        return False

    # --- Plot hooks used by LBM2D.animate_particles ---
    def particle_colors(self, p, n_stripes=8):
        '''Hue = starting stream (middle band moves +x, outer bands -x);
        light/dark vertical stripes in x make the roll-up of the shear layers visible.'''
        import matplotlib.pyplot as plt
        y_rel = p[:, 1] / self.L
        in_middle = (y_rel > 0.25) & (y_rel < 0.75)
        stripe = (p[:, 0] // (self.L / n_stripes)).astype(int) % 2   # 0 = dark, 1 = light
        # tab20 comes in dark/light pairs: 0/1 blue, 6/7 red
        idx = np.where(in_middle, 6, 0) + stripe
        return plt.cm.tab20(idx)

    def decorate_particle_axes(self, ax):
        for y0 in (self.L / 4, 3 * self.L / 4):   # initial positions of the shear layers
            ax.axhline(y0, color="grey", ls="--", lw=0.8)

def plot_solution(sim, save=False, file_name="solution.png"):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    # Plot density
    im0 = ax[0].imshow(sim.history["rho"][-1].T, origin='lower', extent=[0, sim.L, 0, sim.L], cmap='viridis')
    plt.colorbar(im0, ax=ax[0])
    ax[0].set_title('Density Field')
    ax[0].set_xlabel('x')
    ax[0].set_ylabel('y')

    # Plot velocity field
    u_total = np.sqrt(sim.history["u"][-1][..., 0]**2 + sim.history["u"][-1][..., 1]**2)
    im1 = ax[1].imshow(u_total.T, origin='lower', extent=[0, sim.L, 0, sim.L], cmap='jet')
    plt.colorbar(im1, ax=ax[1])
    ax[1].set_title('Velocity Magnitude Field')
    ax[1].set_xlabel('x')
    ax[1].set_ylabel('y')

    # Plot kinetic energy
    fig_KE, ax_KE = plt.subplots(1, 1, figsize=(6, 4))
    ax_KE.plot(sim.history["step"], sim.kinetic_energy_history, marker='o', linestyle='-', color='b')
    ax_KE.set_title('Kinetic Energy')
    ax_KE.set_xlabel('Step')
    ax_KE.set_ylabel('Kinetic Energy')

    if save:
        root, ext = os.path.splitext(file_name)
        fig.savefig(file_name, dpi=150, bbox_inches='tight')
        fig_KE.savefig(f"{root}_KE{ext}", dpi=150, bbox_inches='tight')
        plt.close(fig)
        plt.close(fig_KE)
    else:
        plt.show()


def run_case(args):
    '''One shear-flow run; executed in a separate worker process.
    Must live at module level so Windows worker processes can import it.'''
    import contextlib, io
    i, j, L, U, nu, solve_class = args
    with contextlib.redirect_stdout(io.StringIO()):   # silence prints so they don't break the progress bar
        sim = solve_class(DT, DR, L, nu, U, RHO_0/3)
        num_steps = int(TPRIME * L / U / DT)
        sim.simulate(num_steps=num_steps, order=2, every=10)
    return i, j, sim.kinetic_energy_history[-1], sim.kinetic_energy_history[0]


if __name__ == "__main__":
    visualize = False
    L = 96
    # desired_betas = np.linspace(0.95, 0.999, 20)
    # viscosity = DT/3 * (1/(2*np.array(desired_betas)) - 0.5)
    viscosity = np.geomspace(0.0001,0.0011, 10)

    desired_mach = np.linspace(0.1, 0.3, 10)
    U_0 = np.array(desired_mach) * (DR/DT) * np.sqrt(1/3)
    #print(f"U_0 values for desired Mach numbers {desired_mach}: {U_0}")
    KBC = True
    if KBC:
        from PeriodicShearFlowKBC import PeriodicShearFlowKBC
        solve_class =  PeriodicShearFlowKBC
        postfix = "_KBC"
    else:
        solve_class = PeriodicShearFlow
        postfix = ""


    if visualize:
        sim = solve_class(DT, DR, L, viscosity[1], U_0[1], RHO_0/3)

        t = TPRIME * L/U_0[1]
        num_steps = int(t/DT)
        sim.simulate(num_steps=num_steps, order=2, every=1)
        print(f"Simulated {num_steps} steps, kinetic energy: {sim.kinetic_energy_history[-1]}")

        plot_solution(sim, save=False, file_name=f"shear_flow{postfix}.png")
        sim.animate_particles(save=True, file_name=f"shear_flow_particles{postfix}.gif")
    else: 
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from tqdm import tqdm

        if os.path.exists(f"shear_flow_KE_history_{viscosity[0]:.3f}_{U_0[0]:.3f}{postfix}.npy") and False:
            KE_history = np.load(f"shear_flow_KE_history_{viscosity[0]:.3f}_{U_0[0]:.3f}{postfix}.npy")

        else:

            KE_history = np.zeros((len(viscosity), len(U_0), 4))
            cases = [(i, j, L, U, nu, solve_class) for i, U in enumerate(U_0) for j, nu in enumerate(viscosity)]
            cases.sort(key=lambda c: c[3])   # slowest runs (smallest U_0 -> most steps) start first

            n_workers = min(len(cases), os.cpu_count() or 1)
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                futures = [pool.submit(run_case, c) for c in cases]
                for fut in tqdm(as_completed(futures), total=len(futures), desc="Shear-flow runs", unit="run"):
                    i, j, ke, ke0 = fut.result()
                    KE_history[j][i][0] = ke
                    KE_history[j][i][1] = ke0
                    KE_history[j][i][2] = U_0[i]
                    KE_history[j][i][3] = viscosity[j]


            # save the kinetic energy history to a file for later analysis
            np.save(f"shear_flow_KE_history_{viscosity[0]:.3f}_{U_0[0]:.3f}{postfix}.npy", KE_history) 

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        # One cell per run; viscosity is not evenly spaced (nu ~ 1/beta), so cells are placed
        # by index and the ticks are labelled with the actual U_0 / viscosity values.

        ratio = KE_history[..., 0] / KE_history[..., 1]                      # final / initial KE
        log_ratio = np.where(np.isfinite(ratio), np.log10(ratio), np.nan)    # blown-up runs show blank
        stable = ratio < 1.05    # shape (len(viscosity), len(U_0)); 1 = stable, 0 = unstable   
        
        im = ax[0].imshow(log_ratio, origin='lower', aspect='auto', cmap='viridis')
        fig.colorbar(im, ax=ax[0], label="log10(KE(t'=5) / KE(0))", pad=0.18)   # room for the beta axis
        ax[0].set_title('Kinetic energy ratio')

        ax[1].imshow(stable, origin='lower', aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
        ax[1].set_title('Stable (green) / unstable (red)')

        # Stability boundary: contour where KE ratio = 1.05, interpolated between cells.
        # Blown-up runs (NaN/inf) are set to a large value so the contour does not break there.
        boundary_field = np.nan_to_num(log_ratio, nan=10.0, posinf=10.0)
        for a in ax:
            if boundary_field.min() < np.log10(1.05) < boundary_field.max():   # boundary inside the range
                a.contour(boundary_field, levels=[np.log10(1.05)], colors='black', linewidths=2)

        # Boundary points: in each U_0 column, the geometric midpoint between the highest unstable
        # viscosity and the stable one above it (viscosity is log-spaced -> midpoint in log10).
        order = np.argsort(viscosity)                  # row indices sorted by increasing viscosity
        log_nu = np.log10(viscosity[order])
        U_pts, log_nu_pts = [], []
        for i in range(len(U_0)):
            unstable_idx = np.where(~stable[order, i])[0]
            if len(unstable_idx) == 0 or unstable_idx[-1] == len(order) - 1:
                continue                               # boundary outside the viscosity range in this column
            k = unstable_idx[-1]
            U_pts.append(U_0[i])
            log_nu_pts.append(0.5 * (log_nu[k] + log_nu[k + 1]))
        U_pts, log_nu_pts = np.array(U_pts), np.array(log_nu_pts)

        # Physical -> imshow cell coordinates (linear interpolation in U_0 and in log10(nu))
        to_x = lambda U: np.interp(U, U_0, np.arange(len(U_0)))
        to_y = lambda lnu: np.interp(lnu, log_nu, order)

        if len(U_pts) >= 3:   # need at least 3 points for a parabola
            coeffs = np.polyfit(U_pts, log_nu_pts, 2)  # log10(nu_c) = a U^2 + b U + c
            a2, b2, c2 = coeffs
            print(f"Stability boundary fit: log10(nu_c) = {a2:.4g} U^2 + {b2:.4g} U + {c2:.4g}")

            U_fine = np.linspace(U_0.min(), U_0.max(), 200)
            lnu_fit = np.polyval(coeffs, U_fine)
            inside = (lnu_fit >= log_nu[0]) & (lnu_fit <= log_nu[-1])   # only draw inside the plotted range
            for a in ax:
                a.plot(to_x(U_pts), to_y(log_nu_pts), 'o', mfc='white', mec='black', ms=5)
                a.plot(to_x(U_fine[inside]), to_y(lnu_fit[inside]), '--', color='magenta', lw=2,
                       label='deg-2 fit of log10(nu_c)')
            ax[1].legend(loc='lower right', fontsize=8)

        step = 3   # label every 3rd cell so 20 ticks don't overlap
        for a in ax:
            a.set_xticks(range(0, len(U_0), step), [f"{u:.3f}" for u in U_0[::step]], rotation=45)
            a.set_yticks(range(0, len(viscosity), step), [f"{nu:.1e}" for nu in viscosity[::step]])
            a.set_xlabel('U_0')
            a.set_ylabel('Viscosity')

            # Secondary axes: same cell positions, labelled with Mach number (top) and beta (right)
            mach = U_0 / ((DR/DT) * np.sqrt(1/3))          # Ma = U_0 / c_s
            beta = 1 / (6 * viscosity / DT + 1)              # inverse of nu = dt/3 * (1/(2 beta) - 1/2)
            top = a.secondary_xaxis('top')
            top.set_xticks(range(0, len(U_0), step), [f"{m:.2f}" for m in mach[::step]], rotation=45)
            top.set_xlabel('Mach number')
            right = a.secondary_yaxis('right')
            right.set_yticks(range(0, len(viscosity), step), [f"{b:.4f}" for b in beta[::step]])
            right.set_ylabel('beta')

        fig.tight_layout()
        fig.savefig(f"shear_flow_stability_{viscosity[0]:.3f}_{U_0[0]:.3f}{postfix}.png", dpi=150, bbox_inches='tight')
        plt.show()
        

                



