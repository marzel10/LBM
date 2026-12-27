import os
import numpy as np
from LBM_BGK import LBM2D

DT = float(1.0)
DR = float(1.0)
RHO_0 = float(1.0)
TPRIME = float(5.0)

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ex3_fig")

class PeriodicShearFlow(LBM2D):
    
    periodic = True  # Set periodic boundary conditions (LBM_BGK default anyway)

    def __init__(self, dt, dr, L, viscosity, U_0, P_0):
        super().__init__(dt, dr, L, L, viscosity)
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

def vorticity(u, dr=1.0):
    '''Vorticity w = d(u_y)/dx - d(u_x)/dy of u (Nx, Ny, 2); central differences, periodic in x and y.'''
    ux, uy = u[..., 0], u[..., 1]
    duy_dx = (np.roll(uy, -1, axis=0) - np.roll(uy, 1, axis=0)) / (2 * dr)
    dux_dy = (np.roll(ux, -1, axis=1) - np.roll(ux, 1, axis=1)) / (2 * dr)
    return duy_dx - dux_dy


def plot_solution(sim, save=False, file_name="solution.pdf"):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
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

    # Plot vorticity (symmetric colour scale: red = counter-clockwise, blue = clockwise)
    w = vorticity(sim.history["u"][-1], sim.dr)
    w_max = np.abs(w).max()
    im2 = ax[2].imshow(w.T, origin='lower', extent=[0, sim.L, 0, sim.L], cmap='RdBu_r', vmin=-w_max, vmax=w_max)
    plt.colorbar(im2, ax=ax[2])
    ax[2].set_title(f"Vorticity, t' = {sim.history['step'][-1] * sim.dt * sim.U_0 / sim.L:.2f}")
    ax[2].set_xlabel('x')
    ax[2].set_ylabel('y')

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

def fit_boundary(viscosity, U_0, stable):
    # Boundary points: in each U_0 column, the midpoint between the highest unstable
    # viscosity and the stable one above it.
    order = np.argsort(viscosity)                  # row indices sorted by increasing viscosity (instabilities expected first at low viscosity)
    nu_sorted = viscosity[order]
    U_pts, nu_pts = [], []
    for i in range(len(U_0)):
        unstable_idx = np.where(~stable[order, i])[0]
        if len(unstable_idx) == 0 or unstable_idx[-1] == len(order) - 1:
            continue                               # boundary outside the viscosity range in this column
        k = unstable_idx[-1] # index with the higest unstable viscosity
        U_pts.append(U_0[i]) # append velocity for which instability was found
        nu_pts.append(0.5 * (nu_sorted[k] + nu_sorted[k + 1]))
    U_pts, nu_pts = np.array(U_pts), np.array(nu_pts)

    # Physical -> imshow cell coordinates (linear interpolation in U_0 and in nu between rows)
    to_x = lambda U: np.interp(U, U_0, np.arange(len(U_0)))
    to_y = lambda nu: np.interp(nu, nu_sorted, order)

    if len(U_pts) >= 2:   # need at least 2 points for a line
        coeffs = np.polyfit(U_pts, nu_pts, 1)      # nu_c = a U + b
        a2, b2 = coeffs
        print(f"Stability boundary fit: nu_c = {a2:.4g} U + {b2:.4g}")

        U_fine = np.linspace(U_0.min(), U_0.max(), 200)
        nu_fit = np.polyval(coeffs, U_fine)
    else:
        return None
    c2 = 0.0  # not used, but returned for consistency with the quadratic fit
    return U_pts, nu_pts, U_fine, nu_fit, a2, b2, c2, to_x, to_y

def set_tiks(ax, U_0, viscosity, step=3):
    ax.set_xticks(range(0, len(U_0), step), [f"{u:.3f}" for u in U_0[::step]], rotation=45, fontsize=13)
    ax.set_yticks(range(0, len(viscosity), step), [f"{nu:.1e}" for nu in viscosity[::step]], fontsize=13)
    ax.set_xlabel('U_0', fontsize=15)
    ax.set_ylabel('Viscosity', fontsize=15)

    # Secondary axes: same cell positions, labelled with Mach number (top) and beta (right)
    mach = U_0 / ((DR/DT) * np.sqrt(1/3))          # Ma = U_0 / c_s
    beta = 1 / (6 * viscosity / DT + 1)              # inverse of nu = dt/3 * (1/(2 beta) - 1/2)
    top = ax.secondary_xaxis('top')
    top.set_xticks(range(0, len(U_0), step), [f"{m:.2f}" for m in mach[::step]], rotation=45, fontsize=13)
    top.set_xlabel('Mach number', fontsize=15)
    right = ax.secondary_yaxis('right')
    right.set_yticks(range(0, len(viscosity), step), [f"{b:.4f}" for b in beta[::step]], fontsize=13)
    right.set_ylabel('beta', fontsize=15)

def plot_stability(viscosity, U_0, stable, file_name):

    plt.figure(figsize=(10, 8))
    plt.imshow(stable, origin='lower', aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
    plt.title('Stable (green) / unstable (red)', fontsize=15)
    set_tiks(plt.gca(), U_0, viscosity, step=5)

    outputs = fit_boundary(viscosity, U_0, stable)
    if outputs is None:
        print("Not enough boundary points to fit a line.")
        plt.savefig(file_name, bbox_inches="tight")
        print(f"Stability map saved as {file_name}")
        return

    U_pts, nu_pts, U_fine, nu_fit, a2, b2, c2, to_x, to_y = outputs

    plt.plot(to_x(U_pts), to_y(nu_pts), 'kx', label='Boundary points')
    plt.plot(to_x(U_fine), to_y(nu_fit), 'k--', label=f'Linear fit: nu_c = {a2:.4g} U + {b2:.4g}')
    plt.legend(loc='lower right')   # after the labelled lines exist, otherwise the legend is empty

    plt.savefig(file_name, bbox_inches="tight")
    print(f"Stability map saved as {file_name}")

def plot_vorticity(sim, save=False, file_name="vorticity.pdf"):
    import matplotlib.pyplot as plt

    w = vorticity(sim.history["u"][-1], sim.dr)
    w_max = np.abs(w).max()

    plt.figure(figsize=(6, 5))
    im = plt.imshow(w.T, origin='lower', extent=[0, sim.L, 0, sim.L], cmap='RdBu_r', vmin=-w_max, vmax=w_max)
    plt.colorbar(im, label='Vorticity')
    plt.title(f"Vorticity at t' = {sim.history['step'][-1] * sim.dt * sim.U_0 / sim.L:.2f}")
    plt.xlabel('x')
    plt.ylabel('y')

    if save:
        plt.savefig(file_name, dpi=150, bbox_inches='tight')
        print(f"Vorticity plot saved as {file_name}")
        plt.close()
    else:
        plt.show()

if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    visualize = False
    L = 96
    KBC = False

    if KBC:
        from PeriodicShearFlowKBC import PeriodicShearFlowKBC
        solve_class =  PeriodicShearFlowKBC
        postfix = "_KBC"
        viscosity = np.geomspace(0.000001,0.000011, 10)
        desired_mach = np.linspace(0.1, 0.3, 10)
    else:
        solve_class = PeriodicShearFlow
        postfix = ""
        viscosity = np.geomspace(0.0003,0.003, 50)
        desired_mach = np.linspace(0.1, 0.3, 50)
    U_0 = np.array(desired_mach) * (DR/DT) * np.sqrt(1/3)

    if visualize:
        # Convergence study at fixed Reynolds and Mach number:
        # U (lattice units) stays the same, so Ma = U / c_s is fixed; nu is scaled with L to keep Re = U L / nu.
        v_ref = 0.001            # viscosity at the reference resolution
        Ma = 0.1
        U = Ma * (DR/DT) * np.sqrt(1/3)  # fixed -> Ma ~ 0.1

        Re = U * L / v_ref       # L = 96 here (reference resolution)
        L_refine = [30, 60, 70, 80, 96, 160]

        for L in L_refine:
            v = U * L / Re       # nu grows with L, Re stays fixed
            sim = solve_class(DT, DR, L, v, U, RHO_0/3)
            t = TPRIME * L/U
            num_steps = int(t/DT)
            sim.simulate(num_steps=num_steps, order=2, every=1)
            print(f"L={L}, nu={v:.2e}, Re={U * L / v:.0f}, Ma={U / np.sqrt(1/3):.2f}: simulated {num_steps} steps, "
                  f"kinetic energy: {sim.kinetic_energy_history[-1]/sim.kinetic_energy_history[0]:.4f} times initial KE")
            plot_vorticity(sim, save=True, file_name=f"{FIG_DIR}/ex3_vorticity_{L}.pdf")

        if len(L_refine) == 1:
            plot_solution(sim, save=True, file_name=f"{FIG_DIR}/shear_flow_{L}{postfix}.pdf")
            sim.animate_particles(save=True, file_name=f"{FIG_DIR}/shear_flow_particles_{L}{postfix}.gif")
    else: 
        from concurrent.futures import ProcessPoolExecutor, as_completed
        from tqdm import tqdm

        if os.path.exists(f"{FIG_DIR}/shear_flow_KE_history_{viscosity[0]:.3f}_{U_0[0]:.3f}{postfix}.npy") :
            KE_history = np.load(f"{FIG_DIR}/shear_flow_KE_history_{viscosity[0]:.3f}_{U_0[0]:.3f}{postfix}.npy")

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
            np.save(f"{FIG_DIR}/shear_flow_KE_history_{viscosity[0]:.3f}_{U_0[0]:.3f}{postfix}.npy", KE_history) 

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(13, 5))

        ratio = KE_history[..., 0] / KE_history[..., 1]                      # final / initial KE
        log_ratio = np.where(np.isfinite(ratio), np.log10(ratio), np.nan)    # blown-up runs show blank
        stable = ratio < 1.05    # shape (len(viscosity), len(U_0)); 1 = stable, 0 = unstable   

        plot_stability(viscosity, U_0, stable,f"{FIG_DIR}/ex3_stability{postfix}.pdf")
        
        im = ax[0].imshow(log_ratio, origin='lower', aspect='auto', cmap='viridis')
        fig.colorbar(im, ax=ax[0], label="log10(KE(t'=5) / KE(0))", pad=0.18)   # room for the beta axis
        ax[0].set_title('Kinetic energy ratio')

        ax[1].imshow(stable, origin='lower', aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
        ax[1].set_title('Stable (green) / unstable (red)')

        outputs = fit_boundary(viscosity, U_0, stable)

        if outputs is not None:
            U_pts, nu_pts, U_fine, nu_fit, a2, b2, c2, to_x, to_y = outputs
            ax[0].plot(to_x(U_pts), to_y(nu_pts), 'kx', label='Boundary points')
            ax[0].plot(to_x(U_fine), to_y(nu_fit), 'k--', label=f'Linear fit: nu_c = {a2:.4g} U + {b2:.4g}')

            ax[1].plot(to_x(U_pts), to_y(nu_pts), 'kx', label='Boundary points')
            ax[1].plot(to_x(U_fine), to_y(nu_fit), 'k--', label=f'Linear fit: nu_c = {a2:.4g} U + {b2:.4g}')
            ax[1].legend(loc='lower right', fontsize=8)   # same lines on both panels, so one legend is enough

        set_tiks(ax[0], U_0, viscosity)
        set_tiks(ax[1], U_0, viscosity)

        fig.tight_layout()
        fig.savefig(f"{FIG_DIR}/shear_flow_stability_{viscosity[0]:.3f}_{U_0[0]:.3f}{postfix}.pdf", dpi=150, bbox_inches='tight')
        plt.show()
        

                



