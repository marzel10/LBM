import os
import warnings
from tqdm import tqdm

import numpy as np
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod

class LBM_BGK(ABC):
    def __init__(self, dt, dr, L, viscosity):
        self.dt = dt
        self.dr = dr
        self.L = L
        self.viscosity = viscosity

        self.c_s = dr/dt * np.sqrt(1/3)
        self.beta = (viscosity/(dt*self.c_s**2)+0.5)**(-1)/2
        
        self.c_1D = np.array([-dr/dt, 0, dr/dt])
        self.w_1D = np.array([1/6, 2/3, 1/6])

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Skip incomplete base classes such as LBM1D / LBM2D (they still have abstract methods)
        is_abstract = any(getattr(getattr(cls, name, None), "__isabstractmethod__", False)
                          for name in ("discretize_domain", "initial_conditions", "equilibrium_population",
                                       "streaming", "compute_macroscopic_variables"))
        if is_abstract:
            return
        if cls.boundary_conditions is LBM_BGK.boundary_conditions and not getattr(cls, "periodic", False):
            warnings.warn(
                f"{cls.__name__} does not override boundary_conditions: "
                "periodic boundaries will be used. Set `periodic = True` to silence this.",
                stacklevel=2,
            )


    def simulate(self, num_steps, order:int, every: int = 1):
        lattice = self.discretize_domain()
        rho, u = self.initial_conditions(lattice)

        f = self.equilibrium_population(rho, u, order=order)

        self.on_start(lattice, rho, u, f)
        for step in range(1, num_steps+1):
            f = self.collision(rho, u, f, order=order)
            f = self.streaming(f)
            rho, u = self.compute_macroscopic_variables(f)

            if step % every == 0:
                if self.on_step(step, lattice, rho, u, f):   # early stopping
                    break




    def collision(self, rho, u, f, order:int):
        f_mirror = self.mirror_population(rho, u, f, order=order)
        return f - self.beta * (f - f_mirror)

    def mirror_population(self, rho, u, f, order:int):
        f_eq = self.equilibrium_population(rho, u, order=order)
        return 2*f_eq - f

    @abstractmethod
    def discretize_domain(self):...
    @abstractmethod
    def initial_conditions(self, lattice):...
    @abstractmethod
    def equilibrium_population(self, rho, u, order: int):...
    @abstractmethod
    def streaming(self, f):...
    @abstractmethod
    def compute_macroscopic_variables(self, f):...


    def boundary_conditions(self, f, f_post):
        # Applying periodic boundary conditions by default
        return f


    def on_start(self, lattice, rho, u, f):
        self.history = {"step": [], "rho": [], "u": []}
        self.history["step"].append(0)
        self.history["rho"].append(rho.copy())
        self.history["u"].append(u.copy())

    def on_step(self, step, lattice, rho, u, f):
        self.history["step"].append(step)
        self.history["rho"].append(rho.copy())
        self.history["u"].append(u.copy())

    def equilibrium_1D(self, rho, u, order: int):
        """D1Q3 equilibrium for arrays of any shape; returns shape rho.shape + (3,)."""
        u = u[..., None]
        O1 = self.c_1D * u / self.c_s**2
        O2 = (self.c_1D**2 - self.c_s**2) * u**2 / (2 * self.c_s**4)
        return self.w_1D * rho[..., None] * (1 + O1 + (O2 if order >= 2 else 0))





class LBM1D(LBM_BGK):
    def discretize_domain(self):
        return np.arange(0, self.L, self.dr)

    def equilibrium_population(self, rho, u, order: int):
        return self.equilibrium_1D(rho, u, order)


    def streaming(self, f):
        f_post = f.copy()

        f[:, 0] = np.roll(f[:,0], -1)
        f[:, 2] = np.roll(f[:,2], 1)

        self.boundary_conditions(f, f_post)

        return f

    def compute_macroscopic_variables(self, f):
        rho = np.sum(f, axis=1)
        u = np.sum(f * self.c_1D, axis=1) / rho
        return rho, u


class LBM2D(LBM_BGK):

    def __init__(self, dt, dr, Lx, Ly, viscosity):
        super().__init__(dt, dr, L=Lx if Lx == Ly else None, viscosity=viscosity)   # square domains keep self.L
        self.Lx = Lx
        self.Ly = Ly

    def discretize_domain(self):
        return np.meshgrid(np.arange(0, self.Lx, self.dr), np.arange(0, self.Ly, self.dr), indexing='ij')

    def equilibrium_population(self, rho, u, order: int):
        '''
        D2Q9 equilibrium, built as the product of two D1Q3 equilibria.
        Returns shape (Nx, Ny, 3, 3); velocity index (i, j) means c = (i-1, j-1):
            f[..., 0, :]  cx = -1 (moving left)     f[..., :, 0]  cy = -1 (moving down)
            f[..., 1, :]  cx =  0                   f[..., :, 1]  cy =  0
            f[..., 2, :]  cx = +1 (moving right)    f[..., :, 2]  cy = +1 (moving up)
            f[..., 1, 1]  rest population
        '''
        horizontal_eq = self.equilibrium_1D(rho, u[..., 0], order) # shape (Nx, Ny, 3)
        vertical_eq = self.equilibrium_1D(rho, u[..., 1], order) # shape (Nx, Ny, 3)
        return horizontal_eq[..., :, None] * vertical_eq[..., None, :]/ rho[..., None, None] # shape (Nx, Ny, 3, 3)

    def streaming(self, f):
        f_post = f.copy()  # post-collision populations, needed for bounce-back

        for i in range(3):
            for j in range(3):
                f[:, :, i, j] = np.roll(f_post[:, :, i, j], (i - 1, j - 1), axis=(0, 1))

        self.boundary_conditions(f, f_post)

        return f


    def compute_macroscopic_variables(self, f):
        rho = np.sum(f, axis=(2, 3))
        u_x = np.sum(f *self.c_1D[None, None, :, None], axis=(2, 3)) / rho
        u_y = np.sum(f * self.c_1D[None, None, None, :], axis=(2, 3)) / rho
        u = np.stack((u_x, u_y), axis=-1)
        return rho, u

    def interpolate_periodic(self, u, p, dr):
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

    # ------------------------------------------------------------------
    # Plot hooks: override these in a subclass to change what is shown
    # (e.g. non-dimensional fields), without touching the animation code.
    # ------------------------------------------------------------------
    def plot_fields(self, frame):
        '''Fields to plot for history entry `frame`: returns (P, u) with shapes (Nx, Ny), (Nx, Ny, 2).'''
        rho = self.history["rho"][frame]
        return rho * self.c_s**2, self.history["u"][frame]   # ideal gas: P = rho * cs^2

    def time_label(self, frame):
        '''Time shown in the titles for history entry `frame`.'''
        return f"t={self.history['step'][frame] * self.dt:.0f}"

    def particle_colors(self, p):
        '''Colours for tracer particles starting at positions p (N, 2). Default: by starting height.'''
        return plt.cm.viridis(p[:, 1] / self.Ly)

    def decorate_particle_axes(self, ax):
        '''Extra lines/annotations on the particle plot (none by default).'''
        pass

    def _finish_animation(self, ani, fig, save, file_name, interval):
        if save:
            ani.save(file_name, writer="pillow", fps=1000 // interval)
            print(f"Animation saved as {file_name} in {os.getcwd()}")
            plt.close(fig)
        else:
            plt.show()
        return ani

    def animate_particles(self, n_particles=2000, frame_step=5, interval=30, save=False, file_name="particles.gif", seed=0):
        from matplotlib.animation import FuncAnimation

        rng = np.random.default_rng(seed)
        box = np.array([self.Lx, self.Ly])
        p = rng.uniform(0, 1, size=(n_particles, 2)) * box
        colors = self.particle_colors(p)

        # Advect with the stored LBM velocity (explicit Euler between consecutive history entries,
        # so it stays correct when simulate() was run with every > 1)
        steps = self.history["step"]
        positions, frames = [p.copy()], [0]
        for k in range(len(steps) - 1):
            dt_hist = (steps[k + 1] - steps[k]) * self.dt
            p = (p + self.interpolate_periodic(self.history["u"][k], p, self.dr) * dt_hist) % box
            if (k + 1) % frame_step == 0:
                positions.append(p.copy())
                frames.append(k + 1)

        fig, ax = plt.subplots(figsize=(6, 6))
        scat = ax.scatter(positions[0][:, 0], positions[0][:, 1], c=colors, s=4)
        self.decorate_particle_axes(ax)
        ax.set(xlim=(0, self.Lx), ylim=(0, self.Ly), xlabel="x", ylabel="y")
        ax.set_aspect("equal")

        def update(i):
            scat.set_offsets(positions[i])
            ax.set_title(f"Particles, {self.time_label(frames[i])}")
            return (scat,)

        ani = FuncAnimation(fig, update, frames=len(positions), interval=interval, blit=False)
        return self._finish_animation(ani, fig, save, file_name, interval)

    def animate_flow_fields(self, file_name="flow_fields.gif", interval=50, frame_step=20, save=False):
        from matplotlib.animation import FuncAnimation

        frames = range(0, len(self.history["step"]), frame_step)
        fields = [self.plot_fields(k) for k in frames]

        # Fixed colour scales over all frames: the colorbars are created once
        P_min = min(P.min() for P, _ in fields)
        P_max = max(P.max() for P, _ in fields)
        u_max = max(np.linalg.norm(u, axis=-1).max() for _, u in fields)
        u_norm = plt.Normalize(0, u_max)

        P0, u0 = fields[0]
        x = np.arange(u0.shape[0])
        y = np.arange(u0.shape[1])

        fig, axs = plt.subplots(1, 2, figsize=(10, 5))
        im_P = axs[0].imshow(P0.T, origin="lower", cmap="viridis", vmin=P_min, vmax=P_max)
        fig.colorbar(im_P, ax=axs[0])

        sp = axs[1].streamplot(x, y, u0[..., 0].T, u0[..., 1].T,
                               color=np.linalg.norm(u0, axis=-1).T,
                               cmap="viridis", norm=u_norm, density=1.5)
        fig.colorbar(sp.lines, ax=axs[1])

        for ax in axs.flat:
            ax.set_aspect("equal")
            ax.set(xlabel="x", ylabel="y")

        def update(i):
            nonlocal sp  # sp is reassigned below, so it must refer to the outer variable
            P, u = fields[i]
            im_P.set_data(P.T)
            # Remove the previous streamlines and their arrowheads (arrows are separate patches)
            sp.lines.remove()
            for patch in list(axs[1].patches):
                patch.remove()
            sp = axs[1].streamplot(x, y, u[..., 0].T, u[..., 1].T,
                                   color=np.linalg.norm(u, axis=-1).T,
                                   cmap="viridis", norm=u_norm, density=1.5)
            t_label = self.time_label(frames[i])
            axs[0].set_title(f"Pressure, {t_label}")
            axs[1].set_title(f"Velocity magnitude, {t_label}")
            return im_P, sp.lines

        ani = FuncAnimation(fig, update, frames=len(fields), interval=interval, blit=False)
        return self._finish_animation(ani, fig, save, file_name, interval)
