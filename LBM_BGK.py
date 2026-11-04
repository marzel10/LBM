import warnings

import numpy as np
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
                self.on_step(step, lattice, rho, u, f)



    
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
    def discretize_domain(self):
        return np.meshgrid(np.arange(0, self.L, self.dr), np.arange(0, self.L, self.dr), indexing='ij')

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