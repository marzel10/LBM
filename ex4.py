from abc import abstractmethod

import numpy as np 
from LBM_BGK import LBM2D
import os
class ExactDifferenceForcing():
    def collision(self, rho, u, f, order=2):
         f_mirror = self.mirror_population(rho, u, f, order=order)
         F = self.body_force_contribution(rho, u, order=order)
 
         return (1 - self.beta) * f + self.beta * f_mirror + F
 
    def body_force_contribution(self, rho, u, order):
        if u.ndim == rho.ndim:          # 1D: u is a scalar field, shape (N,)
            u_accelerated = self.Fx * self.dt / rho
        else:                           # 2D: u has shape (Nx, Ny, 2), force along x only
            u_accelerated = np.zeros_like(u)
            u_accelerated[..., 0] = self.Fx * self.dt / rho

        f_eq = self.equilibrium_population(rho, u, order=order)
        f_eq_accelerated = self.equilibrium_population(rho, u + u_accelerated, order=order)

        return f_eq_accelerated - f_eq

    def real_velocity(self, rho, u_x):
        # pass the x-component (or the 1D velocity); the force acts along x only
        return u_x + self.Fx * self.dt / (2 * rho)




class PoiseuilleFlow(ExactDifferenceForcing, LBM2D):
    def __init__(self, dt, dr, H, L, Mach, Reynolds, rho_0):
        self.Reynolds = Reynolds
        self.rho_0 = rho_0
        self.Fx, viscosity = self.compute_Fx(Mach, dr, dt, H)
        super().__init__(dt, dr, L, H, viscosity)   
        self.error = []
        self.end_step = -1

    def initial_conditions(self, lattice):
        x,y = lattice
        rho = self.rho_0 * np.ones_like(x, dtype=np.float64) 
        u_x = self.U_0 * np.ones_like(x, dtype=np.float64)
        u_y = np.zeros_like(x, dtype=np.float64)
        u = np.stack((u_x, u_y), axis=-1)
        
        return rho, u

    
    def compute_Fx(self, Mach, dr, dt, H):
        self.U_0 = Mach * dr/dt * np.sqrt(1/3) # compute the initial velocity based on Mach number and lattice speed of sound
        viscosity = H * self.U_0/ self.Reynolds
        F = 12 * self.rho_0 * viscosity * self.U_0 / (H**2)
        return F, viscosity
    
    def boundary_conditions(self, f, f_post):
        f[:, 0, :, 2] = f_post[:, 0, ::-1, 0] # bottom wall, those particles that were moving downwards after collision move up after streaming
        f[:, -1, :, 0] = f_post[:, -1, ::-1, 2] # top wall, those particles that were moving upwards after collision move down after streaming
        return f

    def analytical_solution(self, rho, y):
        return self.Fx / (2*self.viscosity*rho) * y * (self.Ly - y)

    def y_nodes(self, shift=True):
        # half-way bounce-back: walls at y = 0 and y = H, fluid nodes at the cell centres (j + 1/2)
        return (np.arange(self.Ly) + (0.5 if shift else 0)) * self.dr

    def compute_error(self, shift=True):
        y = self.y_nodes(shift)
        rho = np.mean(self.history['rho'][-1])  # Get the last density field
        u_analytical = self.analytical_solution(rho, y)
        u = np.array(self.history['u'][-1])  # Get the last velocity field
        u_numerical = np.mean(self.real_velocity(rho, u[:, :, 0]), axis=0)  # Average velocity in x-direction

        error = np.linalg.norm(u_numerical - u_analytical) / np.linalg.norm(u_analytical)
        return error

    def on_step(self, step, lattice, rho, u, f):
        super().on_step(step, lattice, rho, u, f)
        if step % 10000 == 0:
            new_error = self.compute_error()
            # on_step is never called with step 0, so compare only once a previous error exists;
            # abs() because the error decreases while the flow develops
            if self.error and abs(new_error - self.error[-1]) < 1e-6:
                print(f"Converged at step {step}, error: {new_error:.6f}")
                
                self.end_step = step
                return True  # Stop the simulation if the error has converged
            self.error.append(new_error)

        return False  

def plot_error(sim, shift=True):
    # Plots error of velocity profile over time, to check if the flow has reached a steady state.
    import matplotlib.pyplot as plt


    y = sim.y_nodes(shift)
    rho = np.mean(sim.history['rho'][-1])  # Get the last density field
    u_analytical = sim.analytical_solution(rho, y)

    u_mean = np.mean(np.array(sim.history['u'])[..., 0], axis=1)  # Average velocity in x-direction over x (steps, Ny)
    u_mean = sim.real_velocity(rho, u_mean)                        # add the F dt / (2 rho) correction
    error = np.linalg.norm(u_mean - u_analytical, axis=1) / np.linalg.norm(u_analytical)
    plt.figure(figsize=(8, 6))
    plt.plot(np.arange(len(error)) * sim.dt, np.log(error))
    plt.xlabel('Time')
    plt.ylabel('LogError of Velocity in x-direction')
    plt.title('Error of Velocity Profile Over Time')



def plot_density(sim):
    import matplotlib.pyplot as plt
    rho = sim.history['rho'][-1]  # Get the last density field

    plt.figure(figsize=(8, 6))
    plt.imshow(rho.T, origin='lower', extent=[0, sim.Lx, 0, sim.Ly], aspect='auto', cmap='viridis')
    plt.colorbar(label='Density')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Density Field at Final Time Step')

  

def plot_velocity_profile(sim):
    import matplotlib.pyplot as plt
    u = sim.history['u'][-1]  # Get the last velocity field

    plt.figure(figsize=(8, 6))
    plt.imshow(u[:, :, 0].T, origin='lower', extent=[0, sim.Lx, 0, sim.Ly], aspect='auto', cmap='viridis')
    plt.colorbar(label='Velocity in x-direction')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Velocity Field at Final Time Step')

    

def plot_velocity_slice(sim, filename="ex4_profile.pdf",shift=True):
    import matplotlib.pyplot as plt
    u = sim.history['u'][-1]  # Get the last velocity field
    x_center = sim.Lx // 2  # Middle of the domain in x-direction

    rho = np.mean(sim.history['rho'][-1])  # Get the last density field
    y = sim.y_nodes(shift)
    u_analytical = sim.analytical_solution(rho, y)

    plt.figure(figsize=(8, 6))
    plt.plot(y, sim.real_velocity(rho, u[x_center, :, 0]), label='LBM Simulation')
    plt.plot(y, u_analytical, 'r--', label='Analytical Solution')
    plt.xlabel('y', fontsize=15)
    plt.ylabel('Velocity in x-direction', fontsize=15)
    plt.title('Velocity Profile at x = L/2', fontsize=16)
    plt.tick_params(axis='both', labelsize=13)
    plt.legend(fontsize=14)
    plt.savefig(filename, bbox_inches="tight") 
     
    return sim.real_velocity(rho, u[x_center, :, 0])
RE = 50 
H = [32, 64, 96]
L= 10 
DR = 1.0
DT = 1.0
RHO_0 = 1.0
MACH = 0.1 # keeping Mach number constant across the simulations ensures acoustic scaling 
SHIFT = True # shift the y nodes by 0.5 to place the walls at y=0 and y=H, and the fluid nodes at the cell centres (j + 1/2)
SUFFIX = "" if SHIFT else "_linear"

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ex4_fig")

if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    errors = []
    end_steps = []
    velocity_slices = []
    if not os.path.exists(f"{FIG_DIR}/ex4_results{SUFFIX}.npz"):
        for h in H:
            sim = PoiseuilleFlow(DT, DR, h, L, Mach=MACH, Reynolds=RE, rho_0=RHO_0)
            print(f"simulation parameters: v={sim.viscosity}, Fx={sim.Fx}, U0={sim.U_0}, beta={sim.beta}")
            sim.simulate(num_steps=1000000, order=2)
            error = sim.compute_error(shift=SHIFT)
            errors.append(error)
            end_steps.append(sim.end_step)
            # plot_error(sim)
            # plot_density(sim)
            velocity_slices.append(plot_velocity_slice(sim, filename=f"{FIG_DIR}/ex4_profile_{h}{SUFFIX}.pdf", shift=SHIFT))
            #plot_velocity_profile(sim)
            print(f"Grid size: {h}, Error: {error:.6f}")

        # save the errors and end_steps to a file for later analysis
        np.savez(f"{FIG_DIR}/ex4_results{SUFFIX}.npz", H=H, errors=errors, end_steps=end_steps)

        # Plot the velocity slices for different grid sizes
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 6))
        for i, h in enumerate(H):
            y = (np.arange(h) + (0.5 if SHIFT else 0)) * DR
            y = y/h # normalize y to [0,1]
            plt.plot(y, velocity_slices[i], label=f'Grid Size: {h}')
        analytical_y = (np.arange(max(H)) + (0.5 if SHIFT else 0)) * DR
        
        u_analytical = sim.analytical_solution(RHO_0, analytical_y)
        plt.plot(analytical_y/max(H), u_analytical, 'k--', label='Analytical Solution')
        plt.xlabel('y', fontsize=15)
        plt.ylabel('Velocity in x-direction', fontsize=15)
        plt.title('Velocity Profiles for Different Grid Sizes', fontsize=16)
        plt.tick_params(axis='both', labelsize=13)
        plt.legend(fontsize=14)
        plt.savefig(f"{FIG_DIR}/ex4_velocity_profiles{SUFFIX}.pdf", bbox_inches="tight")
    else:
        data = np.load(f"{FIG_DIR}/ex4_results{SUFFIX}.npz")
        H = data['H']
        errors = data['errors']
        end_steps = data['end_steps']

    # ploot convergence of error with grid size
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 6))
    slope = np.polyfit(np.log(H[:]), np.log(errors[:]), 1)[0]
    plt.plot(np.log(H[:]), np.log(errors[:]), 'o-', label=f'Error vs Grid Size (slope={slope:.2f})')
    plt.xlabel('log(H)', fontsize=15)
    plt.ylabel('log(Error)', fontsize=15)
    plt.tick_params(axis='both', labelsize=13) 
    plt.title('Convergence of Error with Grid Size', fontsize=15)
    plt.grid(True, which="both", ls="--")
    plt.legend(fontsize=14)
    plt.savefig(f"{FIG_DIR}/ex4_error{SUFFIX}.pdf", bbox_inches="tight")

    # Plot convergence of end time step with grid size
    plt.figure(figsize=(8, 6))
    slope = np.polyfit(np.log(H[:]), np.log(end_steps[:]), 1)[0]
    plt.plot(np.log(H[:]), np.log(end_steps[:]), 'o-', label=f'End Time Step vs Grid Size (slope={slope:.2f})')
    plt.xlabel('log(H)', fontsize=15)
    plt.ylabel('log(End Time Step)', fontsize=15)
    plt.title('Convergence of End Time Step with Grid Size', fontsize=15)
    plt.grid(True, which="both", ls="--")
    plt.legend()
    plt.savefig(f"{FIG_DIR}/ex4_end_step{SUFFIX}.pdf", bbox_inches="tight")
