import numpy as np
import os 
from LBM_BGK import LBM1D
from ex4 import ExactDifferenceForcing


DR = 1
DT = 1
R = 1
a = 2/49
b = 2/21
kappa = 0.02
viscosity = 0.1
T_R = [0.95, 0.9, 0.85]
RHO_L = [1.461727, 1.657270, 1.807140]
RHO_V = [0.579015, 0.425742, 0.319730]

L_X = 200 * DR

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ex5_fig")

class MultiphaseFlow(ExactDifferenceForcing, LBM1D):
    periodic = True

    def __init__(self, dt, dr, L, viscosity, a, b, kappa, R, T_r, rho_L, rho_V):
        super().__init__(dt, dr, L, viscosity)
        self.a = a
        self.b = b
        self.kappa = kappa
        self.R = R
        self.rho_L = rho_L
        self.rho_V = rho_V
        self.T_c, self.P_c, self.rho_c = self.compute_critical_values()
        self.T = T_r * self.T_c

        self.last_rho = None

    def compute_critical_values(self):
        T_c = 8 * self.a / (27 * self.b * self.R)
        P_c = self.R * T_c / (8 * self.b)
        rho_c = 1 / (3 * self.b)
        return T_c, P_c, rho_c

    def initial_conditions(self, lattice):
        liquid_mask = (lattice > self.L/3) & (lattice < 2*self.L/3)
        rho_L = self.rho_L * self.rho_c
        rho_V = self.rho_V * self.rho_c
        rho = np.where(liquid_mask, rho_L, rho_V).astype(np.float64)

        u = np.zeros_like(rho)
        return rho, u

    def compute_Fx(self, rho):
        P = self.non_ideal_pressure(rho)

        psi = self.psi(rho)
        dpsi = self.finite_differences(psi, degree=1)
        d3rho = self.finite_differences(rho, degree=3)

        sign = np.where(P > rho * self.c_s**2, -1.0, 1.0)
        return sign * 2 * psi * dpsi + self.kappa * rho * d3rho

    def body_force_contribution(self, rho, u, order):
        self.Fx = self.compute_Fx(rho)
        return super().body_force_contribution(rho, u, order)

    def psi(self, rho):
        P = self.non_ideal_pressure(rho)
        return np.sqrt(np.abs(P - rho * self.c_s**2))

    def finite_differences(self, array, degree):
        # periodic central differences; np.roll(a, 1)[i] = a[i-1]
        m2, m1 = np.roll(array, 2), np.roll(array, 1)
        p1, p2 = np.roll(array, -1), np.roll(array, -2)
        if degree == 1:
            return (m2 - 8 * m1 + 8 * p1 - p2) / (12 * self.dr)
        if degree == 3:
            return (-m2 + 2 * m1 - 2 * p1 + p2) / (2 * self.dr**3)
        raise ValueError(f"degree {degree} not implemented")

    def non_ideal_pressure(self, rho):
        return self.R * self.T * rho / (1 - self.b * rho) - self.a * rho**2

    def on_step(self, step, lattice, rho, u, f):
        super().on_step(step, lattice, rho, u, f)
        if step % 100 == 0:
            if self.last_rho is not None and np.max(np.abs(rho - self.last_rho)) < 1e-6:
                return True
            self.last_rho = rho.copy()

        return False


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 8))

    lattice_points = np.arange(L_X) * DR
    liquid_mask = (lattice_points > L_X/3) & (lattice_points < 2* L_X/3)

    errors = []
    for T_r, rho_l, rho_v in zip(T_R, RHO_L, RHO_V):
        sim = MultiphaseFlow(DT, DR, L_X, viscosity, a, b, kappa, R, T_r, rho_l, rho_v)
        sim.simulate(num_steps=500000, order=2, every=100)
        rho = sim.history["rho"][-1] / sim.rho_c
        computed_densities = [rho.max(), rho.min()]
        expected_densities = [rho_l, rho_v]
        error_vector = (np.array(computed_densities) - np.array(expected_densities))/expected_densities
        errors.append(np.linalg.norm(error_vector))

        print(f"T_r={T_r}: rho_l={rho.max():.6f} (ref {rho_l}, error {np.abs(error_vector[0])*100:.3f}%), rho_v={rho.min():.6f} (ref {rho_v}, error {np.abs(error_vector[1])*100:.3f}%)")
             
       
        line, = plt.plot(lattice_points, rho, label=f"T_r = {T_r}")
        initial_state = np.where(liquid_mask, rho_l, rho_v)
        plt.plot(lattice_points, initial_state, linestyle='--', color=line.get_color(), label=f"T_r = {T_r} init")

    plt.hlines([1], xmin=0, xmax=L_X, color='black', linestyle=':', label="rho_c")
    plt.xlabel("x", fontsize=15)
    plt.ylabel("rho / rho_c", fontsize=15)
    plt.tick_params(axis="both", labelsize=13)
    plt.legend(fontsize=14)
    os.makedirs(FIG_DIR,exist_ok=True)
    plt.savefig(f"{FIG_DIR}/ex5_coexistence.pdf", bbox_inches="tight")

    plt.figure(figsize=(16, 12))
    plt.plot(T_R, errors, 'o-')
    plt.xlabel("T_r", fontsize=15)
    plt.ylabel("relative error", fontsize=15)
    plt.tick_params(axis="both", labelsize=13)
    plt.savefig(f"{FIG_DIR}/errors_vs_T_r.pdf", bbox_inches="tight")

    plt.show()


