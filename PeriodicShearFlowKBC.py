from LBM_BGK import LBM_BGK
from ex3 import PeriodicShearFlow
import numpy as np

# Code from exercises/KBC_transform.m translated to python
class LBM_KBC(LBM_BGK):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.cxs = np.array([0, 0, 1, 1, 1, 0, -1, -1, -1])
        self.cys = np.array([0, 1, 1, 0, -1, -1, -1, 0, 1])
        self.weights = np.array([4/9, 1/9, 1/36, 1/9, 1/36, 1/9, 1/36, 1/9, 1/36])

        self.moments_transform_matrix = np.ones((np.size(self.cxs), np.size(self.cxs)))
        self.moments_transform_matrix[0, :] = 1
        self.moments_transform_matrix[1, :] = self.cxs
        self.moments_transform_matrix[2, :] = self.cys
        self.moments_transform_matrix[3, :] = self.cxs * self.cys
        self.moments_transform_matrix[4, :] = self.cxs ** 2
        self.moments_transform_matrix[5, :] = self.cys ** 2
        self.moments_transform_matrix[6, :] = self.cxs ** 2 * self.cys
        self.moments_transform_matrix[7, :] = self.cxs * self.cys ** 2
        self.moments_transform_matrix[8, :] = self.cxs ** 2 * self.cys ** 2

        self.populations_transform_matrix = np.linalg.inv(self.moments_transform_matrix)

        self.mask_K = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0])
        self.mask_S = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0])
        self.mask_H = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1])

        self.ix, self.iy = self.cxs + 1, self.cys + 1     # (3,3) index of each of the 9 velocities

    def to_9(self, f33):
        return f33[..., self.ix, self.iy]             # (Nx, Ny, 3, 3) -> (Nx, Ny, 9)

    def to_33(self, f9):
        f33 = np.empty(f9.shape[:-1] + (3, 3))
        f33[..., self.ix, self.iy] = f9               # (Nx, Ny, 9) -> (Nx, Ny, 3, 3)
        return f33
    
    def split_contributions(self, f):
        m = f @ self.moments_transform_matrix.T
        
        k = (m * self.mask_K ) @ self.populations_transform_matrix.T

        s = (m * self.mask_S ) @ self.populations_transform_matrix.T

        h = (m * self.mask_H ) @ self.populations_transform_matrix.T

        return k, s, h


    def update_contributions(self, f):
        k_eq, s_eq, h_eq = self.split_contributions(self.feq9)

        f9 = self.to_9(f)
        k, s, h = self.split_contributions(f9)

        self.k_eq = k_eq
        self.s_eq = s_eq
        self.h_eq = h_eq

        self.k = k
        self.s = s
        self.h = h
        
    def compute_gamma(self):
        '''
        Gamma is the relaxation term for the higher order moments, it is chosed such that the entropy is maximized

        At the beggining delta_h is zero, so we substitute gamma = 2 to fall back into the BGK model
        The fall back is correct because k = k_eq since the first two moments are conserved and k depends only on them
        '''
        entropic_dot = lambda x, y: np.sum( x * y / self.feq9, axis=-1)
        
        delta_s = self.s - self.s_eq
        delta_h = self.h - self.h_eq
        num = entropic_dot(delta_s, delta_h)
        den = entropic_dot(delta_h, delta_h)

        gamma = np.ones_like(num) * 2
        safe = den > 1e-30
        gamma[safe] = 1/self.beta - ( 2 - 1/self.beta ) * num[safe] / den[safe]
        
        return gamma

    def mirror_population(self, rho, u, f, order:int):
        self.feq9 = self.to_9(self.equilibrium_population(rho, u, order))
        self.update_contributions(f)
        gamma = self.compute_gamma()
        # s relaxes as in BGK, but h relaxes with a different rate gamma (we want to damp them because they don't contribute to the NS)
        f_mirror = self.k + (2*self.s_eq - self.s) + (1-gamma[..., None])*self.h + gamma[..., None]*self.h_eq
        return self.to_33(f_mirror)

class PeriodicShearFlowKBC(PeriodicShearFlow, LBM_KBC):
    pass

