# One time file: combine all saved shear-flow KE histories into one stability map.
# Each file has shape (n_nu, n_U, 4): [..., 0] = final KE, [..., 1] = initial KE,
# [..., 2] = U_0, [..., 3] = viscosity. Axis 0 = viscosity index, axis 1 = U_0 index.

import glob
import numpy as np
import matplotlib.pyplot as plt

THRESHOLD = 1.05   # run is unstable if KE(t'=5) / KE(0) > THRESHOLD (or NaN / inf)

files = sorted(glob.glob("shear_flow_KE_history_*.npy"))   # the old 2-column file is skipped

U_all, nu_all, ratio_all = [], [], []
for file in files:
    data = np.load(file)
    U, nu = data[..., 2].copy(), data[..., 3]

    # Older ex3.py runs stored U_0[j] (viscosity index) instead of U_0[i]: the U column is then
    # constant along the U axis. All U_0 values are still there along axis 0, so rebuild the grid.
    if np.allclose(U, U[:, :1]):
        U = np.broadcast_to(U[:, 0][None, :], U.shape)
        print(f"{file}: U_0 column repaired")

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = data[..., 0] / data[..., 1]

    U_all.append(U.ravel())
    nu_all.append(nu.ravel())
    ratio_all.append(ratio.ravel())
    print(f"{file}: {data.shape[0] * data.shape[1]} runs, "
          f"U_0 in [{U.min():.3f}, {U.max():.3f}], nu in [{nu.min():.2e}, {nu.max():.2e}]")

U_all = np.concatenate(U_all)
nu_all = np.concatenate(nu_all)
ratio_all = np.concatenate(ratio_all)

unstable = ~(ratio_all <= THRESHOLD)   # NaN / inf count as unstable
print(f"Total runs: {len(ratio_all)}, unstable: {unstable.sum()}")

fig, ax = plt.subplots(figsize=(9, 7))
ax.scatter(U_all[~unstable], nu_all[~unstable], c="tab:green", s=25, label=f"stable (KE ratio ≤ {THRESHOLD})")
ax.scatter(U_all[unstable], nu_all[unstable], c="tab:red", marker="x", s=25, label=f"unstable (KE ratio > {THRESHOLD})")

ax.set_yscale("log")   # viscosities span several orders of magnitude
ax.set_xlabel("U_0")
ax.set_ylabel("Viscosity")
ax.set_title("Shear-flow stability map (all runs)")

# secondary x-axis with the Mach number  Ma = U_0 / c_s,  c_s = 1/sqrt(3) (lattice units)
c_s = np.sqrt(1 / 3)
sec = ax.secondary_xaxis("top", functions=(lambda u: u / c_s, lambda ma: ma * c_s))
sec.set_xlabel("Mach number")

ax.legend()
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig("shear_flow_stability_all.png", dpi=150, bbox_inches="tight")
plt.show()
