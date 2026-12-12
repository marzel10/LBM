# Stability map of the periodic shear flow with U_0 and viscosity both on log scales.
# Loads all shear_flow_KE_history_*.npy files (or the ones given on the command line).
# Each file has shape (n_nu, n_U, 4): [..., 0] = final KE, [..., 1] = initial KE,
# [..., 2] = U_0, [..., 3] = viscosity. Axis 0 = viscosity index, axis 1 = U_0 index.
#
# Usage:  python plot_stability_loglog.py                 (most recent file only)
#         python plot_stability_loglog.py all             (all files)
#         python plot_stability_loglog.py file1.npy ...   (selected files)

import sys
import glob
import numpy as np
import matplotlib.pyplot as plt

DT, DR = 1.0, 1.0
THRESHOLD = 1.05     # run is unstable if KE(t'=5) / KE(0) > THRESHOLD (or NaN / inf)
FIT_DEG = 2          # polynomial degree of the boundary fit in log-log space
C_S = (DR / DT) * np.sqrt(1 / 3)

import os
# Default: only the most recently written results file. Pass "all" to load every file.
all_files = glob.glob("shear_flow_KE_history_*.npy")
if sys.argv[1:] == ["all"]:
    files = sorted(all_files)
else:
    files = sys.argv[1:] or [max(all_files, key=os.path.getmtime)]
print(f"Using: {files}")

U_all, nu_all, unstable_all = [], [], []
U_bnd, nu_bnd = [], []          # boundary points (one per U_0 column per file)

for file in files:
    data = np.load(file)
    if data.ndim != 3 or data.shape[-1] != 4:
        print(f"{file}: skipped (shape {data.shape})")
        continue
    U, nu = data[..., 2].copy(), data[..., 3]

    # Older ex3.py runs stored U_0[j] (viscosity index) instead of U_0[i]; the U column is then
    # constant along the U axis. For square grids all U_0 values are still on axis 0 -> rebuild.
    if data.shape[1] > 1 and np.allclose(U, U[:, :1]):
        if data.shape[0] != data.shape[1]:
            print(f"{file}: skipped (U_0 column broken and grid not square, cannot repair)")
            continue
        U = np.broadcast_to(U[:, 0][None, :], U.shape)
        print(f"{file}: U_0 column repaired")

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = data[..., 0] / data[..., 1]
    unstable = ~(ratio <= THRESHOLD)    # NaN / inf count as unstable

    U_all.append(U.ravel()); nu_all.append(nu.ravel()); unstable_all.append(unstable.ravel())

    # Boundary per U_0 column: geometric midpoint between the highest unstable viscosity
    # and the next (stable) viscosity above it.
    order = np.argsort(nu[:, 0])
    nu_sorted = nu[order, 0]
    for i in range(data.shape[1]):
        unstable_idx = np.where(unstable[order, i])[0]
        if len(unstable_idx) == 0 or unstable_idx[-1] == len(order) - 1:
            continue                    # boundary outside this file's viscosity range
        k = unstable_idx[-1]
        U_bnd.append(U[0, i])
        nu_bnd.append(np.sqrt(nu_sorted[k] * nu_sorted[k + 1]))

    print(f"{file}: {unstable.size} runs, {unstable.sum()} unstable")

U_all, nu_all, unstable_all = map(np.concatenate, (U_all, nu_all, unstable_all))
U_bnd, nu_bnd = np.array(U_bnd), np.array(nu_bnd)

fig, ax = plt.subplots(figsize=(9, 7))
ax.scatter(U_all[~unstable_all], nu_all[~unstable_all], c="tab:green", s=20,
           label=f"stable (KE ratio ≤ {THRESHOLD})")
ax.scatter(U_all[unstable_all], nu_all[unstable_all], c="tab:red", marker="x", s=20,
           label=f"unstable (KE ratio > {THRESHOLD})")

# Boundary fit: log10(nu_c) = polynomial in log10(U_0)
if len(U_bnd) > FIT_DEG:
    coeffs = np.polyfit(np.log10(U_bnd), np.log10(nu_bnd), FIT_DEG)
    terms = " + ".join(f"{c:.4g}·x^{FIT_DEG - n}" for n, c in enumerate(coeffs))
    print(f"Boundary fit (x = log10 U_0): log10(nu_c) = {terms}")
    U_fine = np.geomspace(U_bnd.min(), U_bnd.max(), 200)
    ax.scatter(U_bnd, nu_bnd, facecolors="white", edgecolors="black", s=30, zorder=3,
               label="boundary points")
    ax.plot(U_fine, 10 ** np.polyval(coeffs, np.log10(U_fine)), "--", color="magenta", lw=2,
            zorder=4, label=f"deg-{FIT_DEG} fit in log-log")
else:
    print("Not enough boundary points for a fit")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("U_0")
ax.set_ylabel("Viscosity")
ax.set_title("Shear-flow stability map (log-log)")

# Secondary axes: Mach number (top) and beta (right)
top = ax.secondary_xaxis("top", functions=(lambda u: u / C_S, lambda ma: ma * C_S))
top.set_xlabel("Mach number")

def nice_ticks(vmin, vmax, mantissas=(1, 1.5, 2, 3, 5, 7)):
    '''Log-scale ticks m * 10^e that lie inside [vmin, vmax].'''
    exps = range(int(np.floor(np.log10(vmin))), int(np.ceil(np.log10(vmax))) + 1)
    t = np.array([m * 10.0**e for e in exps for m in mantissas])
    return t[(t >= vmin * 0.999) & (t <= vmax * 1.001)]

# Fix the limits to the data (with a small margin) so the ticks don't stretch the axes
ax.set_xlim(U_all.min() / 1.1, U_all.max() * 1.1)
ax.set_ylim(nu_all.min() / 1.2, nu_all.max() * 1.2)
x_lo, x_hi = ax.get_xlim()
y_lo, y_hi = ax.get_ylim()

# Plain-number ticks instead of 10^x (the ranges cover only ~1 decade)
plain = plt.FuncFormatter(lambda v, _: f"{v:g}")
for axis, ticks in ((ax.xaxis, nice_ticks(x_lo, x_hi)),
                    (top.xaxis, nice_ticks(x_lo / C_S, x_hi / C_S))):
    axis.set_ticks(ticks)
    axis.set_major_formatter(plain)
    axis.set_minor_formatter(plt.NullFormatter())

nu_ticks = nice_ticks(y_lo, y_hi)
ax.yaxis.set_ticks(nu_ticks)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1e}"))
ax.yaxis.set_minor_formatter(plt.NullFormatter())

right = ax.secondary_yaxis("right", functions=(lambda nu: 1 / (6 * nu / DT + 1),
                                               lambda b: DT / 6 * (1 / b - 1)))
right.set_ylabel("beta")
right.set_yticks(1 / (6 * nu_ticks / DT + 1))   # beta at the same heights as the viscosity ticks
right.yaxis.set_major_formatter(plt.FuncFormatter(lambda b, _: f"{b:.4f}"))
right.yaxis.set_minor_locator(plt.NullLocator())

ax.legend(loc="lower right", fontsize=9)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig("shear_flow_stability_loglog.png", dpi=150, bbox_inches="tight")
plt.show()
