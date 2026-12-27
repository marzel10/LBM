# LBM

Lattice Boltzmann Method (LBM) simulations in Python.

## Files and classes

<table>
  <thead>
    <tr><th>File</th><th>Class</th><th>Inherits from</th><th>Description</th></tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3"><a href="LBM_BGK.py">LBM_BGK.py</a></td>
      <td><code>LBM_BGK</code></td>
      <td><code>ABC</code></td>
      <td>Abstract base class with the simulation loop and BGK collision</td>
    </tr>
    <tr>
      <td><code>LBM1D</code></td>
      <td><code>LBM_BGK</code></td>
      <td>1D solver (D1Q3 lattice)</td>
    </tr>
    <tr>
      <td><code>LBM2D</code></td>
      <td><code>LBM_BGK</code></td>
      <td>2D solver (D2Q9 lattice) with flow field and particle animations</td>
    </tr>
    <tr>
      <td><a href="ex1_AD.py">ex1_AD.py</a></td>
      <td><code>AdvectionDiffusion1D</code></td>
      <td><code>LBM1D</code></td>
      <td>1D advection-diffusion</td>
    </tr>
    <tr>
      <td><a href="ex1_ST.py">ex1_ST.py</a></td>
      <td><code>ShockTube1D</code></td>
      <td><code>LBM1D</code></td>
      <td>1D shock tube</td>
    </tr>
    <tr>
      <td rowspan="2"><a href="ex2.py">ex2.py</a></td>
      <td><code>RunConfig</code></td>
      <td>–</td>
      <td>Dataclass with the run parameters</td>
    </tr>
    <tr>
      <td><code>TaylorGreenVortex2D</code></td>
      <td><code>LBM2D</code></td>
      <td>2D Taylor-Green vortex</td>
    </tr>
    <tr>
      <td><a href="ex3.py">ex3.py</a></td>
      <td><code>PeriodicShearFlow</code></td>
      <td><code>LBM2D</code></td>
      <td>2D periodic shear flow</td>
    </tr>
    <tr>
      <td rowspan="2"><a href="PeriodicShearFlowKBC.py">PeriodicShearFlowKBC.py</a></td>
      <td><code>LBM_KBC</code></td>
      <td><code>LBM_BGK</code></td>
      <td>KBC collision model; reimplements <a href="Excercises/KBC_transform.m">KBC_transform.m</a> in Python</td>
    </tr>
    <tr>
      <td><code>PeriodicShearFlowKBC</code></td>
      <td><code>PeriodicShearFlow</code>, <code>LBM_KBC</code></td>
      <td>Periodic shear flow with KBC collision</td>
    </tr>
    <tr>
      <td rowspan="2"><a href="ex4.py">ex4.py</a></td>
      <td><code>ExactDifferenceForcing</code></td>
      <td>–</td>
      <td>Adds a body force to the collision step using the exact difference method</td>
    </tr>
    <tr>
      <td><code>PoiseuilleFlow</code></td>
      <td><code>ExactDifferenceForcing</code>, <code>LBM2D</code></td>
      <td>2D Poiseuille flow</td>
    </tr>
    <tr>
      <td><a href="ex5.py">ex5.py</a></td>
      <td><code>MultiphaseFlow</code></td>
      <td><code>ExactDifferenceForcing</code>, <code>LBM1D</code></td>
      <td>1D two-phase (liquid-vapour) flow</td>
    </tr>
  </tbody>
</table>
