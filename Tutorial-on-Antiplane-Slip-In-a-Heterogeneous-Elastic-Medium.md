## Antiplane Boundary Element Modeling with and without Material Heterogeneity

This tutorial demonstrates how to solve **antiplane shear problems** using the `bemcs` library — both for:

1. **Homogeneous elastic domains**, and
2. **Heterogeneous domains** with spatial variations in shear modulus.

The steps we follow are:

* Set up the input mesh and connectivity files
* Solve for slip and force coefficients using the BEM solver
* Compute displacement and displacement gradient fields
* Visualize the results within the domain and along the surface

---

### 1. Import Libraries

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings

import bemcs
import bemcs.bemAssembly as GF  # Helper functions for assembly

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")
```

---

### 2. Load Input Mesh

We’ll first read the input mesh describing the geometry of the domain.
Two cases are considered:

* **Homogeneous case** — only the main mesh file is needed
* **Heterogeneous case** — an additional *connectivity file* specifying regions of different material properties is provided

```python
# Case 1: Homogeneous domain with a fault
# fileinput = "testing_mesh.csv"

# Case 2: Heterogeneous domain
fileinput = "HeterogeneousDomainMesh.csv"
connectivity_file = "HeterogeneousDomainMeshConnectivity.csv"

# Read connectivity information if applicable
connmatrix = pd.read_csv(connectivity_file, header=None).values
```

---

### 3. Solve the Antiplane BEM Problem

The `solveAntiplaneBEM()` routine solves for the **quadratic slip** and, if applicable, **force coefficients** on each boundary element.

```python
if "connmatrix" in locals():
    # Heterogeneous case
    els, els_s, quadcoefs, forcecoefs = GF.solveAntiplaneBEM(
        fileinput, connectivity_file
    )
else:
    # Homogeneous case
    els, els_s, quadcoefs, _ = GF.solveAntiplaneBEM(fileinput)
```

* `els` — boundary elements of the model domain
* `els_s` — elements representing the slip surface (fault)
* `quadcoefs` — coefficients of quadratic slip distribution
* `forcecoefs` — coefficients for body or interface forces (heterogeneous case)

---

### 4. Define Observation Grid

We now define a regular grid of observation points within the domain where we’ll evaluate the displacement and stress (displacement gradient) fields.

```python
n_els = len(els.x1)
xlimits = [-4, 4]
ylimits = [-2, 0]

nx_obs, ny_obs = 200, 100
x_obs = np.linspace(-5, 5, nx_obs)
y_obs = np.linspace(-6, -1e-3, ny_obs)
x_obs, y_obs = np.meshgrid(x_obs, y_obs)

xo = x_obs.flatten().reshape(-1, 1)
yo = y_obs.flatten().reshape(-1, 1)
```

---

### 5. Compute Displacement and Stress Kernels

We use **Numba-accelerated** kernel routines to efficiently compute the BEM Green’s functions for slip and, if present, for distributed forces.

```python
# Compute kernels for slip contributions
Kslip_x, Kslip_y, Kslip_u = GF.get_displacement_stress_kernel_slip_antiplane(
    xo.flatten(),
    yo.flatten(),
    els_s.x_centers,
    els_s.y_centers,
    els_s.half_lengths,
    els_s.rot_mats,
    els_s.rot_mats_inv,
    mu=1.0,  # Shear modulus
)
```

For the heterogeneous case, we additionally include kernels due to distributed body forces:

```python
if "connmatrix" in locals():
    Kforce_x, Kforce_y, Kforce_u = GF.get_kernels_trapezoidalforce_antiplane(
        xo, yo, els, connmatrix
    )
    u  = Kslip_u @ quadcoefs + Kforce_u @ forcecoefs
    sx = Kslip_x @ quadcoefs + Kforce_x @ forcecoefs
    sy = Kslip_y @ quadcoefs + Kforce_y @ forcecoefs
else:
    u  = Kslip_u @ quadcoefs
    sx = Kslip_x @ quadcoefs
    sy = Kslip_y @ quadcoefs
```

Here:

* `u` is the displacement field
* `sx` and `sy` are the displacement gradients ( u_{,x} ) and ( u_{,y} )

---

### 6. Visualize Fields Inside the Domain

The helper function `plot_BEM_field()` provides a quick way to visualize scalar fields and the boundary geometry.

```python
plt.figure(figsize=(10, 10))

# Displacement field
plt.subplot(3, 1, 1)
GF.plot_BEM_field(u.reshape(ny_obs, nx_obs), els, xo, yo, xlimits, ylimits,
                  maxval=0.5, n_levels=11, cmap="coolwarm")
plt.title("Displacement field $u$")

# u_x
plt.subplot(3, 1, 2)
GF.plot_BEM_field(sx.reshape(ny_obs, nx_obs), els, xo, yo, xlimits, ylimits,
                  maxval=1, n_levels=11, cmap="RdYlBu_r")
plt.title("Displacement gradient $u_{,x}$")

# u_y
plt.subplot(3, 1, 3)
GF.plot_BEM_field(sy.reshape(ny_obs, nx_obs), els, xo, yo, xlimits, ylimits,
                  maxval=1, n_levels=11, cmap="RdYlBu_r")
plt.title("Displacement gradient $u_{,y}$")

plt.tight_layout()
plt.show()
```

This produces contour plots of the computed fields over the observation grid.

---

### 7. Surface Displacement and Gradient Profiles

We can also extract and plot displacements and gradients along the **top surface** of the domain.

```python
plt.figure(figsize=(8, 10))

# Surface displacement
plt.subplot(2, 1, 1)
index = yo == np.max(yo)
plt.plot(xo[index], u[index], "-")
plt.xlabel("x")
plt.ylabel("u")
plt.grid(True)
plt.title("Surface displacement")
plt.xlim(xlimits)

# Surface gradients
plt.subplot(2, 1, 2)
plt.plot(xo[index], sx[index], "-", label="$u_{,x}$")
plt.plot(xo[index], sy[index], "-", label="$u_{,y}$")
plt.xlabel("x")
plt.ylabel("Displacement gradients")
plt.grid(True)
plt.legend()
plt.title("Surface displacement gradients")
plt.xlim(xlimits)

plt.tight_layout()
plt.show()
```

---

### 8. Slip Distribution Along the Fault

Finally, we can visualize the computed **fault slip distribution** using:

```python
xf, yf, slipnodes = bemcs.get_slipvector_on_fault_antiplane(
    els_s, quadcoefs.flatten(), 10
)

plt.figure(figsize=(4, 4))
plt.plot(slipnodes[yf < 0], yf[yf < 0], ".-")
plt.xlabel("Slip at nodes")
plt.ylabel("y")
plt.grid(True)
plt.title("Slip distribution along the fault")
plt.show()
```

---

### ✅ Summary

This example demonstrates how to:

* Solve **antiplane shear BEM problems** using `bemcs`
* Incorporate **heterogeneity** as equivalent forces at mesh nodes
* Compute and visualize **displacement**, **gradients**, and **slip**

| Case          | Input files                                                              | Notes                                                   |
| ------------- | ------------------------------------------------------------------------ | ------------------------------------------------------- |
| Homogeneous   | `testing_mesh.csv`                                                       | Only slip elements are needed                           |
| Heterogeneous | `HeterogeneousDomainMesh.csv`, `HeterogeneousDomainMeshConnectivity.csv` | Includes force elements representing material contrasts |

---

**Next:**
Explore the [Elastostatic BEM Tutorial](https://github.com/mallickrishg/bemcs/wiki/Tutorial-on-setting-up-and-solving-an-elastostatic-problem-using-the-Boundary-Element-Method) for 2D in-plane deformation examples.