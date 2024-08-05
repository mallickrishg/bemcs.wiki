The typical workflow for a BEM solve using `bemcs` requires the following steps:


## 1. Construct a line mesh using `els` and provide boundary conditions for each element. Note that elements can be of the following types:
  * 's' - slip BC (can be in local or global coordinates)
  * 'u' - displacement BC
  * 't' - traction BC $\hat{n}\cdot\sigma$ (can be in local or global coordinates)

One can construct an element geometry dictionary using `bemcs.initialize_els()` and populate the end points using `numpy` arrays
```# create bemcs data structure
els = bemcs.initialize_els()
els.x1 = np.concatenate([xt1, xf1])
els.y1 = np.concatenate([yt1, yf1])
els.x2 = np.concatenate([xt2, xf2])
els.y2 = np.concatenate([yt2, yf2])
bemcs.standardize_els_geometry(els, reorder=False)
```

Visualizing the final geometry can be done using an inbuilt function `bemcs.plot_els_geometry(els)` and all the properties of `els` is listed by `els.keys()`

`dict_keys(['angles', 'lengths', 'half_lengths', 'x_centers', 'y_centers', 'rot_mats', 'rot_mats_inv', 'x_normals', 'y_normals', 'x_shears', 'y_shears', 'x_nodes', 'y_nodes', 'x1', 'y1', 'x2', 'y2'])`


## 2. Label the nodes as 
  * a. open nodes (tapered to 0)
  * b. 2-overlap nodes (continuity and smoothness constraints)
  * c. triple junctions (continuity and smoothness constraints)

We have `bemcs` functions that can do this automatically if the dictionary `els` exists.

```
index_open, index_overlap, index_triple = bemcs.label_nodes(els)
N_c = 2 * n_els  # central node equations
N_o = 2 * len(index_open)  # open node equations
N_i = 4 * len(index_overlap)  # overlapping node equations
N_t = 6 * len(index_triple)  # triple junction equations
```

## 3. Compute slip and slip-gradient kernels (provided at element edges and element centers)

```
# Design matrices (in x,y coordinates) for slip and slip gradients at each 3qn
matrix_slip, matrix_slip_gradient = bemcs.get_matrices_slip_slip_gradient(els)
```

## 4. Compute displacement and stress kernels (only at element centers)

We first need an array of observation points. 
```
# Patch center locations
obs_xy = np.vstack((els.x_centers, els.y_centers)).T
x_obs = obs_xy[:, 0].reshape(-1, 1)
y_obs = obs_xy[:, 1].reshape(-1, 1)
```
For displacement kernels there is a trick that one should be aware of. Unlike tractions, displacements are discontinuous along the fault because 'slip' is by definition discontinuous. So, care needs to be taken to specify the observation point shifted an infinitesimal amount along the element normal direction.
```
dr = -1e-6 # infinitesimal shift (careful to keep it above rounding errors)
x_obs = (obs_xy[:, 0] + els.x_normals * dr).reshape(-1, 1)
y_obs = (obs_xy[:, 1] + els.y_normals * dr).reshape(-1, 1)
```

Now that we have constructed an array of coordinates, we can compute the relevant kernels as follows:

```
# Compute shear and tensile stress kernels evaluated ONLY at the center of each element
kernels_s = bemcs.get_displacement_stress_kernel(x_obs, y_obs, els, mu, nu, "shear")
kernels_n = bemcs.get_displacement_stress_kernel(x_obs, y_obs, els, mu, nu, "normal")

# Convert to traction kernels [Nobs x Ncoefficients]
traction_kernels_s = bemcs.get_traction_kernels(els, kernels_s, flag="global")
traction_kernels_n = bemcs.get_traction_kernels(els, kernels_n, flag="global")
```
## 5. Use appropriate BC's to construct a linear operator for element centers

## 6. Assemble linear operator for center nodes, open nodes, 2-overlap and triple junction nodes to create a system $L\cdot x = b$, and solve for unknown BEM coefficients