The typical workflow for a BEM solve using `bemcs` requires the following steps or one can work with [this notebook](https://github.com/brendanjmeade/bemcs/blob/main/examples/example_freesurface_fault.ipynb):


## 1. Construct a line mesh using `els` and provide boundary conditions for each element. Note that elements can be of the following types:
  * 's' - slip BC (can be in local or global coordinates)
  * 'u' - displacement BC
  * 't' - traction BC $\hat{n}\cdot\sigma$ (can be in local or global coordinates)

One can construct an element geometry dictionary using `bemcs.initialize_els()` and populate the end points using `numpy` arrays
```python
# create bemcs data structure
els = bemcs.initialize_els()
els.x1 = np.concatenate([xt1, xf1])
els.y1 = np.concatenate([yt1, yf1])
els.x2 = np.concatenate([xt2, xf2])
els.y2 = np.concatenate([yt2, yf2])
bemcs.standardize_els_geometry(els, reorder=False)
```

Visualizing the final geometry can be done using an inbuilt function `bemcs.plot_els_geometry(els)` and all the properties of `els` is listed by `els.keys()`

`dict_keys(['angles', 'lengths', 'half_lengths', 'x_centers', 'y_centers', 'rot_mats', 'rot_mats_inv', 'x_normals', 'y_normals', 'x_shears', 'y_shears', 'x_nodes', 'y_nodes', 'x1', 'y1', 'x2', 'y2'])`


## 2. Label `els` nodes 
  * a. open nodes (tapered to 0)
  * b. 2-overlap nodes (continuity and smoothness constraints)
  * c. triple junctions (continuity and smoothness constraints)

We have `bemcs` functions that can do this automatically if the dictionary `els` exists.

```python
index_open, index_overlap, index_triple = bemcs.label_nodes(els)
N_c = 2 * n_els  # central node equations
N_o = 2 * len(index_open)  # open node equations
N_i = 4 * len(index_overlap)  # overlapping node equations
N_t = 6 * len(index_triple)  # triple junction equations
```

## 3. Compute slip and slip-gradient kernels (provided at element edges and element centers)

```python
# Design matrices (in x,y coordinates) for slip and slip gradients at each 3qn
matrix_slip, matrix_slip_gradient = bemcs.get_matrices_slip_slip_gradient(els)
```

## 4. Compute displacement and stress kernels (only at element centers)

We first need an array of observation points. 
```python
# Patch center locations
obs_xy = np.vstack((els.x_centers, els.y_centers)).T
x_obs = obs_xy[:, 0].reshape(-1, 1)
y_obs = obs_xy[:, 1].reshape(-1, 1)
```
For displacement kernels there is a trick that one should be aware of. Unlike tractions, displacements are discontinuous along the fault because 'slip' is by definition discontinuous displacement. So, care needs to be taken to specify the observation point shifted an infinitesimal amount along the element normal direction.
```python
dr = -1e-6 # infinitesimal shift (careful to keep it above rounding errors)
x_obs = (obs_xy[:, 0] + els.x_normals * dr).reshape(-1, 1)
y_obs = (obs_xy[:, 1] + els.y_normals * dr).reshape(-1, 1)
```

Now that we have constructed an array of coordinates, we can compute the relevant kernels as follows:

```python
# Compute shear and tensile stress kernels evaluated ONLY at the center of each element
kernels_s = bemcs.get_displacement_stress_kernel(x_obs, y_obs, els, mu, nu, "shear")
kernels_n = bemcs.get_displacement_stress_kernel(x_obs, y_obs, els, mu, nu, "normal")

# Convert to traction kernels [Nobs x Ncoefficients]
traction_kernels_s = bemcs.get_traction_kernels(els, kernels_s, flag="global")
traction_kernels_n = bemcs.get_traction_kernels(els, kernels_n, flag="global")
```
## 5. Use appropriate BC's to construct a linear operator for element centers

Provide a list of BC's for each element in `els` in both $x$ and $y$ directions. Here we call these lists `bctype_x` and `bctype_y` and they contain labels as:

* 'u_local' or 'u_global' for displacements in the relevant coordinate system
* 't_local' or 't_global' for tractions in the relevant coordinate system
* 's_local' or 's_global' for slip in the relevant coordinate system

```python
# Linear operator for central node BCs
kerneleval_x = np.zeros((n_els, Nunknowns))
kerneleval_y = np.zeros((n_els, Nunknowns))

# x,y-kernels
for i in np.unique(labels):
    index = np.where(labels == i)[0]
    for j in index:
        if bctype_x[j] == "u_global":
            for k in range(0, 3):
                kerneleval_x[j, k::6] = kernels_s[3][j, k::3]
                kerneleval_x[j, k + 3 :: 6] = kernels_n[3][j, k::3]
        elif bctype_x[j] == "t_local":
            for k in range(0, 3):
                kerneleval_x[j, k::6] = traction_kernels_s[0][j, k::3]
                kerneleval_x[j, k + 3 :: 6] = traction_kernels_n[0][j, k::3]
        elif bctype_x[j] == "s_local":
            kerneleval_x[j, :] = matrix_slip[2::6, :][j, :]
        else:
            raise ValueError("unrecognized boundary condition type")

        if bctype_y[j] == "u_global":
            for k in range(0, 3):
                kerneleval_y[j, k::6] = kernels_s[4][j, k::3]
                kerneleval_y[j, k + 3 :: 6] = kernels_n[4][j, k::3]
        elif bctype_y[j] == "t_local":
            for k in range(0, 3):
                kerneleval_y[j, k::6] = traction_kernels_s[1][j, k::3]
                kerneleval_y[j, k + 3 :: 6] = traction_kernels_n[1][j, k::3]
        elif bctype_y[j] == "s_local":
            kerneleval_y[j, :] = matrix_slip[3::6, :][j, :]
        else:
            raise ValueError("unrecognized boundary condition type")

# Linear Operators for the appropriate boundary conditions
matrix_system_c = np.zeros((N_c, Nunknowns))
# populate matrix_system for central nodes
matrix_system_c[0::2, :] = kerneleval_x
matrix_system_c[1::2, :] = kerneleval_y
```

## 6. Assemble linear operator for center nodes, open nodes, 2-overlap and triple junction nodes to create a system $L\cdot x = b$, and solve for unknown BEM coefficients

Using the lists constructed from node labeling scheme and the node-centers kernel, we can construct a linear BEM operator as follows:

```python
matrix_system_o, matrix_system_i, matrix_system_t = bemcs.construct_smoothoperator(
    els, index_open, index_overlap, index_triple
)

# stack the matrices and create the full linear operator
matrix_system = np.vstack(
    (matrix_system_c, matrix_system_o, matrix_system_i, matrix_system_t)
)
```

The system matrix equations can be solved using matrix inverse and the relevant coefficients can be extracted
```python
# compute quadratic node coefficients (in local (s,n) coordinates)
quadratic_coefs = np.linalg.inv(matrix_system) @ BCvector
print("Linear Operator Condition Number:", np.linalg.cond(matrix_system))

# extract (s,n) components and store them in 2 separate vectors
quadratic_coefs_s = np.zeros((3 * n_els, 1))
quadratic_coefs_n = np.zeros((3 * n_els, 1))
for i in range(n_els):
    quadratic_coefs_s[3 * i : 3 * (i + 1)] = quadratic_coefs[6 * i : 6 * i + 3]
    quadratic_coefs_n[3 * i : 3 * (i + 1)] = quadratic_coefs[6 * i + 3 : 6 * (i + 1)]
```