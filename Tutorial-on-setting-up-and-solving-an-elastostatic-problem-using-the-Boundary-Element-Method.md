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

Visualizing the final geometry can be done using an inbuilt function `bemcs.plot_els_geometry(els)`

## 2. Label the nodes as 
  * a. open nodes (tapered to 0)
  * b. 2-overlap nodes (continuity and smoothness constraints)
  * c. triple junctions (continuity and smoothness constraints)

## 3. Compute slip and slip-gradient kernels (provided at element edges and element centers)

## 4. Compute displacement and stress kernels (only at element centers)

## 5. Use appropriate BC's to construct a linear operator for element centers

## 6. Assemble linear operator for center nodes, open nodes, 2-overlap and triple junction nodes to create a system $L\cdot x = b$, and solve for unknown BEM coefficients