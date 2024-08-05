The typical workflow for a BEM solve using `bemcs` requires the following steps:

1. Construct a line mesh using `els`
2. Label the nodes as 
  * a. open nodes (tapered to 0)
  * b. 2-overlap nodes (continuity and smoothness constraints)
  * c. triple junctions (continuity and smoothness constraints)