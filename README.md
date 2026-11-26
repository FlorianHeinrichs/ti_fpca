# TI-FPCA: Transform-Invariant Functional Principal Component Analysis

This repository contains code that implements the methodology proposed in 
"TI-FPCA: Effective and Interpretable Dimensionality Reduction with 
Transform-Invariant Functional Principal Component Analysis". 

The core functions are in pc_layer.py (GTPCA_Layer, add_principal_component and 
full_embedding):
- GTPCA_Layer contains logic to create a single transform-invariant component
- add_principal_component() adds successively layers/components to the model
- full_embedding() creates a model to project the data into a low-dimensional 
space and possibly back to the original space

An exemplary use of these functions is provided in example.py, where also 
alternative models are trained. Resulting projections are visualized after 
training, see the following figures (reconstructions based on 4 components - 
more components and longer training will yield better results):
![Reconstructions based on 4 (shift-invariant) components](imgs/shift_4.png)
![Reconstructions based on 4 (rotation-invariant) components](imgs/rotation_4.png)

### Citation

If you use this code in your own work, please cite the following paper:

Heinrichs, F. (2025). TI-FPCA: effective and interpretable dimensionality reduction with transform-invariant functional principal component analysis. In *International Conference on Optimization, Learning Algorithms and Applications* (pp. 142-157). Cham: Springer Nature Switzerland.

    @inproceedings{heinrichs2025ti,
      title={TI-FPCA: effective and interpretable dimensionality reduction with transform-invariant functional principal component analysis},
      author={Heinrichs, Florian},
      booktitle={International Conference on Optimization, Learning Algorithms and Applications},
      pages={142--157},
      year={2025},
      organization={Springer}
    }
