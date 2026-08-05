# Publicly available scripts associated with Leung et al. 2026b (MaNGA)

Link to paper: [https://ui.adsabs.harvard.edu/abs/2026MNRAS.tmp.1257L/abstract](https://ui.adsabs.harvard.edu/abs/2026MNRAS.tmp.1257L/abstract)

This repository contains 3 scripts in the folder `scripts`. Together, they reproduce figures 5, 6, 7 and 9 of the paper.

Some of the data required for these scripts are not stored here. They can be found at [https://doi.org/10.17630/009bb751-d000-4404-b397-9e4ed6dd72bf](https://doi.org/10.17630/009bb751-d000-4404-b397-9e4ed6dd72bf). After downloading files from there, the file struction should look like the following:

```
.
├── data
│   ├── balmer_decrement_dust_out                  # directory containing the Av maps calculated using the Balmer decrement method
│   ├── global_stacked_spectrum                    # directory containing the globally (whole datacube) stacked spectra
│   ├── pipe3D_VAC                                 # directory containing the pipe3D results files from the MaNGA VAC
│   ├── posterior_maps                             # directory containing h5 files that store the 16th, 50th and 84th percentiles of the posterior distributions in all voronoi bins at the three stages of the hierarchical modelling process
│   ├── ppxf_results                               # directory containing the MaNGA DAP results obtained from ppxf fitting, only their velocity dispersion values are used in the plots
│   ├── run_params                                 # directory containing json files that store fitting configs
│   ├── sfh_cubes                                  # directory containing the computed fitted SFHs of all voronoi bins from the hierarchical Bayesian model, used to produce figure 9
│   ├── voronoi_binned_cubes                       # directory containing all custom voronoi binned datacubes
│   │   ├── SNR10                                  # binning target SNR=10
│   │   ├── SNR25                                  # binning target SNR=25
│   ├── population_model_fitted_results_table.csv  # Machine readable version of Table 5 in the paper
│   └── skylines.txt                               # table of skyline wavelength, width and flux, adopted from Hanuschik 2003 https://ui.adsabs.harvard.edu/abs/2003A%26A...407.1157H/abstract
├── plots                                          # plots saved by scripts in this repository
└── scripts                                        # The seven scripts
    ├── code_bits                                  # a collection of .py files that adds additional functionalities to the base bagpipes build developed for this study
    ├── src                                        # a second collection of .py files used to perform the hierarchical fitting
    ├── pipes                                      # Output files from bagpipes
    │   ├── posterior                              # the posterior h5 objects from bagpipes, there should be the fits to the global stacked spectra in here
    │   └── hierarchical_posterior                 # the posterior h5 objects from the population model fit (stage 2)
    ├── radial_gradients_plots.ipynb
    ├── maps_plots.ipynb
    └── fig9_radially_binned_SFH.ipynb
```

