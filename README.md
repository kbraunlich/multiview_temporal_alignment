# Multiview Temporal Alignment (MVTA)

Learn a convolutional kernel that temporally aligns MION time series with BOLD responses. The simulations of hemodynamic response function (HRF) variability and mixed signals adapt the unfiltered MVTA method from `macman_srm`. Each learns the kernel by minimizing held-out cross-species differences in a deterministic shared response model (SRM).

A practical advantage of MVTA is its robustness to HRF misspecification. When the assumed HRFs match those used to generate the data, double convolution remains a strong baseline across mixtures of shared, species-specific, and subject-specific signals. In the HRF-variability simulation, we vary the BOLD HRF while holding the MION HRF fixed. In the balanced-signal simulation, MVTA achieves higher mean held-out decoding accuracy than canonical double convolution in all ten BOLD HRF mismatch conditions, averaged across three seeds. In practice, double convolution relies on assumed HRFs for both species, so errors in the BOLD and MION HRF models could compound.

The `development` branch uses singular value decomposition (SVD) to optionally weight directions that carry signal shared across species.

## Requirements

- **Operating system.** Any OS that runs Python 3.11 or newer. Tested on Ubuntu 26.04.1 LTS.
- **Python.** 3.11 or newer. Tested on Python 3.14.7.
- **Python packages** (declared versions, then versions tested):
  - numpy >= 2 (tested 2.5.4)
  - scipy >= 1.11 (tested 1.18.1)
  - matplotlib >= 3.8 (tested 3.11.2)
  - nilearn >= 0.14 (tested 0.14.1)
  - jupyterlab >= 4 (tested 4.6.4)
  - ipykernel >= 6.29 (tested 7.4.0)
  - scikit-learn (pulled in by nilearn; tested 1.9.1)

The deterministic SRM implementation in `mvta/srm.py` is adapted from nltools 0.5.1 (originally BrainIAK).

## Installation

Requires Python 3.11 or newer. Use a separate environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Typical install time on a normal desktop computer: 2 minutes.

## Demo

Start with the HRF-variability simulation on `main`. All data are generated in the notebook.

```bash
jupyter lab learn_hrf_transform_hrf_variability.ipynb
```

The first comparison evaluates one BOLD HRF. The final section repeats it across 11 HRF shapes and three seeds. For each candidate kernel and inner training split, MVTA fits deterministic SRM for 20 iterations at the smallest subject voxel count and averages disparity across held-out BOLD–MION pairs. Decoding fits deterministic SRM for 30 iterations on the outer training runs and matches windows of the held-out run using all fitted components. The reference implementations are `funcs_m2b.inner_loop`, `mvta_validation/a_learn_hrftransform_prfRois.py`, and `funcs_ha.time_segment_matching_bwSpecies` in `macman_srm`.

Two other notebooks explore kernel recovery and signal composition.

1. `learn_hrf_transform_proof_of_principle.ipynb` fits a MION-to-BOLD kernel by minimizing squared error. In the noise-free simulation with one shared neural signal, a 15-second kernel explains 98.77% of the BOLD variance.
2. `learn_hrf_transform_mixed_signals.ipynb` adds species-specific and subject-specific signals. MVTA learns the kernel and is compared with double convolution, no multiview (temporal alignment on the mean time course across voxels), and no alignment (leave MION and BOLD unchanged). Each method is then evaluated with cross-species stimulus epoch decoding in a shared space.

## Instructions for use

`mvta` takes already-extracted 2-D NumPy arrays shaped `(n_time, n_voxels)`, not NIfTI or CIFTI files. The number of time points must be the same across views; the number of voxels can differ. Both groups should have watched the same stimulus, sampled at the same TR. For each subject, runs are stacked vertically (along the time axis) in the same order, so `n_time` is the total number of time points across runs.

**1. Pass in the data.** Collect the BOLD subjects in one list and the MION subjects in another. `run_index` is a 1-D array of length `n_time` that labels the run of each row.

```python
from mvta import apply_kernel, learn_kernels

# bold_views: list of (n_time, n_voxels) arrays, one per BOLD subject
# mion_views: list of (n_time, n_voxels) arrays, one per MION subject
# run_index:  (n_time,) run labels shared by every view
```

Choose a kernel duration that is a multiple of the TR (the notebooks use 15 s).

**2. Perform MVTA.** `learn_kernels` uses nested cross-validation. Each run is held out in turn (outer loop), and the kernel for that fold is scored with leave-one-run-out on the remaining runs (inner loop). Select `objective="macman_srm"` for unfiltered deterministic SRM. The result has shape `(n_runs, kernel_length)`. Apply a kernel with `apply_kernel`, which convolves each run separately and z-scores the result.

```python
kernels = learn_kernels(
    bold_views,
    mion_views,
    run_index,
    kernel_length=kernel_length,
    objective="macman_srm",
)

# kernels[i] was learned with run i held out; apply one of those kernels
mion_aligned = [apply_kernel(view, kernels[0], run_index) for view in mion_views]
```

**3. Perform hyperalignment.** After the MION series have been temporally transformed, project the two groups into a shared space with a spatial hyperalignment method of your choice. Fit that model on training runs and apply it to held-out runs, using the same outer run split as the kernel. 

Both simulation notebooks call `decode_methods(..., protocol="macman_srm", n_components=50)` to evaluate every temporal preparation with the same unfiltered SRM fitting and decoding procedure. Each temporal preparation has its own SRM fit and is evaluated by chance-corrected stimulus epoch decoding.

## Cite

If you use this code, please cite:

Braunlich, K., Duyck, M., Duffield, S., Behel, K., Baker, C. I., & Conway, B. R. (2026). *Translating functional brain activity between humans and monkeys*. bioRxiv. https://www.biorxiv.org/content/10.64898/2026.10.01.755966v1
