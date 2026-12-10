# Gradient Pattern Analysis (GPA)

Python implementation of Gradient Pattern Analysis (GPA) for characterizing spatial patterns in numerical matrices and scientific images.

The library analyzes gradient lattices, identifies symmetric contributions, and calculates GPA descriptors and gradient moments.

## Installation

Install the latest release from PyPI:

```bash
pip install gradient-pattern-analysis
```

The package is imported as `gpa` (`from gpa import GPA`).

Or install the development version directly from GitHub:

```bash
pip install git+https://github.com/Desduh/gpa.git
```

For development (editable install, with the test dependencies):

```bash
git clone https://github.com/Desduh/gpa.git
cd gpa
pip install -e ".[test]"
```

### Requirements

- Python >= 3.10
- NumPy >= 1.22
- SciPy >= 1.8
- Matplotlib >= 3.5

## Quick Start

```python
import numpy as np
from gpa import GPA

matrix = np.array([
    [1, 1, 1, 1, 1],
    [1, 2, 2, 2, 1],
    [1, 2, 3, 2, 1],
    [1, 2, 2, 2, 1],
    [1, 1, 1, 1, 1]
])

gpa = GPA(matrix)
results = gpa.evaluate()       # {'G1': ..., 'G2': ..., 'G3': ..., 'G4': ..., 'G4_complex': ...}

gpa.plot_gradient_lattice()
gpa.plot_asymmetric_gradient_lattice()
gpa.plot_delaunay_triangulation()
```

A step-by-step introduction is available in `notebooks/01_gpa_tutorial.ipynb`.

## GPA Workflow

The GPA framework illustrates the complete process, from the input matrix to the extraction of GPA descriptors and gradient moments.

<p align="center">
  <img src="https://raw.githubusercontent.com/Desduh/gpa/main/data/gpa_framework.png" alt="GPA framework">
</p>

### Gradient Lattice Extraction

The gradient lattice extraction workflow is divided into six stages:

<p align="center">
  <img src="https://raw.githubusercontent.com/Desduh/gpa/main/data/fig1_gpa_overview.png" alt="Gradient lattice extraction workflow">
</p>

- **(a) Initial matrix:** input image with the analysis centre and the mask (in blue).
- **(b) Gradient lattice extraction:** computation of the spatial gradient at each pixel.
- **(c) Low-magnitude gradient removal:** removal of weak gradient vectors below the magnitude threshold.
- **(d) Find the mirror partner:** for each vector at *p*, search for candidates around the mirror point *p′* = 2*c* − *p*.
- **(e) Compare the two vectors:** a candidate is symmetric if it is opposite to the vector at *p*, within the angle and magnitude tolerances; if any candidate passes, the vector is removed.
- **(f) Asymmetric lattice:** the vectors that remain after the removal of the symmetric ones.

The resulting asymmetric gradient lattice is used for the subsequent GPA analysis.

## Gradient Moments

After the symmetry removal, the GPA moments are computed from the asymmetric gradient lattice. In the equations below, $V$ is the number of valid gradient vectors (inside the mask and above the magnitude threshold), $V_A$ is the number of asymmetric vectors that remain, and $v_i$ is an asymmetric gradient vector.

| Moment | Measures | Range | Symmetric | Laminar | Random |
|---|---|---|---|---|---|
| G1 | Geometry of the asymmetric vectors (Delaunay triangulation) | $[0, 2]$ | 0 | $2 - 4/N + 1/N^2$ for $N \times N$ (→ 2) | → 2 |
| G2 | Moduli and global alignment of the vectors | $[0, 2]$ | 0 | 1 | close to 2 |
| G3 | Phases: alignment of each vector with its position relative to the center | $[0, 2]$ | 0 | 1.5 | ≈ 1.5 |
| G4 | Moduli and phases combined as complex numbers (complex entropy) | $[0, \infty)$ | 0 | $\ln V_A$ | large, unstable |

### G1 - Triangulation

The asymmetric vectors are connected by a Delaunay triangulation with $N_C$ edges:

$$G_1 = \frac{N_C - V_A}{V_A}$$

For an $N \times N$ laminar pattern, $G_1 = 2 - 4/N + 1/N^2$ (Sautter, 2023, Eq. 2.10), so G1 depends on the matrix size.

References: Rosa, Sharma & Valdivia (1999); Sautter (2023).

### G2 - Moduli

$$G_2 = \frac{V_A}{V}\left(2 - \frac{\left|\sum_{i=1}^{V_A} v_i\right|}{\sum_{i=1}^{V_A} |v_i|}\right)$$

The fraction $|\sum v_i| / \sum |v_i|$ is 1 when the vectors are parallel and close to 0 when they cancel out. Sautter (2023) uses this value divided by 2, in $[0, 1]$.

Reference: Rosa et al. (2018).

### G3 - Phases

With $u_i = (\cos\varphi_i, \sin\varphi_i)$ the direction of the gradient and $r_i$ the unit vector from the analysis center to the pixel:

$$G_3 = \frac{V_A}{V} + \frac{1}{2V_A}\sum_{i=1}^{V_A}\left(u_i \cdot r_i + 1\right)$$

$u_i \cdot r_i$ is $+1$ for a vector pointing away from the center, $0$ for a tangential vector and $-1$ for a vector pointing towards it. This implementation returns twice the value of Sautter (2023, Eq. 2.6), so that G1, G2 and G3 share the range $[0, 2]$.

References: Sautter (2023); Sautter, Rosa & Pontes (2023); Barauna et al. (2024).

### G4 - Complex entropy

Each asymmetric vector is written as a complex number, $z_i = |v_i|\,e^{i\varphi_i}$, and normalized by their sum:

$$p_i = \frac{z_i}{\sum_{j=1}^{V_A} z_j}, \qquad G_4 = \left|-\sum_{i=1}^{V_A} p_i \ln p_i\right|$$

G4 equals $\ln V_A$ for parallel vectors of equal modulus and grows quickly as the vectors cancel out. It is not bounded, depends on $V_A$, and is unstable for noisy fields. If the vectors cancel exactly, NaN is returned. The complex value, before the modulus, is stored in `gpa.G4_complex`.

References: Ramos et al. (2000); Rosa et al. (2003); Sautter (2023); Barauna et al. (2024).

### Conventions

- If no asymmetric vector remains ($V_A = 0$), G1, G2, G3 and G4 are 0.
- If there is no valid vector ($V = 0$), G2, G3 and G4 are NaN, with a warning.

## Main Parameters

All are arguments of `evaluate()`; the analysis center is set with `setPosition(cx, cy)` (default: the center of the matrix).

| Parameter | Default | Description |
|---|---|---|
| `magnitude_threshold` | `0` | Minimum gradient magnitude, as a fraction (0 to 1) of the maximum inside the mask |
| `magnitude_tolerance` | `0` | Largest difference between the moduli of two vectors for them to be a symmetric pair, as a fraction of the maximum |
| `angle_tolerance` | `15` | Largest deviation, in degrees, from two vectors being exactly opposite |
| `symmetric_position_tolerance` | `1` | Search window, in pixels per axis, around the mirrored position `2c - p` |
| `mask` | `None` | Region to analyse (pixels with 0 are left out) |
| `moments` | all | `"G1"`, `"G2"`, `"G3"` and/or `"G4"` |
| `noise_sigma` | `None` | Noise standard deviation of the input: a single value, or a 2D map with one value per pixel (sigma image) |
| `noise_threshold` | `3` | Number of noise standard deviations a vector must exceed (used with `noise_sigma`) |

With the default `magnitude_tolerance = 0`, two vectors are a symmetric pair only if their moduli are exactly equal. In images with noise this rarely happens; consider a positive tolerance (e.g. `0.25`) for real data.

### Noise threshold

When the noise of the input is known, pass it and the vectors that noise alone could produce are left out of the analysis:

```python
g = GPA(image)
g.setPosition(cx, cy)
sigma = GPA.estimate_noise_sigma(image, region=background)   # region without structure
g.evaluate(mask=mask, noise_sigma=sigma)                     # |grad| > 3 * sigma / sqrt(2)
g.evaluate(mask=mask, noise_sigma=sigma_map)                 # one sigma per pixel
print(g.settings)                                            # every option actually used
```

With a single value, a vector is kept if `|grad| > noise_threshold * noise_sigma / sqrt(2)`, where `noise_sigma / sqrt(2)` is the standard deviation of each gradient component that white noise produces with central differences. For pure noise, a fraction `exp(-k**2/2)` of the vectors pass `noise_threshold = k` (1.1 % for k = 3). With a map, the noise is propagated through the finite differences and each vector is compared with the noise at its own position. `GPA.estimate_noise_sigma` gives a robust (MAD) estimate of a single value.

### Bad pixels

Non-finite pixels (NaN, inf), and pixels with a non-finite or non-positive value in a `noise_sigma` map, are left out of the analysis together with the neighbours whose finite differences use them and the mirrored positions of those pixels, so that they do not create an artificial asymmetry. They are not replaced by any value. The removed pixels are in `gpa.bad_pixel_excluded`, and the mask you passed in `gpa.user_mask`.

## Visualization

Visualize the gradient lattice:

```python
gpa.plot_gradient_lattice()
```

Visualize the Delaunay triangulation:

```python
gpa.plot_delaunay_triangulation()
```

## Notebooks

| Notebook | Content |
|---|---|
| `notebooks/01_gpa_tutorial.ipynb` | Step-by-step introduction: evaluate, plots, parameters, mask and noise |
| `notebooks/02_gpa_basic_usage.ipynb` | Canonical patterns, mask, noise threshold and the moments as a function of matrix size |
| `notebooks/03_gpa_visualization.ipynb` | Plotting options and diagnostic plots |
| `notebooks/04_gpa_G3_canonical_examples.ipynb` | G3 on canonical patterns, compared with the values of Sautter (2023) |
| `notebooks/04_gpa_G4_canonical_examples.ipynb` | G4 on canonical patterns |
| `notebooks/05_gpa_basic_galaxies_usage.ipynb` | GPA applied to galaxy images (also needs `sep` and `astropy`) |

## Tests

The tests cover the input validation, the gradient lattice, the thresholds, the symmetry removal, the canonical patterns (with their known moments), bad pixels, per-pixel noise and the plots. Run them before pushing changes:

```bash
pip install -e ".[test]"
python -m pytest
```

## Releasing a new version

Releases are published to PyPI automatically by GitHub Actions (`.github/workflows/publish.yml`):

1. Update `__version__` in `src/gpa/__init__.py` (e.g. `0.2.0` → `0.2.1`) and commit.
2. On GitHub, create a release with a tag of the same version (e.g. `v0.2.1`).
3. The workflow runs the tests, builds the package and uploads it to PyPI.

A version number can be uploaded to PyPI only once; fix mistakes with a new version.

## Project Structure

```text
gpa/
├── src/gpa/
│   ├── __init__.py      # public API: GPA, GPAWarning, __version__
│   ├── gpa.py           # GPA class: gradient lattice, symmetry removal, G1-G4
│   ├── _plotting.py     # plotting methods (journal style)
│   └── _warnings.py     # GPAWarning
├── tests/               # pytest suite
├── notebooks/           # tutorial and examples
├── data/                # figures and example images
├── LICENSE
├── pyproject.toml
└── readme.md
```

## Scientific Background

Gradient Pattern Analysis characterizes spatial structures through the organization of local gradients and the asymmetries that remain after symmetric contributions are removed.

This library is a Python adaptation of the GPA implementation originally developed within the CyMorph project.

Original implementation:

[CyMorph](https://github.com/rsautter/CyMorph)

## References

### Rosa et al. (2018)

Rosa, R. R., de Carvalho, R. R., Sautter, R. A., et al.

*Gradient pattern analysis applied to galaxy morphology.*

**Monthly Notices of the Royal Astronomical Society: Letters**, 477(1), L101–L105 (2018).

[DOI: 10.1093/mnrasl/sly054](https://doi.org/10.1093/mnrasl/sly054)

### Barchi et al. (2020)

Barchi, P. H., de Carvalho, R. R., Rosa, R. R., et al.

*Machine and Deep Learning applied to galaxy morphology - A comparative study.*

**Astronomy and Computing**, 30, 100334 (2020).

[DOI: 10.1016/j.ascom.2019.100334](https://doi.org/10.1016/j.ascom.2019.100334)

### Kolesnikov et al. (2024)

Kolesnikov, I., Sampaio, V. M., de Carvalho, R. R., et al.

*Unveiling galaxy morphology through an unsupervised-supervised hybrid approach.*

**Monthly Notices of the Royal Astronomical Society**, 528(1), 82–107 (2024).

[DOI: 10.1093/mnras/stad3934](https://doi.org/10.1093/mnras/stad3934)

### Rosa, Sharma & Valdivia (1999)

Rosa, R. R., Sharma, A. S., & Valdivia, J. A.

*Characterization of asymmetric fragmentation patterns in spatially extended systems.*

**International Journal of Modern Physics C**, 10(1), 147–163 (1999).

[DOI: 10.1142/S0129183199000103](https://doi.org/10.1142/S0129183199000103)

### Ramos et al. (2000)

Ramos, F. M., Rosa, R. R., Rodrigues Neto, C., & Zanandrea, A.

*Generalized complex entropic form for gradient pattern analysis of spatio-temporal dynamics.*

**Physica A: Statistical Mechanics and its Applications**, 283(1–2), 171–174 (2000).

### Rosa et al. (2003)

Rosa, R. R., et al.

*Gradient pattern analysis of structural dynamics: application to molecular system relaxation.*

**Brazilian Journal of Physics**, 33 (2003).

### Sautter (2023)

Sautter, R. A.

*Gradient Pattern Analysis: Enhancements and Applications Including the Influence of Noise on Pattern Formation.*

Doctoral thesis in Applied Computing, National Institute for Space Research (INPE), São José dos Campos (2023).

[http://urlib.net/8JMKD3MGP3W34T/49M7R4L](http://urlib.net/8JMKD3MGP3W34T/49M7R4L)

### Sautter, Rosa & Pontes (2023)

Sautter, R. A., Rosa, R. R., & Pontes, J. R. M.

*Incremental Gradient Pattern Analysis of Stochastic Complex Ginzburg-Landau Dynamics.*

Preprint (2023).

### Barauna et al. (2024)

Barauna, L. O., Sautter, R. A., Rosa, R. R., Rempel, E. L., & Frery, A. C.

*Characterizing Complex Spatiotemporal Patterns from Entropy Measures.*

**Entropy**, 26(6), 508 (2024).

[DOI: 10.3390/e26060508](https://doi.org/10.3390/e26060508)

## Author

**Carlos Eduardo Falandes**

MSc Student in Applied Computing  
National Institute for Space Research (INPE)
## License

MIT License. See [LICENSE](https://github.com/Desduh/gpa/blob/main/LICENSE).
