# Gradient Pattern Analysis (GPA)

Python implementation of Gradient Pattern Analysis (GPA) for characterizing spatial patterns in numerical matrices and scientific images.

The library analyzes gradient fields, identifies symmetric contributions, and calculates GPA descriptors and gradient moments.

## Installation

Install the library directly from GitHub:

```bash
pip install git+https://github.com/Desduh/gpa.git
```

### Requirements

- Python >= 3.9
- NumPy
- SciPy
- Matplotlib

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
```

A complete example is available in:

```text
notebooks/gpa_basic_usage.ipynb
```

## GPA Workflow

The GPA framework illustrates the complete process, from the input matrix to the extraction of GPA descriptors and gradient moments.

<p align="center">
  <img src="./data/gpa_framework.png" alt="GPA framework">
</p>

### Gradient Lattice Extraction

The gradient lattice extraction workflow is divided into four main stages:

<p align="center">
  <img src="./data/gradient_lattice_extraction_workflow.png" alt="Gradient lattice extraction workflow">
</p>

- **(a) Initial matrix:** input scalar field.
- **(b) Gradient lattice extraction:** calculation of the spatial gradient.
- **(c) Low-magnitude gradient removal:** removal of weak gradient vectors.
- **(d) Symmetry-based gradient removal:** removal of approximately symmetric gradient contributions.

The resulting asymmetric gradient field is used for the subsequent GPA analysis.

## Gradient Moments

After the symmetry removal, the GPA moments are computed from the asymmetric gradient field. In the equations below, $V$ is the number of valid gradient vectors (inside the mask and above the magnitude threshold), $V_A$ is the number of asymmetric vectors that remain, and $v_i$ is an asymmetric gradient vector.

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

$u_i \cdot r_i$ is $+1$ for a vector pointing away from the center, $0$ for a tangential vector and $-1$ for a vector pointing towards it. This implementation returns twice the value of Sautter (2023, Eq. 2.6), so that G1, G2 and G3 share the range $[0, 2]$; the original value is stored in `gpa.G3_normalized`.

References: Sautter (2023); Sautter, Rosa & Pontes (2023); Barauna et al. (2024).

### G4 - Complex entropy

Each asymmetric vector is written as a complex number, $z_i = |v_i|\,e^{i\varphi_i}$, and normalized by their sum:

$$p_i = \frac{z_i}{\sum_{j=1}^{V_A} z_j}, \qquad G_4 = \left|-\sum_{i=1}^{V_A} p_i \ln p_i\right|$$

G4 equals $\ln V_A$ for parallel vectors of equal modulus and grows quickly as the vectors cancel out. It is not bounded, depends on $V_A$, and is unstable for noisy fields. If the vectors cancel exactly, NaN is returned. The complex value, before the modulus, is stored in `gpa.G4_complex`.

References: Ramos et al. (2000); Rosa et al. (2003); Sautter (2023); Barauna et al. (2024).

### Conventions

- If no asymmetric vector remains ($V_A = 0$), G1, G2, G3 and G4 are 0.
- If there is no valid vector ($V = 0$), G2, G3 and G4 are NaN, with a warning.

## Implementation Status

| Component | Status |
|---|---|
| G1 | Implemented |
| G2 | Implemented |
| G3 | Implemented |
| G4 | Implemented |

## Main Parameters

| Parameter | Description |
|---|---|
| `magnitude_threshold` | Minimum gradient magnitude, as a fraction of the maximum (default 0.01; 0 when `noise_sigma` is given) |
| `radial_distance_tolerance` | Radial grouping tolerance (`greedy` only) |
| `magnitude_tolerance` | Gradient magnitude similarity, as a fraction of the maximum |
| `angle_tolerance` | Opposite orientation tolerance (degrees) |
| `symmetric_position_tolerance` | Opposite position tolerance (pixels) |
| `symmetry_method` | `"greedy"` (default, original pairing) or `"best"` (order-independent: a vector is symmetric if any candidate near its reflection passes the tests) |
| `noise_sigma` | Noise standard deviation of the input, same units. If given, switches on a noise threshold |
| `noise_threshold` | Number of noise standard deviations for that threshold (default 3) |

### Noise threshold

Without `noise_sigma`, nothing changes: the defaults reproduce the original behaviour
exactly. When the noise of the input is known, pass it and the vectors are filtered
in units of noise instead of as a fraction of the maximum, so the threshold means the
same thing for bright and faint inputs:

```python
g = GPA(image)
g.setPosition(cx, cy)
sigma = GPA.estimate_noise_sigma(image, region=~mask)   # region without structure
g.evaluate(mask=mask, noise_sigma=sigma)                # |grad| > 3 * sigma / sqrt(2)
g.evaluate(mask=mask, noise_sigma=sigma, noise_threshold=5)
print(g.settings)                                       # every option actually used
```

A vector is kept if `|grad| > noise_threshold * noise_sigma / sqrt(2)`
(`noise_sigma / sqrt(2)` is the standard deviation of each gradient component that
white noise produces with central differences; for pure noise, `exp(-k**2/2)` of the
vectors survive `noise_threshold = k`). If `magnitude_threshold` is also given
explicitly, both thresholds are applied.

## Visualization

Visualize the gradient field:

```python
gpa.plot_gradient_field()
```

Visualize the Delaunay triangulation:

```python
gpa.plot_delaunay_triangulation()
```

## Examples

The example notebook demonstrates:

- Input matrix creation
- Gradient field visualization
- Symmetry analysis
- Asymmetric gradient field extraction
- Delaunay triangulation
- GPA descriptor calculation

```text
notebooks/gpa_basic_usage.ipynb
```

## Project Structure

```text
gradient-pattern-analysis/
│
├── gpa/
│   ├── __init__.py
│   └── gpa.py
│
├── notebooks/
│   └── gpa_basic_usage.ipynb
│
├── data/
│   ├── gpa_framework.png
│   └── gradient_lattice_extraction_workflow.png
│
├── pyproject.toml
└── README.md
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