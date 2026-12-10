"""
Gradient Pattern Analysis (GPA).

Characterizes spatial patterns in 2D matrices and images through their
gradient lattice: the gradient vectors that are symmetric about a center are
removed, and the asymmetric lattice is described by four gradient moments,
G1 (Delaunay triangulation), G2 (moduli), G3 (phases) and G4 (complex
entropy).

>>> from gpa import GPA
>>> gpa = GPA(image)
>>> gpa.evaluate()
{'G1': ..., 'G2': ..., 'G3': ..., 'G4': ..., 'G4_complex': ...}
"""
from ._warnings import GPAWarning
from .gpa import GPA

__version__ = "0.2.0"

__all__ = ["GPA", "GPAWarning", "__version__"]
