import warnings
import numpy as np
from math import atan2, sqrt, pi
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt
from numpy.typing import NDArray

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 14,
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.dpi": 100,      
    "savefig.dpi": 300,     
    "axes.linewidth": 1.2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 5,
    "ytick.major.size": 5,
})



class GPA:
    def __init__(self, matrix: NDArray[np.number]):
        """
        Gradient Pattern Analysis (GPA) implementation.

        This class implements the Gradient Pattern Analysis (GPA) method for
        two-dimensional images. Given an input image, it computes the gradient
        field, removes radially symmetric gradient vectors with respect to a
        reference center, and evaluates the four GPA moments (G1, G2, G3, and G4).

        Reference
        ---------
        Paper:

        Example
        -------
        >>> gpa = GPA(image)
        >>> gpa.setPosition(cx, cy)
        >>> results = gpa.evaluate()

        The analysis center is defined with ``setPosition(cx, cy)``, where
        ``(cx, cy)`` corresponds to the point from which radial symmetry is
        evaluated. By default, the geometric center of the image is used.

        The tolerance parameters control the removal of radially symmetric
        gradient vectors:

        The ``evaluate()`` method returns a dictionary containing the requested
        GPA moments, for example:

        >>> {
        ...     "G1": 0.81,
        ...     "G2": 0.34,
        ...     "G3": 1.25,
        ...     "G4": 4.12
        ... }

        Parameters
        ----------
        matrix : numpy.ndarray
            Two-dimensional input image :math:`I(x, y)`. The input must be a
            2D NumPy array.
        """
        
        if not np.issubdtype(matrix.dtype, np.number) or np.iscomplexobj(matrix):
            raise TypeError(
                "Input matrix must contain only real numerical values."
            )

        # The input must be two-dimensional.
        if matrix.ndim != 2:
            raise ValueError(
                "Input matrix must be two-dimensional."
            )

        # GPA requires a minimum matrix size of 3 × 3.
        if matrix.shape[0] < 3 or matrix.shape[1] < 3:
            raise ValueError(
                "Input matrix must have at least 3 rows and 3 columns."
            )

        # Convert the input matrix to float32.
        self.matrix = matrix.astype(np.float32, copy=False)

        # Image dimensions
        self.rows, self.cols = self.matrix.shape

        # Coordinates of the image center
        self.cx = (self.cols - 1) / 2
        self.cy = (self.rows - 1) / 2

        # Gradient field components:
        #
        # ∇I = (Gx, Gy)
        #
        self.gradient_dx = None
        self.gradient_dy = None

        # Gradient field after removing
        # radially symmetric vectors
        self.gradient_asymmetric_dx = None
        self.gradient_asymmetric_dy = None

        # Gradient properties:
        #
        # phases -> orientation:
        # θ = atan2(Gy, Gx)
        #
        # mods -> magnitude:
        # |∇I| = sqrt(Gx² + Gy²)
        #
        self.phases = None
        self.mods = None

        # Coordinates of the removed points and
        # the remaining asymmetric points
        self.removedP = np.empty((0, 2), dtype=np.int32)
        self.nremovedP = np.empty((0, 2), dtype=np.int32)

        # Total number of gradient vectors and
        # remaining asymmetric vectors
        self.totalVet = self.rows * self.cols
        self.totalAssimetric = self.rows * self.cols

        # Measure of gradient orientation diversity
        self.phaseDiversity = 0.0

        # Maximum gradient magnitude found in the image
        self.maxGrad = 0.0

    def setPosition(self, cx: float, cy: float):
        """
        Set the reference center used in the GPA analysis.

        If this method is not called, the geometric center of the input image
        is used by default.

        Parameters
        ----------
        cx : float
            X-coordinate of the reference center.
        cy : float
            Y-coordinate of the reference center.
        """
        self.cx = float(cx)
        self.cy = float(cy)



    def evaluate(
        self,
        magnitude_threshold=None,
        magnitude_tolerance=0.25,
        angle_tolerance=15,
        radial_distance_tolerance=0.5,
        symmetric_position_tolerance=0.5,
        mask=None,
        moments=["G1", "G2", "G3", "G4"],
        symmetry_method="greedy",
        noise_sigma=None,
        noise_threshold=None,
    ):
        """
        Perform Gradient Pattern Analysis (GPA) and compute the selected
        gradient moments.

        The analysis removes radially symmetric contributions from the
        gradient field before computing the selected GPA moments.

        Parameters
        ----------
        magnitude_threshold : float or None, optional
            Minimum gradient magnitude, as a fraction (0 to 1) of the maximum
            gradient magnitude inside the mask: a vector is analysed only if
            ``|grad| / max|grad| > magnitude_threshold``.
            If ``None`` (default), it is 0.01 when ``noise_sigma`` is not given
            (original behaviour) and 0 when it is given, so that only the
            noise threshold is applied. An explicit value is always applied.

        magnitude_tolerance : float, optional
            Tolerance for the difference between the magnitudes of two
            gradient vectors, expressed as a fraction of the maximum
            gradient magnitude.

        angle_tolerance : float, optional
            Angular tolerance, in degrees, for considering two gradient
            vectors approximately opposite.

        radial_distance_tolerance : float, optional
            Tolerance for grouping pixels with similar radial distances.

        symmetric_position_tolerance : float, optional
            Tolerance, in pixels, for considering two pixels approximately
            symmetric with respect to the analysis center.

        mask : numpy.ndarray, optional
            Binary mask defining the valid image region. If ``None``, the
            entire image is considered.

        noise_sigma : float or None, optional
            Standard deviation of the noise of the input matrix, in the same
            units as the matrix (for images, the background rms). If given,
            it switches on a second threshold expressed in units of noise: a
            vector is analysed only if

                |grad| > noise_threshold * noise_sigma / sqrt(2),

            where ``noise_sigma / sqrt(2)`` is the standard deviation of each
            gradient component that white noise produces with central
            differences.

        noise_threshold : float or None, optional
            Number of noise standard deviations used with ``noise_sigma``
            (``None`` means 3). Passing it without ``noise_sigma`` has no
            effect and issues a warning.

        symmetry_method : {"greedy", "best"}, optional
            How approximately symmetric vectors are found.

            - ``"greedy"`` (default, original behaviour): pixels are grouped by
              integer radial distance and each vector is paired with the FIRST
              candidate (in an arbitrary pixel order) that passes the tests; the
              pair is then removed. The result depends on the pixel order and on
              ``radial_distance_tolerance``.
            - ``"best"``: a vector is removed if ANY candidate pixel within
              ``symmetric_position_tolerance`` of its reflection 2c - p passes the
              magnitude and angle tests. The relation is symmetric (if q is a
              partner of p, p is a partner of q), so there is no pairing order,
              no radial grouping (``radial_distance_tolerance`` is ignored) and
              the computation is fully vectorized.

        moments : list of str, tuple of str, str, or None, optional
            GPA moments to compute. Valid options are ``"G1"``, ``"G2"``,
            ``"G3"``, and ``"G4"``. If ``None``, all four moments are
            computed.

        Returns
        -------
        dict
            Dictionary containing the computed GPA moments, with the moment
            names as keys.

        Raises
        ------
        ValueError
            If a required parameter is ``None``, if a parameter has an
            invalid value, if the mask shape does not match the input
            matrix, or if an invalid GPA moment is requested.

        TypeError
            If ``moments`` is not a string, list, tuple, or ``None``.
        """

        if moments is None:
            moments = ["G1", "G2", "G3", "G4"]

        if noise_sigma is not None:
            noise_sigma = float(noise_sigma)
            if not np.isfinite(noise_sigma) or noise_sigma <= 0:
                raise ValueError(
                    "noise_sigma must be a finite positive number."
                )
            if noise_threshold is None:
                noise_threshold = 3.0
            if noise_threshold < 0:
                raise ValueError(
                    "noise_threshold must be non-negative."
                )
        elif noise_threshold is not None:
            warnings.warn(
                "noise_threshold has no effect without noise_sigma.",
                UserWarning
            )

        if magnitude_threshold is None:
            magnitude_threshold = 0.01 if noise_sigma is None else 0.0

        if magnitude_tolerance is None:
            raise ValueError(
                "magnitude_tolerance must be provided."
            )

        if magnitude_threshold < 0 or magnitude_threshold > 1:
            raise ValueError(
                "magnitude_threshold must be between 0 and 1."
            )

        if magnitude_tolerance < 0 or magnitude_tolerance > 1:
            raise ValueError(
                "magnitude_tolerance must be between 0 and 1."
            )

        if angle_tolerance < 0:
            raise ValueError(
                "angle_tolerance must be non-negative."
            )

        if radial_distance_tolerance < 0:
            raise ValueError(
                "radial_distance_tolerance must be non-negative."
            )

        if symmetric_position_tolerance < 0:
            raise ValueError(
                "symmetric_position_tolerance must be non-negative."
            )

        if magnitude_threshold > 0.15:
            warnings.warn(
                "magnitude_threshold is greater than 0.15. "
                "This may remove a large number of gradient vectors "
                "and affect the GPA results.",
                UserWarning
            )

        if radial_distance_tolerance > 5:
            warnings.warn(
                "radial_distance_tolerance is greater than 5. "
                "Large values may significantly increase computational "
                "cost and affect the GPA results.",
                UserWarning
            )

        if symmetric_position_tolerance > min(self.matrix.shape) / 2:
            warnings.warn(
                "symmetric_position_tolerance is large relative to "
                "the matrix size. This may affect the definition of "
                "the symmetry center.",
                UserWarning
            )

        if angle_tolerance > 180:
            warnings.warn(
                "angle_tolerance is greater than 180 degrees. "
                "This may cause a large number of gradient vectors "
                "to be considered approximately opposite.",
                UserWarning
            )

        if mask is not None:
            if mask.shape != self.matrix.shape:
                raise ValueError(
                    "mask must have the same shape as the input matrix."
                )

            self.mask = np.asarray(mask, dtype=np.float32)

        else:
            self.mask = np.ones_like(
                self.matrix,
                dtype=np.float32
            )

        if symmetry_method not in ("greedy", "best"):
            raise ValueError(
                "symmetry_method must be 'greedy' or 'best'."
            )

        if isinstance(moments, str):
            moments = [moments]

        elif isinstance(moments, tuple):
            moments = list(moments)

        elif not isinstance(moments, list):
            raise TypeError(
                "moments must be a string, list, tuple, or None."
            )

        available_moments = {
            "G1": self._G1,
            "G2": self._G2,
            "G3": self._G3,
            "G4": self._G4
        }

        for moment in moments:
            if moment not in available_moments:
                raise ValueError(
                    f"Invalid GPA moment '{moment}'. "
                    f"Available options are: "
                    f"{list(available_moments.keys())}"
                )

        # Compute the image gradient field, as well as the
        # corresponding magnitudes and orientations.
        self._setGradients()

        # Vectors that pass the magnitude threshold(s); used by both
        # symmetry methods and by the final count.
        self.noise_sigma = noise_sigma
        self.above_threshold = self._above_threshold(
            magnitude_threshold, noise_sigma, noise_threshold
        )
        self.settings = {
            "magnitude_threshold": magnitude_threshold,
            "noise_sigma": noise_sigma,
            "noise_threshold": (
                noise_threshold if noise_sigma is not None else None
            ),
            "magnitude_tolerance": magnitude_tolerance,
            "angle_tolerance": angle_tolerance,
            "radial_distance_tolerance": radial_distance_tolerance,
            "symmetric_position_tolerance": symmetric_position_tolerance,
            "symmetry_method": symmetry_method,
            "center": (self.cx, self.cy),
        }

        # Update the image dimensions
        self.cols = len(self.matrix[0])
        self.rows = len(self.matrix)

        # Compute the radial distance map:
        #
        # r = sqrt((x - cx)² + (y - cy)²)
        #
        # Each pixel is assigned its integer radial distance
        # from the analysis center.
        yy, xx = np.indices((self.rows, self.cols))
        radial_distance_map = np.floor(
            np.sqrt((xx - self.cx)**2 + (yy - self.cy)**2)
        ).astype(np.int32)

        # Retrieve the unique radial distances present in the image
        unique_radii = np.unique(radial_distance_map).astype(np.int32)

        # Remove radially symmetric gradient vectors,
        # producing the asymmetric gradient field.
        if symmetry_method == "best":
            self._update_asymmetric_mat_best(
                magnitude_threshold,
                magnitude_tolerance,
                angle_tolerance,
                symmetric_position_tolerance
            )
        else:
            self._update_asymmetric_mat(
                unique_radii,
                radial_distance_map,
                magnitude_threshold,
                magnitude_tolerance,
                angle_tolerance,
                radial_distance_tolerance,
                symmetric_position_tolerance
            )

        # Compute the requested GPA moments
        results = {}

        for moment in moments:
            results[moment] = available_moments[moment]()

        self.radial_distance_map = radial_distance_map

        return results


        
    def _setGradients(self):
        """
        Compute the image gradient field and its associated properties.

        For an image I(x, y), the gradient is defined as:

            ∇I(x, y) = (Gx, Gy)

        where:

            Gx = ∂I/∂x

        is the intensity variation along the horizontal direction, and

            Gy = ∂I/∂y

        is the intensity variation along the vertical direction.

        The gradient magnitude is computed as:

            |∇I| = sqrt(Gx² + Gy²)

        which measures the strength of the local intensity variation.

        The gradient orientation is given by:

            θ = atan2(Gy, Gx)

        representing the angle of the gradient vector with respect to the
        x-axis.

        These quantities are subsequently used by the GPA algorithm to
        identify asymmetric structures through comparisons of gradient
        vector magnitudes and orientations.
        """

        # Compute the horizontal (gx) and vertical (gy)
        # gradients of the input image.
        #
        # gx = ∂I/∂x
        # gy = ∂I/∂y
        self.gy, self.gx = self.gradient(self.matrix)

        # Store the original gradient components.
        # These arrays remain unchanged throughout the analysis.
        self.gradient_dx = self.gx.copy()
        self.gradient_dy = self.gy.copy()

        # Create copies of the gradient components that will
        # be modified during the symmetry-removal procedure.
        self.gradient_asymmetric_dx = self.gx.copy()
        self.gradient_asymmetric_dy = self.gy.copy()

        # Compute the gradient magnitude:
        #
        # |∇I| = sqrt(Gx² + Gy²)
        self.mods = np.sqrt(self.gx**2 + self.gy**2)

        # Store the maximum gradient magnitude INSIDE the mask.
        # This value is used later for normalization:
        #
        # |∇I| / max_{mask}(|∇I|)
        #
        # Restricting the maximum to the mask prevents other sources
        # outside the analysed region (stars, neighbouring galaxies)
        # from setting the magnitude threshold and tolerance.
        valid = self.mask != 0
        if np.any(valid):
            self.maxGrad = self.mods[valid].max()
        else:
            self.maxGrad = np.float32(0.0)

        # Compute the gradient orientation:
        #
        # θ = atan2(Gy, Gx)
        #
        # The result is initially in the interval [-π, π].
        angle = np.arctan2(self.gy, self.gx)

        # Convert negative angles to the interval [0, 2π].
        self.phases = np.where(
            angle >= 0,
            angle,
            angle + 2 * np.pi
        ).astype(np.float32)



    def gradient(self, matrix):
        """
        Compute the spatial gradient of a two-dimensional image using
        finite differences.

        For an image I(x, y), the gradient is defined as:

            ∇I(x, y) = (Gx, Gy)

        where:

            Gx = ∂I/∂x
            Gy = ∂I/∂y

        Central differences are used for interior pixels:

            Gx = [I(x+1, y) - I(x-1, y)] / 2
            Gy = [I(x, y+1) - I(x, y-1)] / 2

        Forward and backward differences are used at the image boundaries.

        Parameters
        ----------
        matrix : numpy.ndarray
            Two-dimensional input image.

        Returns
        -------
        tuple of numpy.ndarray
            A tuple ``(dy, dx)`` containing the vertical and horizontal
            gradient components, respectively.
        """

        # np.gradient uses exactly the same scheme (edge_order=1):
        # central differences inside, forward/backward differences
        # on the borders. Vectorized replacement of the original loops.
        m = np.asarray(matrix, dtype=np.float32)
        dy, dx = np.gradient(m)
        dy = dy.astype(np.float32)
        dx = dx.astype(np.float32)

        return dy, dx



    def _update_asymmetric_mat(
        self,
        unique_radii,
        radial_distance_map,
        magnitude_threshold,
        magnitude_tolerance,
        angle_tolerance,
        radial_distance_tolerance,
        symmetric_position_tolerance
    ):
        """
        Remove radially symmetric contributions from the gradient field.

        Starting from the gradient field

        ∇I(x, y) = (Gx, Gy),

        the gradient magnitude and orientation are defined as

        |∇I| = sqrt(Gx² + Gy²)

        θ = atan2(Gy, Gx).

        The algorithm groups pixels according to their radial distance from
        the analysis center and compares gradient vectors within each group.

        Gradient vectors whose magnitude is below the specified relative
        threshold are first removed. The remaining vectors are then tested
        for radial symmetry.

        Parameters
        ----------
        unique_radii : array-like
            Unique radial distances used to group pixels.

        radial_distance_map : array-like
            Map containing the radial distance of each pixel from the
            analysis center.

        magnitude_threshold : float
            Minimum gradient magnitude threshold, expressed as a fraction
            of the maximum gradient magnitude.

        magnitude_tolerance : float
            Tolerance for the difference between the magnitudes of two
            gradient vectors, expressed as a fraction of the maximum
            gradient magnitude.

        angle_tolerance : float
            Angular tolerance, in degrees, for considering two vectors
            approximately opposite.

        radial_distance_tolerance : float
            Tolerance, in pixels, for grouping pixels with similar radial
            distances.

        symmetric_position_tolerance : float
            Tolerance, in pixels, for considering two pixels approximately
            symmetric with respect to the analysis center.
        """

        # Convert the arrays to the same data types used by the
        # original Cython implementation.

        mask = np.asarray(self.mask, dtype=np.float32)

        angle_tolerance = max(
            angle_tolerance,
            1,
        )

        unique_radii = np.asarray(
            unique_radii,
            dtype=np.int32
        )

        radial_distance_map = np.asarray(
            radial_distance_map,
            dtype=np.int32
        )

        # Convert the tolerance values to float32.

        angle_tolerance = np.float32(
            np.deg2rad(angle_tolerance)
        )

        radial_distance_tolerance = np.float32(
            radial_distance_tolerance
        )

        symmetric_position_tolerance = np.float32(
            symmetric_position_tolerance
        )

        # Points removed specifically because of radial symmetry.

        removedP = []

        # Local references.

        gx = self.gradient_asymmetric_dx
        gy = self.gradient_asymmetric_dy
        mods = self.mods
        phases = self.phases
        max_grad = self.maxGrad
        above = self.above_threshold

        # Flat image (no gradient anywhere): nothing to analyse.
        # Avoids 0/0 = NaN in the magnitude normalization below.
        if not np.isfinite(max_grad) or max_grad <= 0:
            self.removedP = np.empty((0, 2), dtype=np.int32)
            self.nremovedP = np.empty((0, 2), dtype=np.int32)
            self.totalVet = 0
            self.totalAssimetric = 0
            return

        # Pre-compute the coordinates of every pixel.

        yy, xx = np.indices(
            radial_distance_map.shape,
            dtype=np.int32
        )

        flat_x = xx.ravel()
        flat_y = yy.ravel()
        flat_radii = radial_distance_map.ravel()

        # Sort radial distances ONCE.

        order = np.argsort(flat_radii)
        sorted_radii = flat_radii[order]

        # Process each radial distance.

        for radius in unique_radii:

            left = np.searchsorted(
                sorted_radii,
                radius - radial_distance_tolerance,
                side="left"
            )

            right = np.searchsorted(
                sorted_radii,
                radius + radial_distance_tolerance,
                side="right"
            )

            indices = order[left:right]

            x = flat_x[indices]
            y = flat_y[indices]

            lx = len(x)

            if lx < 2:
                continue

            # Create coordinate lookup only for this radial group.

            coordinate_to_index = {
                (int(x[k]), int(y[k])): k
                for k in range(lx)
            }

            for i in range(lx):

                px = x[i]
                py = y[i]

                if mask[py, px] == 0:
                    continue

                if (
                    gx[py, px] == 0.0
                    and
                    gy[py, px] == 0.0
                ):
                    continue

                # Remove vectors below the magnitude threshold.

                if not above[py, px]:

                    gx[py, px] = np.float32(0.0)
                    gy[py, px] = np.float32(0.0)

                    continue

                target_x = 2.0 * self.cx - px
                target_y = 2.0 * self.cy - py

                candidate_indices = []

                x_min = int(
                    np.ceil(
                        target_x - symmetric_position_tolerance
                    )
                )

                x_max = int(
                    np.floor(
                        target_x + symmetric_position_tolerance
                    )
                )

                y_min = int(
                    np.ceil(
                        target_y - symmetric_position_tolerance
                    )
                )

                y_max = int(
                    np.floor(
                        target_y + symmetric_position_tolerance
                    )
                )

                for candidate_y in range(
                    y_min,
                    y_max + 1
                ):

                    for candidate_x in range(
                        x_min,
                        x_max + 1
                    ):

                        k = coordinate_to_index.get(
                            (candidate_x, candidate_y)
                        )

                        if k is not None and k > i:
                            candidate_indices.append(k)

                # Preserve original candidate order.

                candidate_indices.sort()

                for j in candidate_indices:

                    px2 = x[j]
                    py2 = y[j]

                    if mask[py2, px2] == 0:
                        continue

                    if (
                        gx[py2, px2] == 0.0
                        and
                        gy[py2, px2] == 0.0
                    ):
                        continue

                    # Only compare vectors that are also above
                    # the magnitude threshold.

                    if not above[py2, px2]:
                        continue

                    if (
                        abs(
                            mods[py, px]
                            - mods[py2, px2]
                        )
                        <= magnitude_tolerance * max_grad
                    ):

                        angle_opposite = (
                            abs(
                                self._angleDifference(
                                    phases[py, px],
                                    phases[py2, px2]
                                )
                                - np.pi
                            )
                            <= angle_tolerance
                        )

                        if angle_opposite:

                            # Store the vectors removed specifically
                            # because of radial symmetry.

                            removedP.append(
                                [py, px]
                            )

                            removedP.append(
                                [py2, px2]
                            )

                            gx[py, px] = np.float32(0.0)
                            gy[py, px] = np.float32(0.0)

                            gx[py2, px2] = np.float32(0.0)
                            gy[py2, px2] = np.float32(0.0)

                            break

        # Store the points removed by radial symmetry.

        if len(removedP) > 0:

            self.removedP = np.array(
                removedP,
                dtype=np.int32
            )

        else:

            self.removedP = np.empty(
                (0, 2),
                dtype=np.int32
            )

        # Reset the vector counters.

        self.totalVet = 0
        self.totalAssimetric = 0

        nremovedP = []

        # Count vectors according to their final classification.

        for j in range(self.rows):

            for i in range(self.cols):

                if mask[j, i] == 0:
                    continue

                # Ignore vectors below the magnitude threshold.

                if not above[j, i]:
                    continue

                self.totalVet += 1

                # Vector remains after radial-symmetry removal.

                if (
                    gy[j, i] != 0.0
                    or
                    gx[j, i] != 0.0
                ):

                    nremovedP.append(
                        [j, i]
                    )

                    self.totalAssimetric += 1

        # Store the remaining asymmetric points.

        if len(nremovedP) > 0:

            self.nremovedP = np.array(
                nremovedP,
                dtype=np.int32
            )

        else:

            self.nremovedP = np.empty(
                (0, 2),
                dtype=np.int32
            )



    def _update_asymmetric_mat_best(
        self,
        magnitude_threshold,
        magnitude_tolerance,
        angle_tolerance,
        symmetric_position_tolerance
    ):
        """
        Vectorized, order-independent removal of symmetric gradient vectors.

        For every valid vector v(p) (inside the mask and above
        ``magnitude_threshold``), the candidates are the pixels q whose
        coordinates lie within ``symmetric_position_tolerance`` (per axis) of
        the reflected position p' = 2c - p, as in the original method. v(p) is
        removed if AT LEAST ONE valid candidate satisfies

            | |v(p)| - |v(q)| | <= magnitude_tolerance * max|v|
            | angle(v(p), v(q)) - pi | <= angle_tolerance.

        The test is symmetric in p and q, so the result does not depend on the
        order in which pixels are visited and there is no greedy pairing.
        """
        mask = np.asarray(self.mask) != 0
        max_grad = self.maxGrad

        if not np.isfinite(max_grad) or max_grad <= 0:
            self.removedP = np.empty((0, 2), dtype=np.int32)
            self.nremovedP = np.empty((0, 2), dtype=np.int32)
            self.totalVet = 0
            self.totalAssimetric = 0
            return

        gx = self.gradient_dx
        gy = self.gradient_dy
        mods = self.mods
        phases = self.phases

        ang_tol = np.float32(np.deg2rad(max(angle_tolerance, 1)))
        T = float(symmetric_position_tolerance)

        valid = mask & self.above_threshold

        rows, cols = mods.shape
        yy, xx = np.indices((rows, cols))
        tx = 2.0 * self.cx - xx
        ty = 2.0 * self.cy - yy
        bx = np.floor(tx).astype(np.int64)
        by = np.floor(ty).astype(np.int64)
        r = int(np.ceil(T)) + 1

        symmetric = np.zeros((rows, cols), dtype=bool)

        for oy in range(-r, r + 1):
            qy = by + oy
            near_y = np.abs(qy - ty) <= T + 1e-9
            for ox in range(-r, r + 1):
                qx = bx + ox
                ok = (
                    near_y
                    & (np.abs(qx - tx) <= T + 1e-9)
                    & (qx >= 0) & (qx < cols)
                    & (qy >= 0) & (qy < rows)
                    & valid
                )
                if not ok.any():
                    continue
                qyc = np.clip(qy, 0, rows - 1)
                qxc = np.clip(qx, 0, cols - 1)
                ok &= valid[qyc, qxc] & ~((qyc == yy) & (qxc == xx))

                same_mod = (
                    np.abs(mods - mods[qyc, qxc])
                    <= magnitude_tolerance * max_grad
                )
                d = np.abs(phases - phases[qyc, qxc])
                d = np.minimum(d, 2 * np.pi - d)
                opposite = np.abs(d - np.pi) <= ang_tol

                symmetric |= ok & same_mod & opposite

        # Same bookkeeping as the original method.
        removed_low = mask & ~valid
        self.gradient_asymmetric_dx = gx.copy()
        self.gradient_asymmetric_dy = gy.copy()
        zero = removed_low | symmetric
        self.gradient_asymmetric_dx[zero] = np.float32(0.0)
        self.gradient_asymmetric_dy[zero] = np.float32(0.0)

        self.symmetric_map = symmetric
        self.removedP = np.argwhere(symmetric).astype(np.int32)
        self.nremovedP = np.argwhere(valid & ~symmetric).astype(np.int32)
        self.totalVet = int(valid.sum())
        self.totalAssimetric = int(len(self.nremovedP))

    def _above_threshold(self, magnitude_threshold, noise_sigma,
                         noise_threshold):
        """
        Boolean map of the vectors that pass the magnitude threshold
        (fraction of the maximum) and, if ``noise_sigma`` is given, the
        noise threshold.
        """
        mods = self.mods
        max_grad = self.maxGrad
        if not np.isfinite(max_grad) or max_grad <= 0:
            return np.zeros(mods.shape, dtype=bool)
        # Same float32 operation as the original element-wise test,
        # so the default is bit-for-bit identical.
        above = (mods / max_grad) > magnitude_threshold
        if noise_sigma is not None:
            sigma_grad = np.float32(noise_sigma / np.sqrt(2.0))
            above &= mods > np.float32(noise_threshold) * sigma_grad
        return above

    def _angleDifference(self, a1, a2):
        diff = abs(a1-a2)
        return min(diff, 2*np.pi-diff)
    

    
    def _G1(self):
        """
        Compute the first-order Gradient Pattern Analysis (G1) index.

        This implementation reproduces in Python the original first-order
        Gradient Pattern Analysis formulation introduced by Rosa, Sharma,
        and Valdivia (1999). The mathematical procedure and normalization
        used in the original implementation are preserved; only the
        programming language has been changed from the original
        implementation to Python.

        The G1 index is calculated from the Delaunay triangulation of the
        non-zero asymmetric gradient vectors. The spatial position of each
        gradient vector is combined with its normalized gradient components
        to define the points used in the triangulation.

        The number of unique Delaunay edges is compared with the total
        number of non-zero asymmetric gradient vectors according to

            G1 = (N_edges - N_asymmetric) / N_asymmetric

        where ``N_edges`` is the number of unique edges in the Delaunay
        triangulation and ``N_asymmetric`` is the number of non-zero
        asymmetric gradient vectors.

        The gradient components are rescaled using the same normalization
        factor as in the original implementation. This scaling affects only
        the spatial representation of the gradient vectors used to construct
        the asymmetric triangulation.

        References
        ----------
        Rosa, R. R., Sharma, A. S., & Valdivia, J. A. (1999).
        "Characterization of Asymmetric Fragmentation Patterns in Spatially
        Extended Systems."
        International Journal of Modern Physics C, 10(1), 147-163.
        https://doi.org/10.1142/S0129183199000103

        Notes
        -----
        This Python implementation is intended to preserve the mathematical
        formulation of the original 1999 method, rather than introduce a new
        definition of the G1 parameter.
        """
        dx = self.gradient_asymmetric_dx
        dy = self.gradient_asymmetric_dy

        # Select non-zero asymmetric gradient vectors
        mask = self.mask

        naozero = np.flatnonzero(
            ((dx != 0) | (dy != 0)) &
            (mask != 0)
        )

        if self.totalAssimetric < 3:

            self.n_edges = 0

            G1 = 0.0

            return G1

        # IDL factor, computed only over the asymmetric vectors inside
        # the mask (pixels outside the mask are never zeroed, so using
        # the full field would let other sources set the scale).
        dx_valid = dx.ravel()[naozero]
        dy_valid = dy.ravel()[naozero]

        factor = 1.0 / (
            2.0 * np.sqrt(
                np.abs(np.max(dx_valid))**2 +
                np.abs(np.max(dy_valid))**2
            )
        )

        # Convert flattened IDL indices to (row, column)
        rows, cols = np.unravel_index(
            naozero,
            dx.shape
        )

        # IDL:
        #
        # vvx = dx(naozero)*factor + naozero MOD my
        # vvy = dy(naozero)*factor + naozero/my

        self.vvx = (
            dx[rows, cols] * factor
            + cols
        )

        self.vvy = (
            dy[rows, cols] * factor
            + rows
        )

        # Delaunay triangulation
        triangulation_points = np.column_stack(
            (self.vvx, self.vvy)
        ).astype(np.float64)

        self.triangles = Delaunay(
            triangulation_points
        )

        # Number of unique Delaunay edges
        indptr, indices = (
            self.triangles.vertex_neighbor_vertices
        )

        self.n_edges = len(indices) / 2.0

        # GPA / Fragmentation
        G1 = (
            self.n_edges - self.totalAssimetric
        ) / self.totalAssimetric

        return G1

    def _G2(self):
        """
        Compute the second Gradient Pattern Analysis (GPA) moment.

        The second GPA moment is defined as

            G2 = (V / VA) · (2 - D)

        where

            V  = number of remaining asymmetric gradient vectors,
            VA = total number of valid gradient vectors, and

            D = |Σvi| / Σ|vi|

        is the vectorial diversity (or alignment) measure. Values of
        ``D`` close to 1 indicate highly aligned gradient vectors,
        whereas smaller values indicate greater directional diversity.

        Returns
        -------
        float
            The second GPA moment (G2).
        """

        # Count the remaining asymmetric gradient vectors.
        if len(self.nremovedP) > 0:
            self.totalAssimetric = len(self.nremovedP[:, 0])
        else:
            self.totalAssimetric = 0

        # No valid gradient vectors (empty mask, flat image, or every
        # vector inside the mask below magnitude_threshold): G2 is undefined.
        if self.totalVet == 0:
            warnings.warn(
                "No valid gradient vectors above the magnitude threshold(s) "
                "inside the mask; G2 is undefined and NaN is returned.",
                UserWarning
            )
            self.phaseDiversity = 0.0
            return float("nan")

        # Compute the vectorial diversity:
        #
        # D = |Σvi| / Σ|vi|
        self.phaseDiversity = self._vectorialVariety()

        # Compute the second GPA moment:
        #
        # G2 = (V / VA) · (2 - D)
        G2 = (
            float(self.totalAssimetric) / float(self.totalVet)
        ) * (2.0 - self.phaseDiversity)

        return G2

    
    def _G3(self):
        """
        Compute the third Gradient Pattern Analysis (GPA) moment (phase).

        This is the "enhanced" G3, based on the alignment between the phase
        of each asymmetric gradient vector and its position with respect to
        the analysis (symmetry) center:

            G3 = 1/2 · ( VA/V + (1 / (2·VA)) · Σ_i (u_i · v_i + 1) )

        where

            VA  = number of remaining asymmetric gradient vectors,
            V   = total number of valid gradient vectors,
            u_i = (cos φ_i, sin φ_i), unit vector of the gradient phase φ_i,
            v_i = (cos θ_i, sin θ_i), unit vector pointing from the analysis
                  center (cx, cy) to the position of vector i.

        The dot product u_i · v_i is +1 when the vector points along its
        position relative to the center (outwards), 0 when they are
        perpendicular and -1 when they are opposite (inwards). It replaces
        the classical phase term Σ φ_i / 2π, which jumps for angles close
        to 0 and 2π. The sum term lies in [0, 1], so the published G3 lies
        in [0, 1].

        Scale used here: [0, 2]
        -----------------------
        To match G1 and G2 (G2 in this class is the classical
        G2 = (VA/V)(2 - D), bounded in [0, 2]), this method returns

            G3 = 2 · G3_published = VA/V + (1 / (2·VA)) · Σ_i (u_i · v_i + 1)

        This mirrors the thesis, where the normalized G2 is the classical
        one divided by 2 (Sautter, 2023, Sec. 2.3, after Eq. 2.5). The
        value on the published [0, 1] scale is stored in
        ``self.G3_normalized``. Reference values on this [0, 2] scale:
        laminar and random patterns -> 1.5 (thesis Tables 2.2 and 2.3 give
        0.750 on the [0, 1] scale); all vectors asymmetric and pointing
        away from the center -> 2; all pointing towards it -> 1.

        Notes
        -----
        - The "+1" is inside the sum, as written explicitly in the GPA
          tutorial (Sautter, 2023, Eq. 3). Eq. 2.6 of the thesis, Eq. 19 of
          the Incremental GPA preprint and Eq. A3 of Barauna et al. (2024)
          print it without brackets; only the bracketed reading reproduces
          the values the thesis tabulates (Tables 2.2 and 2.3: G3 = 0.750
          for laminar and random patterns).
        - A vector located exactly at the center has no defined direction
          θ_i; its dot product is taken as 0.
        - If no asymmetric vector remains (VA = 0) the sum term is 0/0; it
          is taken as 0, so G3 = 0 (consistent with G2 = 0).

        References
        ----------
        Sautter, R. A., & Rosa, R. R. (2023).
        "A Short Tutorial on Gradient Pattern Analysis for Visual
        Computing." Abstract submitted to ICCV 2023, Paris.
        (Eq. 3, bracketed form used here)

        Sautter, R. A. (2023).
        "Gradient Pattern Analysis: Enhancements and Applications Including
        the Influence of Noise on Pattern Formation."
        Doctoral thesis (Applied Computing), INPE, São José dos Campos.
        sid.inpe.br/mtc-m21d/2023/08.22.19.06-TDI.
        http://urlib.net/8JMKD3MGP3W34T/49M7R4L  (Eq. 2.6)

        Sautter, R. A., Rosa, R. R., & Pontes, J. R. M. (2023).
        "Incremental Gradient Pattern Analysis of Stochastic Complex
        Ginzburg-Landau Dynamics." Preprint, dated June 23, 2023.
        (Eq. 19, Sec. IV.B "Enhanced G3")

        Barauna, L. O., Sautter, R. A., Rosa, R. R., Rempel, E. L., &
        Frery, A. C. (2024).
        "Characterizing Complex Spatiotemporal Patterns from Entropy
        Measures." Entropy, 26(6), 508.
        https://doi.org/10.3390/e26060508  (Eq. A3)

        Returns
        -------
        float
            The third GPA moment (G3).
        """

        # Count the remaining asymmetric gradient vectors.
        if len(self.nremovedP) > 0:
            self.totalAssimetric = len(self.nremovedP[:, 0])
        else:
            self.totalAssimetric = 0

        # No valid gradient vectors: G3 is undefined (same rule as G2).
        if self.totalVet == 0:
            warnings.warn(
                "No valid gradient vectors above the magnitude threshold(s) "
                "inside the mask; G3 is undefined and NaN is returned.",
                UserWarning
            )
            return float("nan")

        VA = self.totalAssimetric
        V = self.totalVet

        if VA == 0:
            self.phaseAlignment = np.empty(0, dtype=np.float64)
            self.G3_normalized = 0.0
            return 0.0

        rows = self.nremovedP[:, 0]
        cols = self.nremovedP[:, 1]

        # u_i: unit vector of the gradient phase φ_i.
        phi = self.phases[rows, cols].astype(np.float64)
        ux = np.cos(phi)
        uy = np.sin(phi)

        # v_i: unit vector from the analysis center to the pixel.
        px = cols.astype(np.float64) - self.cx
        py = rows.astype(np.float64) - self.cy
        r = np.sqrt(px**2 + py**2)

        with np.errstate(invalid="ignore", divide="ignore"):
            vx = np.where(r > 0, px / r, 0.0)
            vy = np.where(r > 0, py / r, 0.0)

        # u_i · v_i for each asymmetric vector (kept for inspection).
        self.phaseAlignment = ux * vx + uy * vy

        # Value on the published [0, 1] scale (thesis Eq. 2.6), kept for
        # direct comparison with Tables 2.2 and 2.3 of the thesis.
        self.G3_normalized = 0.5 * (
            VA / V
            + (self.phaseAlignment + 1.0).sum() / (2.0 * VA)
        )

        # Returned value on the [0, 2] scale of G1 and G2:
        #
        # G3 = 2 · G3_normalized = VA/V + (1/(2·VA)) · Σ (u_i · v_i + 1)
        G3 = 2.0 * self.G3_normalized

        return float(G3)

    def _G4(self):
        """
        Compute the fourth Gradient Pattern Analysis (GPA) moment
        (complex entropic form).

        Each asymmetric gradient vector is written as a complex number that
        combines its modulus (G2) and its phase (G3):

            z_i = |v_i| · exp(i·φ_i) = Gx_i + i·Gy_i

        The complex numbers are normalized by their sum,

            z = Σ_i z_i,    p_i = z_i / z,

        and G4 is the modulus of the complex Shannon entropy of the p_i:

            G4 = | - Σ_i p_i · ln(p_i) |

        where the sums run over the VA asymmetric vectors.

        Interpretation
        --------------
        - Laminar pattern (all z_i equal): p_i = 1/VA and G4 = ln(VA).
        - G4 is not bounded: it grows with the number of asymmetric vectors
          and cannot be put on the [0, 2] scale of G1, G2 and G3.
        - When the asymmetric vectors nearly cancel each other
          (|z| ≈ 0), the p_i become very large and G4 is unstable; in that
          case NaN is returned with a warning.

        Notes
        -----
        - The complex logarithm uses the principal branch (numpy.log), with
          the phase of p_i in (-π, π]. The value depends on this choice.
        - The thesis (Eq. 2.7) keeps the complex value with the minus sign;
          Barauna et al. (2024, Eq. A4) take its modulus. Both give the same
          real number, returned here. The complex value is stored in
          ``self.G4_complex``.
        - Vectors with z_i = 0 contribute 0 (convention 0·ln 0 = 0).
        - If no asymmetric vector remains (VA = 0), G4 = 0, consistent with
          G2 and G3.

        References
        ----------
        Ramos, F. M., Rosa, R. R., Rodrigues Neto, C., & Zanandrea, A. (2000).
        "Generalized complex entropic form for gradient pattern analysis of
        spatio-temporal dynamics."
        Physica A: Statistical Mechanics and its Applications, 283(1-2),
        171-174.  (complex entropic form)

        Rosa, R. R., et al. (2003).
        "Gradient pattern analysis of structural dynamics: application to
        molecular system relaxation."
        Brazilian Journal of Physics, 33.  (normalization z = Σ z_i, as
        attributed by Sautter, 2023)

        Sautter, R. A. (2023).
        "Gradient Pattern Analysis: Enhancements and Applications Including
        the Influence of Noise on Pattern Formation."
        Doctoral thesis (Applied Computing), INPE, São José dos Campos.
        http://urlib.net/8JMKD3MGP3W34T/49M7R4L  (Eq. 2.7)

        Barauna, L. O., Sautter, R. A., Rosa, R. R., Rempel, E. L., &
        Frery, A. C. (2024).
        "Characterizing Complex Spatiotemporal Patterns from Entropy
        Measures." Entropy, 26(6), 508.
        https://doi.org/10.3390/e26060508  (Eqs. 5 and A4, modulus form)

        Returns
        -------
        float
            The fourth GPA moment (G4).
        """

        # Count the remaining asymmetric gradient vectors.
        if len(self.nremovedP) > 0:
            self.totalAssimetric = len(self.nremovedP[:, 0])
        else:
            self.totalAssimetric = 0

        # No valid gradient vectors: G4 is undefined (same rule as G2/G3).
        if self.totalVet == 0:
            warnings.warn(
                "No valid gradient vectors above the magnitude threshold(s) "
                "inside the mask; G4 is undefined and NaN is returned.",
                UserWarning
            )
            self.G4_complex = complex("nan")
            return float("nan")

        if self.totalAssimetric == 0:
            self.G4_complex = 0j
            return 0.0

        rows = self.nremovedP[:, 0]
        cols = self.nremovedP[:, 1]

        # z_i = |v_i| exp(i φ_i) = Gx + i Gy
        z_i = (
            self.gradient_asymmetric_dx[rows, cols].astype(np.float64)
            + 1j * self.gradient_asymmetric_dy[rows, cols].astype(np.float64)
        )

        # Normalization by the sum of all asymmetric vectors.
        z = z_i.sum()

        # Vectors that cancel out: z ≈ 0 makes p_i = z_i / z diverge.
        sum_modulus = np.abs(z_i).sum()
        if sum_modulus <= 0 or np.abs(z) <= 1e-12 * sum_modulus:
            warnings.warn(
                "The asymmetric gradient vectors cancel out (|Σ z_i| ≈ 0); "
                "G4 is undefined and NaN is returned.",
                UserWarning
            )
            self.G4_complex = complex("nan")
            return float("nan")

        p = z_i / z

        # Convention 0·ln(0) = 0.
        nonzero = p != 0
        entropy = -np.sum(p[nonzero] * np.log(p[nonzero]))

        # Complex value (thesis, Eq. 2.7) and its modulus (Barauna, Eq. A4).
        self.G4_complex = complex(entropy)
        G4 = np.abs(entropy)

        return float(G4)

    def _vectorialVariety(self):
        """
        Compute the vectorial diversity (alignment) measure.

        The quantity is defined as

            D = |Σvi| / Σ|vi|

        where

            vi = (Gx, Gy)

        is an asymmetric gradient vector.

        This measure quantifies the overall alignment of the asymmetric
        gradient vectors. Values close to 1 indicate that the vectors are
        predominantly aligned in the same direction, whereas values close
        to 0 indicate a more diverse or isotropic distribution of
        orientations.

        Returns
        -------
        float
            The vectorial diversity (alignment) measure.
        """

        sum_x = 0.0
        sum_y = 0.0
        sum_magnitude = 0.0

        if self.totalAssimetric < 1:
            return 0.0

        for i in range(self.totalAssimetric):

            row = self.nremovedP[i, 0]
            col = self.nremovedP[i, 1]

            gx = self.gradient_asymmetric_dx[row, col]
            gy = self.gradient_asymmetric_dy[row, col]

            magnitude = np.sqrt(gx**2 + gy**2)

            sum_x += gx
            sum_y += gy
            sum_magnitude += magnitude

        if sum_magnitude <= 0.0:
            return 0.0

        vectorial_diversity = (
            np.sqrt(sum_x**2 + sum_y**2)
            / sum_magnitude
        )

        return vectorial_diversity



    def plot_delaunay_triangulation(
        self,
        show_image=True,
        show_scale=True,
        show_center=True,
        line_color="red"
    ):
        """
        Plot the asymmetric gradient field and its Delaunay triangulation.

        The triangulation is constructed from the positions of the
        remaining asymmetric gradient vectors.

        Parameters
        ----------
        show_image : bool, default=True
            If True, display the original matrix as the background.

        show_scale : bool, default=True
            If True, display the x and y axes, including tick marks
            and labels. If False, hide the ticks and labels while
            preserving the plot area.

        show_center : bool, default=True
            If True, display the analysis center.

        line_color : str, default="red"
            Color of the Delaunay triangulation lines.
        """

        gx = self.gradient_asymmetric_dx
        gy = self.gradient_asymmetric_dy

        valid = (
            self.mask.astype(bool)
            & ((gx != 0) | (gy != 0))
        )

        has_vectors = np.any(valid)

        # Pixel-centered coordinates
        y, x = np.mgrid[
            0:self.rows,
            0:self.cols
        ]

        x = x + 0.5
        y = y + 0.5

        # Determine plotting region
        if max(self.rows, self.cols) > 50 and has_vectors:

            rows, cols = np.where(valid)

            margin = 2

            ymin = max(rows.min() - margin, 0)
            ymax = min(rows.max() + margin + 1, self.rows)

            xmin = max(cols.min() - margin, 0)
            xmax = min(cols.max() + margin + 1, self.cols)

        else:

            ymin = 0
            ymax = self.rows

            xmin = 0
            xmax = self.cols

        if not has_vectors:

            print("No asymmetric gradient vectors remaining.")
            return

        # Not enough points for Delaunay triangulation
        if not hasattr(self, "vvx") or len(self.vvx) < 3:

            print(
                "Not enough asymmetric gradient vectors "
                "for Delaunay triangulation."
            )

            return

        # Figure
        fig, ax = plt.subplots(figsize=(5, 5))

        # Background image
        if show_image:

            ax.imshow(
                self.matrix[ymin:ymax, xmin:xmax],
                cmap="gray",
                origin="lower",
                extent=[
                    xmin,
                    xmax,
                    ymin,
                    ymax
                ]
            )

        # Normalize vectors for visualization
        max_gx = np.max(np.abs(gx))
        max_gy = np.max(np.abs(gy))

        factor = 1.0 / (
            2.0 * np.sqrt(
                max_gx**2 +
                max_gy**2
            )
        )

        u = gx * factor
        v = gy * factor

        # Asymmetric gradient vectors
        ax.quiver(
            x[valid],
            y[valid],
            u[valid],
            v[valid],
            color=line_color,
            angles="xy",
            scale_units="xy",
            scale=1
        )

        # Delaunay triangulation
        ax.triplot(
            self.vvx + 0.5,
            self.vvy + 0.5,
            self.triangles.simplices,
            color=line_color,
            linewidth=0.8
        )

        # Triangulation points
        ax.scatter(
            self.vvx + 0.5,
            self.vvy + 0.5,
            s=8,
            color=line_color,
            zorder=3
        )

        # Analysis center
        if show_center:

            ax.scatter(
                self.cx + 0.5,
                self.cy + 0.5,
                marker="x",
                color="blue",
                s=100,
                linewidths=2,
                zorder=4
            )

        # Plot limits
        margin = 0.5

        ax.set_xlim(
            xmin - margin,
            xmax + margin
        )

        ax.set_ylim(
            ymin - margin,
            ymax + margin
        )

        # Minimal style
        if show_scale:

            ax.set_xlabel("x [pixel]")
            ax.set_ylabel("y [pixel]")

            # Last pixel in the displayed region
            xmax_pixel = xmax - 1
            ymax_pixel = ymax - 1

            # Number of pixels in the displayed region
            width = xmax_pixel - xmin + 1
            height = ymax_pixel - ymin + 1

            # Generate integer pixel coordinates
            if width <= 15:

                xticks = np.arange(
                    xmin,
                    xmax_pixel + 1
                )

            else:

                xticks = np.linspace(
                    xmin,
                    xmax_pixel,
                    15
                ).round().astype(int)

                xticks = np.unique(xticks)

            if height <= 15:

                yticks = np.arange(
                    ymin,
                    ymax_pixel + 1
                )

            else:

                yticks = np.linspace(
                    ymin,
                    ymax_pixel,
                    15
                ).round().astype(int)

                yticks = np.unique(yticks)

            # Place ticks at the center of each pixel
            ax.set_xticks(xticks + 0.5)
            ax.set_yticks(yticks + 0.5)

            # Show all labels for small images
            if width <= 15:

                ax.set_xticklabels([
                    str(value) for value in xticks
                ])

            else:

                # Show only 3 labels
                xlabels = np.linspace(
                    0,
                    len(xticks) - 1,
                    3
                ).round().astype(int)

                # Always show zero when present
                zero_index = np.where(xticks == 0)[0]

                if len(zero_index) > 0:

                    xlabels = np.unique(
                        np.append(
                            xlabels,
                            zero_index[0]
                        )
                    )

                ax.set_xticklabels([
                    str(xticks[i]) if i in xlabels else ""
                    for i in range(len(xticks))
                ])

            if height <= 15:

                ax.set_yticklabels([
                    str(value) for value in yticks
                ])

            else:

                # Show only 3 labels
                ylabels = np.linspace(
                    0,
                    len(yticks) - 1,
                    3
                ).round().astype(int)

                # Always show zero when present
                zero_index = np.where(yticks == 0)[0]

                if len(zero_index) > 0:

                    ylabels = np.unique(
                        np.append(
                            ylabels,
                            zero_index[0]
                        )
                    )

                ax.set_yticklabels([
                    str(yticks[i]) if i in ylabels else ""
                    for i in range(len(yticks))
                ])

            # Remove plot borders
            for spine in ax.spines.values():

                spine.set_visible(False)

        else:

            # Remove ticks and labels
            ax.set_xticks([])
            ax.set_yticks([])

            ax.set_xlabel("")
            ax.set_ylabel("")

            # Keep plot boundary
            for spine in ax.spines.values():

                spine.set_visible(True)
                spine.set_linewidth(0.8)

        ax.set_aspect("equal")

        plt.tight_layout(pad=0)

        plt.show()

    def plot_gradient_field(
        self,
        fixed_length=True,
        show_image=True,
        show_scale=True,
        show_center=True,
        color="red"
    ):
        """
        Plot the image gradient field as a vector field.

        Each arrow represents a gradient vector:

            ∇I = (Gx, Gy)

        Parameters
        ----------
        fixed_length : bool, default=True
            If True, normalize all vectors to the same length so that
            only their orientations are represented. If False, preserve
            the relative gradient magnitudes.

        show_image : bool, default=True
            If True, display the original matrix as the background
            of the gradient field.

        show_scale : bool, default=True
            If True, display the x and y axes, including tick marks
            and labels. If False, hide the ticks and labels while
            preserving the plot area.

        show_center : bool, default=True
            If True, display the analysis center.

        color : str, default="red"
            Color of the gradient vectors.
        """

        # Pixels where vectors will be displayed
        valid = self.mask.astype(bool)

        gx = self.gradient_dx
        gy = self.gradient_dy

        # Coordinate grid
        y, x = np.mgrid[
            0:self.rows,
            0:self.cols
        ]

        x = x + 0.5
        y = y + 0.5

        # Normalize vectors or preserve magnitudes
        if fixed_length:

            magnitude = np.sqrt(gx**2 + gy**2)

            # Avoid division by zero
            magnitude[magnitude == 0] = 1

            scale = 0.5

            u = (gx / magnitude) * scale
            v = (gy / magnitude) * scale

        else:

            max_gx = np.max(np.abs(gx))
            max_gy = np.max(np.abs(gy))

            factor = 1.0 / (
                2.0 * np.sqrt(
                    max_gx**2 +
                    max_gy**2
                )
            )

            u = gx * factor
            v = gy * factor

        # Bounding box of the mask
        rows, cols = np.where(valid)

        margin = 2

        ymin = max(rows.min() - margin, 0)
        ymax = min(rows.max() + margin + 1, self.rows)

        xmin = max(cols.min() - margin, 0)
        xmax = min(cols.max() + margin + 1, self.cols)

        # Figure
        fig, ax = plt.subplots(figsize=(5, 5))

        # Background image
        if show_image:

            ax.imshow(
                self.matrix[ymin:ymax, xmin:xmax],
                cmap="gray",
                origin="lower",
                extent=[
                    xmin,
                    xmax,
                    ymin,
                    ymax
                ]
            )

        # Gradient vectors
        ax.quiver(
            x[valid],
            y[valid],
            u[valid],
            v[valid],
            color=color,
            angles="xy",
            scale_units="xy",
            scale=1
        )

        # Analysis center
        if show_center:

            ax.scatter(
                self.cx + 0.5,
                self.cy + 0.5,
                marker="x",
                color="blue",
                s=50,
                linewidths=2
            )

        # Plot limits
        margin = 0.5

        ax.set_xlim(xmin - margin, xmax + margin)
        ax.set_ylim(ymin - margin, ymax + margin)

        # Minimal style
        if show_scale:

            ax.set_xlabel("x [pixel]")
            ax.set_ylabel("y [pixel]")

            # Last pixel in the displayed region
            xmax_pixel = xmax - 1
            ymax_pixel = ymax - 1

            # Number of pixels in the displayed region
            width = xmax_pixel - xmin + 1
            height = ymax_pixel - ymin + 1

            # Generate integer pixel coordinates
            if width <= 15:

                xticks = np.arange(
                    xmin,
                    xmax_pixel + 1
                )

            else:

                xticks = np.linspace(
                    xmin,
                    xmax_pixel,
                    15
                ).round().astype(int)

                xticks = np.unique(xticks)

            if height <= 15:

                yticks = np.arange(
                    ymin,
                    ymax_pixel + 1
                )

            else:

                yticks = np.linspace(
                    ymin,
                    ymax_pixel,
                    15
                ).round().astype(int)

                yticks = np.unique(yticks)

            # Place ticks at the center of each pixel
            ax.set_xticks(xticks + 0.5)
            ax.set_yticks(yticks + 0.5)

            # Show all labels for small images
            if width <= 15:

                ax.set_xticklabels([
                    str(value) for value in xticks
                ])

            else:

                # Show only 3 labels
                xlabels = np.linspace(
                    0,
                    len(xticks) - 1,
                    3
                ).round().astype(int)

                # Always show zero when present
                zero_index = np.where(xticks == 0)[0]

                if len(zero_index) > 0:

                    xlabels = np.unique(
                        np.append(
                            xlabels,
                            zero_index[0]
                        )
                    )

                ax.set_xticklabels([
                    str(xticks[i]) if i in xlabels else ""
                    for i in range(len(xticks))
                ])

            if height <= 15:

                ax.set_yticklabels([
                    str(value) for value in yticks
                ])

            else:

                # Show only 3 labels
                ylabels = np.linspace(
                    0,
                    len(yticks) - 1,
                    3
                ).round().astype(int)

                # Always show zero when present
                zero_index = np.where(yticks == 0)[0]

                if len(zero_index) > 0:

                    ylabels = np.unique(
                        np.append(
                            ylabels,
                            zero_index[0]
                        )
                    )

                ax.set_yticklabels([
                    str(yticks[i]) if i in ylabels else ""
                    for i in range(len(yticks))
                ])

            # Remove plot borders
            for spine in ax.spines.values():
                spine.set_visible(False)

        else:

            # Remove ticks and labels
            ax.set_xticks([])
            ax.set_yticks([])

            ax.set_xlabel("")
            ax.set_ylabel("")

            # Keep the boundary of the image/plot
            for spine in ax.spines.values():

                spine.set_visible(True)
                spine.set_linewidth(0.8)

        ax.set_aspect("equal")

        plt.tight_layout(pad=0)

        plt.show()

    def plot_asymmetric_gradient_field(
        self,
        fixed_length=True,
        show_image=True,
        show_scale=True,
        show_center=True,
        color="red"
    ):
        """
        Plot the asymmetric gradient field obtained after removing
        symmetric gradient contributions.

        Parameters
        ----------
        fixed_length : bool, default=True
            If True, normalize all vectors to the same length so that
            only their orientations are represented. If False, preserve
            the relative gradient magnitudes.

        show_image : bool, default=True
            If True, display the original matrix as the background
            of the gradient field.

        show_scale : bool, default=True
            If True, display the x and y axes, including tick marks
            and labels. If False, hide the ticks and labels while
            preserving the plot area.

        show_center : bool, default=True
            If True, display the analysis center used to identify
            symmetric gradient contributions.

        color : str, default="red"
            Color of the asymmetric gradient vectors.
        """

        gx = self.gradient_asymmetric_dx
        gy = self.gradient_asymmetric_dy

        valid = (
            self.mask.astype(bool)
            & ((gx != 0) | (gy != 0))
        )

        has_vectors = np.any(valid)

        # Coordinate grid
        y, x = np.mgrid[
            0:self.rows,
            0:self.cols
        ]

        x = x + 0.5
        y = y + 0.5

        # Determine plotting region
        if max(self.rows, self.cols) > 50 and has_vectors:

            rows, cols = np.where(valid)

            margin = 2

            ymin = max(rows.min() - margin, 0)
            ymax = min(rows.max() + margin + 1, self.rows)

            xmin = max(cols.min() - margin, 0)
            xmax = min(cols.max() + margin + 1, self.cols)

        else:

            ymin = 0
            ymax = self.rows

            xmin = 0
            xmax = self.cols

        # Normalize vectors if requested
        if has_vectors:

            if fixed_length:

                magnitude = np.sqrt(gx**2 + gy**2)

                # Avoid division by zero
                magnitude[magnitude == 0] = 1

                scale = 0.5

                u = (gx / magnitude) * scale
                v = (gy / magnitude) * scale

            else:

                max_gx = np.max(np.abs(gx))
                max_gy = np.max(np.abs(gy))

                factor = 1.0 / (
                    2.0 * np.sqrt(
                        max_gx**2 +
                        max_gy**2
                    )
                )

                u = gx * factor
                v = gy * factor

        else:

            print("No asymmetric gradient vectors remaining.")

            return

        # Figure
        fig, ax = plt.subplots(figsize=(5, 5))

        # Background image
        if show_image:

            ax.imshow(
                self.matrix[ymin:ymax, xmin:xmax],
                cmap="gray",
                origin="lower",
                extent=[
                    xmin,
                    xmax,
                    ymin,
                    ymax
                ]
            )

        # Asymmetric gradient vectors
        ax.quiver(
            x[valid],
            y[valid],
            u[valid],
            v[valid],
            color=color,
            angles="xy",
            scale_units="xy",
            scale=1
        )

        # Analysis center
        if show_center:

            ax.scatter(
                self.cx + 0.5,
                self.cy + 0.5,
                marker="x",
                color="blue",
                s=50,
                linewidths=2,
                zorder=4
            )

        # Plot limits
        margin = 0.5

        ax.set_xlim(
            xmin - margin,
            xmax + margin
        )

        ax.set_ylim(
            ymin - margin,
            ymax + margin
        )

        # Scale and ticks
        if show_scale:

            ax.set_xlabel("x [pixel]")
            ax.set_ylabel("y [pixel]")

            # Last pixel in the displayed region
            xmax_pixel = xmax - 1
            ymax_pixel = ymax - 1

            # Number of pixels in the displayed region
            width = xmax_pixel - xmin + 1
            height = ymax_pixel - ymin + 1

            # Generate integer pixel coordinates
            if width <= 15:

                xticks = np.arange(
                    xmin,
                    xmax_pixel + 1
                )

            else:

                xticks = np.linspace(
                    xmin,
                    xmax_pixel,
                    15
                ).round().astype(int)

                xticks = np.unique(xticks)

            if height <= 15:

                yticks = np.arange(
                    ymin,
                    ymax_pixel + 1
                )

            else:

                yticks = np.linspace(
                    ymin,
                    ymax_pixel,
                    15
                ).round().astype(int)

                yticks = np.unique(yticks)

            # Place ticks at the center of each pixel
            ax.set_xticks(xticks + 0.5)
            ax.set_yticks(yticks + 0.5)

            # Show all labels for small images
            if width <= 15:

                ax.set_xticklabels([
                    str(value)
                    for value in xticks
                ])

            else:

                # Show only 3 labels
                xlabels = np.linspace(
                    0,
                    len(xticks) - 1,
                    3
                ).round().astype(int)

                # Always show zero when present
                zero_index = np.where(
                    xticks == 0
                )[0]

                if len(zero_index) > 0:

                    xlabels = np.unique(
                        np.append(
                            xlabels,
                            zero_index[0]
                        )
                    )

                ax.set_xticklabels([
                    str(xticks[i])
                    if i in xlabels
                    else ""
                    for i in range(len(xticks))
                ])

            if height <= 15:

                ax.set_yticklabels([
                    str(value)
                    for value in yticks
                ])

            else:

                # Show only 3 labels
                ylabels = np.linspace(
                    0,
                    len(yticks) - 1,
                    3
                ).round().astype(int)

                # Always show zero when present
                zero_index = np.where(
                    yticks == 0
                )[0]

                if len(zero_index) > 0:

                    ylabels = np.unique(
                        np.append(
                            ylabels,
                            zero_index[0]
                        )
                    )

                ax.set_yticklabels([
                    str(yticks[i])
                    if i in ylabels
                    else ""
                    for i in range(len(yticks))
                ])

            # Remove plot borders
            for spine in ax.spines.values():
                spine.set_visible(False)

        else:

            # Remove ticks and labels
            ax.set_xticks([])
            ax.set_yticks([])

            ax.set_xlabel("")
            ax.set_ylabel("")

            # Keep the plot boundary
            for spine in ax.spines.values():

                spine.set_visible(True)
                spine.set_linewidth(0.8)

        ax.set_aspect("equal")

        plt.tight_layout(pad=0)

        plt.show()