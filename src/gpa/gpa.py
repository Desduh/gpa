import warnings
import numpy as np
from math import atan2, sqrt, pi
from scipy.spatial import Delaunay
from scipy import ndimage as ndi
import matplotlib.pyplot as plt
from numpy.typing import NDArray


class GPAWarning(UserWarning):
    """Warning issued by the GPA class."""


def _format_gpa_warning(message, category, filename, lineno, line=None):
    if issubclass(category, GPAWarning):
        return f"WARNING: {message} [gpa]\n"
    return _format_gpa_warning._original(
        message, category, filename, lineno, line
    )


# Install the formatter only once (safe with importlib.reload).
if not getattr(warnings.formatwarning, "_is_gpa_formatter", False):
    _format_gpa_warning._original = warnings.formatwarning
    _format_gpa_warning._is_gpa_formatter = True
    warnings.formatwarning = _format_gpa_warning


def _warn(message, tag=None, stacklevel=3):
    """
    Issue a GPAWarning. ``tag`` (e.g. the moment or the parameter name)
    is shown in brackets before the message. ``stacklevel`` points the
    warning at the user's call, so filters work per call site.
    """
    if tag:
        message = f"[{tag}] {message}"
    warnings.warn(GPAWarning(message), stacklevel=stacklevel)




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
        magnitude_threshold=0,
        magnitude_tolerance=0,
        angle_tolerance=15,
        # radial_distance_tolerance=0.5,
        symmetric_position_tolerance=1,
        mask=None,
        moments=["G1", "G2", "G3", "G4"],
        # symmetry_method="greedy",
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
        magnitude_threshold : float, default 0
            Minimum gradient magnitude, as a fraction (0 to 1) of the maximum
            gradient magnitude inside the mask: a vector is analysed only if
            ``|grad| / max|grad| > magnitude_threshold``.

        magnitude_tolerance : float, default 0
            Maximum difference between the magnitudes of two gradient vectors
            for them to be considered symmetric, as a fraction of the maximum
            gradient magnitude.

        angle_tolerance : float, default 15
            Angular tolerance, in degrees, for considering two gradient
            vectors approximately opposite.

        symmetric_position_tolerance : float, default 1
            Tolerance, in pixels along each axis, around the mirrored
            position ``2c - p`` where a symmetric partner is searched.

        mask : numpy.ndarray or None, default None
            Binary mask defining the valid image region. If ``None``, the
            entire image is considered.

        moments : str, list or tuple of str, or None, default all
            GPA moments to compute: ``"G1"``, ``"G2"``, ``"G3"`` and/or
            ``"G4"``. If ``None``, all four are computed.

        noise_sigma : float, numpy.ndarray or None, default None
            Standard deviation of the noise of the input matrix, in the same
            units as the matrix. Either:

            - a single value (for images, the background rms). A vector is
              analysed only if

                  |grad| > noise_threshold * noise_sigma / sqrt(2),

              where ``noise_sigma / sqrt(2)`` is the standard deviation of
              each gradient component that white noise produces with central
              differences; or

            - a 2D array with the shape of the matrix, one standard deviation
              per pixel (the "sigma image" or weight map, as in statmorph;
              a map in variance or inverse variance must be converted
              first). The noise of each gradient component is propagated
              through the finite-difference stencil,

                  sigma_gx(x)^2 = (sigma(x+1)^2 + sigma(x-1)^2) / 4

              (one-sided differences at the borders), and a vector is
              analysed only if
              ``|grad| > noise_threshold * sqrt((sigma_gx^2 + sigma_gy^2)/2)``.
              For a constant map this equals the single-value rule inside
              the image. Each vector is judged by the noise at its own
              position. Pixels with a non-finite or non-positive sigma are
              treated as bad pixels.

            The per-pixel threshold is stored in ``self.gradient_noise``.

        noise_threshold : float or None, default None
            Number of noise standard deviations used with ``noise_sigma``
            (``None`` means 3). Ignored, with a warning, without
            ``noise_sigma``.

        Bad pixels
        ----------
        Non-finite pixels (NaN, inf) of the matrix, and pixels with a
        non-finite or non-positive value in a ``noise_sigma`` map, are
        treated as bad. A bad pixel spoils the central differences of its
        four neighbours, so the bad pixel and those neighbours are removed
        from the analysis. They are not replaced by any value: they are
        masked, together with their mirrored positions 2c - p, so that the
        vectors there are not counted as asymmetric for lack of a partner
        (``self.mask`` is updated; the mask you passed is kept in
        ``self.user_mask``). The bad pixels are stored in
        ``self.bad_pixels``, the pixels whose differences use them in
        ``self.bad_pixel_footprint``, and all the pixels removed (with the
        mirrored ones) in ``self.bad_pixel_excluded``.

        Returns
        -------
        dict
            The computed GPA moments, keyed by name. When G4 is requested,
            it also holds ``"G4_complex"``, the complex entropy whose
            modulus is G4.

        Raises
        ------
        ValueError
            If a parameter has an invalid value, if the mask shape does not
            match the input matrix, or if an invalid moment is requested.
        TypeError
            If ``moments`` is not a string, list, tuple, or ``None``.

        Warns
        -----
        GPAWarning
            For parameter values that may distort the results, and when a
            moment is undefined (NaN is returned).
        """

        if moments is None:
            moments = ["G1", "G2", "G3", "G4"]

        # noise_sigma: a single value or a per-pixel map (sigma image).
        noise_map = None
        if noise_sigma is not None:
            if np.ndim(noise_sigma) == 0:
                noise_sigma = float(noise_sigma)
                if not np.isfinite(noise_sigma) or noise_sigma <= 0:
                    raise ValueError(
                        "noise_sigma must be a finite positive number."
                    )
            else:
                noise_map = np.asarray(noise_sigma, dtype=np.float64)
                if noise_map.shape != self.matrix.shape:
                    raise ValueError(
                        "A noise_sigma map must have the same shape as the "
                        "input matrix."
                    )
                usable = np.isfinite(noise_map) & (noise_map > 0)
                if not np.any(usable):
                    raise ValueError(
                        "The noise_sigma map has no finite positive value."
                    )
            if noise_threshold is None:
                noise_threshold = 3.0
            if noise_threshold < 0:
                raise ValueError(
                    "noise_threshold must be non-negative."
                )
            elif noise_threshold > 5:
                _warn(
                    "noise_threshold is greater than 5. This may remove "
                    "faint gradient vectors of the structure, not only noise, "
                    "and affect the GPA results.",
                    tag="noise_threshold",
                    stacklevel=3
                )
            elif noise_threshold > 3:
                _warn(
                    f"noise_threshold = {noise_threshold:g} is above 3. Pure "
                    "noise is already rare at 3 standard deviations (about "
                    "1% of the vectors pass), so higher values mainly "
                    "remove faint gradient vectors of the object itself "
                    "(outskirts, arms, tidal features), which can change "
                    "the GPA moments.",
                    tag="noise_threshold",
                    stacklevel=3
                )

        elif noise_threshold is not None:
            _warn(
                "noise_threshold has no effect without noise_sigma.",
                tag="noise_threshold",
                stacklevel=3
            )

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

        # if radial_distance_tolerance < 0:
        #     raise ValueError(
        #         "radial_distance_tolerance must be non-negative."
        #     )

        if symmetric_position_tolerance < 0:
            raise ValueError(
                "symmetric_position_tolerance must be non-negative."
            )

        if magnitude_threshold > 0.15:
            _warn(
                "magnitude_threshold is greater than 0.15. "
                "This may remove a large number of gradient vectors "
                "and affect the GPA results.",
                tag="magnitude_threshold",
                stacklevel=3
            )

        # if radial_distance_tolerance > 5:
        #     _warn(
        #         "radial_distance_tolerance is greater than 5. "
        #         "Large values may significantly increase computational "
        #         "cost and affect the GPA results.",
        #         tag="radial_distance_tolerance",
        #         stacklevel=3
        #     )

        if symmetric_position_tolerance > min(self.matrix.shape) / 2:
            _warn(
                "symmetric_position_tolerance is large relative to "
                "the matrix size. This may affect the definition of "
                "the symmetry center.",
                tag="symmetric_position_tolerance",
                stacklevel=3
            )

        if angle_tolerance > 180:
            _warn(
                "angle_tolerance is greater than 180 degrees. "
                "This may cause a large number of gradient vectors "
                "to be considered approximately opposite.",
                tag="angle_tolerance",
                stacklevel=3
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

        # if symmetry_method not in ("greedy", "best"):
        #     raise ValueError(
        #         "symmetry_method must be 'greedy' or 'best'."
        #     )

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

        # Bad pixels (non-finite values of the matrix or of the noise map)
        # and the pixels whose central differences use them.
        self.user_mask = self.mask.copy()
        self.bad_pixels = self._find_bad_pixels(noise_map)
        self.bad_pixel_footprint = ndi.binary_dilation(
            self.bad_pixels,
            structure=ndi.generate_binary_structure(2, 1),
        )
        self.n_bad_pixels = int(self.bad_pixels.sum())
        # The removed pixels are not replaced by any value: they are masked.
        # Their mirrored positions (2c - p) are masked too, otherwise the
        # vectors there would lose their partners and be counted as
        # asymmetric only because of the bad pixels.
        self.bad_pixel_excluded = self._with_mirror(self.bad_pixel_footprint)
        self.mask = np.where(
            self.bad_pixel_excluded, 0.0, self.mask
        ).astype(np.float32)

        if self.n_bad_pixels > 0 and not np.any(self.mask != 0):
            _warn(
                "Every pixel inside the mask is a bad pixel or a neighbour "
                "of one; there is nothing to analyse.",
                tag="bad_pixels",
                stacklevel=3
            )

        # Compute the image gradient field, as well as the
        # corresponding magnitudes and orientations.
        self._setGradients()

        # Vectors that pass the magnitude threshold(s); used by both
        # symmetry methods and by the final count.
        self.noise_sigma = noise_map if noise_map is not None else noise_sigma
        self.above_threshold = self._above_threshold(
            magnitude_threshold, noise_sigma, noise_threshold, noise_map
        )
        self.settings = {
            "magnitude_threshold": magnitude_threshold,
            "noise_sigma": (
                f"per-pixel map {noise_map.shape}"
                if noise_map is not None else noise_sigma
            ),
            "noise_threshold": (
                noise_threshold if noise_sigma is not None else None
            ),
            "n_bad_pixels": self.n_bad_pixels,
            "magnitude_tolerance": magnitude_tolerance,
            "angle_tolerance": angle_tolerance,
            # "radial_distance_tolerance": radial_distance_tolerance,
            "symmetric_position_tolerance": symmetric_position_tolerance,
            # "symmetry_method": symmetry_method,
            "center": (self.cx, self.cy),
        }

        # Update the image dimensions
        # self.cols = len(self.matrix[0])
        # self.rows = len(self.matrix)

        # Compute the radial distance map:
        #
        # r = sqrt((x - cx)² + (y - cy)²)
        #
        # Each pixel is assigned its integer radial distance
        # from the analysis center.
        # yy, xx = np.indices((self.rows, self.cols))
        # radial_distance_map = np.floor(
        #     np.sqrt((xx - self.cx)**2 + (yy - self.cy)**2)
        # ).astype(np.int32)

        # Retrieve the unique radial distances present in the image
        # unique_radii = np.unique(radial_distance_map).astype(np.int32)

        # Remove radially symmetric gradient vectors,
        # producing the asymmetric gradient field.
        # if symmetry_method == "best":
        self._update_asymmetric_mat(
            magnitude_tolerance,
            angle_tolerance,
            symmetric_position_tolerance
        )
        # else:
        #     self._update_asymmetric_mat_radial(
        #         unique_radii,
        #         radial_distance_map,
        #         magnitude_threshold,
        #         magnitude_tolerance,
        #         angle_tolerance,
        #         radial_distance_tolerance,
        #         symmetric_position_tolerance
        #     )

        # Compute the requested GPA moments
        results = {}

        for moment in moments:
            results[moment] = available_moments[moment]()

        # G4 is returned both as a real number (modulus, "G4") and as the
        # complex entropy before the modulus ("G4_complex").
        if "G4" in results:
            results["G4_complex"] = self.G4_complex

        # self.radial_distance_map = radial_distance_map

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
        #
        # Non-finite pixels are set to 0 only for the finite differences,
        # so that NaN does not spread; the pixels they affect are already
        # excluded by the mask (see evaluate).
        matrix = self.matrix
        if not np.all(np.isfinite(matrix)):
            matrix = np.where(np.isfinite(matrix), matrix, 0.0).astype(np.float32)
        self.gy, self.gx = self.gradient(matrix)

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



    # def _update_asymmetric_mat_radial(
    #     self,
    #     unique_radii,
    #     radial_distance_map,
    #     magnitude_threshold,
    #     magnitude_tolerance,
    #     angle_tolerance,
    #     radial_distance_tolerance,
    #     symmetric_position_tolerance
    # ):
    #     """
    #     Remove radially symmetric contributions from the gradient field.

    #     Starting from the gradient field

    #     ∇I(x, y) = (Gx, Gy),

    #     the gradient magnitude and orientation are defined as

    #     |∇I| = sqrt(Gx² + Gy²)

    #     θ = atan2(Gy, Gx).

    #     The algorithm groups pixels according to their radial distance from
    #     the analysis center and compares gradient vectors within each group.

    #     Gradient vectors whose magnitude is below the specified relative
    #     threshold are first removed. The remaining vectors are then tested
    #     for radial symmetry.

    #     Parameters
    #     ----------
    #     unique_radii : array-like
    #         Unique radial distances used to group pixels.

    #     radial_distance_map : array-like
    #         Map containing the radial distance of each pixel from the
    #         analysis center.

    #     magnitude_threshold : float
    #         Minimum gradient magnitude threshold, expressed as a fraction
    #         of the maximum gradient magnitude.

    #     magnitude_tolerance : float
    #         Tolerance for the difference between the magnitudes of two
    #         gradient vectors, expressed as a fraction of the maximum
    #         gradient magnitude.

    #     angle_tolerance : float
    #         Angular tolerance, in degrees, for considering two vectors
    #         approximately opposite.

    #     radial_distance_tolerance : float
    #         Tolerance, in pixels, for grouping pixels with similar radial
    #         distances.

    #     symmetric_position_tolerance : float
    #         Tolerance, in pixels, for considering two pixels approximately
    #         symmetric with respect to the analysis center.
    #     """

    #     # Convert the arrays to the same data types used by the
    #     # original Cython implementation.

    #     mask = np.asarray(self.mask, dtype=np.float32)

    #     angle_tolerance = max(
    #         angle_tolerance,
    #         1,
    #     )

    #     unique_radii = np.asarray(
    #         unique_radii,
    #         dtype=np.int32
    #     )

    #     radial_distance_map = np.asarray(
    #         radial_distance_map,
    #         dtype=np.int32
    #     )

    #     # Convert the tolerance values to float32.

    #     angle_tolerance = np.float32(
    #         np.deg2rad(angle_tolerance)
    #     )

    #     radial_distance_tolerance = np.float32(
    #         radial_distance_tolerance
    #     )

    #     symmetric_position_tolerance = np.float32(
    #         symmetric_position_tolerance
    #     )

    #     # Points removed specifically because of radial symmetry.

    #     removedP = []

    #     # Local references.

    #     gx = self.gradient_asymmetric_dx
    #     gy = self.gradient_asymmetric_dy
    #     mods = self.mods
    #     phases = self.phases
    #     max_grad = self.maxGrad
    #     above = self.above_threshold

    #     # Flat image (no gradient anywhere): nothing to analyse.
    #     # Avoids 0/0 = NaN in the magnitude normalization below.
    #     if not np.isfinite(max_grad) or max_grad <= 0:
    #         self.removedP = np.empty((0, 2), dtype=np.int32)
    #         self.nremovedP = np.empty((0, 2), dtype=np.int32)
    #         self.totalVet = 0
    #         self.totalAssimetric = 0
    #         return

    #     # Pre-compute the coordinates of every pixel.

    #     yy, xx = np.indices(
    #         radial_distance_map.shape,
    #         dtype=np.int32
    #     )

    #     flat_x = xx.ravel()
    #     flat_y = yy.ravel()
    #     flat_radii = radial_distance_map.ravel()

    #     # Sort radial distances ONCE.

    #     order = np.argsort(flat_radii)
    #     sorted_radii = flat_radii[order]

    #     # Process each radial distance.

    #     for radius in unique_radii:

    #         left = np.searchsorted(
    #             sorted_radii,
    #             radius - radial_distance_tolerance,
    #             side="left"
    #         )

    #         right = np.searchsorted(
    #             sorted_radii,
    #             radius + radial_distance_tolerance,
    #             side="right"
    #         )

    #         indices = order[left:right]

    #         x = flat_x[indices]
    #         y = flat_y[indices]

    #         lx = len(x)

    #         if lx < 2:
    #             continue

    #         # Create coordinate lookup only for this radial group.

    #         coordinate_to_index = {
    #             (int(x[k]), int(y[k])): k
    #             for k in range(lx)
    #         }

    #         for i in range(lx):

    #             px = x[i]
    #             py = y[i]

    #             if mask[py, px] == 0:
    #                 continue

    #             if (
    #                 gx[py, px] == 0.0
    #                 and
    #                 gy[py, px] == 0.0
    #             ):
    #                 continue

    #             # Remove vectors below the magnitude threshold.

    #             if not above[py, px]:

    #                 gx[py, px] = np.float32(0.0)
    #                 gy[py, px] = np.float32(0.0)

    #                 continue

    #             target_x = 2.0 * self.cx - px
    #             target_y = 2.0 * self.cy - py

    #             candidate_indices = []

    #             x_min = int(
    #                 np.ceil(
    #                     target_x - symmetric_position_tolerance
    #                 )
    #             )

    #             x_max = int(
    #                 np.floor(
    #                     target_x + symmetric_position_tolerance
    #                 )
    #             )

    #             y_min = int(
    #                 np.ceil(
    #                     target_y - symmetric_position_tolerance
    #                 )
    #             )

    #             y_max = int(
    #                 np.floor(
    #                     target_y + symmetric_position_tolerance
    #                 )
    #             )

    #             for candidate_y in range(
    #                 y_min,
    #                 y_max + 1
    #             ):

    #                 for candidate_x in range(
    #                     x_min,
    #                     x_max + 1
    #                 ):

    #                     k = coordinate_to_index.get(
    #                         (candidate_x, candidate_y)
    #                     )

    #                     if k is not None and k > i:
    #                         candidate_indices.append(k)

    #             # Preserve original candidate order.

    #             candidate_indices.sort()

    #             for j in candidate_indices:

    #                 px2 = x[j]
    #                 py2 = y[j]

    #                 if mask[py2, px2] == 0:
    #                     continue

    #                 if (
    #                     gx[py2, px2] == 0.0
    #                     and
    #                     gy[py2, px2] == 0.0
    #                 ):
    #                     continue

    #                 # Only compare vectors that are also above
    #                 # the magnitude threshold.

    #                 if not above[py2, px2]:
    #                     continue

    #                 if (
    #                     abs(
    #                         mods[py, px]
    #                         - mods[py2, px2]
    #                     )
    #                     <= magnitude_tolerance * max_grad
    #                 ):

    #                     angle_opposite = (
    #                         abs(
    #                             self._angleDifference(
    #                                 phases[py, px],
    #                                 phases[py2, px2]
    #                             )
    #                             - np.pi
    #                         )
    #                         <= angle_tolerance
    #                     )

    #                     if angle_opposite:

    #                         # Store the vectors removed specifically
    #                         # because of radial symmetry.

    #                         removedP.append(
    #                             [py, px]
    #                         )

    #                         removedP.append(
    #                             [py2, px2]
    #                         )

    #                         gx[py, px] = np.float32(0.0)
    #                         gy[py, px] = np.float32(0.0)

    #                         gx[py2, px2] = np.float32(0.0)
    #                         gy[py2, px2] = np.float32(0.0)

    #                         break

    #     # Store the points removed by radial symmetry.

    #     if len(removedP) > 0:

    #         self.removedP = np.array(
    #             removedP,
    #             dtype=np.int32
    #         )

    #     else:

    #         self.removedP = np.empty(
    #             (0, 2),
    #             dtype=np.int32
    #         )

    #     # Reset the vector counters.

    #     self.totalVet = 0
    #     self.totalAssimetric = 0

    #     nremovedP = []

    #     # Count vectors according to their final classification.

    #     for j in range(self.rows):

    #         for i in range(self.cols):

    #             if mask[j, i] == 0:
    #                 continue

    #             # Ignore vectors below the magnitude threshold.

    #             if not above[j, i]:
    #                 continue

    #             self.totalVet += 1

    #             # Vector remains after radial-symmetry removal.

    #             if (
    #                 gy[j, i] != 0.0
    #                 or
    #                 gx[j, i] != 0.0
    #             ):

    #                 nremovedP.append(
    #                     [j, i]
    #                 )

    #                 self.totalAssimetric += 1

    #     # Store the remaining asymmetric points.

    #     if len(nremovedP) > 0:

    #         self.nremovedP = np.array(
    #             nremovedP,
    #             dtype=np.int32
    #         )

    #     else:

    #         self.nremovedP = np.empty(
    #             (0, 2),
    #             dtype=np.int32
    #         )



    def _update_asymmetric_mat(
        self,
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
                         noise_threshold, noise_map=None):
        """
        Boolean map of the vectors that pass the magnitude threshold
        (fraction of the maximum) and, if ``noise_sigma`` is given, the
        noise threshold: a single value, or a per-pixel map (``noise_map``).
        """
        mods = self.mods
        max_grad = self.maxGrad
        self.gradient_noise = None
        if not np.isfinite(max_grad) or max_grad <= 0:
            return np.zeros(mods.shape, dtype=bool)
        # Same float32 operation as the original element-wise test,
        # so the default is bit-for-bit identical.
        above = (mods / max_grad) > magnitude_threshold
        if noise_map is not None:
            # Each vector is judged by the noise at its own position: a
            # structure can be significant on one side of the galaxy and
            # not at the opposite position.
            self.gradient_noise = self._gradient_noise(noise_map)
            with np.errstate(invalid="ignore"):
                above &= mods > noise_threshold * self.gradient_noise
        elif noise_sigma is not None:
            sigma_grad = np.float32(noise_sigma / np.sqrt(2.0))
            above &= mods > np.float32(noise_threshold) * sigma_grad
            self.gradient_noise = np.full(mods.shape, sigma_grad)
        return above

    def _mirror_index(self):
        """
        Nearest pixel to the mirrored position 2c - p of every pixel p, and
        whether it lies inside the image.
        """
        yy, xx = np.indices((self.rows, self.cols))
        mx = np.rint(2.0 * self.cx - xx).astype(np.int64)
        my = np.rint(2.0 * self.cy - yy).astype(np.int64)
        inside = (mx >= 0) & (mx < self.cols) & (my >= 0) & (my < self.rows)
        return my, mx, inside

    def _with_mirror(self, region):
        """
        ``region`` plus its mirror image about the analysis center: a pixel
        is included if it, or the pixel nearest to 2c - p, is in ``region``.
        """
        region = np.asarray(region, dtype=bool)
        my, mx, inside = self._mirror_index()
        mirrored = np.zeros_like(region)
        mirrored[inside] = region[my[inside], mx[inside]]
        return region | mirrored

    @staticmethod
    def _gradient_noise(sigma):
        """
        Standard deviation of one gradient component, propagated from a
        per-pixel noise map through the stencil of ``GPA.gradient``
        (``np.gradient``, edge_order=1):

            interior:  var(gx) = (sigma(x+1)^2 + sigma(x-1)^2) / 4
            borders:   var(gx) =  sigma(x+1)^2 + sigma(x)^2   (one-sided)

        and the same along y. Returns sqrt((var(gx) + var(gy)) / 2), the
        rms of the two components, which equals sigma / sqrt(2) inside an
        image of constant noise. NaN where the stencil uses a bad value.
        """
        var = np.asarray(sigma, dtype=np.float64) ** 2
        var = np.where(np.isfinite(var) & (var > 0), var, np.nan)

        def component(v, axis):
            v = np.moveaxis(v, axis, -1)
            out = np.empty_like(v)
            out[..., 1:-1] = (v[..., 2:] + v[..., :-2]) / 4.0
            out[..., 0] = v[..., 1] + v[..., 0]
            out[..., -1] = v[..., -1] + v[..., -2]
            return np.moveaxis(out, -1, axis)

        var_gx = component(var, axis=1)
        var_gy = component(var, axis=0)
        return np.sqrt((var_gx + var_gy) / 2.0)

    def _find_bad_pixels(self, noise_map=None):
        """
        Boolean map of bad pixels: non-finite values of the matrix and, when
        a ``noise_sigma`` map is given, pixels where it is non-finite or not
        positive.
        """
        bad = ~np.isfinite(np.asarray(self.matrix, dtype=np.float64))
        if noise_map is not None:
            bad |= ~(np.isfinite(noise_map) & (noise_map > 0))
        return bad

    @staticmethod
    def estimate_noise_sigma(image, region=None, order=2):
        """
        Robust estimate of the white-noise standard deviation of an image,
        from the median absolute deviation (MAD) of finite differences
        along rows and columns:

            order=1: d = I[i+1] - I[i]                sigma = 1.4826 MAD(d) / sqrt(2)
            order=2: d = I[i-1] - 2 I[i] + I[i+1]     sigma = 1.4826 MAD(d) / sqrt(6)

        ``order=2`` also cancels locally linear variations of the field
        (e.g. the profile of a galaxy), so it can be used on the whole
        image; ``order=1`` needs a region without structure.

        Parameters
        ----------
        image : numpy.ndarray
            Two-dimensional image.
        region : numpy.ndarray of bool or None
            Pixels to use; every pixel of a difference must be inside.
        order : {1, 2}
            Order of the finite differences.

        Returns
        -------
        float
            The estimated standard deviation (NaN if there is no data).
        """
        m = np.asarray(image, dtype=np.float64)
        ok = np.isfinite(m)
        if region is not None:
            ok &= np.asarray(region, dtype=bool)
        if order == 1:
            d = np.concatenate([
                (m[:, 1:] - m[:, :-1])[ok[:, 1:] & ok[:, :-1]],
                (m[1:, :] - m[:-1, :])[ok[1:, :] & ok[:-1, :]],
            ])
            scale = np.sqrt(2.0)
        elif order == 2:
            d = np.concatenate([
                (m[:, 2:] - 2 * m[:, 1:-1] + m[:, :-2])[ok[:, 2:] & ok[:, 1:-1] & ok[:, :-2]],
                (m[2:, :] - 2 * m[1:-1, :] + m[:-2, :])[ok[2:, :] & ok[1:-1, :] & ok[:-2, :]],
            ])
            scale = np.sqrt(6.0)
        else:
            raise ValueError("order must be 1 or 2")
        if d.size == 0:
            return float("nan")
        mad = np.median(np.abs(d - np.median(d)))
        return float(1.4826 * mad / scale)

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

            G2 = (VA / V) · (2 - D)

        where

            VA = number of remaining asymmetric gradient vectors,
            V  = total number of valid gradient vectors, and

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
            _warn(
                "No valid gradient vectors above the magnitude threshold(s) "
                "inside the mask; G2 is undefined and NaN is returned.",
                tag="G2",
                stacklevel=4
            )
            self.phaseDiversity = 0.0
            return float("nan")

        # Compute the vectorial diversity:
        #
        # D = |Σvi| / Σ|vi|
        self.phaseDiversity = self._vectorialVariety()

        # Compute the second GPA moment:
        #
        # G2 = (VA / V) · (2 - D)
        G2 = (
            float(self.totalAssimetric) / float(self.totalVet)
        ) * (2.0 - self.phaseDiversity)

        return float(G2)

    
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
            _warn(
                "No valid gradient vectors above the magnitude threshold(s) "
                "inside the mask; G3 is undefined and NaN is returned.",
                tag="G3",
                stacklevel=4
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
            _warn(
                "No valid gradient vectors above the magnitude threshold(s) "
                "inside the mask; G4 is undefined and NaN is returned.",
                tag="G4",
                stacklevel=4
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
            _warn(
                "The asymmetric gradient vectors cancel out (|Σ z_i| ≈ 0); "
                "G4 is undefined and NaN is returned.",
                tag="G4",
                stacklevel=4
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

        if self.totalAssimetric < 1:
            return 0.0

        # Same sums as the original loop, vectorized (float64 accumulation).
        rows = self.nremovedP[:, 0]
        cols = self.nremovedP[:, 1]

        gx = self.gradient_asymmetric_dx[rows, cols].astype(np.float64)
        gy = self.gradient_asymmetric_dy[rows, cols].astype(np.float64)

        sum_x = gx.sum()
        sum_y = gy.sum()
        sum_magnitude = np.sqrt(gx**2 + gy**2).sum()

        if sum_magnitude <= 0.0:
            return 0.0

        vectorial_diversity = (
            np.sqrt(sum_x**2 + sum_y**2)
            / sum_magnitude
        )

        return float(vectorial_diversity)




    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------
    #
    # All plots follow a journal (Nature-like) style: one-column width
    # (89 mm), sans-serif type at 7-8 pt, thin frame and outward ticks.
    # The style is applied only inside each plot (matplotlib.rc_context),
    # so it does not change other figures. To use the same style in your
    # own figures:
    #
    #     plt.rcParams.update(GPA.STYLE)

    STYLE = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.default": "regular",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "axes.titlelocation": "left",
        "axes.titleweight": "regular",
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.linewidth": 0.5,
        "axes.edgecolor": "black",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "lines.linewidth": 0.75,
        "figure.dpi": 200,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "image.interpolation": "nearest",
    }

    # One journal column: 89 mm.
    _FIG_WIDTH = 3.5

    # Analysis-center marker: Okabe-Ito blue, safe for colour-blind readers.
    _CENTER_COLOR = "#0072B2"

    def _plot_region(self, crop_to, always_crop=False):
        """
        Pixel region shown by a plot: the bounding box of ``crop_to`` plus
        a 2-pixel margin, or the whole matrix. Returns (xmin, xmax, ymin,
        ymax) in pixel-edge coordinates.
        """
        crop = np.any(crop_to) and (
            always_crop or max(self.rows, self.cols) > 50
        )
        if not crop:
            return 0, self.cols, 0, self.rows

        rows, cols = np.where(crop_to)
        margin = 2
        return (
            max(cols.min() - margin, 0),
            min(cols.max() + margin + 1, self.cols),
            max(rows.min() - margin, 0),
            min(rows.max() + margin + 1, self.rows),
        )

    def _new_figure(self, region):
        """Figure one journal column wide, with the aspect of the region."""
        xmin, xmax, ymin, ymax = region
        aspect = (ymax - ymin) / max(xmax - xmin, 1)
        height = float(np.clip(self._FIG_WIDTH * aspect, 1.5, 4.5))
        return plt.subplots(
            figsize=(self._FIG_WIDTH, height), layout="constrained"
        )

    def _draw_image(self, ax, region, show_scale):
        """Input matrix as a greyscale background, with a slim colour bar."""
        xmin, xmax, ymin, ymax = region
        im = ax.imshow(
            self.matrix[ymin:ymax, xmin:xmax],
            cmap="gray",
            origin="lower",
            extent=[xmin, xmax, ymin, ymax],
            alpha=0.85,
            zorder=0,
        )
        # if show_scale:
        #     # Colour bar with exactly the height of the image
        #     cax = ax.inset_axes([1.03, 0.0, 0.04, 1.0])
        #     cbar = ax.figure.colorbar(im, cax=cax)
        #     cbar.set_label("Intensity, I(x, y)")
        #     cbar.outline.set_linewidth(0.5)
        #     cbar.ax.tick_params(width=0.5, length=2)

    def _vector_components(self, gx, gy, fixed_length):
        """
        Arrow components in pixel units: unit length 0.7 when
        ``fixed_length`` is True, otherwise proportional to the gradient
        magnitude, the longest arrow being 0.9 pixel.
        """
        if fixed_length:
            magnitude = np.sqrt(gx**2 + gy**2)
            magnitude = np.where(magnitude == 0, 1, magnitude)
            return 0.7 * gx / magnitude, 0.7 * gy / magnitude

        longest = np.max(np.sqrt(gx**2 + gy**2))
        factor = 0.9 / longest if longest > 0 else 0.0
        return gx * factor, gy * factor

    @staticmethod
    def _draw_arrows(ax, x, y, u, v, color, pivot="middle", span=10):
        """
        Thin arrows whose width scales with the pixel size; ``span`` is the
        number of pixels shown along the longer side, so that arrows stay
        visible in large images.
        """
        ax.quiver(
            x, y, u, v,
            color=color,
            angles="xy",
            scale_units="xy",
            scale=1,
            units="xy",
            width=max(0.07, 0.004 * span),
            headwidth=3.5,
            headlength=4,
            headaxislength=3.5,
            pivot=pivot,
            linewidth=0,
            zorder=2,
        )

    def _draw_center(self, ax):
        """Analysis center: a cross with a white halo."""
        import matplotlib.patheffects as pe

        ax.plot(
            self.cx + 0.5,
            self.cy + 0.5,
            marker="+",
            markersize=7,
            markeredgewidth=1.2,
            color=self._CENTER_COLOR,
            linestyle="none",
            zorder=5,
            path_effects=[pe.withStroke(linewidth=2.4, foreground="white")],
        )

    @staticmethod
    def _pixel_ticks(lo, hi, nbins=5):
        """At most ``nbins`` integer ticks between pixel indices lo and hi."""
        from matplotlib.ticker import MaxNLocator

        ticks = MaxNLocator(nbins=nbins, integer=True).tick_values(lo, hi)
        return [int(t) for t in ticks if lo <= t <= hi]

    def _style_axes(self, ax, region, show_scale):
        """Limits, equal aspect, frame and pixel ticks (at pixel centres)."""
        xmin, xmax, ymin, ymax = region
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal")

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.5)

        if show_scale:
            xt = self._pixel_ticks(xmin, xmax - 1)
            yt = self._pixel_ticks(ymin, ymax - 1)
            ax.set_xticks([t + 0.5 for t in xt])
            ax.set_xticklabels([str(t) for t in xt])
            ax.set_yticks([t + 0.5 for t in yt])
            ax.set_yticklabels([str(t) for t in yt])
            ax.set_xlabel("x (pixel)")
            ax.set_ylabel("y (pixel)")
        else:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel("")
            ax.set_ylabel("")

    @staticmethod
    def _set_title(ax, default, title):
        """
        Title above the plot: ``default`` when ``title`` is None, the given
        text when it is a string, and no title when it is False or "".
        """
        text = default if title is None else title
        if text:
            ax.set_title(text, loc="center", pad=4)

    def plot_delaunay_triangulation(
        self,
        show_image=True,
        show_scale=True,
        show_center=True,
        line_color="red",
        title=None
    ):
        """
        Plot the asymmetric gradient field and its Delaunay triangulation.

        The triangulation is constructed from the positions of the
        remaining asymmetric gradient vectors (the tip of each arrow, as
        used by G1).

        Parameters
        ----------
        show_image : bool, default=True
            If True, display the original matrix as the background.

        show_scale : bool, default=True
            If True, display the x and y axes, including tick marks
            and labels. If False, hide them while preserving the plot
            area.

        show_center : bool, default=True
            If True, display the analysis center.

        line_color : str, default="red"
            Color of the Delaunay triangulation lines.

        title : str, None or False, default=None
            Title above the plot. ``None`` shows a default description
            with the number of vectors; a string replaces it; ``False``
            or ``""`` shows no title.
        """

        gx = self.gradient_asymmetric_dx
        gy = self.gradient_asymmetric_dy

        valid = (
            self.mask.astype(bool)
            & ((gx != 0) | (gy != 0))
        )

        if not np.any(valid):
            print("No asymmetric gradient vectors remaining.")
            return

        # Not enough points for Delaunay triangulation
        if not hasattr(self, "vvx") or len(self.vvx) < 3:
            print(
                "Not enough asymmetric gradient vectors "
                "for Delaunay triangulation."
            )
            return

        region = self._plot_region(valid)

        # Arrows go from each pixel centre to its triangulation vertex,
        # (vvx, vvy), in the same order as G1 builds them.
        naozero = np.flatnonzero(
            ((gx != 0) | (gy != 0)) & (self.mask != 0)
        )
        tri_rows, tri_cols = np.unravel_index(naozero, gx.shape)

        with plt.rc_context(self.STYLE):
            fig, ax = self._new_figure(region)

            if show_image:
                self._draw_image(ax, region, show_scale)

            # Triangulation edges and vertices
            ax.triplot(
                self.vvx + 0.5,
                self.vvy + 0.5,
                self.triangles.simplices,
                color=line_color,
                linewidth=0.4,
                alpha=0.8,
                zorder=1,
            )
            ax.plot(
                self.vvx + 0.5,
                self.vvy + 0.5,
                linestyle="none",
                marker="o",
                markersize=1.6,
                markeredgewidth=0,
                color=line_color,
                zorder=3,
            )

            # Asymmetric gradient vectors, drawn from the pixel centre
            self._draw_arrows(
                ax, tri_cols + 0.5, tri_rows + 0.5,
                self.vvx - tri_cols, self.vvy - tri_rows,
                color=line_color, pivot="tail",
                span=max(region[1] - region[0], region[3] - region[2]),
            )

            if show_center:
                self._draw_center(ax)

            self._set_title(
                ax,
                f"Delaunay triangulation ($V_A$ = {len(self.vvx)}, "
                f"{int(self.n_edges)} edges)",
                title,
            )
            self._style_axes(ax, region, show_scale)
            plt.show()

    def plot_gradient_field(
        self,
        fixed_length=True,
        show_image=True,
        show_scale=True,
        show_center=True,
        color="red",
        title=None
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
            and labels. If False, hide them while preserving the plot
            area.

        show_center : bool, default=True
            If True, display the analysis center.

        color : str, default="red"
            Color of the gradient vectors.

        title : str, None or False, default=None
            Title above the plot. ``None`` shows a default description
            with the number of vectors; a string replaces it; ``False``
            or ``""`` shows no title.
        """

        # Pixels where vectors will be displayed
        valid = self.mask.astype(bool)

        gx = self.gradient_dx
        gy = self.gradient_dy

        y, x = np.mgrid[0:self.rows, 0:self.cols]
        x = x + 0.5
        y = y + 0.5

        u, v = self._vector_components(gx, gy, fixed_length)

        # Bounding box of the mask
        region = self._plot_region(valid, always_crop=True)

        with plt.rc_context(self.STYLE):
            fig, ax = self._new_figure(region)

            if show_image:
                self._draw_image(ax, region, show_scale)

            self._draw_arrows(
                ax, x[valid], y[valid], u[valid], v[valid], color,
                span=max(region[1] - region[0], region[3] - region[2]),
            )

            if show_center:
                self._draw_center(ax)

            self._set_title(
                ax,
                f"Gradient field ({int(valid.sum())} vectors)",
                title,
            )
            self._style_axes(ax, region, show_scale)
            plt.show()

    def plot_asymmetric_gradient_field(
        self,
        fixed_length=True,
        show_image=True,
        show_scale=True,
        show_center=True,
        color="red",
        title=None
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
            and labels. If False, hide them while preserving the plot
            area.

        show_center : bool, default=True
            If True, display the analysis center used to identify
            symmetric gradient contributions.

        color : str, default="red"
            Color of the asymmetric gradient vectors.

        title : str, None or False, default=None
            Title above the plot. ``None`` shows a default description
            with the number of vectors; a string replaces it; ``False``
            or ``""`` shows no title.
        """

        gx = self.gradient_asymmetric_dx
        gy = self.gradient_asymmetric_dy

        valid = (
            self.mask.astype(bool)
            & ((gx != 0) | (gy != 0))
        )

        if not np.any(valid):
            print("No asymmetric gradient vectors remaining.")
            return

        y, x = np.mgrid[0:self.rows, 0:self.cols]
        x = x + 0.5
        y = y + 0.5

        u, v = self._vector_components(gx, gy, fixed_length)

        region = self._plot_region(valid)

        with plt.rc_context(self.STYLE):
            fig, ax = self._new_figure(region)

            if show_image:
                self._draw_image(ax, region, show_scale)

            self._draw_arrows(
                ax, x[valid], y[valid], u[valid], v[valid], color,
                span=max(region[1] - region[0], region[3] - region[2]),
            )

            if show_center:
                self._draw_center(ax)

            self._set_title(
                ax,
                f"Asymmetric gradient field ($V_A$ = {int(valid.sum())} "
                f"of $V$ = {self.totalVet})",
                title,
            )
            self._style_axes(ax, region, show_scale)
            plt.show()