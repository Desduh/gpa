"""Plotting methods of the GPA class (gradient lattice, asymmetric lattice and
Delaunay triangulation), in a journal style."""
import numpy as np
import matplotlib.pyplot as plt


class GPAPlotting:
    """
    Plotting methods shared by :class:`gpa.GPA`. They read the state left by
    ``GPA.evaluate()``; this class is not meant to be used on its own.
    """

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
        """Input matrix as a greyscale background."""
        xmin, xmax, ymin, ymax = region
        im = ax.imshow(
            self.matrix[ymin:ymax, xmin:xmax],
            cmap="gray",
            origin="lower",
            extent=[xmin, xmax, ymin, ymax],
            alpha=0.85,
            zorder=0,
        )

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
        Plot the asymmetric gradient lattice and its Delaunay triangulation.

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

    def plot_gradient_lattice(
        self,
        fixed_length=True,
        show_image=True,
        show_scale=True,
        show_center=True,
        color="red",
        title=None
    ):
        """
        Plot the image gradient lattice as a vector lattice.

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
            of the gradient lattice.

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
                f"Gradient lattice ({int(valid.sum())} vectors)",
                title,
            )
            self._style_axes(ax, region, show_scale)
            plt.show()

    def plot_asymmetric_gradient_lattice(
        self,
        fixed_length=True,
        show_image=True,
        show_scale=True,
        show_center=True,
        color="red",
        title=None
    ):
        """
        Plot the asymmetric gradient lattice obtained after removing
        symmetric gradient contributions.

        Parameters
        ----------
        fixed_length : bool, default=True
            If True, normalize all vectors to the same length so that
            only their orientations are represented. If False, preserve
            the relative gradient magnitudes.

        show_image : bool, default=True
            If True, display the original matrix as the background
            of the gradient lattice.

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
                f"Asymmetric gradient lattice ($V_A$ = {int(valid.sum())} "
                f"of $V$ = {self.totalVet})",
                title,
            )
            self._style_axes(ax, region, show_scale)
            plt.show()
