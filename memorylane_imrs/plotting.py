"""Data panels: each function draws one result into a given axes (it does not know the page layout).

ROI analyses: brain maps (cortical surface + subcortex), network bars, one ROI vs. its null distribution.
ImRs analyses: one outcome per memory condition, either before vs. after ImRs (session panel: ratings, positivity
index) or once (category panel: identity index).

All ROI arrays are in atlas order (`memorylane_imrs.atlas`). Brain maps show the 100 cortical ROIs on the fsaverage5
inflated surface (Schaefer-100 7-network annotation) and the 7 subcortical ROIs with `subcortex_visualization`
(aseg, medial view, values mirrored to both hemispheres).

The page layout of the paper figures (size, positions in mm, schematics, letters) is in `memorylane_imrs.figures`;
the shared look (fonts, colours, small helpers such as `half_violin`) in `memorylane_imrs.figures.style`.

Used by: the analysis notebooks (`3_analysis/2a_*` to `6b_*`) and `memorylane_imrs.figures.imrs`.
"""

import io

import matplotlib as mpl
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nibabel.freesurfer.io import read_annot
from nilearn import datasets, plotting
from scipy.stats import sem

from memorylane_imrs import atlas
from memorylane_imrs.figures.style import (LW, NEG, POS, RESC, beeswarm, bracket, ci95, glyph_center, half_violin,
                                           stars)

# --- Rendering helpers ---

def _fig_to_array(fig, dpi=200):
    """Render a figure to an RGBA array (transparent background)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, transparent=True, bbox_inches="tight")
    buf.seek(0)
    return mpimg.imread(buf)


def _crop_to_alpha(img):
    """Crop an RGBA array to its non-transparent content."""
    rows = np.where(img[..., 3].max(axis=1) > 0)[0]
    cols = np.where(img[..., 3].max(axis=0) > 0)[0]
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def _masked(values, mask):
    """Values with ROIs outside `mask` set to NaN; returns (cortical, subcortical)."""
    masked = np.where(np.asarray(mask, dtype=bool), np.asarray(values, dtype=float), np.nan)
    return masked[:atlas.N_CORTICAL], masked[atlas.N_CORTICAL:]


def _surface_data(cortical):
    """Per-vertex values of both hemispheres (fsaverage5) from the 100 cortical values."""
    annot = atlas.fetch_surface_annot()
    lh_labels, _, _ = read_annot(annot["lh"])
    rh_labels, _, _ = read_annot(annot["rh"])
    # annotation label 0 = medial wall -> NaN
    lh_data = np.concatenate(([np.nan], cortical[:50]))[lh_labels]
    rh_data = np.concatenate(([np.nan], cortical[50:]))[rh_labels]
    return {"left": lh_data, "right": rh_data}, datasets.fetch_surf_fsaverage()


def _plot_surface_view(ax, fsaverage, data, view, hemi, cmap, vmin, vmax):
    """One inflated-surface view of one hemisphere, on the sulcal depth map."""
    plotting.plot_surf_stat_map(
        fsaverage.infl_left if hemi == "left" else fsaverage.infl_right, data[hemi],
        hemi=hemi, view=view, colorbar=False,
        bg_map=fsaverage.sulc_left if hemi == "left" else fsaverage.sulc_right,
        cmap=cmap, axes=ax, vmin=vmin, vmax=vmax, bg_on_data=True, darkness=0.5,
    )


def _subcortex_image(subcortical, cmap, vmin, vmax, na_fill, dpi=200):
    """Cropped RGBA image of the 7 subcortical values (medial view, both hemispheres)."""
    from subcortex_visualization.plotting import plot_subcortical_data

    # long format expected by subcortex_visualization; masked (NaN) regions are drawn in na_fill
    rows = [{"region": name.lower(), "Hemisphere": hemi, "value": float(value)}
            for name, value in zip(atlas.SUBCORTICAL_NAMES, subcortical) if np.isfinite(value)
            for hemi in ("L", "R")]
    fig = plot_subcortical_data(
        subcortex_data=pd.DataFrame(rows, columns=["region", "Hemisphere", "value"]),
        atlas="aseg_subcortex", value_column="value", hemisphere="both", views=["medial"],
        cmap=cmap, vmin=vmin, vmax=vmax, midpoint=None, NA_fill=na_fill,
        line_color="black", line_thickness=2.5, show_legend=False, show_figure=False,
    )
    img = _crop_to_alpha(_fig_to_array(fig, dpi=dpi))
    plt.close(fig)
    return img


# --- Brain maps ---

def brain_map_images(values, mask, vmin, vmax, cmap="viridis", na_fill="#e4e4e4", dpi=600):
    """Separate images of the four surface views and the subcortex, for composing a figure panel.

    Parameters
    ----------
    values : array-like, shape (107,)
        One value per ROI, atlas order.
    mask : array-like of bool, shape (107,)
        ROIs to show (e.g. q < 0.05); the others are drawn in grey (`na_fill`, subcortex) or left as background
        (cortex).
    vmin, vmax : float
        Colour scale.
    cmap : str
    na_fill : str
        Colour of the masked subcortical regions.
    dpi : int
        Resolution of the rendered images.

    Returns
    -------
    dict
        'lh_lateral', 'lh_medial', 'rh_lateral', 'rh_medial', 'subcortex' -> RGBA arrays cropped to their content.
    """
    cortical, subcortical = _masked(values, mask)
    data, fsaverage = _surface_data(cortical)

    images = {}
    for hemi in ("left", "right"):
        for view in ("lateral", "medial"):
            fig = plt.figure(figsize=(4, 3))
            ax = fig.add_axes([0, 0, 1, 1], projection="3d")
            _plot_surface_view(ax, fsaverage, data, view, hemi, cmap, vmin, vmax)
            images[f"{hemi[0]}h_{view}"] = _crop_to_alpha(_fig_to_array(fig, dpi=dpi))
            plt.close(fig)
    images["subcortex"] = _subcortex_image(subcortical, cmap, vmin, vmax, na_fill, dpi=dpi)
    return images


# --- Network summary ---

def _darken(color, factor=0.8):
    r, g, b = mpl.colors.to_rgb(color)
    return (r * factor, g * factor, b * factor)


def plot_network_bars(ax, values, q, alpha=0.05, point_size=5.0, point_lw=0.35, filled_tint=0.25, seed=0):
    """Mean (± SEM across ROIs) of the cortical ROIs per Yeo network, with one dot per ROI.

    Dots are jittered within the bar; significant ROIs (q < alpha) are filled with a light tint of the network
    colour, the others open.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    values : array-like, shape (107,) or (100,)
        One value per ROI, atlas order (only the 100 cortical ROIs are used).
    q : array-like, same shape as `values`
        FDR-corrected p-value per ROI.
    alpha : float
    point_size, point_lw : float
        Dot area (pt^2) and edge width.
    filled_tint : float
        Fraction of white mixed into the network colour of the filled dots.
    seed : int
        Seed of the jitter.

    Returns
    -------
    dict
        {network: (mean, sem, n_significant, n_rois)}.
    """
    values = np.asarray(values, dtype=float)[:atlas.N_CORTICAL]
    q = np.asarray(q, dtype=float)[:atlas.N_CORTICAL]
    roi_networks = atlas.cortical_networks()
    colors = atlas.NETWORK_COLORS

    means, sems = [], []
    for net in atlas.NETWORKS:
        valid = values[(roi_networks == net) & np.isfinite(values)]
        means.append(valid.mean() if valid.size else np.nan)
        sems.append(sem(valid) if valid.size > 1 else 0.0)

    x = np.arange(len(atlas.NETWORKS))
    ax.bar(x, means, width=0.62, color=colors, edgecolor=[_darken(c) for c in colors], linewidth=0.3, zorder=1)
    ax.errorbar(x, means, yerr=sems, fmt="none", ecolor="black", elinewidth=0.6, capsize=1.0, capthick=0.6,
                zorder=4)

    # one dot per ROI: filled = significant, open = not significant
    summary = {}
    rng = np.random.default_rng(seed)
    for i, net in enumerate(atlas.NETWORKS):
        sel = roi_networks == net
        sig = q[sel] < alpha
        summary[net] = (means[i], sems[i], int(sig.sum()), int(sel.sum()))
        y, dark = values[sel], _darken(colors[i])
        jitter = rng.uniform(-0.18, 0.18, sel.sum())
        tint = tuple(1 - (1 - ch) * (1 - filled_tint) for ch in mpl.colors.to_rgb(colors[i]))
        ax.scatter(i + jitter[sig], y[sig], s=point_size, color=tint, edgecolors=dark, linewidths=point_lw,
                   zorder=3)
        ax.scatter(i + jitter[~sig], y[~sig], s=point_size, facecolors="white", edgecolors=dark,
                   linewidths=point_lw, zorder=3)

    ax.set_xticks(x)
    ax.set_xlim(-0.6, len(atlas.NETWORKS) - 0.4)
    ax.set_xticklabels(atlas.NETWORKS, rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax.grid(False)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    return summary


# --- One ROI: participants vs. group-level null ---

def plot_subjects_vs_null(ax, observed_r, null_dist, q, title=None, seed=0):
    """Participant correlations in one ROI next to the group-level null distribution of the mean.

    Participants: jittered dots, a left-facing half-violin, and the mean ± 95% CI. Null: a right-facing
    half-violin (KDE of a fixed-seed subsample of 200,000 draws) with a white line at its mean. A bracket between
    the two shows the significance stars of `q`.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    observed_r : array-like, shape (n_participants,)
    null_dist : array-like
        Group-level null distribution (`memorylane_imrs.permutation.group_null`).
    q : float
        FDR-corrected p-value of the ROI.
    title : str, optional
    seed : int
        Seed of the jitter and the KDE subsample.

    Returns
    -------
    matplotlib.axes.Axes
    """
    color, null_color, null_w = "#136DC7", "black", 0.3
    observed_r = np.asarray(observed_r, dtype=float)
    null_dist = np.asarray(null_dist, dtype=float)
    rng = np.random.default_rng(seed)
    null_kde = rng.choice(null_dist, size=min(200_000, null_dist.size), replace=False)
    lo, hi = min(observed_r.min(), null_dist.min()), max(observed_r.max(), null_dist.max())
    lim = (lo - 0.2 * (hi - lo), hi + 0.2 * (hi - lo))      # room for the KDE tails

    # participants
    jitter = rng.uniform(-0.08, 0.08, observed_r.size)
    ax.scatter(jitter, observed_r, s=7, color=color, edgecolors="white", linewidths=0.3, zorder=3)
    half_violin(ax, observed_r, -0.26, -1, color, lim)
    ax.errorbar(0.17, observed_r.mean(), yerr=ci95(observed_r), fmt="o", ms=3.2, color="black",
                mfc=color, mec="black", mew=0.5, elinewidth=0.8, capsize=0, zorder=5)

    # null
    half_violin(ax, null_kde, 1.0, 1, null_color, (null_dist.min(), null_dist.max()), width=null_w, alpha=0.92)
    ax.plot([1.0, 1.0 + null_w], [null_dist.mean()] * 2, color="white", lw=0.6, zorder=4, solid_capstyle="butt")
    ax.axhline(0, color="0.75", lw=LW, zorder=0)

    # significance bracket between the participant mean and the null
    x_null = 1.0 + null_w / 2
    bracket(ax, stars(q), 0.17, x_null, lim[1] + 0.04 * (lim[1] - lim[0]), 0.03 * (lim[1] - lim[0]))

    ax.set_ylim(lim)
    ax.spines["left"].set_bounds(*lim)
    ax.set_xlim(-0.6, 1.5)
    ax.set_xticks([0, x_null])
    ax.set_xticklabels(["Subjects", "Null"])
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.1))
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    if title:
        ax.set_title(title, pad=10)
    return ax


# --- Two analyses: ROI effects against each other ---

def plot_roi_scatter(ax, x, y, xlabel, ylabel, point_size=12.0):
    """Group-mean effect per ROI in two analyses, coloured by Yeo network (subcortex grey), with a least-squares line.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    x, y : array-like, shape (107,)
        One value per ROI (atlas order) in each analysis.
    xlabel, ylabel : str
    point_size : float
        Dot area (pt^2).

    Returns
    -------
    list
        Legend handles (one per network, then 'Subcortex').
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    networks = np.concatenate([atlas.cortical_networks(), ["Subcortex"] * len(atlas.SUBCORTICAL_NAMES)])
    colors = dict(zip(atlas.NETWORKS, atlas.NETWORK_COLORS)) | {"Subcortex": (0.6, 0.6, 0.6)}
    handles = []
    for net, color in colors.items():
        sel = networks == net
        handles.append(ax.scatter(x[sel], y[sel], s=point_size, color=color, edgecolor=_darken(color, 0.7),
                                  linewidth=0.4, zorder=3, label=net))
    slope, intercept = np.polyfit(x, y, 1)
    ax.plot([x.min(), x.max()], [slope * x.min() + intercept, slope * x.max() + intercept], color="black",
            lw=0.8, zorder=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    return handles

# --- ImRs: one outcome per memory condition ---

CONDITIONS = ["positive", "negative_nonrescripted", "negative_rescripted"]
COND_LABELS = {"positive": "Positive", "negative_nonrescripted": "Negative (non-rescripted)",
               "negative_rescripted": "Negative (rescripted)"}
COLORS = {"positive": POS, "negative_nonrescripted": NEG, "negative_rescripted": RESC}

# geometry of the condition panels (data units unless stated)
SESSION_X = {1: 0.0, 2: 1.0}
SIDE = {1: -1, 2: 1}                        # distributions face outward, participants and means inward
XLIM_SESSION = (-0.55, 1.55)
VIOLIN_GAP, VIOLIN_W = 0.06, 0.38
LANE_START, LANE_STEP = 0.11, 0.13          # inward lanes per condition, k = 0 closest to the session tick
XLIM_CATEGORY = (-0.45, 2.6)
SWARM_DX_MM, SWARM_BINS = 0.35, 40          # dot spacing within a swarm row (mm); rows = y-range / SWARM_BINS
DOT_S, MEAN_MS = 2.5, 3.6
STAR_FS, STAR_UP_MM = 11, 1.2               # interaction star: size, distance of its centre from the line (mm)


def _swarm_spacing(lim, xlim, ax_w_mm):
    """Beeswarm (dx, dy) in data units: dot spacing of SWARM_DX_MM, and SWARM_BINS rows over the y-range."""
    return SWARM_DX_MM * (xlim[1] - xlim[0]) / ax_w_mm, (lim[1] - lim[0]) / SWARM_BINS


def _mean_marker(ax, x, y, cond):
    """Group mean ± 95% CI in the condition colour."""
    ax.errorbar(x, y.mean(), yerr=ci95(y), fmt="o", ms=MEAN_MS, color="black", mfc=COLORS[cond], mec="black",
                mew=0.5, elinewidth=0.7, capsize=0, zorder=6)


def _y_axis(ax, lim, yticks):
    """y-range with a 3% margin; the left spine spans exactly `lim`."""
    pad = 0.03 * (lim[1] - lim[0])
    ax.set_ylim(lim[0] - pad, lim[1] + pad)
    ax.spines["left"].set_bounds(*lim)
    ax.set_yticks(yticks)


def plot_session_panel(ax, plot_df, metric, lim, yticks, ax_w_mm, zero_line=False, p_interaction=None):
    """One outcome in sessions 1 and 2 for the three conditions.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    plot_df : pandas.DataFrame
        One row per participant x session x condition; columns 'session', 'category' (see CONDITIONS), `metric`.
    metric : str
        Column to plot.
    lim : tuple of float
        Outcome range: violins are cut here and the left spine spans it (all values must lie within).
    yticks : list of float
    ax_w_mm : float
        Width of the axes in mm (for the beeswarm spacing).
    zero_line : bool
        Draw a light horizontal line at 0.
    p_interaction : float, optional
        p-value of the session x condition interaction (rescripted vs. non-rescripted); if < .05, stars are placed
        at the midpoint of the rescripted line, on the side away from the non-rescripted line.

    Returns
    -------
    dict
        {(condition, session): (x, group mean)}.
    """
    dx, dy = _swarm_spacing(lim, XLIM_SESSION, ax_w_mm)
    means = {}
    for sess in (1, 2):
        x0, side = SESSION_X[sess], SIDE[sess]
        for k, cond in enumerate(CONDITIONS):
            y = plot_df.loc[(plot_df["session"] == sess) & (plot_df["category"] == cond), metric].dropna().to_numpy()
            assert lim[0] <= y.min() and y.max() <= lim[1], (metric, cond, sess, y.min(), y.max())
            half_violin(ax, y, x0 + side * VIOLIN_GAP, side, COLORS[cond], lim, width=VIOLIN_W, alpha=0.16,
                        outline_lw=0.6)
            x = x0 - side * (LANE_START + k * LANE_STEP)
            ax.scatter(x + beeswarm(y, dy, dx), y, s=DOT_S, color=COLORS[cond], edgecolors="none", alpha=0.9,
                       zorder=3)
            _mean_marker(ax, x, y, cond)
            means[(cond, sess)] = (x, y.mean())
    for cond in CONDITIONS:
        (x1, y1), (x2, y2) = means[(cond, 1)], means[(cond, 2)]
        ax.plot([x1, x2], [y1, y2], color=COLORS[cond], lw=1.0, zorder=4)

    if zero_line:
        ax.axhline(0, color="0.85", lw=LW, zorder=0)
    _y_axis(ax, lim, yticks)
    ax.set_xlim(XLIM_SESSION)
    ax.set_xticks([SESSION_X[1], SESSION_X[2]])
    ax.set_xticklabels(["1", "2"])
    ax.set_xlabel("Session", labelpad=1)

    if p_interaction is not None and p_interaction < 0.05:
        (x1, y1), (x2, y2) = means[("negative_rescripted", 1)], means[("negative_rescripted", 2)]
        (_, v1), (_, v2) = means[("negative_nonrescripted", 1)], means[("negative_nonrescripted", 2)]
        side = 1 if (y1 + y2) >= (v1 + v2) else -1
        label = stars(p_interaction)
        dy_pt = side * STAR_UP_MM / 25.4 * 72 - glyph_center(label, STAR_FS)     # mm -> pt, centred on the glyph
        ax.annotate(label, ((x1 + x2) / 2, (y1 + y2) / 2), xytext=(0, dy_pt), textcoords="offset points",
                    ha="center", va="baseline", fontsize=STAR_FS, zorder=7)
    return means


def condition_legend_handles():
    """Legend entries of the three conditions (line + mean marker)."""
    return [mpl.lines.Line2D([], [], color=COLORS[c], lw=1.0, marker="o", ms=MEAN_MS, mfc=COLORS[c], mec="black",
                             mew=0.5, label=COND_LABELS[c]) for c in CONDITIONS]


def plot_category_panel(ax, values_by_condition, lim, yticks, ax_w_mm, tick_labels, p_bracket=None):
    """One outcome per condition (e.g. identity index): beeswarm, mean ± 95% CI and half-violin per condition.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    values_by_condition : dict
        {condition: participant values}.
    lim, yticks, ax_w_mm
        As in `plot_session_panel`.
    tick_labels : dict
        {condition: x tick label}.
    p_bracket : float, optional
        p-value of rescripted vs. non-rescripted; drawn as a bracket with stars between their means.

    Returns
    -------
    dict
        {condition: group mean}.
    """
    swarm_x, mean_x, violin_x, violin_w = -0.08, 0.17, 0.26, 0.24     # offsets from the condition tick
    dx, dy = _swarm_spacing(lim, XLIM_CATEGORY, ax_w_mm)
    means = {}
    for k, cond in enumerate(CONDITIONS):
        y = values_by_condition[cond]
        assert lim[0] <= y.min() and y.max() <= lim[1], (cond, y.min(), y.max())
        ax.scatter(k + swarm_x + beeswarm(y, dy, dx), y, s=DOT_S, color=COLORS[cond], edgecolors="none", alpha=0.9,
                   zorder=3)
        _mean_marker(ax, k + mean_x, y, cond)
        half_violin(ax, y, k + violin_x, 1, COLORS[cond], lim, width=violin_w, alpha=0.16, outline_lw=0.6)
        means[cond] = y.mean()
    ax.axhline(0, color="0.85", lw=LW, zorder=0)
    _y_axis(ax, lim, yticks)
    ax.set_xlim(XLIM_CATEGORY)
    ax.set_xticks(range(3))
    ax.set_xticklabels([tick_labels[c] for c in CONDITIONS])
    ax.tick_params(axis="x", length=0, pad=3)
    if p_bracket is not None:
        span = lim[1] - lim[0]
        bracket(ax, stars(p_bracket), 1 + mean_x, 2 + mean_x, lim[1] - 0.02 * span, 0.03 * span)
    return means
