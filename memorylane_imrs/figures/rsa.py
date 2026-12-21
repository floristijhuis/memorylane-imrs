"""Layout and schematic panels of the three full-width RSA-type figures (180 x 67.5 mm).

    Fig. RSAfilm / RSAam                          Fig. domain_transfer
    a  RSA schematic (draw_rsa_schematic)         a  template schematic (draw_template_schematic)
    b  brain maps (draw_brain_panel)              b  brain maps (draw_brain_panel)
    c  one ROI vs. null (plotting.plot_subjects_vs_null, in rsa_axes()[0])
    d  network bars (plotting.plot_network_bars, in rsa_axes()[1])
                                                  c  network bars (in domain_transfer_axis())

The data panels are drawn with `memorylane_imrs.plotting` into the axes returned here; `finalize_*` adds the
y-labels and panel letters and saves the figure. Supplementary brain-map figures (180 mm wide, one row per analysis:
four surface views, subcortex, colour bar) are built with `new_brain_rows_figure` and `draw_brain_row`.

Used by: `3_analysis/2a_*` to `4b_*` (main figures and supplementary brain maps), `6b_*` (supplementary brain maps).
"""

import matplotlib as mpl
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from memorylane_imrs.figures.style import (FS, FS_TITLE, LW, LW_AX, NEG, POS, RESC, ax_mm, new_figure,
                                           panel_letter, place_image, save_figure, size_mm, text_mm)

FIG_W, FIG_H = 180.0, 67.5      # mm
Y_TITLE = 63.5                  # common baseline of the panel titles (a title, b 'L'/'R', c title)
YLABEL_RHO = r"$\rho$"
YLABEL_CPI = r"$C_{\mathrm{PI}}$"


def _truncate(name, lo, hi):
    """Colormap `name` restricted to [lo, hi] (drops the near-white / near-black ends)."""
    return mpl.colors.LinearSegmentedColormap.from_list(
        f"{name}_{lo}_{hi}", mpl.colormaps[name](np.linspace(lo, hi, 256)))


# schematics: RDMs in blue and patterns in grey, so that viridis only encodes real results (panel b)
RDM_CMAP = _truncate("Blues", 0.2, 1.0)            # light = similar, dark = dissimilar
PATTERN_CMAP = _truncate("Greys", 0.15, 0.95)      # illustrative voxel values


def new_rsa_figure():
    """Empty 180 x 67.5 mm canvas."""
    return new_figure(FIG_W, FIG_H)


# --- Panel a: RSA schematic ---

def draw_rsa_schematic(fig, neural, labels, title, seed=3, rescripted=False, legend_x=26.5):
    """RSA schematic: single-trial patterns -> neural RDM <-> valence RDM (x 0-55 mm).

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    neural : numpy.ndarray, shape (n, n)
        Neural RDM (1 - Pearson r) of one example participant and ROI; rows: session 1 then session 2.
    labels : numpy.ndarray, shape (n,)
        Valence per row (0 = negative, 1 = positive); the valence RDM is derived from it.
    title : str
        Panel title, on the common title baseline.
    seed : int
        Seed of the illustrative voxel patterns.
    rescripted : bool
        Autobiographical memories: the second pattern of each session is drawn as a rescripted memory, crossed out
        (excluded from the RDMs), and the key lists the three memory types. `neural` and `labels` contain only the
        included trials.
    legend_x : float
        x (mm) of the valence key when `rescripted` (the longer labels need more room).

    Returns
    -------
    matplotlib.axes.Axes
    """
    x0_mm, y0_mm = 0.0, 0.5
    W, H = 55.0, Y_TITLE - y0_mm
    ax = ax_mm(fig, x0_mm, y0_mm, W, H)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    cmap, pattern_cmap = RDM_CMAP, PATTERN_CMAP
    labels = np.asarray(labels).astype(int)
    n = len(labels)
    m = n - 1
    lower = np.tril(np.ones((n, n), bool), k=-1)
    model = (labels[:, None] != labels[None, :]).astype(float)
    sess_split = n // 2                         # first trial of session 2

    def text(x, y, s, **kw):
        ax.text(x, y, s, color="black", fontsize=FS, **kw)

    def arrow(p0, p1, style="-|>"):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=4, lw=LW, color="black",
                                     shrinkA=0, shrinkB=0))

    def cells(rects, colors):
        ax.add_collection(PatchCollection(rects, facecolors=colors, edgecolors=colors, linewidths=0.12))

    def strip_runs(x, y, step, vals, horizontal, width):
        """Valence colour strip along an RDM edge, one rectangle per run of equal labels."""
        i = 0
        while i < len(vals):
            j = i
            while j + 1 < len(vals) and vals[j + 1] == vals[i]:
                j += 1
            length = (j - i + 1) * step
            col = POS if vals[i] else NEG
            if horizontal:
                ax.add_patch(Rectangle((x + i * step, y), length, width, lw=0, color=col))
            else:
                ax.add_patch(Rectangle((x, y - (j + 1) * step), width, length, lw=0, color=col))
            i = j + 1

    # --- RDMs (lower triangles) with valence strips and the session boundary ---
    T, S, G, YB = 22.0, 1.0, 0.35, 5.0          # RDM size, strip width, strip gap, RDM bottom (mm)
    c = T / m

    def rdm(x0, M, name):
        vals = M[lower]
        lo, hi = np.nanmin(vals), np.nanmax(vals)
        # one masked mesh without edges, rasterized: per-cell patches spill past the diagonal and show seams
        C = np.ma.masked_array(M[1:, :-1], ~np.tril(np.ones((m, m), bool)))
        ax.pcolormesh(x0 + c * np.arange(m + 1), YB + T - c * np.arange(m + 1), C, cmap=cmap, vmin=lo, vmax=hi,
                      shading="flat", edgecolors="none", linewidth=0, antialiased=False, rasterized=True)
        strip_runs(x0 - G - S, YB + T, c, labels[1:], False, S)
        strip_runs(x0, YB - G - S, c, labels[:-1], True, S)
        yb = YB + T - (sess_split - 1) * c
        xs = x0 + sess_split * c
        ax.plot([x0 - G - S, xs], [yb, yb], color="white", lw=0.8, solid_capstyle="butt")
        ax.plot([xs, xs], [YB - G - S, yb], color="white", lw=0.8, solid_capstyle="butt")
        text(x0 + T / 2, YB - G - S - 1.2, name, ha="center", va="top")
        return x0 + T / 2

    xl, xr = 1 + S + G, W - 1 - T
    cx_n = rdm(xl, neural, "Neural RDM")
    rdm(xr, model, "Valence RDM")
    yc = YB + T * 0.38
    arrow((xl + T + 1.0, yc), (xr - G - S - 1.0, yc), "<|-|>")
    text((xl + T + xr - G - S) / 2, yc + 0.9, r"$\rho$", ha="center", va="bottom")

    # --- single-trial patterns (illustrative columns; valence tags from `labels`) ---
    rng = np.random.default_rng(seed)
    n_vox, cw, ch = 18, 1.5, 15.0
    ytop = YB + T + 11.5 + ch
    ybot = ytop - ch
    R_TAG, Y_TAG = 0.55, ytop + 1.6
    step, gap = 2.3, 3.6                        # gap: room for the 'Session 1' / 'Session 2' labels
    group = [0, 1, None, 2]                     # None = vertical dots
    gw = step * (len(group) - 1) + cw
    x_start = cx_n - (2 * gw + gap) / 2
    per_sess = n // 2
    shown = [[0, 1, per_sess - 1], [per_sess, per_sess + 1, n - 1]]    # trial indices of the drawn patterns
    for s in range(2):
        gx = x_start + s * (gw + gap)
        k = 0
        for j, slot in enumerate(group):
            x = gx + j * step
            if slot is None:
                for dy in (-1.0, 0, 1.0):
                    ax.plot(x + cw / 2, ybot + ch / 2 + dy, "o", ms=0.7, color="black", mew=0)
                continue
            excluded = rescripted and slot == 1
            vh = ch / n_vox
            cells([Rectangle((x, ytop - (q + 1) * vh), cw, vh) for q in range(n_vox)],
                  [pattern_cmap(v) for v in rng.random(n_vox)])
            tag = RESC if excluded else (POS if labels[shown[s][k]] else NEG)
            ax.add_patch(Circle((x + cw / 2, Y_TAG), R_TAG, lw=0, color=tag))
            if excluded:
                for xa, xb in ((x - 0.25, x + cw + 0.25), (x + cw + 0.25, x - 0.25)):
                    ax.plot([xa, xb], [ybot - 0.25, ytop + 0.25], color="black", lw=LW, solid_capstyle="butt")
            k += 1
        yb = ybot - 0.9
        ax.plot([gx, gx, gx + gw, gx + gw], [yb + 0.5, yb, yb, yb + 0.5], color="black", lw=LW)
        text(gx + gw / 2, yb - 0.6, f"Session {s + 1}", ha="center", va="top")
    text(cx_n, Y_TAG + 1.7, "Recall activity patterns", ha="center", va="bottom")
    text(x_start - 1.5, ybot + ch / 2, "Voxels in parcel", ha="center", va="center", rotation=90)
    y_from = ybot - 4.3
    arrow((cx_n, y_from), (cx_n, YB + T + 0.8))
    text(cx_n + 0.8, (y_from + YB + T + 0.8) / 2, r"$1 - r$", ha="left", va="center")

    # --- valence key beside the patterns ---
    entries, lx = [(NEG, "Negative"), (POS, "Positive")], xr
    if rescripted:
        entries = [(NEG, "Negative (non-rescripted)"), (POS, "Positive"), (RESC, "Negative (rescripted)")]
        lx = legend_x
    for k, (col, name) in enumerate(entries):
        y = Y_TAG - k * 2.6
        ax.add_patch(Circle((lx + R_TAG, y), R_TAG, lw=0, color=col))
        ax.text(lx + 2 * R_TAG + 0.8, y, name, fontsize=FS, ha="left", va="center_baseline")

    # --- dissimilarity key right of the valence RDM (no numbers: RDMs are rescaled per matrix) ---
    kx, kw = x0_mm + W + 0.6, 1.2
    kax = ax_mm(fig, kx, y0_mm + YB, kw, T)
    kax.imshow(np.linspace(1, 0, 256)[:, None], cmap=cmap, aspect="auto", extent=(0, 1, 0, 1),
               interpolation="bilinear")
    kax.axis("off")
    for y, lab, ha in [(YB, "Similar", "left"), (YB + T, "Dissimilar", "right")]:
        text_mm(fig, kx + kw + 0.5, y0_mm + y, lab, fontsize=FS, rotation=90, rotation_mode="anchor", ha=ha, va="top")

    ax.text(W / 2, H, title, ha="center", va="baseline", fontsize=FS_TITLE)
    return ax


# --- Panel a: template schematic (Fig. domain_transfer) ---

def draw_template_schematic(fig, seed=4):
    """Valence-template schematic (x 3-55 mm): film-clip templates -> positivity index of each memory.

    Top: positive and negative film-clip trial patterns; their means are the templates. Bottom: memory i is
    correlated with both templates (r_i+, r_i-); PI_i = r_i+ - r_i-. Voxel patterns are illustrative.
    """
    x0, y0, W, H = 3.0, 1.0, 52.0, 64.5
    ax = ax_mm(fig, x0, y0, W, H)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    rng = np.random.default_rng(seed)
    greys = mpl.colormaps["Greys"]
    N_VOX, CW, CH, STEP = 14, 2.2, 12.0, 3.1
    FS_EQ = FS_TITLE + 1                        # PI formula, one step above the box headings

    def text(x, y, s, size=FS, **kw):
        ax.text(x, y, s, fontsize=size, color="black", **kw)

    def arrow(p0, p1, style="-|>"):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=4.5, lw=LW, color="black",
                                     shrinkA=0, shrinkB=0, zorder=4))

    def column(x, ytop, edge=None, lighten=1.0, z=2):
        vh = CH / N_VOX
        rects = [Rectangle((x, ytop - (q + 1) * vh), CW, vh) for q in range(N_VOX)]
        cols = [greys(0.1 + 0.8 * v) for v in rng.random(N_VOX)]
        if lighten < 1:
            cols = [tuple(1 - lighten * (1 - ch) for ch in c[:3]) for c in cols]
        ax.add_collection(PatchCollection(rects, facecolors=cols, edgecolors=cols, linewidths=0.12, zorder=z))
        if edge:
            ax.add_patch(Rectangle((x, ytop - CH), CW, CH, fill=False, ec=edge, lw=1.0, zorder=z + 1))

    def vdots(x, yc):
        for d in (-0.9, 0, 0.9):
            ax.plot(x, yc + d, "o", ms=0.7, color="black", mew=0)

    def box(y_lo, y_hi):
        ax.add_patch(FancyBboxPatch((0.3, y_lo), W - 0.6, y_hi - y_lo, boxstyle="round,pad=0,rounding_size=1.4",
                                    fc="#F2F2F2", ec="none", zorder=0))

    gw = 3 * STEP + CW
    X_P, X_N = 12.5, W - 12.5

    # --- film clip box: positive and negative trial patterns ---
    YB = 37.5
    box(YB, H - 0.3)
    text(W / 2, H - 1.7, "Film clip recall", size=FS_TITLE, ha="center", va="top")
    Y_TR = H - 11.0
    for cx, col, lab in ((X_P, POS, "Positive trials"), (X_N, NEG, "Negative trials")):
        g0 = cx - gw / 2
        text(cx, Y_TR + 3.3, lab, ha="center", va="baseline")
        for x in (g0, g0 + STEP, g0 + 3 * STEP):
            column(x, Y_TR)
            ax.add_patch(Circle((x + CW / 2, Y_TR + 1.6), 0.65, color=col, lw=0, zorder=3))
        vdots(g0 + 2 * STEP + CW / 2, Y_TR - CH / 2)

    # --- autobiographical box: templates and memory i ---
    y_hi = YB - 1.8
    box(0.3, y_hi)
    text(W / 2, y_hi - 1.4, "Autobiographical\nmemory recall", size=FS_TITLE, ha="center", va="top", linespacing=1.15)
    Y_T = 25.0
    for cx, col in ((X_P, POS), (X_N, NEG)):
        y_from = Y_TR - CH - 1.0
        arrow((cx, y_from), (cx, Y_T + 0.9))
        text(cx + 1.0, (y_from + YB) / 2 + 0.3, "mean", ha="left", va="center")
        column(cx - CW / 2, Y_T, edge=col)

    xm = W / 2 - CW / 2                         # memory i, in front of the other memories
    for k, a in ((2, 0.35), (1, 0.6)):
        column(xm + 0.8 * k, Y_T + 0.8 * k, lighten=a, z=1)
    column(xm, Y_T, edge="black", z=3)

    # labels under the three columns share one vertical centre
    two_line = 2 * FS * 1.1 * 25.4 / 72
    y_lab = Y_T - CH - 1.0 - two_line / 2
    text(X_P, y_lab, "Positive\ntemplate", ha="center", va="center", linespacing=1.1)
    text(X_N, y_lab, "Negative\ntemplate", ha="center", va="center", linespacing=1.1)
    text(W / 2, y_lab, "Memory $i$", ha="center", va="center")

    ym = Y_T - CH / 2
    for cx, lab, sgn in ((X_P, r"$r_i^{+}$", -1), (X_N, r"$r_i^{-}$", 1)):
        x_t = cx - sgn * (CW / 2 + 0.9)
        x_m = W / 2 + sgn * (CW / 2 + 0.9 + (1.8 if sgn > 0 else 0))
        arrow((x_m, ym), (x_t, ym), "<|-|>")
        text((x_t + x_m) / 2, ym + 0.8, lab, ha="center", va="bottom")
    text(W / 2, 2.6, r"$\mathrm{PI}_i = r_i^{+} - r_i^{-}$", size=FS_EQ, ha="center", va="baseline")
    return ax


# --- Panel b: brain maps ---

def draw_brain_panel(fig, images, vmin, vmax, ticks, cbar_title=YLABEL_RHO, cbar_title_pad=3):
    """Brain renders (x 64-136 mm): lateral and medial views of both hemispheres, the subcortex, a colour bar.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
    images : dict
        Output of `memorylane_imrs.plotting.brain_map_images` (rendered with the same vmin, vmax).
    vmin, vmax : float
        Colour scale of the renders (viridis).
    ticks : list of float
        Colour bar ticks.
    cbar_title, cbar_title_pad
        Label above the colour bar and its distance (pt).

    Returns
    -------
    matplotlib.colorbar.Colorbar
    """
    X0, CW, GAPX = 67.0, 25.5, 3.0              # columns: L at 67-92.5 mm, R at 95.5-121 mm
    ROWS = {"lateral": (42.5, 19.0), "medial": (20.5, 19.0)}   # (y, h)
    for row, (y, h) in ROWS.items():
        for k, hemi in enumerate(["lh", "rh"]):
            place_image(fig, images[f"{hemi}_{row}"], X0 + k * (CW + GAPX), y, CW, h)
        text_mm(fig, X0 - 3.0, y + h / 2, row.capitalize(), rotation=90, ha="center", va="center", fontsize=FS)
    for k, hemi in enumerate(["L", "R"]):
        text_mm(fig, X0 + k * (CW + GAPX) + CW / 2, Y_TITLE, hemi, ha="center", va="baseline", fontsize=FS)
    place_image(fig, images["subcortex"], X0, 1.5, 2 * CW + GAPX, 16.5)

    # colour bar, right of the surfaces
    cax = ax_mm(fig, 127.0, 28.0, 1.5, 26.0)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin, vmax), cmap="viridis"), cax=cax)
    cb.outline.set_linewidth(LW_AX)
    cb.ax.tick_params(width=LW_AX, length=2, labelsize=FS, pad=1.5)
    cb.set_ticks(ticks)
    cb.ax.set_title(cbar_title, fontsize=FS, pad=cbar_title_pad)

    _nonsig_swatch(fig, images, 127.0, 23.5)
    return cb


def _nonsig_swatch(fig, images, x, y, label="n.s."):
    """Swatch at (x, y) mm in the grey of the masked cortex (the sulcal background of the renders), with a label."""
    px = np.concatenate([images[k][images[k][..., 3] > 0.99][:, :3]
                         for k in ("lh_lateral", "rh_lateral", "lh_medial", "rh_medial")])
    nonsig_grey = mpl.colors.to_hex(np.median(px[np.ptp(px, axis=1) < 0.01], axis=0))
    sax = ax_mm(fig, x, y, 1.5, 1.5)
    sax.add_patch(Rectangle((0, 0), 1, 1, color=nonsig_grey, lw=0))
    sax.set_xlim(0, 1)
    sax.set_ylim(0, 1)
    sax.axis("off")
    text_mm(fig, x + 2.1, y + 0.75, label, ha="left", va="center", fontsize=FS)


# --- Axes of the data panels, and finishing ---

def rsa_axes(fig):
    """Axes of panel c (one ROI vs. null) and panel d (network bars) of Fig. RSAfilm / RSAam."""
    return ax_mm(fig, 152.0, 38.0, 25.0, 22.0), ax_mm(fig, 152.0, 11.0, 25.0, 20.5)


def domain_transfer_axis(fig):
    """Axes of panel c (network bars) of Fig. domain_transfer."""
    return ax_mm(fig, 148.0, 11.0, 30.0, 52.0)


def _upright_ylabel(ax, label, width_mm):
    """Horizontal y-label 9 mm left of the axis (same position in all RSA-type figures)."""
    ax.set_ylabel(label, rotation=0, ha="center", va="center")
    ax.yaxis.set_label_coords(-9.0 / width_mm, 0.5)


def finalize_rsa(fig, ax_c, ax_d, out_stem):
    """Fig. RSAfilm / RSAam: y-labels, panel c title on the title baseline, panel letters; save."""
    for ax in (ax_c, ax_d):
        _upright_ylabel(ax, YLABEL_RHO, 25.0)
    box = ax_c.get_position()
    ax_c.set_title(ax_c.get_title(), pad=0, y=1 + (Y_TITLE - box.y1 * FIG_H) / (box.height * FIG_H))
    for letter, x in [("a", 0.0), ("b", 59.0), ("c", 138.0)]:
        panel_letter(fig, letter, x, FIG_H - 0.5)
    panel_letter(fig, "d", 138.0, 34.5)
    save_figure(fig, out_stem)


def finalize_domain_transfer(fig, ax_c, out_stem):
    """Fig. domain_transfer: y-label, panel letters; save."""
    _upright_ylabel(ax_c, YLABEL_CPI, 30.0)
    for letter, x in [("a", 0.0), ("b", 59.0), ("c", 138.0)]:
        panel_letter(fig, letter, x, FIG_H - 0.5)
    save_figure(fig, out_stem)


# --- Supplementary brain-map figures ---

ROW_H = 52.0                    # mm per row
HEADER_H = 7.0                  # mm above the first row, for the figure title


def new_brain_rows_figure(n_rows, title):
    """180 mm wide canvas for `n_rows` rows of brain maps, with a title saying what the maps show
    (e.g. 'Film clip memories')."""
    fig = new_figure(FIG_W, HEADER_H + n_rows * ROW_H + 1.0)
    text_mm(fig, 88.0, size_mm(fig)[1] - 4.5, title, ha="center", va="baseline", fontsize=FS_TITLE + 1)
    return fig


def draw_brain_row(fig, row, images, vmin, vmax, title, letter, show_nonsig=True, cbar_title=YLABEL_RHO,
                   nonsig_label="n.s."):
    """One row of a supplementary brain-map figure: lateral and medial views of both hemispheres, the subcortex,
    a colour bar, a title and a panel letter.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        From `new_brain_rows_figure`.
    row : int
        Row number, 0 = top.
    images : dict
        Output of `memorylane_imrs.plotting.brain_map_images` (rendered with the same vmin, vmax).
    vmin, vmax : float
        Colour scale of the renders (viridis).
    title, letter : str
    show_nonsig : bool
        Add a grey swatch (for maps with masked ROIs).
    cbar_title : str
    nonsig_label : str
        Label of the swatch (e.g. 'not tested' for ROIs left out of an analysis).
    """
    top = size_mm(fig)[1] - HEADER_H - row * ROW_H
    panel_letter(fig, letter, 0.0, top - 0.5)
    text_mm(fig, 88.0, top - 4.0, title, ha="center", va="baseline", fontsize=FS_TITLE)

    # left lateral, left medial, right lateral, right medial; subcortex centred below
    for k, view in enumerate(["lh_lateral", "lh_medial", "rh_lateral", "rh_medial"]):
        place_image(fig, images[view], 8.0 + k * 38.0, top - 33.0, 36.0, 24.0)
    place_image(fig, images["subcortex"], 63.0, top - 50.5, 50.0, 16.5)
    for k, hemi in enumerate(["L", "L", "R", "R"]):
        text_mm(fig, 26.0 + k * 38.0, top - 7.8, hemi, ha="center", va="baseline", fontsize=FS)

    cax = ax_mm(fig, 166.0, top - 30.0, 1.5, 20.0)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin, vmax), cmap="viridis"), cax=cax)
    cb.outline.set_linewidth(LW_AX)
    cb.ax.tick_params(width=LW_AX, length=2, labelsize=FS, pad=1.5)
    cb.ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    cb.ax.set_title(cbar_title, fontsize=FS, pad=3)
    if show_nonsig:
        _nonsig_swatch(fig, images, 166.0, top - 35.0, nonsig_label)
    return cb
