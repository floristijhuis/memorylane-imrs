"""Page layout of Fig. ImRs neural (180 x 83 mm, full page width).

Panels: a, positivity index per session and memory condition in the combined mask (`plotting.plot_session_panel`);
b, interaction estimate b per ROI on the cortical surface, with a horizontal colour bar; c, identity index per
memory condition (`plotting.plot_category_panel`). One condition legend runs across the top.

Layout rules (asserted): equal horizontal gaps between the panels; the top of the lateral surfaces at the top of the
a and c y-axes; the colour-bar tick labels on the line of 'Session'; L / R on the baseline of the second title line of
a and c. `imrs_neural_figure` solves the free layout parameters (hemisphere width, shift of panel b, colour-bar height)
from measurements of the rendered text, so the rules hold whatever the fonts render to.

Used by: `3_analysis/6a_*` (panels a and b) and `7_*` (panel c, and the complete figure).
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from memorylane_imrs import plotting
from memorylane_imrs.atlas import N_ROIS
from memorylane_imrs.figures.style import (FS, FS_LETTER, FS_TITLE, LW_AX, MM, ax_mm, place_image, save_figure,
                                           set_style, text_mm)

# --- Layout (mm) ---
W, H = 180.0, 83.0
LEG_Y, LETTER_Y, TITLE_Y = H - 3.0, H - 6.5, H - 13.0     # legend centre, letter top, 2nd title line / L-R baseline
AX_Y, AX_H = 10.0, 55.0                                   # a and c axes: bottom, height
AX_A, GAP, GAP_HEMI, MARGIN_R = 12.0, 7.0, 3.0, 1.5
YLABEL_C = 8.5                                            # c: tick labels + y-label left of the axis (estimate)
ROW_GAP, CB_GAP, CB_W = 1.0, 8.5, 30.0                    # surface row gap; colour bar -> medial row; colour-bar length

# --- Content ---
LIM_PI, TICKS_PI = (-0.8, 0.8), [-0.8, 0, 0.8]
LIM_II, TICKS_II = (-0.2, 0.4), [-0.2, 0, 0.2, 0.4]
VMIN_B, VMAX_B = 0.0, 0.3                                 # colour scale of the interaction estimates
NA_GREY = "#e4e4e4"
TICK_CAT = {"positive": "Positive", "negative_nonrescripted": "Negative\nnon-resc.",
            "negative_rescripted": "Negative\nresc."}
CB_LABEL = "Interaction estimate $b$"


def _mm(fig, value):
    """Display units (pixels) -> mm."""
    return value / fig.dpi * 25.4


def _draw_panel_a(fig, x, w, participants, p_interaction):
    """Positivity index per session and condition, with the interaction star."""
    ax = ax_mm(fig, x, AX_Y, w, AX_H)
    plotting.plot_session_panel(ax, participants, "pi", LIM_PI, TICKS_PI, w, zero_line=True,
                                p_interaction=p_interaction)
    ax.set_ylabel("Positivity index")
    ax.yaxis.set_label_coords(-7.0 / w, 0.5)
    text_mm(fig, x + w / 2, TITLE_Y, "Neural valence\n(combined mask)", ha="center", va="baseline", fontsize=FS_TITLE,
            linespacing=1.15)
    return ax


def _draw_panel_b(fig, x0, cw, cb_y, images):
    """Lateral and medial surfaces of both hemispheres, horizontal colour bar and 'not tested' swatch."""
    row_h = cw * _image_aspect(images)
    med_y = cb_y + CB_GAP
    img_axes = []
    for row, y in (("medial", med_y), ("lateral", med_y + row_h + ROW_GAP)):
        for k, hemi in enumerate(["lh", "rh"]):
            img_axes.append(place_image(fig, images[f"{hemi}_{row}"], x0 + k * (cw + GAP_HEMI), y, cw, row_h))
        text_mm(fig, x0 - 3.0, y + row_h / 2, row.capitalize(), rotation=90, ha="center", va="center", fontsize=FS)
    for k, hemi in enumerate(["L", "R"]):
        text_mm(fig, x0 + k * (cw + GAP_HEMI) + cw / 2, TITLE_Y, hemi, ha="center", va="baseline", fontsize=FS)

    centre = x0 + cw + GAP_HEMI / 2
    cax = ax_mm(fig, centre - CB_W / 2, cb_y, CB_W, 1.5)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(VMIN_B, VMAX_B), cmap="viridis"), cax=cax,
                      orientation="horizontal")
    cb.outline.set_linewidth(LW_AX)
    cb.ax.tick_params(width=LW_AX, length=2, labelsize=FS, pad=1.5)
    cb.set_ticks([VMIN_B, (VMIN_B + VMAX_B) / 2, VMAX_B])
    text_mm(fig, centre, cb_y + 3.3, CB_LABEL, ha="center", va="baseline", fontsize=FS)
    swatch_x = centre + CB_W / 2 + 4.0
    sax = ax_mm(fig, swatch_x, cb_y, 1.5, 1.5)
    sax.add_patch(Rectangle((0, 0), 1, 1, color=NA_GREY, lw=0))
    sax.set_xlim(0, 1)
    sax.set_ylim(0, 1)
    sax.axis("off")
    text_mm(fig, swatch_x + 2.1, cb_y + 0.75, "not tested", ha="left", va="center", fontsize=FS)
    return img_axes


def _draw_panel_c(fig, x, w, identity, p_identity):
    """Identity index per condition, with a bracket for rescripted vs. non-rescripted."""
    ax = ax_mm(fig, x, AX_Y, w, AX_H)
    plotting.plot_category_panel(ax, identity, LIM_II, TICKS_II, w, TICK_CAT, p_bracket=p_identity)
    ax.set_ylabel("Identity index")
    ax.yaxis.set_label_coords(-7.0 / w, 0.5)
    text_mm(fig, x + w / 2, TITLE_Y, "Cross-session\npattern stability", ha="center", va="baseline",
            fontsize=FS_TITLE, linespacing=1.15)
    return ax


def _image_aspect(images):
    """Mean height / width of the four surface renders."""
    return np.mean([images[k].shape[0] / images[k].shape[1]
                    for k in ("lh_lateral", "rh_lateral", "lh_medial", "rh_medial")])


def _draw(width, cw, b_shift, cb_y, pi_participants, p_interaction, images, identity, p_identity):
    """Draw the page for given layout parameters; returns the figure and the measured positions (mm)."""
    set_style()
    fig = plt.figure(figsize=(width * MM, H * MM))
    w = (W - MARGIN_R - AX_A - 2 * GAP - (4.5 + 2 * cw + GAP_HEMI) - YLABEL_C) / 2      # width of the a and c axes
    x0 = AX_A + w + GAP + 4.5 + b_shift
    cx = AX_A + w + GAP + 4.5 + 2 * cw + GAP_HEMI + GAP + YLABEL_C
    fig.legend(handles=plotting.condition_legend_handles(), loc="center", bbox_to_anchor=(0.5, LEG_Y / H), ncol=3,
               frameon=False, handlelength=1.6, handletextpad=0.4, columnspacing=2.0, borderaxespad=0, borderpad=0)
    ax_a = _draw_panel_a(fig, AX_A, w, pi_participants, p_interaction)
    img_axes = _draw_panel_b(fig, x0, cw, cb_y, images)
    ax_c = _draw_panel_c(fig, cx, w, identity, p_identity) if identity is not None else None

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = {t.get_text(): t.get_window_extent(renderer) for t in fig.findobj(mpl.text.Text)
             if t.get_text().strip() and t.get_visible()}
    left_of = lambda ax: min(_mm(fig, b.x0) for b in [ax.yaxis.label.get_window_extent(renderer)]
                             + [t.get_window_extent(renderer) for t in ax.get_yticklabels()])
    m = {"a_left": left_of(ax_a), "a_right": _mm(fig, ax_a.get_window_extent(renderer).x1),
         "b_left": _mm(fig, texts["Lateral"].x0), "b_right": max(_mm(fig, a.get_tightbbox(renderer).x1) for a in img_axes),
         "brain_top": max(_mm(fig, a.get_tightbbox(renderer).y1) for a in img_axes),
         "spine_top": AX_Y + AX_H * ax_a.transLimits.transform((0, LIM_PI[1]))[1],
         "session_bottom": _mm(fig, texts["Session"].y0), "cbtick_bottom": _mm(fig, texts[f"{VMIN_B:.2f}"].y0)}
    m["gap_ab"] = m["b_left"] - m["a_right"]
    letters = [("a", m["a_left"]), ("b", m["b_left"])]
    if ax_c is not None:
        m["c_left"] = left_of(ax_c)
        m["gap_bc"] = m["c_left"] - m["b_right"]
        letters.append(("c", m["c_left"]))
    for letter, x in letters:
        text_mm(fig, max(x - 3.0, 0.0), LETTER_Y, letter, fontsize=FS_LETTER, fontweight="bold", ha="left", va="top")
    return fig, m


def roi_images(roi_b):
    """Surface renders of the interaction estimates.

    Parameters
    ----------
    roi_b : pandas.Series
        Interaction estimate b per tested ROI (index = atlas label); other ROIs are shown grey (not tested).

    Returns
    -------
    dict
        Output of `plotting.brain_map_images`.
    """
    assert VMIN_B < roi_b.min() and roi_b.max() <= VMAX_B, (roi_b.min(), roi_b.max())
    values = np.full(N_ROIS, np.nan)
    values[roi_b.index.to_numpy() - 1] = roi_b.to_numpy(dtype=float)
    return plotting.brain_map_images(values, ~np.isnan(values), VMIN_B, VMAX_B, na_fill=NA_GREY)


def imrs_neural_figure(pi_participants, p_interaction, roi_b, out_stem, identity=None, p_identity=None, n_iter=6):
    """Draw and save Fig. ImRs neural: panels a and b, and panel c if the identity index is given.

    The layout is solved for the full figure. Without `identity` the page ends after panel b (panels a and b at the
    same positions as in the full figure).

    Parameters
    ----------
    pi_participants : pandas.DataFrame
        Positivity index per participant x session x condition (columns session, category, pi), combined mask.
    p_interaction : float
        One-sided p of the session x rescripting interaction (star in a if < .05).
    roi_b : pandas.Series
        Interaction estimate per tested ROI (index = atlas label).
    out_stem : str or pathlib.Path
        Output path without extension (PDF, SVG and PNG are saved).
    identity : dict, optional
        {condition: identity index per participant}, combined mask (panel c).
    p_identity : float, optional
        One-sided p of rescripted vs. non-rescripted identity index (bracket in c).
    n_iter : int
        Iterations of the layout solver.

    Returns
    -------
    dict
        Measured positions (mm) of the saved figure.
    """
    images = roi_images(roi_b)
    aspect = _image_aspect(images)
    # solve on the full page: panel c is needed for the equal-gap rule; only its frame (ticks, labels) is measured,
    # so without identity-index data placeholder values are drawn there (that page is not saved)
    frame = identity if identity is not None else {c: np.linspace(0.0, 0.2, 5) for c in plotting.CONDITIONS}
    cw, b_shift, cb_y = 32.0, 0.0, 7.0
    for _ in range(n_iter):
        fig, m = _draw(W, cw, b_shift, cb_y, pi_participants, p_interaction, images, frame, None)
        plt.close(fig)
        cb_y += m["session_bottom"] - m["cbtick_bottom"]                 # colour-bar ticks onto the 'Session' line
        cw += (m["spine_top"] - m["brain_top"]) / (2 * aspect) * 0.9       # top of the brains onto the axis tops
        b_shift += (m["gap_bc"] - m["gap_ab"]) / 2                         # equal gaps
    assert abs(m["gap_ab"] - m["gap_bc"]) < 0.05 and abs(m["brain_top"] - m["spine_top"]) < 0.05 \
        and abs(m["cbtick_bottom"] - m["session_bottom"]) < 0.05, m

    width = W if identity is not None else m["b_right"] + MARGIN_R
    fig, m = _draw(width, cw, b_shift, cb_y, pi_participants, p_interaction, images, identity, p_identity)
    _check_text(fig, width)
    save_figure(fig, out_stem)
    plt.close(fig)
    return m


def _check_text(fig, width):
    """No overlapping text and nothing outside the page."""
    renderer = fig.canvas.get_renderer()
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in fig.findobj(mpl.text.Text)
             if t.get_text().strip() and t.get_visible()]
    overlaps = [(a, b) for i, (a, box_a) in enumerate(boxes) for (b, box_b) in boxes[i + 1:] if box_a.overlaps(box_b)]
    outside = [a for a, box in boxes if _mm(fig, box.x0) < 0 or _mm(fig, box.x1) > width or _mm(fig, box.y0) < 0
               or _mm(fig, box.y1) > H]
    assert not overlaps and not outside, (overlaps, outside)


def identity_panel_figure(identity, p_identity, out_stem, width=52.0, height=75.0, ax_w=37.0):
    """Draw and save panel c of Fig. ImRs neural on its own page (same panel as in the complete figure).

    Parameters
    ----------
    identity : dict
        {condition: identity index per participant}, combined mask.
    p_identity : float
        One-sided p of rescripted vs. non-rescripted (bracket).
    out_stem : str or pathlib.Path
    width, height, ax_w : float
        Page size and axes width (mm); the axes height and title position are those of the complete figure.

    Returns
    -------
    dict
        {condition: group mean}.
    """
    set_style()
    fig = plt.figure(figsize=(width * MM, height * MM))
    _draw_panel_c(fig, width - ax_w - MARGIN_R, ax_w, identity, p_identity)
    means = {c: np.mean(v) for c, v in identity.items()}
    fig.canvas.draw()
    _check_text(fig, width)
    save_figure(fig, out_stem)
    plt.close(fig)
    return means
