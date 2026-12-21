"""Paper figures at final print size.

How this relates to `memorylane_imrs.plotting`
----------------------------------------------
Think of a paper figure as a page with several boxes (panels):

- `memorylane_imrs.plotting` fills ONE box with a result: a brain map, the network bars, one ROI against its null
  distribution, or an ImRs outcome per memory condition. It does not know where the box is or how big the page is,
  so the same functions also make stand-alone (supplementary) plots.
- This subpackage makes the PAGE: it sets the size and the style (fonts, line widths, colours), decides where each
  box goes (positions in mm), draws the parts that are not data plots (the schematics in panel a, the arrangement
  of the brain renders with their colour bar), adds titles and panel letters, and saves the files.

    style   the shared look (fonts, colours, line widths, small drawing helpers) and the tools to place things in mm;
            used by all figures and by `plotting`
    rsa     the page layout of Fig. RSAfilm, Fig. RSAam and Fig. domain_transfer, incl. their schematics, and of the
            supplementary brain-map figures
    imrs    the page layout of Fig. ImRs neural (panels a and b in notebook 6a, the complete figure in notebook 7)

The other ImRs figures (Fig. ImRs behavioral, supplementary ROI panels) need no layout module: their notebooks place
`plotting` panels on a `style.new_figure` page with `style.ax_mm`.

Example (Fig. RSAfilm, in the notebook)::

    fig = rsa.new_rsa_figure()                                   # the page
    rsa.draw_rsa_schematic(fig, rdm, labels, "Film clip recall") # panel a: schematic
    images = plotting.brain_map_images(rho, q < .05, 0, 0.06)    # brain renders (plotting)
    rsa.draw_brain_panel(fig, images, 0, 0.06, ticks=[0, 0.03, 0.06])   # panel b: arranged on the page
    ax_c, ax_d = rsa.rsa_axes(fig)                               # the boxes for panels c and d
    plotting.plot_subjects_vs_null(ax_c, rho_roi, null, q_roi)   # panel c (plotting)
    plotting.plot_network_bars(ax_d, rho, q)                     # panel d (plotting)
    rsa.finalize_rsa(fig, ax_c, ax_d, "outputs/fig_rsafilm")     # y-labels, letters, save
"""
