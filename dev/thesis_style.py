"""Matplotlib font settings shared with the figures of the other dissertation chapters
(Computer Modern, like the LaTeX body text). Apply after a script's own rcParams so its
sizes and tick style are kept and only the fonts change:

    plt.rcParams.update(THESIS_RC)
"""

THESIS_RC = {
    "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],  # DejaVu covers glyphs cmr10 lacks
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,  # cmr10 has no unicode minus
}
