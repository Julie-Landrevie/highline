"""Figure 1: net balance (gain - cost) of a higher block by situation (one panel: the README allows no sub-figures)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import decision as dec
from . import i18n
from .stats import pct


def make(cell_list, lev, path, lang="en"):
    F = i18n.FIG[lang]
    fig, ax0 = plt.subplots(figsize=(8.2, 5.8))
    cs = dec.one_dim(cell_list)
    for i, c in enumerate(cs):
        for j, (w, col, lab) in enumerate(((1, "tab:blue", F["w1"]), (2, "tab:orange", F["w2"]))):
            lo, hi = pct(c["draws"][:, 1] - w * c["draws"][:, 0])
            y0 = i + (j - 0.5) * 0.28
            ax0.plot([lo, hi], [y0, y0], color=col, lw=2)
            ax0.plot(c["point"][1] - w * c["point"][0], y0, "o", color=col, label=lab if i == 0 else None)
    ax0.axvline(0, color="grey", lw=0.8)
    ax0.set_yticks(range(len(cs)))
    ax0.set_yticklabels([i18n.label(c["key"], dec.DIM_ORDER, lang) for c in cs], fontsize=8)
    ax0.invert_yaxis()
    ax0.set_xlabel(F["x0"], fontsize=8)
    ax0.set_title(F["t0"], fontsize=10)
    ax0.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
