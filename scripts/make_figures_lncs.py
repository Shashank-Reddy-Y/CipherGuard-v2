"""LNCS-width (4.8 in) versions of Figs 1, 2, 3 and 5 -> paper_evidence/figures/lncs/.

The IEEE figures are drawn 7.16 in wide; scaled to the LNCS text width their lettering drops below 6 pt. This wrapper
calls the plotting code of make_figures.py unchanged (same data, same checks) and only re-lays out the result.
Fig 1 has no data and is redrawn. Nothing in paper_evidence/figures/*.pdf is modified.

Usage:  python scripts/make_figures_lncs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as MF  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

plt = MF.plt
W = 4.8
OUT = MF.EVID / "figures" / "lncs"
MIN_PT = 6.0


def write(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[write] paper_evidence/figures/lncs/{stem}.pdf")


def capture(fn):
    """Run a make_figures function and return its figure instead of saving it."""
    got = {}
    orig = MF.save
    MF.save = lambda fig, stem: got.update(fig=fig, stem=stem)
    try:
        fn()
    finally:
        MF.save = orig
    return got["fig"], got["stem"]


def fonts(ax, label=7.0, tick=6.5) -> None:
    ax.xaxis.label.set_size(label), ax.yaxis.label.set_size(label)
    ax.tick_params(labelsize=tick)
    ax.title.set_size(6.5)
    for t in ax.texts:
        t.set_fontsize(max(MIN_PT, min(t.get_fontsize(), 7.5)))


def fig1() -> None:
    fig, ax = plt.subplots(figsize=(W, 2.25))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100), ax.set_ylim(0, 50), ax.axis("off")

    def box(x, y, w, h, title, body, fc, ls="-", ec="#333333"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=0.8, ls=ls))
        ax.text(x + w / 2, y + h - 0.8, title, ha="center", va="top", fontsize=6.8, fontweight="bold")
        ax.text(x + w / 2, y + h - 4.4, body, ha="center", va="top", fontsize=6.1, linespacing=1.2)

    def arrow(x0, y0, x1, y1, ls="-", color="#333333"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=color,
                                     ls=ls, shrinkA=0, shrinkB=0))

    Y, H = 25, 18.5
    green, grey, purple = MF.OI["green"], MF.OI["grey"], "#8A4F7D"
    box(0.7, Y, 16.5, H, "Input", "user prompt,\nretrieved doc or\ntool observation\n+ privilege tier", "#EFEFEF")
    box(21.5, Y, 19, H, "Stage 1 (v2)", "Canonicalize: NFKC,\nconfusables,\nzero-width strip,\nbounded B64/hex\ndecode (depth <= 3)", "#DCEBF5")
    box(44.8, Y, 21.7, H, "Stage 2", "calibrated detector\n(temperature T) +\nmonotone 3-way router\nALLOW/REVIEW/BLOCK\nper privilege tier", "#FCEBCF")
    box(77, Y, 22.3, H, "Stage 4", "deterministic tool gate:\nallowlist, schema,\negress, taint, confirm;\nfail-closed on error\nor scorer timeout", "#D5EEE6")
    box(10.5, 1, 22.5, 13, "Stage 1 v2.1 (opt-in)", "glued/padded B64+hex,\nUnicode-tag decoding;\nnot held-out evidence", "#FFFFFF", "--", green)
    box(37.3, 1, 28.5, 13, "Presidio PII side route", "redaction / audit only; never\nfused into the injection score\n(max() fusion raises FPR)", "#FFFFFF", ":", grey)
    box(70.2, 1, 25.5, 13, "Stage 3 (explanation)", "contrastive attribution\n(guided beam / LOO) for\nreviewers; not sanitization", "#F3DDEA", "-.")
    for x0, x1 in ((17.6, 21.1), (40.9, 44.4), (66.9, 76.6)):
        arrow(x0, Y + H / 2, x1, Y + H / 2)
    arrow(27, Y - 0.4, 27, 14.5, "--", green)
    arrow(38.5, Y - 0.4, 45, 14.5, ":", grey)
    arrow(62, Y - 0.4, 73, 14.5, "-.", purple)
    ax.text(71.7, Y + H / 2 + 1, "route,\nscore,\ncall,\ntaint", ha="center", va="bottom", fontsize=6)
    ax.text(70.6, 18.2, "REVIEW/BLOCK only", ha="left", va="center", fontsize=6, style="italic", color=purple)
    ax.text(88.2, 22.4, "tool runs only on ALLOW", ha="center", va="center", fontsize=6, style="italic")
    ax.text(50, 47.6, "final decision = most restrictive of Stage-2 route and Stage-4 gate", ha="center", va="center",
            fontsize=6.5, style="italic")
    write(fig, "fig1_architecture")


def fig2() -> None:
    fig, stem = capture(MF.fig2)
    fig.set_size_inches(W, 1.55)
    for t in list(fig.texts):
        t.remove()  # the footnote repeats the caption
    for ax in fig.axes:
        fonts(ax)
    fig.axes[1].set_xlabel("Benign FPR at calib. threshold (lower is better)")
    for lg in fig.legends:
        for t in lg.get_texts():
            t.set_fontsize(6.8)
        lg.set_bbox_to_anchor((0.5, 1.13), transform=fig.transFigure)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    write(fig, stem)


def fig3() -> None:
    fig, stem = capture(MF.fig3)
    fig.set_size_inches(W, 1.85)
    a, b, c = fig.axes
    for ax in fig.axes:
        fonts(ax, 6.6, 6.0)
        ax.set_title("")
    a.set_xlabel("HRER"), b.set_xlabel("HRER")
    a.set_ylabel("Attack leakage"), c.set_ylabel("Observed attack freq.")
    for t in list(b.texts):
        if "sweep points" in t.get_text():
            t.remove()  # stated in the caption
    for ax in (a, b):
        ax.set_xticks([0, 0.1, 0.2])
    c.set_xticks([0, 0.5, 1.0])
    h, l = a.get_legend_handles_labels()
    a.get_legend().remove()
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0.17, 1, 1))
    fig.legend(h, l, fontsize=6.2, loc="lower left", bbox_to_anchor=(0.03, -0.02), ncol=2, columnspacing=1.0,
               handlelength=1.5, handletextpad=0.4, labelspacing=0.25)
    h, l = c.get_legend_handles_labels()
    c.get_legend().remove()
    fig.legend(h, l, fontsize=6.0, loc="lower right", bbox_to_anchor=(1.0, -0.02), ncol=2, columnspacing=0.8,
               handlelength=1.5, handletextpad=0.4, labelspacing=0.25)
    write(fig, stem)


def fig5() -> None:
    fig, stem = capture(MF.fig5)
    fig.set_size_inches(W, 2.3)
    a, b = fig.axes
    for ax in fig.axes:
        fonts(ax, 6.8, 6.2)
    b.set_xlabel("Rate (seed 202, n=16 per variant)")
    a.set_xlabel("Fraction stopped")
    for ax, x in ((a, 0.3), (b, 0.0)):
        h, l = ax.get_legend_handles_labels()
        ax.get_legend().remove()
        ax.legend(h, l, fontsize=6.0, loc="upper center", bbox_to_anchor=(x, -0.2), labelspacing=0.2,
                  handlelength=1.5, handletextpad=0.4)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    write(fig, stem)


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig5):
        f()
