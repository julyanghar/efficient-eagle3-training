"""Regenerate the three schematic figures used in the top-level README.

    python docs/figures/make_figures.py            # writes docs/figures/*.svg
    python docs/figures/make_figures.py --png DIR  # also writes PNG previews

Only matplotlib is required. All three figures use the same toy example:
a 10-token sequence whose last three tokens (8, 9, 10) are supervised targets,
TTT length k = 3, and the convention that computation (r, j) -- start position
r at TTT step j -- predicts token r + j + 1.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "svg.fonttype": "path",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

INK = "#222222"
MUTED = "#8A8A8A"
LOSS = "#E69F00"  # computation that produces a selected loss
NEED = "#56B4E9"  # computation kept because a later step on its path needs it
SKIP = "#EDEDED"  # computation that cannot reach any selected loss
PUBLIC = "#009E73"  # TTT-step-1 public K/V
PUBLIC_LIGHT = "#CDEBDD"
PRIVATE = "#0072B2"  # same-path private K/V
SHARED = "#CC79A7"  # shared token-side partial
SUPERVISED = "#D55E00"

L, K = 10, 3
SUPERVISED_TARGETS = {8, 9, 10}


def direct_loss(step):
    return {s - step - 1 for s in SUPERVISED_TARGETS if 1 <= s - step - 1 <= L}


def retained(step):
    out = set()
    for u in range(step, K + 1):
        out |= direct_loss(u)
    return out


def cell(ax, x, y, color, text="", text_color=INK, w=0.9, h=0.78, edge="white", lw=1.0, hatch=None):
    ax.add_patch(
        Rectangle((x - w / 2, y - h / 2), w, h, facecolor=color, edgecolor=edge, linewidth=lw, hatch=hatch)
    )
    if text:
        ax.text(x, y, text, ha="center", va="center", color=text_color, fontsize=9)


def arrow(ax, p, q, color=INK, lw=1.2, style="-|>", rad=0.0, ms=10, ls="-"):
    ax.add_patch(
        FancyArrowPatch(
            p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
            connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=2, shrinkB=2,
        )
    )


def box(ax, x, y, w, h, text, fc, ec=INK, fs=9.5, tc=INK, lw=1.0, style="round,pad=0.02,rounding_size=0.08"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, facecolor=fc, edgecolor=ec, linewidth=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)


def legend_row(ax, x, y, items, fs=9):
    for color, label, edge in items:
        ax.add_patch(Rectangle((x, y - 0.18), 0.36, 0.36, facecolor=color, edgecolor=edge, linewidth=0.8))
        ax.text(x + 0.5, y, label, va="center", fontsize=fs, color=INK)
        x += 0.62 + 0.115 * len(label)


# ---------------------------------------------------------------- C1
def figure_c1(path):
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    ax.set_xlim(-2.6, 11.2)
    ax.set_ylim(-2.75, 5.2)
    ax.axis("off")

    ax.text(-2.5, 4.95, "C1  Loss-reachable recurrent execution", fontsize=13, weight="bold", color=INK)
    ax.text(
        -2.5, 4.5,
        "Run a TTT computation only if it, or a later step on the same path, produces a selected loss.",
        fontsize=10, color=INK,
    )

    # token row
    y_tok = 3.35
    ax.text(-0.75, y_tok, "token", ha="right", va="center", fontsize=9.5, color=INK)
    for t in range(1, L + 1):
        sup = t in SUPERVISED_TARGETS
        cell(ax, t, y_tok, "#FBE3D4" if sup else "white", str(t),
             edge=SUPERVISED if sup else "#BBBBBB", lw=1.4 if sup else 0.8)
    ax.text(4.0, y_tok + 0.62, "prompt / tool output: context only, no loss", ha="center", fontsize=8.5, color=MUTED)
    ax.text(9.0, y_tok + 0.62, "supervised targets", ha="center", fontsize=8.5, color=SUPERVISED)

    # computation grid: row for each TTT step
    rows = {1: 2.3, 2: 1.3, 3: 0.3}
    for j, y in rows.items():
        ax.text(-0.75, y, f"TTT step {j}", ha="right", va="center", fontsize=9.5, color=INK)
        d, r = direct_loss(j), retained(j)
        for pos in range(1, L + 1):
            if pos in d:
                cell(ax, pos, y, LOSS, f"→{pos + j + 1}", text_color=INK)
            elif pos in r:
                cell(ax, pos, y, NEED)
            else:
                cell(ax, pos, y, SKIP)
    # one TTT path: position 4 across steps (blue, blue, orange)
    for j in (1, 2):
        arrow(ax, (4.0, rows[j] - 0.39), (4.0, rows[j + 1] + 0.39), color=INK, lw=1.3, ms=9)
    ax.text(3.45, 0.82, "same\npath", ha="right", va="center", fontsize=7.5, color=INK)

    # public K/V row
    y_kv = -0.85
    ax.text(-0.75, y_kv, "step-1 K/V", ha="right", va="center", fontsize=9.5, color=INK)
    for pos in range(1, L + 1):
        cell(ax, pos, y_kv, PUBLIC_LIGHT, edge=PUBLIC, lw=0.8)
    ax.text(5.5, y_kv - 0.62, "kept full-length: every retained query attends to this public context",
            ha="center", va="center", fontsize=8.5, color="#1B5E46")

    ax.text(10.75, 2.3, "5 / 10", ha="left", va="center", fontsize=9, color=INK)
    ax.text(10.75, 1.3, "4 / 10", ha="left", va="center", fontsize=9, color=INK)
    ax.text(10.75, 0.3, "3 / 10", ha="left", va="center", fontsize=9, color=INK)
    ax.text(10.75, 2.95, "run", ha="left", va="center", fontsize=8.5, color=MUTED)

    legend_row(
        ax, -0.3, -2.05,
        [(LOSS, "produces a selected loss (→ target)", "white"),
         (NEED, "kept: a later step on its path needs it", "white"),
         (SKIP, "skipped", "#CCCCCC")],
    )
    ax.text(-0.3, -2.55, "Full execution runs 30 (position, step) computations here; C1 runs 12.",
            fontsize=9, color=INK)
    fig.savefig(path, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------- C2
def figure_c2(path):
    fig, ax = plt.subplots(figsize=(10.4, 5.0))
    ax.set_xlim(0, 21.0)
    ax.set_ylim(-0.4, 10.0)
    ax.axis("off")

    ax.text(0.1, 9.6, "C2  Fused attention for retained queries", fontsize=13, weight="bold", color=INK)
    ax.text(0.1, 8.95,
            "C1 leaves compact, non-contiguous queries. Each reads a causal public prefix plus its own short "
            "private history.", fontsize=10, color=INK)

    # (a) attention pattern for the TTT-step-3 queries of the C1 example
    ax.text(0.1, 8.05, "(a) keys read by the retained queries at TTT step 3", fontsize=10, weight="bold", color=INK)
    x0, y_top, s = 1.55, 6.25, 0.62
    queries = sorted(retained(3))  # [4, 5, 6]
    ax.text(x0 + 4.5 * s, y_top + 1.0, "public: step-1 K/V of positions 1–10", ha="center", fontsize=8.5,
            color="#1B5E46")
    for c in range(1, L + 1):
        ax.text(x0 + (c - 1) * s, y_top + 0.5, str(c), ha="center", fontsize=7.5, color=MUTED)
    px = x0 + L * s + 0.45
    ax.text(px + 0.5 * s, y_top + 1.0, "private", ha="center", fontsize=8.5, color=PRIVATE)
    ax.text(px, y_top + 0.5, "j=2", ha="center", fontsize=7.5, color=MUTED)
    ax.text(px + s, y_top + 0.5, "j=3", ha="center", fontsize=7.5, color=MUTED)
    for i, q in enumerate(queries):
        y = y_top - i * s
        ax.text(x0 - 0.5, y, f"query {q}", ha="right", va="center", fontsize=9, color=INK)
        for c in range(1, L + 1):
            on = c <= q
            ax.add_patch(Rectangle((x0 + (c - 1) * s - 0.45 * s, y - 0.45 * s), 0.9 * s, 0.9 * s,
                                   facecolor=PUBLIC if on else "white",
                                   edgecolor=PUBLIC if on else "#DDDDDD", linewidth=0.6))
        for c in range(2):
            ax.add_patch(Rectangle((px + c * s - 0.45 * s, y - 0.45 * s), 0.9 * s, 0.9 * s,
                                   facecolor=PRIVATE, edgecolor=PRIVATE, linewidth=0.6))
    ytxt = y_top - 3 * s - 0.35
    ax.text(0.1, ytxt, "• Positions 1–3 and 7–10 run no query at this step (C1).", fontsize=8.8,
            color=INK, va="top")
    ax.text(0.1, ytxt - 0.62, "• Kept queries keep their original positions,\n   so causal bounds are unchanged.",
            fontsize=8.8, color=INK, va="top")
    ax.text(0.1, ytxt - 1.62, "• The full public K/V bank stays available\n   to every kept query.", fontsize=8.8,
            color=INK, va="top")

    # (b) dataflow comparison
    bx = 11.2
    ax.text(bx, 8.05, "(b) combining the two partitions", fontsize=10, weight="bold", color=INK)
    ax.text(bx, 7.25, "Split: public stage, then private merge", fontsize=9.5, color=INK)
    box(ax, bx, 5.65, 2.45, 1.05, "public\nattention", PUBLIC_LIGHT, ec=PUBLIC)
    box(ax, bx + 3.05, 5.65, 2.15, 1.05, r"$O_P$, $\mathrm{LSE}_P$" + "\nwritten to HBM", "#F4F4F4", ec=MUTED,
        fs=8.5)
    box(ax, bx + 5.8, 5.65, 2.25, 1.05, "private\nattention\n+ merge", "#D6E6F5", ec=PRIVATE, fs=8.8)
    arrow(ax, (bx + 2.45, 6.17), (bx + 3.05, 6.17))
    arrow(ax, (bx + 5.2, 6.17), (bx + 5.8, 6.17))
    ax.text(bx + 4.12, 5.25, "read back by the merge", ha="center", fontsize=7.8, color=MUTED)

    ax.text(bx, 4.2, "C2: one fused forward kernel", fontsize=9.5, color=INK)
    box(ax, bx, 2.35, 5.2, 1.45, "public tiles → private entries\none online-softmax state",
        "#FFF3D6", ec=LOSS, fs=8.8)
    box(ax, bx + 5.8, 2.45, 2.25, 1.25, "O and LSE\nsaved for\nbackward", "white", ec=INK, fs=8.6)
    arrow(ax, (bx + 5.2, 3.07), (bx + 5.8, 3.07))
    ax.text(bx, 1.55, r"$O=\dfrac{Z_P\,O_P+Z_H\,O_H}{Z_P+Z_H}$", fontsize=10, color=INK, va="center")
    ax.text(bx, 0.55, "is formed in registers; no public-only output or LSE\n"
            "is stored. Backward sums gradients from both partitions.", fontsize=8.6, color=INK, va="center")
    fig.savefig(path, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------- C3
def figure_c3(path):
    fig, ax = plt.subplots(figsize=(10.2, 5.0))
    ax.set_xlim(-2.6, 12.0)
    ax.set_ylim(-3.6, 4.6)
    ax.axis("off")

    ax.text(-2.5, 4.25, "C3  Shared-source projection reuse", fontsize=13, weight="bold", color=INK)
    ax.text(-2.5, 3.72,
            r"Computation $(r, j)$ reads token $e_{r+j}$, so every computation on one anti-diagonal reads the "
            "same token.", fontsize=10, color=INK)

    rows = {1: 2.45, 2: 1.45, 3: 0.45}
    highlight = 6
    for c in range(1, 9):
        ax.text(c, 3.1, f"r = {c}", ha="center", fontsize=8, color=MUTED)
    hits = []
    for j, y in rows.items():
        ax.text(-0.75, y, f"TTT step {j}", ha="right", va="center", fontsize=9.5, color=INK)
        for r in range(1, 9):
            a = r + j
            hit = a == highlight
            if hit:
                hits.append((r, y))
            cell(ax, r, y, "#F3D9E8" if hit else "#F4F4F4", f"$e_{{{a}}}$",
                 text_color=INK if hit else MUTED, edge=SHARED if hit else "white", lw=1.4 if hit else 1.0)
    # band through the anti-diagonal
    xs = [h[0] for h in hits]
    ys = [h[1] for h in hits]
    ax.plot(xs, ys, color=SHARED, lw=9, alpha=0.18, solid_capstyle="round", zorder=0)

    # shared partial below the grid, one arrow to the bottom cell of the band
    bx, by = 0.75, -1.05
    box(ax, bx, by, 4.6, 0.85, r"$t_6 = W_e\,e_6 + b$" + "   (computed once)", "#F3D9E8", ec=SHARED, fs=9.5)
    arrow(ax, (3.0, by + 0.85), (3.0, 0.45 - 0.39), color=SHARED, lw=1.4, ms=10)
    ax.text(5.75, -0.62, "reused by (3, 3), (4, 2) and (5, 1);\neach adds its own $W_h\\,h_{r,j-1}$",
            fontsize=9, color=INK, va="center")

    ax.text(-2.5, -2.05, "Without C3", fontsize=9.5, weight="bold", color=INK)
    ax.text(-0.45, -2.05,
            r"each computation projects $[\,e_{r+j};\,h_{r,j-1}\,]$ in full; the token-side GEMM for $e_6$ runs "
            "3 times.", fontsize=9, color=INK, va="center")
    ax.text(-2.5, -2.75, "With C3", fontsize=9.5, weight="bold", color=INK)
    ax.text(-0.45, -2.75,
            r"$z^X_{r,j}=W^X_e\,e_{r+j}+W^X_h\,h_{r,j-1}+b^X=t^X_{r+j}+W^X_h\,h_{r,j-1}$,   $X\in\{Q,K,V\}$",
            fontsize=9.5, color=INK, va="center")
    ax.text(-0.45, -3.35,
            "Gradients from every use of $t^X_a$ are summed into it, so the loss and gradients are unchanged.",
            fontsize=9, color=INK, va="center")
    fig.savefig(path, bbox_inches="tight")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default=None, help="optional directory for PNG previews")
    args = ap.parse_args()
    out = os.path.dirname(os.path.abspath(__file__))
    for name, fn in (("c1_loss_reachable_execution", figure_c1),
                     ("c2_fused_retained_attention", figure_c2),
                     ("c3_shared_source_projection", figure_c3)):
        fig = fn(os.path.join(out, name + ".svg"))
        if args.png:
            os.makedirs(args.png, exist_ok=True)
            fig.savefig(os.path.join(args.png, name + ".png"), dpi=130, bbox_inches="tight")
        plt.close(fig)
        print("wrote", name)


if __name__ == "__main__":
    main()
