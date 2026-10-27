"""Editable vector schematics for the English synopsis."""
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUTPUT = Path(__file__).resolve().parents[1] / "images"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
TEAL = "#d6edef"
GREEN = "#e2efdc"
INK = "#263b40"


def canvas(width, height):
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax, x, y, width, height, label, color="white", fontsize=12):
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.035,rounding_size=0.08",
        facecolor=color, edgecolor=INK, linewidth=1.3,
    ))
    ax.text(x + width / 2, y + height / 2, label,
            ha="center", va="center", fontsize=fontsize, color=INK)


def arrow(ax, start, end, label=None, dashed=False, offset=0.14):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=12, linewidth=1.2,
        color=INK, linestyle="--" if dashed else "-",
    ))
    if label:
        ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + offset,
                label, ha="center", va="bottom", fontsize=10, color=INK)


def save(fig, name):
    fig.savefig(OUTPUT / name, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def multihead_gru():
    fig, ax = canvas(10.7, 3.8)
    box(ax, 0.1, 1.5, 0.9, 0.8, "Audio")
    box(ax, 1.45, 1.35, 1.25, 1.1, "CNN\nencoder")
    box(ax, 3.1, 1.35, 1.35, 1.1, "Feature\nsequence")
    arrow(ax, (1.03, 1.9), (1.41, 1.9))
    arrow(ax, (2.73, 1.9), (3.06, 1.9))
    for y, label in [(2.85, "GRU 1"), (1.5, "GRU 2"), (0.15, "GRU k")]:
        box(ax, 5.1, y, 1.25, 0.8, label, TEAL)
        arrow(ax, (4.48, 1.9), (5.06, y + 0.4))
        arrow(ax, (6.39, y + 0.4), (7.45, 1.9))
    ax.text(5.72, 2.5, r"Hidden width $H/k$", ha="center", fontsize=10)
    box(ax, 7.5, 1.35, 1.25, 1.1, "Concat.\nwidth H", TEAL)
    box(ax, 9.25, 1.35, 1.25, 1.1, "Event\noutput")
    arrow(ax, (8.79, 1.9), (9.21, 1.9))
    ax.text(3.75, 0.55, "The full feature sequence\nis supplied to every head",
            ha="center", fontsize=10, color=INK)
    save(fig, "kgru_eng.pdf")


def selected_depth():
    fig, ax = canvas(5.7, 5.2)
    for y, label in [(4.45, "Encoder layer 1"),
                     (3.55, "Encoder layer 2"),
                     (2.65, "Encoder layer d")]:
        box(ax, 1.45, y, 2.8, 0.6, label, TEAL, fontsize=14)
    arrow(ax, (2.85, 4.42), (2.85, 4.19))
    arrow(ax, (2.85, 3.52), (2.85, 3.29))
    ax.plot([0.15, 5.55], [2.17, 2.17], "--", color=INK, linewidth=1.2)
    ax.text(0.2, 2.27, "Shared depth d", ha="left", fontsize=11)
    box(ax, 0.2, 0.6, 2.2, 1.0, "Task 1\ncontinuation", GREEN, fontsize=14)
    box(ax, 3.3, 0.6, 2.2, 1.0, "Task T\ncontinuation", GREEN, fontsize=14)
    arrow(ax, (2.85, 2.61), (1.3, 1.64))
    arrow(ax, (2.85, 2.61), (4.4, 1.64))
    ax.text(2.85, 0.98, r"$\ldots$", ha="center", fontsize=20)
    save(fig, "mtl_lth_algo_stage_1_eng.pdf")


def mean_teacher():
    fig, ax = canvas(9.5, 4.0)
    box(ax, 0.15, 1.55, 1.55, 0.9, "Recording\nfrom task i")
    box(ax, 3.2, 2.65, 1.7, 0.85, "Student", TEAL, fontsize=13)
    box(ax, 3.2, 0.55, 1.7, 0.85, "Teacher", GREEN, fontsize=13)
    box(ax, 6.4, 2.65, 1.65, 0.85, r"$p_j(x;\theta)$")
    box(ax, 6.4, 0.55, 1.65, 0.85, r"$p_j(x;\bar\theta)$")
    box(ax, 8.55, 1.55, 0.75, 0.9, "MSE", TEAL)
    arrow(ax, (1.74, 2.0), (3.16, 3.07))
    arrow(ax, (1.74, 2.0), (3.16, 0.97))
    arrow(ax, (4.05, 2.61), (4.05, 1.44), dashed=True)
    ax.text(4.2, 2.03, "EMA of\nparameters", fontsize=10, va="center")
    arrow(ax, (4.94, 3.07), (6.36, 3.07), "Output j")
    arrow(ax, (4.94, 0.97), (6.36, 0.97), "Output j")
    arrow(ax, (8.09, 3.07), (8.72, 2.49))
    arrow(ax, (8.09, 0.97), (8.72, 1.51))
    ax.text(7.2, 0.15, "No teacher gradients", ha="center", fontsize=10)
    ax.text(1.65, 3.65, "Reference label for i; no reference label for j",
            fontsize=11, color=INK)
    save(fig, "mean_teacher_algo_eng.pdf")


if __name__ == "__main__":
    multihead_gru()
    selected_depth()
    mean_teacher()
