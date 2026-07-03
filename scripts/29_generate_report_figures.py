from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "paper" / "figures"


# ==========================================================
# GLOBAL STYLE
# ==========================================================

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


COLORS = {
    "white": "#FFFFFF",
    "black": "#222222",
    "gray": "#F3F4F6",
    "gray_edge": "#5F6368",
    "blue": "#E3F2FD",
    "blue_edge": "#1F77B4",
    "purple": "#F0E7FF",
    "purple_edge": "#6A4C93",
    "yellow": "#FFF8D6",
    "yellow_edge": "#B7950B",
    "green": "#E5F4E8",
    "green_edge": "#2E7D32",
    "orange": "#FFF0DA",
    "orange_edge": "#E36C0A",
    "red": "#FDE7E7",
    "red_edge": "#C62828",
}


def ensure_output_dir():
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(fig, filename_stem: str):
    png_path = FIG_DIR / f"{filename_stem}.png"
    pdf_path = FIG_DIR / f"{filename_stem}.pdf"

    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def init_canvas(width=8.8, height=4.2, xlim=(0, 10), ylim=(0, 6)):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def box(
    ax,
    x,
    y,
    w,
    h,
    text,
    fc,
    ec,
    fontsize=8.5,
    lw=1.4,
    radius=0.06,
    weight="normal",
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.015,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)

    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=COLORS["black"],
        wrap=True,
    )
    return patch


def diamond(
    ax,
    cx,
    cy,
    w,
    h,
    text,
    fc,
    ec,
    fontsize=8.3,
    lw=1.4,
):
    points = np.array(
        [
            [cx, cy + h / 2],
            [cx + w / 2, cy],
            [cx, cy - h / 2],
            [cx - w / 2, cy],
        ]
    )

    patch = Polygon(
        points,
        closed=True,
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(patch)

    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=COLORS["black"],
        wrap=True,
    )
    return patch


def arrow(
    ax,
    start,
    end,
    text=None,
    text_pos=0.5,
    dx=0,
    dy=0,
    color="#333333",
    lw=1.25,
    ms=10,
):
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        color=color,
        shrinkA=4,
        shrinkB=4,
    )
    ax.add_patch(arr)

    if text is not None:
        tx = start[0] + (end[0] - start[0]) * text_pos + dx
        ty = start[1] + (end[1] - start[1]) * text_pos + dy

        ax.text(
            tx,
            ty,
            text,
            ha="center",
            va="center",
            fontsize=7.6,
            color=color,
            bbox=dict(
                boxstyle="round,pad=0.12",
                facecolor="white",
                edgecolor="none",
                alpha=0.95,
            ),
        )


# ==========================================================
# FIGURE 1: OVERALL SYSTEM ARCHITECTURE
# ==========================================================

def draw_system_architecture():
    """
    Compact double-column architecture figure.

    Intended LaTeX usage:
    \\begin{figure*}[t]
        \\centering
        \\includegraphics[width=0.95\\textwidth]{figures/fig1_system_architecture.pdf}
        \\caption{Overall architecture of the proposed voice-based classroom attendance system.}
        \\label{fig:system_architecture}
    \\end{figure*}
    """

    fig, ax = init_canvas(
        width=10.8,
        height=2.8,
        xlim=(0, 12.4),
        ylim=(0, 3.4),
    )

    y = 1.75
    h = 0.72
    w = 1.38
    gap = 0.18

    blocks = [
        ("Microphone", COLORS["gray"], COLORS["gray_edge"]),
        ("Audio\nRecorder", COLORS["blue"], COLORS["blue_edge"]),
        ("PhoWhisper\nASR", COLORS["purple"], COLORS["purple_edge"]),
        ("Keyword\nCheck", COLORS["yellow"], COLORS["yellow_edge"]),
        ("ECAPA-TDNN\nSV", COLORS["green"], COLORS["green_edge"]),
        ("Decision", COLORS["orange"], COLORS["orange_edge"]),
        ("UI / CSV\nLog", COLORS["gray"], COLORS["gray_edge"]),
    ]

    x0 = 0.35
    xs = []

    for i, (label, fc, ec) in enumerate(blocks):
        x = x0 + i * (w + gap)
        xs.append(x)
        box(ax, x, y, w, h, label, fc, ec, fontsize=8.4)

    for i in range(len(xs) - 1):
        arrow(
            ax,
            (xs[i] + w, y + h / 2),
            (xs[i + 1], y + h / 2),
            lw=1.25,
            ms=10,
        )

    # Minimal annotations, no long descriptive sentence inside the figure.
    box(
        ax,
        xs[2] + 0.08,
        0.52,
        1.75,
        0.55,
        'Transcript\ncontains "có mặt"',
        COLORS["yellow"],
        COLORS["yellow_edge"],
        fontsize=7.7,
        lw=1.2,
    )

    box(
        ax,
        xs[4] - 0.05,
        0.52,
        1.9,
        0.55,
        "Voice matches\nclaimed identity",
        COLORS["green"],
        COLORS["green_edge"],
        fontsize=7.7,
        lw=1.2,
    )

    arrow(
        ax,
        (xs[2] + w / 2, y),
        (xs[2] + 0.95, 1.07),
        text="text",
        dx=0.18,
        dy=0.02,
        lw=1.05,
        ms=9,
    )

    arrow(
        ax,
        (xs[4] + w / 2, y),
        (xs[4] + 0.9, 1.07),
        text="embedding",
        dx=0.32,
        dy=0.02,
        lw=1.05,
        ms=9,
    )

    save_figure(fig, "fig1_system_architecture")
    plt.close(fig)


# ==========================================================
# FIGURE 2: ATTENDANCE DECISION FLOWCHART
# ==========================================================

def draw_decision_flowchart():
    """
    Compact flowchart with clean branches.

    Intended LaTeX usage:
    \\begin{figure}[t]
        \\centering
        \\includegraphics[width=\\linewidth]{figures/fig2_decision_flowchart.pdf}
        \\caption{Decision logic of the attendance verification pipeline.}
        \\label{fig:decision_flowchart}
    \\end{figure}
    """

    fig, ax = init_canvas(
        width=6.0,
        height=6.6,
        xlim=(0, 8),
        ylim=(0, 10),
    )

    # Main vertical path
    box(
        ax,
        3.0,
        8.75,
        2.0,
        0.58,
        "Start",
        COLORS["gray"],
        COLORS["gray_edge"],
        fontsize=8.5,
        radius=0.18,
    )

    box(
        ax,
        2.45,
        7.65,
        3.1,
        0.68,
        "Claim identity\nand record speech",
        COLORS["blue"],
        COLORS["blue_edge"],
        fontsize=8.2,
    )

    box(
        ax,
        2.45,
        6.55,
        3.1,
        0.68,
        "PhoWhisper ASR\ntranscription",
        COLORS["purple"],
        COLORS["purple_edge"],
        fontsize=8.2,
    )

    diamond(
        ax,
        4.0,
        5.25,
        2.5,
        1.05,
        'Keyword\n"có mặt"\ndetected?',
        COLORS["yellow"],
        COLORS["yellow_edge"],
        fontsize=8.0,
    )

    diamond(
        ax,
        4.0,
        3.45,
        2.5,
        1.05,
        "Speaker\nverified?",
        COLORS["green"],
        COLORS["green_edge"],
        fontsize=8.0,
    )

    # Terminal states
    box(
        ax,
        0.45,
        4.87,
        1.95,
        0.62,
        "MISSING\nKEYWORD",
        COLORS["red"],
        COLORS["red_edge"],
        fontsize=7.9,
    )

    box(
        ax,
        0.45,
        3.07,
        1.95,
        0.62,
        "VOICE\nMISMATCH",
        COLORS["red"],
        COLORS["red_edge"],
        fontsize=7.9,
    )

    box(
        ax,
        5.95,
        3.07,
        1.6,
        0.62,
        "PRESENT",
        COLORS["green"],
        COLORS["green_edge"],
        fontsize=8.2,
        weight="bold",
    )

    # Vertical arrows
    arrow(ax, (4.0, 8.75), (4.0, 8.33), lw=1.2, ms=9)
    arrow(ax, (4.0, 7.65), (4.0, 7.23), lw=1.2, ms=9)
    arrow(ax, (4.0, 6.55), (4.0, 5.82), lw=1.2, ms=9)
    arrow(
        ax,
        (4.0, 4.72),
        (4.0, 3.98),
        text="Yes",
        dx=0.35,
        dy=0,
        lw=1.2,
        ms=9,
    )

    # No branches
    arrow(
        ax,
        (2.75, 5.25),
        (2.4, 5.18),
        text="No",
        dx=-0.05,
        dy=0.23,
        lw=1.2,
        ms=9,
    )
    arrow(
        ax,
        (2.75, 3.45),
        (2.4, 3.38),
        text="No",
        dx=-0.05,
        dy=0.23,
        lw=1.2,
        ms=9,
    )

    # Yes branch to PRESENT: horizontal, clean.
    arrow(
        ax,
        (5.25, 3.45),
        (5.95, 3.38),
        text="Yes",
        dx=0.0,
        dy=0.25,
        lw=1.2,
        ms=9,
    )

    save_figure(fig, "fig2_decision_flowchart")
    plt.close(fig)


# ==========================================================
# FIGURE 3: SPEAKER VERIFICATION SCORING
# ==========================================================

def draw_speaker_verification_scoring():
    """
    Clean speaker verification scoring diagram.

    Intended LaTeX usage:
    \\begin{figure*}[t]
        \\centering
        \\includegraphics[width=0.9\\textwidth]{figures/fig3_speaker_verification_scoring.pdf}
        \\caption{Speaker verification scoring based on claimed-speaker similarity and impostor margin.}
        \\label{fig:sv_scoring}
    \\end{figure*}
    """

    fig, ax = init_canvas(
        width=10.2,
        height=4.4,
        xlim=(0, 12),
        ylim=(0, 6),
    )

    # Left side
    box(
        ax,
        0.35,
        3.05,
        1.55,
        0.75,
        "Input\nAudio",
        COLORS["gray"],
        COLORS["gray_edge"],
        fontsize=8.6,
    )

    box(
        ax,
        2.35,
        3.05,
        1.8,
        0.75,
        "ECAPA-TDNN\nEmbedding",
        COLORS["green"],
        COLORS["green_edge"],
        fontsize=8.4,
    )

    arrow(ax, (1.9, 3.43), (2.35, 3.43), lw=1.2, ms=9)

    # Profile comparison
    box(
        ax,
        5.0,
        4.15,
        2.25,
        0.68,
        "Claimed\nProfile",
        COLORS["blue"],
        COLORS["blue_edge"],
        fontsize=8.2,
    )

    box(
        ax,
        5.0,
        2.55,
        2.25,
        0.68,
        "Other\nProfiles",
        COLORS["orange"],
        COLORS["orange_edge"],
        fontsize=8.2,
    )

    arrow(ax, (4.15, 3.43), (5.0, 4.47), text="cosine", dx=0.0, dy=0.18, lw=1.1, ms=9)
    arrow(ax, (4.15, 3.43), (5.0, 2.89), text="max cosine", dx=0.1, dy=-0.22, lw=1.1, ms=9)

    # Scores
    box(
        ax,
        8.1,
        4.15,
        1.35,
        0.68,
        r"$S_{claim}$",
        COLORS["blue"],
        COLORS["blue_edge"],
        fontsize=11,
    )

    box(
        ax,
        8.1,
        2.55,
        1.35,
        0.68,
        r"$S_{imp}$",
        COLORS["orange"],
        COLORS["orange_edge"],
        fontsize=11,
    )

    arrow(ax, (7.25, 4.49), (8.1, 4.49), lw=1.1, ms=9)
    arrow(ax, (7.25, 2.89), (8.1, 2.89), lw=1.1, ms=9)

    # Margin and rule
    box(
        ax,
        10.1,
        3.35,
        1.55,
        0.82,
        r"$m = S_{claim}$" + "\n" + r"$- S_{imp}$",
        COLORS["yellow"],
        COLORS["yellow_edge"],
        fontsize=8.8,
    )

    arrow(ax, (9.45, 4.49), (10.1, 3.92), lw=1.1, ms=9)
    arrow(ax, (9.45, 2.89), (10.1, 3.57), lw=1.1, ms=9)

    box(
        ax,
        4.45,
        0.92,
        3.1,
        0.8,
        r"Accept if $S_{claim} \geq \tau_s$ and $m \geq \tau_m$"
        + "\n"
        + r"$(\tau_s=0.35,\ \tau_m=0.05)$",
        COLORS["green"],
        COLORS["green_edge"],
        fontsize=8.3,
    )

    arrow(ax, (10.85, 3.35), (7.55, 1.35), lw=1.1, ms=9)

    save_figure(fig, "fig3_speaker_verification_scoring")
    plt.close(fig)


# ==========================================================
# FIGURE 4: LIVE ECAPA SCORES
# ==========================================================

def draw_live_ecapa_scores():
    """
    Final live ECAPA score figure.
    """

    students = [
        "student_001",
        "student_002",
        "student_004",
        "student_006",
        "student_003",
        "student_005",
    ]

    scores = [
        0.778775,
        0.310641,
        0.272454,
        0.202484,
        0.190649,
        0.179310,
    ]

    fig, ax = plt.subplots(figsize=(7.2, 3.9))

    y = np.arange(len(students))

    colors = [
        COLORS["green"] if sid == "student_001" else COLORS["gray"]
        for sid in students
    ]

    edge_colors = [
        COLORS["green_edge"] if sid == "student_001" else COLORS["gray_edge"]
        for sid in students
    ]

    bars = ax.barh(
        y,
        scores,
        color=colors,
        edgecolor=edge_colors,
        linewidth=1.1,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(students)
    ax.invert_yaxis()

    ax.set_xlabel("Cosine similarity")
    ax.set_xlim(0, 0.9)

    ax.axvline(
        0.35,
        linestyle="--",
        linewidth=1.1,
        color=COLORS["red_edge"],
        label=r"$\tau_s = 0.35$",
    )

    for bar, score in zip(bars, scores):
        ax.text(
            score + 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.3f}",
            va="center",
            ha="left",
            fontsize=8,
        )

    ax.grid(axis="x", linestyle="--", alpha=0.28)
    ax.legend(loc="lower right", fontsize=8, frameon=True)

    ax.set_title("Live ECAPA Similarity Scores for a student_001 Utterance", fontsize=10)

    save_figure(fig, "fig4_live_ecapa_scores")
    plt.close(fig)


# ==========================================================
# MAIN
# ==========================================================

def main():
    ensure_output_dir()

    print("\nGenerating improved paper-quality figures...")
    print(f"Output directory: {FIG_DIR}")

    draw_system_architecture()
    draw_decision_flowchart()
    draw_speaker_verification_scoring()
    draw_live_ecapa_scores()

    print("\nDone.")
    print("Generated figures:")
    print("- fig1_system_architecture.png / .pdf")
    print("- fig2_decision_flowchart.png / .pdf")
    print("- fig3_speaker_verification_scoring.png / .pdf")
    print("- fig4_live_ecapa_scores.png / .pdf")


if __name__ == "__main__":
    main()