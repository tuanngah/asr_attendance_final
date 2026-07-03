from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "paper" / "figures"

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

RECORDINGS_CSV = METADATA_DIR / "recordings.csv"
ENROLLMENT_CSV = METADATA_DIR / "enrollment_manifest.csv"
TEST_CSV = METADATA_DIR / "test_manifest.csv"


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)


COLORS = {
    "attendance": "#DFF2E1",
    "midterm": "#D9EAF7",
    "enrollment": "#DFF2E1",
    "test": "#FFF0D9",
    "unused": "#EAEAEA",
    "mfcc": "#FCE2E2",
    "ecapa": "#DFF2E1",
    "edge": "#333333",
    "threshold": "#C62828",
}


def ensure_output_dir():
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(fig, filename_stem: str):
    png_path = FIG_DIR / f"{filename_stem}.png"
    pdf_path = FIG_DIR / f"{filename_stem}.pdf"

    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")

    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV file: {path}")

    return pd.read_csv(path)


# ==========================================================
# FIGURE 5: DATASET DISTRIBUTION BY STUDENT AND SOURCE
# ==========================================================

def draw_dataset_distribution():
    df = load_csv(RECORDINGS_CSV)

    # Expected columns:
    # recording_id, student_id, source, category, utterance_id, take, ...
    counts = (
        df.groupby(["student_id", "source"])
        .size()
        .reset_index(name="count")
    )

    pivot = counts.pivot(
        index="student_id",
        columns="source",
        values="count",
    ).fillna(0)

    # Make order stable.
    pivot = pivot.sort_index()

    sources = list(pivot.columns)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    bottom = np.zeros(len(pivot))

    color_map = {
        "attendance_extra": COLORS["attendance"],
        "midterm": COLORS["midterm"],
    }

    for source in sources:
        values = pivot[source].values

        ax.bar(
            pivot.index,
            values,
            bottom=bottom,
            label=source,
            color=color_map.get(source, "#EAEAEA"),
            edgecolor=COLORS["edge"],
            linewidth=0.8,
        )

        bottom += values

    ax.set_title("Audio Dataset Distribution by Student and Source")
    ax.set_xlabel("Student ID")
    ax.set_ylabel("Number of audio files")
    ax.legend(title="Source", fontsize=8, title_fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    for i, total in enumerate(bottom):
        ax.text(
            i,
            total + 1,
            f"{int(total)}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.xticks(rotation=25, ha="right")

    save_figure(fig, "fig5_dataset_distribution")
    plt.close(fig)


# ==========================================================
# FIGURE 6: SPLIT DISTRIBUTION BY STUDENT
# ==========================================================

def draw_split_distribution():
    df = load_csv(RECORDINGS_CSV)

    if "split" not in df.columns:
        raise ValueError("recordings.csv must contain a 'split' column.")

    counts = (
        df.groupby(["student_id", "split"])
        .size()
        .reset_index(name="count")
    )

    pivot = counts.pivot(
        index="student_id",
        columns="split",
        values="count",
    ).fillna(0)

    pivot = pivot.sort_index()

    preferred_order = ["enrollment", "test", "unused"]
    splits = [s for s in preferred_order if s in pivot.columns]
    splits += [s for s in pivot.columns if s not in splits]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    bottom = np.zeros(len(pivot))

    color_map = {
        "enrollment": COLORS["enrollment"],
        "test": COLORS["test"],
        "unused": COLORS["unused"],
    }

    for split in splits:
        values = pivot[split].values

        ax.bar(
            pivot.index,
            values,
            bottom=bottom,
            label=split,
            color=color_map.get(split, "#EAEAEA"),
            edgecolor=COLORS["edge"],
            linewidth=0.8,
        )

        bottom += values

    ax.set_title("Enrollment, Test, and Unused Split by Student")
    ax.set_xlabel("Student ID")
    ax.set_ylabel("Number of audio files")
    ax.legend(title="Split", fontsize=8, title_fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    for i, total in enumerate(bottom):
        ax.text(
            i,
            total + 1,
            f"{int(total)}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.xticks(rotation=25, ha="right")

    save_figure(fig, "fig6_data_split_by_student")
    plt.close(fig)


# ==========================================================
# FIGURE 7: MFCC VS ECAPA LIVE COMPARISON
# ==========================================================

def draw_mfcc_vs_ecapa_live_comparison():
    """
    Values are taken from the live microphone tests.

    MFCC live debug:
    - score_claim    = -0.088386
    - score_impostor = 0.446092
    - margin         = -0.534478

    ECAPA live debug:
    - score_claim    = 0.778775
    - score_impostor = 0.310641
    - margin         = 0.468135

    This figure shows why MFCC was not used as the final speaker verification
    method for the live microphone demo.
    """

    methods = ["MFCC baseline", "ECAPA final"]

    score_claim = [-0.088386, 0.778775]
    score_impostor = [0.446092, 0.310641]
    margin = [-0.534478, 0.468135]

    x = np.arange(len(methods))
    width = 0.24

    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    b1 = ax.bar(
        x - width,
        score_claim,
        width,
        label="Score claim",
        color="#D9EAF7",
        edgecolor=COLORS["edge"],
        linewidth=0.8,
    )

    b2 = ax.bar(
        x,
        score_impostor,
        width,
        label="Score impostor",
        color="#FFF0D9",
        edgecolor=COLORS["edge"],
        linewidth=0.8,
    )

    b3 = ax.bar(
        x + width,
        margin,
        width,
        label="Margin",
        color="#DFF2E1",
        edgecolor=COLORS["edge"],
        linewidth=0.8,
    )

    ax.axhline(
        0.35,
        linestyle="--",
        linewidth=1.2,
        color=COLORS["threshold"],
        label="ECAPA score threshold = 0.35",
    )

    ax.axhline(
        0.05,
        linestyle=":",
        linewidth=1.2,
        color="#6A4C93",
        label="ECAPA margin threshold = 0.05",
    )

    ax.set_title("Live Speaker Verification: MFCC Baseline vs ECAPA Final")
    ax.set_ylabel("Cosine similarity / margin")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    def annotate_bars(bars):
        for bar in bars:
            height = bar.get_height()
            y = height + 0.025 if height >= 0 else height - 0.065

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y,
                f"{height:.3f}",
                ha="center",
                va="bottom" if height >= 0 else "top",
                fontsize=8,
            )

    annotate_bars(b1)
    annotate_bars(b2)
    annotate_bars(b3)

    ax.text(
        0.5,
        -0.22,
        "Test condition: live microphone audio from student_001.",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=9,
        style="italic",
    )

    save_figure(fig, "fig7_mfcc_vs_ecapa_live_comparison")
    plt.close(fig)


# ==========================================================
# FIGURE 8: FINAL DEMO DECISION SUMMARY
# ==========================================================

def draw_final_demo_decision_summary():
    """
    A compact figure summarizing three final live demo scenarios.
    """

    scenarios = [
        "Correct identity\nstudent_001",
        "Wrong claim\nstudent_002",
        "Wrong claim\nstudent_003",
    ]

    accepted = [1, 0, 0]

    labels = [
        "PRESENT",
        "VOICE_MISMATCH",
        "VOICE_MISMATCH",
    ]

    transcript_ok = [1, 1, 1]

    fig, ax = plt.subplots(figsize=(8.5, 4.2))

    x = np.arange(len(scenarios))

    bars = ax.bar(
        x,
        accepted,
        color=["#DFF2E1", "#FCE2E2", "#FCE2E2"],
        edgecolor=COLORS["edge"],
        linewidth=0.9,
    )

    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Accepted decision")
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Reject", "Accept"])
    ax.set_title("Final Live Demo Attendance Decisions")
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    for i, bar in enumerate(bars):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            accepted[i] + 0.06,
            labels[i],
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            0.08,
            'Keyword\n"có mặt"\ndetected',
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.text(
        0.5,
        -0.25,
        "All three cases contained the attendance keyword; only the correct speaker identity was accepted.",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=9,
        style="italic",
    )

    save_figure(fig, "fig8_final_demo_decisions")
    plt.close(fig)


# ==========================================================
# MAIN
# ==========================================================

def main():
    ensure_output_dir()

    print("\nGenerating data and result figures...")
    print(f"Output directory: {FIG_DIR}")

    draw_dataset_distribution()
    draw_split_distribution()
    draw_mfcc_vs_ecapa_live_comparison()
    draw_final_demo_decision_summary()

    print("\nDone.")
    print("Generated figures:")
    print("- fig5_dataset_distribution.png / .pdf")
    print("- fig6_data_split_by_student.png / .pdf")
    print("- fig7_mfcc_vs_ecapa_live_comparison.png / .pdf")
    print("- fig8_final_demo_decisions.png / .pdf")


if __name__ == "__main__":
    main()