"""Plot cumulative and segment errors from evaluate.py's gap 4 CSVs."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTPUT = Path(__file__).resolve().parent / "graphs"
DATA = OUTPUT.parents[1] / "evaluation"


def plot_errors(fig, kind, title, xlabel, columns, seq="00"):
    folder = DATA / seq
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.105, right=.98, bottom=.29, top=.77, wspace=.4)
    fig.suptitle(f"Sequence {seq} — {title}", fontsize=14, weight="bold")
    cumulative = kind == "cate"
    for model, label, color, marker in [
        ("vo", "VO", "#2463a2", "o"),
        ("dpc", "Our DPC-Net", "#c44916", "s"),
        ("original", "Original DPC-Net", "#298047", "^"),
    ]:
        if model == "original" and not (folder / f"original_direct_gap4_{kind}.csv").exists():
            continue
        data = np.genfromtxt(folder / f"{model}_direct_gap4_{kind}.csv",
                             delimiter=",", names=True)
        x = data["frame" if cumulative else "length_m"]
        for ax, (field, ylabel) in zip(axes, columns):
            ax.plot(x, data[field], label=label, color=color, lw=2,
                    marker=None if cumulative else marker, markersize=4)
            ax.set_ylabel(ylabel)
    metric = "Cumulative Error Norm" if cumulative else "error"
    for ax, component in zip(axes, ["Translational", "Rotational"]):
        ax.set_title(f"{component} {metric}", fontsize=11)
        ax.set_xlabel(xlabel)
        ax.grid(color="#dee3eb", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
        if cumulative:
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter("{x:,.0f}")
        else:
            ax.set_xticks(x)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               ncol=3, frameon=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", default="00", help="KITTI sequence ID (default: 00)")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(16, 3.4))
    left, right = fig.subfigures(1, 2)
    plot_errors(left, "cate", "Cumulative Errors", "Timestep",
                [("translation_m", "Cumulative Error Norm (m)"),
                 ("rotation_deg", "Cumulative Error Norm (deg)")], seq=args.seq)
    plot_errors(right, "segments", "Segment Errors", "Segment length (m)",
                [("translation_percent", "Average error (%)"),
                 ("rotation_deg_per_m", "Average error (deg/m)")], seq=args.seq)
    for extension in ("svg", "pdf", "png"):
        fig.savefig(OUTPUT / f"sequence_{args.seq}.{extension}", dpi=300)
    plt.close(fig)
