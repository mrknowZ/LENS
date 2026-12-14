"""Generate the standalone LENS robustness chart and report from frozen scores."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from scripts.evaluate_robustness import CONDITIONS, ROOT

LABELS = ("Clean", "JPEG 90", "JPEG 70", "JPEG 50", "Resize 50%", "Resize 25%")
METHODS = {
    "C2": ("C2", "#a74629", "s"),
    "frozen_fusion": ("LENS fusion", "#176778", "o"),
}


def chart(results, destination):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.45))
        fig.subplots_adjust(left=.075, bottom=.21, right=.98, top=.74, wspace=.24)
        fig.text(.075, .93, "LENS under JPEG compression and resizing",
                 fontsize=19, weight="bold", color="#14252e")
        fig.text(.075, .86, "750 OpenSDID test images · thresholds fixed on 750 clean calibration images",
                 fontsize=10, color="#445863")
        for axis, metric, title, reference, reference_label in zip(
            axes, ("auc", "fpr"), ("Overall AUROC", "False-positive rate"),
            (.5, .05), ("Chance AUROC", "Clean calibration budget")
        ):
            axis.set_title(title, loc="left", weight="bold", pad=10)
            axis.set_ylim(0, 1.02)
            axis.set_yticks([0, .25, .5, .75, 1])
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            axis.set_xticks(range(len(LABELS)), LABELS, rotation=24, ha="right")
            axis.tick_params(axis="both", length=0, pad=6, labelcolor="#334650")
            axis.grid(axis="y", color="#e0e7ea", linewidth=.8)
            axis.set_axisbelow(True)
            for spine in axis.spines.values():
                spine.set_visible(False)
            for key, (label, color, marker) in METHODS.items():
                y = [results[condition][key]["all_test"][metric] for condition in CONDITIONS]
                axis.plot(range(len(y)), y, color=color, marker=marker, label=label,
                          linewidth=2.4, markersize=6)
            axis.axhline(reference, linestyle="--", color="#667781", linewidth=.9)
            axis.text(4.99, reference + .045, reference_label, fontsize=8, ha="right",
                      color="#445863")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .012),
                   ncols=2, frameon=False)
        for extension in ("png", "pdf"):
            fig.savefig(destination / f"lens-robustness.{extension}", dpi=300,
                        facecolor="white", metadata={"Title": "LENS robustness on OpenSDID"})
        plt.close(fig)


def report(metrics, destination):
    results = metrics["conditions"]
    lines = [
        "# LENS robustness on OpenSDID",
        "",
        "JPEG compression and downsampling reduced discrimination for both frozen methods. "
        "LENS fusion ranked images better than C2 under every tested transformation, while "
        "its clean operating threshold produced more false positives in every degraded condition.",
        "",
        "![Overall AUROC and false-positive rate by transformation](lens-robustness.png)",
        "",
        "## Protocol",
        "",
        "The same 750 images were scored in all six conditions, with 458 manipulated images "
        "and 292 authentic images. The small-edit analysis pairs the 144 images with 1–5% "
        "edited area with all 292 authentic images. JPEG was re-encoded at qualities 90, 70 "
        "and 50 with 4:2:0 chroma subsampling. Resize conditions scale each dimension to "
        "50% or 25% using bicubic interpolation, then save as PNG without upscaling.",
        "",
        f"Thresholds were {metrics['thresholds']['C2']:.6f} for C2 and "
        f"{metrics['thresholds']['frozen_fusion']:.6f} for LENS fusion "
        "(0.70 C2 + 0.20 CLIP + 0.10 DINOv2). Each cutoff maximized recall with a 5% "
        "false-positive budget on 750 clean local calibration images. Both cutoffs yielded "
        "15/306 calibration false positives and were held fixed across conditions. "
        "The cross-model comparison calibrates on 161 official-test-origin images, "
        "so its fixed-threshold rates can differ.",
        "",
        "## Results",
        "",
        "| Condition | Method | Overall AUROC | Small-edit AUROC | Small-edit recall | False-positive rate |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for condition, label in zip(CONDITIONS, LABELS):
        for key, (method, _, _) in METHODS.items():
            overall = results[condition][key]["all_test"]
            small = results[condition][key]["test_1_to_5pct"]
            lines.append(
                f"| {label} | {method} | {overall['auc']:.3f} | {small['auc']:.3f} | "
                f"{small['tpr']:.1%} ({small['tp']}/{small['tp'] + small['fn']}) | "
                f"{overall['fpr']:.1%} ({overall['fp']}/{overall['fp'] + overall['tn']}) |"
            )
    lines += [
        "",
        "LENS fusion's overall AUROC fell from 0.917 clean to 0.720–0.760 after "
        "transformation. Its small-edit AUROC fell from 0.886 to 0.636–0.686. "
        "With resizing, its small-edit recall rose from 31.9% to 77.1% and 86.8%, "
        "while the false-positive rate increased from 4.1% to 52.4% and 72.6%. "
        "C2 flagged 91.1% and 96.2% of authentic images at those resize levels. "
        "The paired recall and false-positive rates show how often the unchanged thresholds "
        "flagged both authentic and manipulated images after resizing.",
        "",
        "The table gives exploratory point estimates on the previously inspected local test split. "
        "Clean scores come from the frozen cache. Three image reruns matched C2 exactly "
        "and differed by at most 0.00048 across the encoder scores.",
        "",
        "[Metrics](../../outputs/robustness/metrics.json) · "
        "[Score archive](../../outputs/robustness/scores.npz) · "
        "[PDF figure](lens-robustness.pdf)",
        "",
    ]
    (destination / "lens-robustness-findings.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    metrics = json.loads((ROOT / "outputs/robustness/metrics.json").read_text())
    destination = ROOT / "docs/research"
    assert tuple(metrics["conditions"]) == CONDITIONS
    chart(metrics["conditions"], destination)
    report(metrics, destination)


if __name__ == "__main__":
    main()
