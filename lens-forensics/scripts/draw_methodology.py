"""Draw the implemented GPU fusion experiment as a publication-ready flowchart."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def main():
    output = Path("docs/diagrams")
    output.mkdir(parents=True, exist_ok=True)
    figure, ax = plt.subplots(figsize=(12, 12))
    ax.set(xlim=(0, 12), ylim=(0, 12))
    ax.axis("off")
    figure.patch.set_facecolor("white")

    def box(x, y, width, height, title, detail, color="#eaf2f7"):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=.12",
                                   facecolor=color, edgecolor="#31546c", linewidth=1.1))
        ax.text(x + width / 2, y + height * .72, title, ha="center", va="center",
                fontsize=12, fontweight="bold", color="#173449")
        ax.text(x + width / 2, y + height * .32, detail, ha="center", va="center",
                fontsize=10, color="#294657", linespacing=1.5)

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="-|>", color="#537384", lw=1.4))

    ax.text(6, 11.7, "LENS methodology", ha="center", fontsize=23, fontweight="bold", color="#173449")
    box(2, 10.2, 8, .9, "OpenSDID SD1.5 · 5,000 images",
        "Source ID and pixel-duplicate checks · partial-edit masks")
    box(2, 8.7, 8, .9, "Partition before model fitting",
        "3,500 train · 750 validation · 750 test", "#e5f3ee")
    arrow((6, 10.08), (6, 9.73))
    branches = [
        (.3, "Frequency descriptors", "Full resolution · 8 × 8 patches\nDCT and Haar features"),
        (4.3, "CLIP ViT-L/14", "224 × 224 padded full frame\nFrozen encoder · RTX 4070"),
        (8.3, "DINOv2 ViT-B/14", "224 × 224 padded full frame\nFrozen encoder · RTX 4070"),
    ]
    for x, title, detail in branches:
        box(x, 6.8, 3.4, 1.05, title, detail)
        arrow((6, 8.58), (x + 1.7, 7.98))
    box(.3, 4.95, 3.4, 1.05, "C2 image score",
        "Train patch LightGBM\nMean + smoothed top-quarter")
    for x, name in [(4.3, "CLIP"), (8.3, "DINOv2")]:
        box(x, 4.95, 3.4, 1.05, name + " image score",
            "768-d embedding · L2 normalize\nTrain logistic regression")
    for x, _, _ in branches:
        arrow((x + 1.7, 6.68), (x + 1.7, 6.13))
        arrow((x + 1.7, 4.83), (6, 4.18))
    box(2, 3.1, 8, .95, "Validation selects fusion weights and thresholds",
        "0.7 C2 + 0.2 CLIP + 0.1 DINOv2\nYouden cutoff · matched validation sensitivity", "#e5f3ee")
    box(2, 1.55, 8, .9, "Evaluate frozen choices on the 750 test images",
        "AUROC · small-edit AUROC · false positives · missed edits\nPaired bootstrap confidence intervals")
    arrow((6, 2.98), (6, 2.58))
    ax.text(6, .5, "Masks supervise C2 training and define edit-size groups.\n"
            "Probe fitting runs on CPU. Global encoders remain frozen.",
            ha="center", fontsize=10, color="#537384")
    for extension in ("png", "pdf", "svg"):
        path = output / f"methodology.{extension}"
        figure.savefig(path, dpi=240, bbox_inches="tight")
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(figure)


if __name__ == "__main__":
    main()
