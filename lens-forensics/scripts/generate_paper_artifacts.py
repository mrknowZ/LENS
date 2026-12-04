"""Generate 300-DPI vector PDF figures and LaTeX tables from real LENS ablation outputs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import render_heatmap_rgb, render_localization_overlay

BIN_ORDER = ["0-1%", "1-2.5%", "2.5-5%", "5-10%", "10-20%", ">20%"]


def _latex_escape(text: Any) -> str:
    s = str(text)
    replacements = [
        ("\\", "\\textbackslash{}"),
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("{", "\\{"),
        ("}", "\\}"),
        ("~", "\\textasciitilde{}"),
        ("^", "\\textasciicircum{}"),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    return s


def _fmt_float(val: Any, digits: int = 3) -> str:
    if val is None:
        return "---"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "---"
    if math.isnan(f) or math.isinf(f):
        return "---"
    return f"{f:.{digits}f}"


def _fmt_ci(est: Any, lo: Any, hi: Any, digits: int = 3) -> str:
    e_s = _fmt_float(est, digits)
    if e_s == "---":
        return "---"
    lo_s = _fmt_float(lo, digits)
    hi_s = _fmt_float(hi, digits)
    if lo_s == "---" or hi_s == "---":
        return e_s
    return f"{e_s} [{lo_s}, {hi_s}]"


def _fmt_pval(val: Any) -> str:
    if val is None:
        return "---"
    try:
        p = float(val)
    except (TypeError, ValueError):
        return "---"
    if math.isnan(p) or math.isinf(p):
        return "---"
    if p < 1e-4:
        return "$<$1e-4"
    return f"{p:.4f}"


def _plot_mask_area_dilution_curve(
    table1_df: pd.DataFrame,
    table2_df: pd.DataFrame,
    out_path: Path,
    dpi: int = 300,
) -> None:
    """Plot 2-panel mask-area dilution curve (pooling operators & baseline comparison)."""
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig, (ax_pool, ax_base) = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=True)
    x = np.arange(len(BIN_ORDER))

    # Left panel: Table 2 dilution mechanism (fixed patch features)
    pool_styles = {
        "Mean": {"color": "#64748b", "marker": "o", "ls": "--", "lw": 2.0},
        "Max": {"color": "#f97316", "marker": "s", "ls": "-.", "lw": 1.7},
        "TopK(alpha=0.01)": {"color": "#2563eb", "marker": "^", "ls": "-", "lw": 1.9},
        "TopK(alpha=0.05)": {"color": "#dc2626", "marker": "D", "ls": "-", "lw": 2.3},
        "TopK(alpha=0.10)": {"color": "#9333ea", "marker": "v", "ls": ":", "lw": 1.6},
        "TopK(alpha=0.25)": {"color": "#0891b2", "marker": "P", "ls": ":", "lw": 1.6},
        "TextureWeightedTopK(alpha=0.05)": {"color": "#16a34a", "marker": "*", "ls": "-", "lw": 2.0},
    }

    ax_pool.axvspan(-0.35, 2.35, color="#fef2f2", alpha=0.85, zorder=0, label="<=5% Small-Edit Regime")
    for p_name, style in pool_styles.items():
        sub = table2_df[table2_df["pooling_method"] == p_name]
        if sub.empty:
            continue
        sub_map = sub.set_index("area_bin")
        ys = np.array(
            [float(sub_map.loc[b, "auroc"]) if b in sub_map.index else np.nan for b in BIN_ORDER],
            dtype=np.float64,
        )
        lo = np.array(
            [float(sub_map.loc[b, "auroc_ci_low"]) if b in sub_map.index else np.nan for b in BIN_ORDER],
            dtype=np.float64,
        )
        hi = np.array(
            [float(sub_map.loc[b, "auroc_ci_high"]) if b in sub_map.index else np.nan for b in BIN_ORDER],
            dtype=np.float64,
        )
        valid = np.isfinite(ys)
        if not np.any(valid):
            continue
        ax_pool.plot(
            x[valid],
            ys[valid],
            label=p_name,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["ls"],
            linewidth=style["lw"],
            markersize=5.5,
        )
        if p_name in ("Mean", "TopK(alpha=0.05)"):
            ci_ok = valid & np.isfinite(lo) & np.isfinite(hi)
            if np.any(ci_ok):
                ax_pool.fill_between(x[ci_ok], lo[ci_ok], hi[ci_ok], color=style["color"], alpha=0.14)

    ax_pool.axhline(0.5, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax_pool.set_xticks(x)
    ax_pool.set_xticklabels(BIN_ORDER, rotation=18)
    ax_pool.set_ylim(0.35, 1.04)
    ax_pool.set_xlabel("Edited Mask-Area Bin")
    ax_pool.set_ylabel("Image-Level AUROC (95% CI)")
    ax_pool.set_title("(a) Evidence Dilution Mechanism (Fixed Patch Cues)")
    ax_pool.grid(True, linestyle="--", alpha=0.35)
    ax_pool.legend(loc="lower right", fontsize=7.5, frameon=True)

    # Right panel: Table 1 LENS vs baselines
    base_styles = {
        "LENS": {"color": "#dc2626", "marker": "D", "ls": "-", "lw": 2.4},
        "NPR": {"color": "#2563eb", "marker": "o", "ls": "--", "lw": 1.9},
        "TruFor": {"color": "#16a34a", "marker": "s", "ls": "-.", "lw": 1.9},
        "AEROBLADE": {"color": "#9333ea", "marker": "^", "ls": ":", "lw": 1.8},
        "CLIP-Probe": {"color": "#d97706", "marker": "v", "ls": ":", "lw": 1.8},
    }

    ax_base.axvspan(-0.35, 2.35, color="#fef2f2", alpha=0.85, zorder=0, label="<=5% Small-Edit Regime")
    for m_name, style in base_styles.items():
        sub = table1_df[table1_df["method"] == m_name]
        if sub.empty or not bool(sub["available"].any()):
            continue
        sub_map = sub.set_index("area_bin")
        ys = np.array(
            [float(sub_map.loc[b, "auroc"]) if b in sub_map.index else np.nan for b in BIN_ORDER],
            dtype=np.float64,
        )
        lo = np.array(
            [float(sub_map.loc[b, "auroc_ci_low"]) if b in sub_map.index else np.nan for b in BIN_ORDER],
            dtype=np.float64,
        )
        hi = np.array(
            [float(sub_map.loc[b, "auroc_ci_high"]) if b in sub_map.index else np.nan for b in BIN_ORDER],
            dtype=np.float64,
        )
        valid = np.isfinite(ys)
        if not np.any(valid):
            continue
        ax_base.plot(
            x[valid],
            ys[valid],
            label=m_name,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["ls"],
            linewidth=style["lw"],
            markersize=5.5,
        )
        ci_ok = valid & np.isfinite(lo) & np.isfinite(hi)
        if np.any(ci_ok):
            ax_base.fill_between(x[ci_ok], lo[ci_ok], hi[ci_ok], color=style["color"], alpha=0.14)

    ax_base.axhline(0.5, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax_base.set_xticks(x)
    ax_base.set_xticklabels(BIN_ORDER, rotation=18)
    ax_base.set_xlabel("Edited Mask-Area Bin")
    ax_base.set_title("(b) LENS vs. Forensic Baselines Across Area Bins")
    ax_base.grid(True, linestyle="--", alpha=0.35)
    ax_base.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_risk_coverage_curve(
    results_json: Dict[str, Any],
    out_path: Path,
    dpi: int = 300,
) -> None:
    """Plot selective risk-coverage abstention curve comparing Unconditional vs Quality-Mondrian."""
    curves = results_json.get("conformal_curves", {})
    fig, ax = plt.subplots(figsize=(6.4, 4.4))

    styles = {
        "Unconditional": {"color": "#64748b", "ls": "--", "lw": 2.0},
        "Quality-Mondrian": {"color": "#dc2626", "ls": "-", "lw": 2.3},
    }
    for mode, style in styles.items():
        if mode not in curves:
            continue
        c_data = curves[mode]
        cov = np.asarray(c_data.get("coverage", []), dtype=np.float64)
        risk = np.asarray(c_data.get("risk", []), dtype=np.float64)
        if cov.size == 0:
            continue
        aurc = _fmt_float(c_data.get("aurc"), 4)
        c5 = _fmt_float(c_data.get("coverage_at_5pct_risk"), 3)
        ece = _fmt_float(c_data.get("ece"), 3)
        lbl = f"{mode} (AURC={aurc}, Cov@5%={c5}, ECE={ece})"
        ax.plot(cov, risk, label=lbl, color=style["color"], linestyle=style["ls"], linewidth=style["lw"])

    ax.axhline(0.05, color="#0f766e", linestyle=":", linewidth=1.3, label="5% Target Selective Risk")
    ax.set_xlim(0.0, 1.02)
    cur_top = ax.get_ylim()[1]
    ax.set_ylim(0.0, max(0.32, min(1.05, cur_top * 1.25)))
    ax.set_xlabel("Selective Coverage (Fraction Non-Abstained)")
    ax.set_ylabel("Selective Risk (Error Rate)")
    ax.set_title("Stage 5 Conformal Risk-Coverage Abstention Curve")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_qualitative_grid(
    qual_npz_path: Path,
    out_path: Path,
    dpi: int = 300,
) -> None:
    """Plot 4-column qualitative localization grid from real evaluated test samples."""
    if not qual_npz_path.exists():
        raise FileNotFoundError(
            f"Qualitative sample archive not found: {qual_npz_path}. "
            "Run scripts/train_and_ablate.py first."
        )

    with np.load(qual_npz_path, allow_pickle=False) as data:
        categories = [str(x) for x in data["categories"].tolist()]
        rgbs = data["rgbs"]
        gt_masks = data["gt_masks"]
        heatmaps = data["heatmaps"]
        binary_masks = data["binary_masks"]
        probs = data["calibrated_probs"]
        scores = data["anomaly_scores"]
        triage = [str(x) for x in data["triage_labels"].tolist()]
        ratios = data["mask_area_ratios"]

    n_rows = len(categories)
    fig, axes = plt.subplots(n_rows, 4, figsize=(11.2, 2.75 * max(1, n_rows)))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "Input RGB (512x512)",
        "Ground Truth Mask",
        "Fused Anomaly Heatmap",
        "RGB-Guided Overlay + Mask",
    ]

    for row in range(n_rows):
        rgb = rgbs[row]
        gt = gt_masks[row]
        hm = heatmaps[row]
        bm = binary_masks[row]
        hm_rgb = render_heatmap_rgb(hm, rgb.shape[:2])
        ov_rgb = render_localization_overlay(rgb, hm, bm)

        imgs = [rgb, (gt > 0).astype(np.uint8) * 255, hm_rgb, ov_rgb]
        cmaps = [None, "gray", None, None]

        for col in range(4):
            ax = axes[row, col]
            ax.imshow(imgs[col], cmap=cmaps[col])
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(col_titles[col], fontsize=9.5, fontweight="bold")
            if col == 0:
                row_lbl = (
                    f"{categories[row]}\n"
                    f"GT={ratios[row]*100:.2f}% | P={probs[row]:.2f}\n"
                    f"Pred={triage[row]} (s={scores[row]:.2f})"
                )
                ax.set_ylabel(row_lbl, fontsize=7.8, rotation=0, ha="right", va="center", labelpad=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _write_table1_tex(df: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Stratified detection (AUROC [95\\% CI], AP) and localization (Pixel F1) across edit mask-area bins.}",
        "\\label{tab:table1_mask_area}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Method & Area Bin & AUROC [95\\% CI] & AP & TPR@1\\%FPR & Pixel F1 & DeLong $p_{\\text{Holm}}$ \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        avail = bool(r.get("available", True))
        if not avail:
            lines.append(
                f"{_latex_escape(r['method'])} & {_latex_escape(r['area_bin'])} & "
                f"\\multicolumn{{5}}{{c}}{{\\textit{{Unavailable ({_latex_escape(r.get('note', 'GPU/cache required'))})}}}} \\\\"
            )
            continue
        lines.append(
            f"{_latex_escape(r['method'])} & {_latex_escape(r['area_bin'])} & "
            f"{_fmt_ci(r['auroc'], r['auroc_ci_low'], r['auroc_ci_high'])} & "
            f"{_fmt_float(r['ap'])} & {_fmt_float(r['tpr_at_1pct_fpr'])} & "
            f"{_fmt_float(r['pixel_f1'])} & {_fmt_pval(r.get('delong_p_holm_vs_lens'))} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_table2_tex(df: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Evidence dilution mechanism proof holding Stage 2 patch cues fixed across Stage 3 pooling operators.}",
        "\\label{tab:table2_dilution}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Pooling & Area Bin & AUROC [95\\% CI] & AP & $\\Delta$AUROC vs Mean & TPR@1\\%FPR & DeLong $p_{\\text{Holm}}$ \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{_latex_escape(r['pooling_method'])} & {_latex_escape(r['area_bin'])} & "
            f"{_fmt_ci(r['auroc'], r['auroc_ci_low'], r['auroc_ci_high'])} & "
            f"{_fmt_float(r['ap'])} & {_fmt_float(r['delta_auroc_vs_mean'])} & "
            f"{_fmt_float(r['tpr_at_1pct_fpr'])} & {_fmt_pval(r.get('delong_p_holm_vs_mean'))} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_table3_tex(df: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Component ablations (channels, boundary ring $r$, patch size $p$, scorer), E7 4-class triage, and E10 CPU latency.}",
        "\\label{tab:table3_ablation}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "Group & Variant & Overall AUROC & $\\le$5\\% AUROC & Pixel F1 & Boundary F1 & Bal. Acc & Latency (ms) \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        lat_s = (
            f"{_fmt_float(r['latency_ms_mean'], 2)} $\\pm$ {_fmt_float(r['latency_ms_std'], 2)}"
            if _fmt_float(r["latency_ms_mean"], 2) != "---"
            else "---"
        )
        if not bool(r.get("available", True)):
            lines.append(
                f"{_latex_escape(r['ablation_group'])} & {_latex_escape(r['variant'])} & "
                f"\\multicolumn{{6}}{{c}}{{\\textit{{Unavailable ({_latex_escape(r.get('notes', 'cache absent'))})}}}} \\\\"
            )
            continue
        lines.append(
            f"{_latex_escape(r['ablation_group'])} & {_latex_escape(r['variant'])} & "
            f"{_fmt_float(r['overall_auroc'])} & {_fmt_float(r['small_area_auroc'])} & "
            f"{_fmt_float(r['pixel_f1'])} & {_fmt_float(r['boundary_f1'])} & "
            f"{_fmt_float(r['balanced_accuracy'])} & {lat_s} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_table4_tex(df: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Degradation robustness and conformal risk-coverage comparison (Unconditional vs. Quality-Mondrian).}",
        "\\label{tab:table4_robustness_conformal}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "Section & Condition & AUROC & Pixel F1 & ECE & Brier & AURC & Cov@5\\% & Abstain \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{_latex_escape(r['section'])} & {_latex_escape(r['condition'])} & "
            f"{_fmt_float(r['auroc'])} & {_fmt_float(r['pixel_f1'])} & "
            f"{_fmt_float(r['ece'])} & {_fmt_float(r['brier'])} & "
            f"{_fmt_float(r['aurc'], 4)} & {_fmt_float(r['coverage_at_5pct_risk'])} & "
            f"{_fmt_float(r['abstain_rate'])} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_all_artifacts(
    input_dir: Path,
    output_dir: Optional[Path] = None,
    dpi: int = 300,
) -> Dict[str, List[str]]:
    """Read train_and_ablate outputs and generate 300-DPI PDF figures and LaTeX tables."""
    out_root = output_dir if output_dir is not None else input_dir
    fig_dir = out_root / "figures"
    tex_dir = out_root / "tables"

    json_path = input_dir / "ablation_results.json"
    if not json_path.exists():
        raise FileNotFoundError(
            f"Missing {json_path}. Run scripts/train_and_ablate.py before generating paper artifacts."
        )
    results_json = json.loads(json_path.read_text(encoding="utf-8"))

    t1_df = pd.read_csv(input_dir / "table1_mask_area.csv")
    t2_df = pd.read_csv(input_dir / "table2_dilution.csv")
    t3_df = pd.read_csv(input_dir / "table3_ablation.csv")
    t4_df = pd.read_csv(input_dir / "table4_robustness_conformal.csv")

    fig1 = fig_dir / "mask_area_dilution_curve.pdf"
    fig2 = fig_dir / "risk_coverage_abstention_curve.pdf"
    fig3 = fig_dir / "qualitative_localization_grid.pdf"

    _plot_mask_area_dilution_curve(t1_df, t2_df, fig1, dpi=dpi)
    _plot_risk_coverage_curve(results_json, fig2, dpi=dpi)
    _plot_qualitative_grid(input_dir / "qualitative_samples.npz", fig3, dpi=dpi)

    tex1 = tex_dir / "table1_mask_area.tex"
    tex2 = tex_dir / "table2_dilution.tex"
    tex3 = tex_dir / "table3_ablation.tex"
    tex4 = tex_dir / "table4_robustness_conformal.tex"

    _write_table1_tex(t1_df, tex1)
    _write_table2_tex(t2_df, tex2)
    _write_table3_tex(t3_df, tex3)
    _write_table4_tex(t4_df, tex4)

    return {
        "figures": [str(fig1), str(fig2), str(fig3)],
        "tables": [str(tex1), str(tex2), str(tex3), str(tex4)],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate 300-DPI vector PDF figures and LaTeX tables from LENS ablation outputs."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory containing ablation_results.json and table*.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Root directory where figures/ and tables/ will be saved (defaults to --input-dir).",
    )
    parser.add_argument("--dpi", type=int, default=300, help="PDF figure DPI (default: 300).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    generated = generate_all_artifacts(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        dpi=int(args.dpi),
    )
    print(
        f"[LENS] Generated {len(generated['figures'])} PDF figures and "
        f"{len(generated['tables'])} LaTeX tables in {args.output_dir or args.input_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
