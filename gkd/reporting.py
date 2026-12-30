"""Vẽ 3 biểu đồ PNG cho XSum (ROUGE-2 Sampling & Greedy + Loss) và xuất toàn bộ bảng kết quả vào ./result/."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

METHOD_STYLES = {
    "supervised_kd":  {"label": "Supervised KD (λ=0, FKL)",    "short": "Sup-KD",   "color": "#4C78A8", "marker": "o"},
    "imit_kd":        {"label": "ImitKD (λ=0.5, FKL)",         "short": "ImitKD",   "color": "#F58518", "marker": "^"},
    "gkd_supervised": {"label": "GKD Supervised (λ=0)",        "short": "GKD-Sup",  "color": "#54A24B", "marker": "D"},
    "gkd_mixed":      {"label": "GKD Mixed (λ=0.5)",           "short": "GKD-Mix",  "color": "#B279A2", "marker": "s"},
    "gkd_on_policy":  {"label": "GKD On-Policy (λ=1.0)",       "short": "GKD-OnP",  "color": "#E45756", "marker": "*"},
}


def render_plots_bytes(summary: dict) -> dict[str, bytes]:
    """
    Vẽ 3 biểu đồ trực quan và trả về bytes ảnh PNG:
      1. data_scaling_rouge2.png     — Đường cong hiệu quả dữ liệu (Trái: Temp γ=1 giống Hình 3; Phải: Greedy)
      2. rouge2_bar_comparison.png   — Biểu đồ cột so sánh mọi cấu hình (Temp Sampling vs Greedy)
      3. training_loss_curves.png    — Đường cong loss theo step ở từng mức dữ liệu
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_res = summary["teacher_sft"]
    s_res = summary["student_sft"]
    runs = summary["distillation_runs"]
    fractions = sorted({r["data_fraction"] for r in runs})

    plots: dict[str, bytes] = {}

    # ------------------------------------------------------------------
    # Biểu đồ 1: Data Scaling Curve (2 panel: Temp Sampling γ=1 | Greedy)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    x_pos = list(range(len(fractions)))
    x_labels = [
        f"{f * 100:g}%\n({next(r['num_train_samples'] for r in runs if r['data_fraction'] == f):,} mẫu)"
        for f in fractions
    ]

    panels = [
        (axes[0], "rouge2_sampling", "ROUGE-2 — Temperature Sampling (γ=1, giống Hình 3)"),
        (axes[1], "rouge2_greedy",   "ROUGE-2 — Greedy Sampling (giống Hình 1)"),
    ]

    for ax, metric_key, title in panels:
        for key, style in METHOD_STYLES.items():
            m_runs = sorted([r for r in runs if r["method"] == key], key=lambda r: r["data_fraction"])
            if not m_runs:
                continue
            xs = [fractions.index(r["data_fraction"]) for r in m_runs]
            ys = [r[metric_key] for r in m_runs]
            ms = 11 if style["marker"] == "*" else 7
            ax.plot(xs, ys, label=style["label"], color=style["color"], marker=style["marker"], markersize=ms, linewidth=2.3)
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, fontweight="bold", color=style["color"])

        ax.axhline(t_res[metric_key], color="#2E7D32", linestyle="--", linewidth=1.7, label=f"Teacher: Flan-T5-Large XSum ({t_res[metric_key]:.1f})")
        ax.axhline(s_res[metric_key], color="#666666", linestyle=":", linewidth=1.7, label=f"Student gốc: Flan-T5-Small ({s_res[metric_key]:.1f})")

        ax.set_title(title, fontsize=11.2, fontweight="bold", pad=10)
        ax.set_xlabel("Tỷ lệ dữ liệu Distillation (XSum train)", fontsize=10)
        ax.set_ylabel("Validation ROUGE-2", fontsize=10)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best", frameon=True, fontsize=8)

    fig.suptitle("XSum Data Efficiency: Flan-T5-Large (780M) → Flan-T5-Small (77M)", fontsize=13, fontweight="bold")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    plots["data_scaling_rouge2.png"] = buf.getvalue()

    # ------------------------------------------------------------------
    # Biểu đồ 2: So sánh cột (ROUGE-2 Temp Sampling — đúng tiêu chuẩn Hình 3)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=160)
    bar_labels = ["Teacher\n(Large XSum)", "Student gốc\n(Small SFT)"]
    bar_values = [t_res["rouge2_sampling"], s_res["rouge2_sampling"]]
    bar_colors = ["#2E7D32", "#888888"]

    for f in fractions:
        for key, style in METHOD_STYLES.items():
            matched = [r for r in runs if r["method"] == key and r["data_fraction"] == f]
            if not matched:
                continue
            bar_labels.append(f"{style['short']}\n({f * 100:g}%)")
            bar_values.append(matched[0]["rouge2_sampling"])
            bar_colors.append(style["color"])

    bars = ax.bar(range(len(bar_labels)), bar_values, color=bar_colors, edgecolor="black", linewidth=0.6, alpha=0.9)
    for bar, val in zip(bars, bar_values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.25, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_title("XSum ROUGE-2 (Temperature Sampling γ=1): Teacher vs Student gốc vs GKD", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Validation ROUGE-2", fontsize=11)
    ax.set_xticks(range(len(bar_labels)))
    ax.set_xticklabels(bar_labels, fontsize=8.5)
    ax.set_ylim(0, max(bar_values) * 1.18 + 1)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    plots["rouge2_bar_comparison.png"] = buf.getvalue()

    # ------------------------------------------------------------------
    # Biểu đồ 3: Đường cong Training Loss theo từng mức dữ liệu
    # ------------------------------------------------------------------
    n_frac = len(fractions)
    fig, axes = plt.subplots(1, n_frac, figsize=(4.4 * n_frac, 4.2), dpi=150, sharey=True)
    if n_frac == 1:
        axes = [axes]

    for ax, f in zip(axes, fractions):
        for key, style in METHOD_STYLES.items():
            matched = [r for r in runs if r["method"] == key and r["data_fraction"] == f]
            if not matched:
                continue
            hist = matched[0]["loss_history"]
            ax.plot([h["step"] for h in hist], [h["loss"] for h in hist], label=style["label"], color=style["color"], linewidth=1.8)
        ax.set_title(f"Data = {f * 100:g}%", fontsize=11, fontweight="bold")
        ax.set_xlabel("Training Step")
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel("GKD Divergence Loss")
    axes[-1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Training Loss Curves trên XSum", fontsize=12.5, fontweight="bold")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    plots["training_loss_curves.png"] = buf.getvalue()

    return plots


def save_local_results(summary: dict, plots: dict[str, bytes], result_dir: Path) -> None:
    """Lưu summary.json, summary.csv, sample_predictions.txt và toàn bộ PNG vào ./result/."""
    result_dir.mkdir(parents=True, exist_ok=True)

    # 1. JSON đầy đủ
    (result_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 2. CSV tổng hợp (đầy đủ ROUGE-2 Sampling, ROUGE-2 Greedy, ROUGE-1, ROUGE-L)
    with (result_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Model / Method", "Lambda", "Divergence", "Data Fraction", "Train Samples",
            "Steps", "ROUGE-2 (Temp γ=1)", "ROUGE-2 (Greedy)", "ROUGE-1 (Temp)", "ROUGE-L (Temp)", "Time (s)",
        ])
        t_res, s_res = summary["teacher_sft"], summary["student_sft"]
        t_label = "Teacher (Pre-finetuned XSum)" if t_res.get("steps", 0) == 0 else "Teacher (Flan-T5-Large SFT)"
        writer.writerow([
            t_label, "-", "Pretrained" if t_res.get("steps", 0) == 0 else "CE", "100%", 204045, t_res["steps"],
            t_res["rouge2_sampling"], t_res["rouge2_greedy"], t_res["rouge1_sampling"], t_res["rougeL_sampling"], t_res["elapsed_sec"],
        ])
        writer.writerow([
            "Student gốc (Flan-T5-Small SFT)", "-", "CE", "100%", 204045, s_res["steps"],
            s_res["rouge2_sampling"], s_res["rouge2_greedy"], s_res["rouge1_sampling"], s_res["rougeL_sampling"], s_res["elapsed_sec"],
        ])
        for r in summary["distillation_runs"]:
            div_str = f"jsd({r['beta']:g})" if r["divergence"] == "jsd" else r["divergence"]
            writer.writerow([
                r["method"], r["lambda_on_policy"], div_str, f"{r['data_fraction'] * 100:g}%",
                r["num_train_samples"], r["steps"],
                r["rouge2_sampling"], r["rouge2_greedy"], r["rouge1_sampling"], r["rougeL_sampling"], r["elapsed_sec"],
            ])

    # 3. So sánh định tính các bản tóm tắt mẫu
    lines = ["=== SO SÁNH BẢN TÓM TẮT MẪU TRÊN XSUM VALIDATION ===\n"]
    all_entries = [
        ("Teacher (Flan-T5-Large SFT)", summary["teacher_sft"]["samples"]),
        ("Student gốc (Flan-T5-Small SFT)", summary["student_sft"]["samples"]),
    ] + [
        (f"{r['method']} (data={r['data_fraction'] * 100:g}%, R2_samp={r['rouge2_sampling']})", r["samples"])
        for r in summary["distillation_runs"]
    ]

    num_examples = min(5, len(summary["teacher_sft"]["samples"]))
    for idx in range(num_examples):
        doc = summary["teacher_sft"]["samples"][idx]["document"]
        ref = summary["teacher_sft"]["samples"][idx]["reference"]
        lines.append(f"\n{'=' * 78}\nBài báo #{idx + 1}: {doc}...\nTóm tắt chuẩn (Human): {ref}\n{'-' * 78}")
        for label, samples in all_entries:
            s = samples[idx]
            lines.append(
                f"[{label}]\n"
                f"  • Temp (γ=1) [R2={s['rouge2_sampling']:5.1f}]: {s['pred_sampling']}\n"
                f"  • Greedy     [R2={s['rouge2_greedy']:5.1f}]: {s['pred_greedy']}\n"
            )

    (result_dir / "sample_predictions.txt").write_text("\n".join(lines), encoding="utf-8")

    # 4. Lưu toàn bộ biểu đồ PNG
    for fname, png_bytes in plots.items():
        (result_dir / fname).write_bytes(png_bytes)


def print_summary_table(summary: dict, result_dir: Path) -> None:
    """In bảng tổng hợp gọn gàng ra terminal."""
    t_res, s_res = summary["teacher_sft"], summary["student_sft"]

    print("\n" + "=" * 86)
    print(f"{'Phương pháp':<22} | {'Dữ liệu':<8} | {'λ':<4} | {'Div':<10} | {'R2 (Temp γ=1)':>13} | {'R2 (Greedy)':>11}")
    print("-" * 86)
    t_mode = "Pre-FT" if t_res.get("steps", 0) == 0 else "CE"
    print(f"{'Teacher (Large XSum)':<22} | {'100%':<8} | {'-':<4} | {t_mode:<10} | {t_res['rouge2_sampling']:>13.2f} | {t_res['rouge2_greedy']:>11.2f}")
    print(f"{'Student (Small SFT)':<22} | {'100%':<8} | {'-':<4} | {'CE':<10} | {s_res['rouge2_sampling']:>13.2f} | {s_res['rouge2_greedy']:>11.2f}")
    print("-" * 86)
    for r in summary["distillation_runs"]:
        frac_str = f"{r['data_fraction'] * 100:g}%"
        div_str = f"jsd({r['beta']:g})" if r["divergence"] == "jsd" else r["divergence"]
        print(
            f"{r['method']:<22} | {frac_str:<8} | {r['lambda_on_policy']:<4.1f} | {div_str:<10} | "
            f"{r['rouge2_sampling']:>13.2f} | {r['rouge2_greedy']:>11.2f}"
        )
    print("=" * 86)
    print(f"Đã xuất toàn bộ bảng kết quả và biểu đồ vào: {result_dir.resolve()}")
