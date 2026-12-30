"""
Vẽ 5 biểu đồ so sánh trực quan cho XSum và xuất toàn bộ bảng số liệu vào ./result/:
  1. 1_data_scaling_rouge2.png     — Đường cong Data Efficiency (Trái: Temp γ=1 giống Hình 3; Phải: Greedy giống Hình 1)
  2. 2_improvement_over_student.png— Mức tăng ΔROUGE-2 so với Student SFT gốc ở từng mức dữ liệu (giống Hình 6 & 7)
  3. 3_sampling_vs_greedy_gap.png  — So sánh trực tiếp Greedy vs Temp (γ=1) & độ sụt giảm (chứng minh Mode-Seeking)
  4. 4_rouge1_rouge2_rougel.png    — So sánh đồng thời ROUGE-1, ROUGE-2, ROUGE-L ở 0.5% vs 100% dữ liệu
  5. 5_training_loss_curves.png    — Đường cong Loss cùng thang đo (kèm trung bình trượt mượt mà)
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

METHOD_STYLES = {
    "supervised_kd":  {"label": "Supervised KD (λ=0, FKL)",    "short": "Sup-KD",   "color": "#4C78A8", "marker": "o"},
    "imit_kd":        {"label": "ImitKD (λ=0.5, FKL)",         "short": "ImitKD",   "color": "#F58518", "marker": "^"},
    "gkd_supervised": {"label": "GKD Supervised (λ=0, JSD)",   "short": "GKD-Sup",  "color": "#54A24B", "marker": "D"},
    "gkd_mixed":      {"label": "GKD Mixed (λ=0.5, JSD)",      "short": "GKD-Mix",  "color": "#B279A2", "marker": "s"},
    "gkd_on_policy":  {"label": "GKD On-Policy (λ=1.0, JSD)",  "short": "GKD-OnP",  "color": "#E45756", "marker": "*"},
}


def _to_png_bytes(fig) -> bytes:
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _moving_average(values: list[float], window: int = 5) -> list[float]:
    """Trung bình trượt đơn giản để làm mượt đường loss mà không cần numpy/scipy."""
    out = []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        seg = values[lo : i + 1]
        out.append(sum(seg) / len(seg))
    return out


def _annotate_non_overlapping(ax, points_by_x: dict[int, list[tuple[float, str]]]) -> None:
    """Đặt nhãn số tại mỗi cột x sao cho các nhãn gần nhau tự tách trên/dưới, không bị đè chữ."""
    for x, items in points_by_x.items():
        # Sắp xếp từ thấp -> cao; điểm cao nhất đẩy lên trên, điểm thấp hơn đẩy xuống dưới nếu quá sát
        items_sorted = sorted(items, key=lambda t: t[0])
        n = len(items_sorted)
        for rank, (y, color) in enumerate(items_sorted):
            if n == 1:
                dy = 8
            elif rank == n - 1:
                dy = 8
            elif rank == 0:
                dy = -14
            else:
                dy = 6 if (items_sorted[rank + 1][0] - y) > (y - items_sorted[rank - 1][0]) else -13
            ax.annotate(
                f"{y:.1f}",
                (x, y),
                textcoords="offset points",
                xytext=(0, dy),
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color=color,
            )


def render_plots_bytes(summary: dict) -> dict[str, bytes]:
    """Vẽ đủ 5 biểu đồ so sánh trực quan và trả về dict {filename: png_bytes}."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_res = summary["teacher_sft"]
    s_res = summary["student_sft"]
    runs = summary["distillation_runs"]
    fractions = sorted({r["data_fraction"] for r in runs})
    active_methods = [k for k in METHOD_STYLES if any(r["method"] == k for r in runs)]

    # Nhãn divergence động đúng với cấu hình thực tế đã chạy (JSD(0.9), Reverse KL, Forward KL...)
    cfg = summary.get("config", {})
    gkd_div = cfg.get("gkd_divergence", "jsd")
    gkd_beta = cfg.get("gkd_beta", 0.9)
    div_tag = f"JSD({gkd_beta:g})" if gkd_div == "jsd" else gkd_div.upper()
    styles = {
        k: {**v, "label": v["label"].replace("JSD", div_tag)}
        for k, v in METHOD_STYLES.items()
    }

    plots: dict[str, bytes] = {}

    # ==================================================================
    # BIỂU ĐỒ 1: Data Scaling Curve (Trái: Temp γ=1 | Phải: Greedy)
    # ==================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), dpi=160)
    x_pos = list(range(len(fractions)))
    x_labels = [
        f"{f * 100:g}%\n({next(r['num_train_samples'] for r in runs if r['data_fraction'] == f):,} mẫu)"
        for f in fractions
    ]

    for ax, metric_key, title in [
        (axes[0], "rouge2_sampling", "ROUGE-2 — Temperature Sampling (γ=1, giống Hình 3)"),
        (axes[1], "rouge2_greedy",   "ROUGE-2 — Greedy Sampling (giống Hình 1)"),
    ]:
        points_by_x: dict[int, list[tuple[float, str]]] = {i: [] for i in x_pos}
        for key in active_methods:
            style = styles[key]
            m_runs = sorted([r for r in runs if r["method"] == key], key=lambda r: r["data_fraction"])
            xs = [fractions.index(r["data_fraction"]) for r in m_runs]
            ys = [r[metric_key] for r in m_runs]
            ms = 11 if style["marker"] == "*" else 7
            ax.plot(xs, ys, label=style["label"], color=style["color"], marker=style["marker"], markersize=ms, linewidth=2.3)
            for x, y in zip(xs, ys):
                points_by_x[x].append((y, style["color"]))

        _annotate_non_overlapping(ax, points_by_x)
        ax.axhline(t_res[metric_key], color="#2E7D32", linestyle="--", linewidth=1.7, label=f"Teacher: Flan-T5-Large XSum ({t_res[metric_key]:.1f})")
        ax.axhline(s_res[metric_key], color="#666666", linestyle=":", linewidth=1.7, label=f"Student gốc: Flan-T5-Small SFT ({s_res[metric_key]:.1f})")

        ax.set_title(title, fontsize=11.2, fontweight="bold", pad=10)
        ax.set_xlabel("Tỷ lệ dữ liệu Distillation (XSum train)", fontsize=10)
        ax.set_ylabel("Validation ROUGE-2", fontsize=10)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best", frameon=True, fontsize=8)

    fig.suptitle("XSum Data Efficiency: Flan-T5-Large (783M) → Flan-T5-Small (77M)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    plots["1_data_scaling_rouge2.png"] = _to_png_bytes(fig)

    # ==================================================================
    # BIỂU ĐỒ 2: Mức cải thiện ΔROUGE-2 so với Student SFT gốc
    # ==================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=160)
    n_m = max(1, len(active_methods))
    width = 0.72 / n_m

    for ax, metric_key, title in [
        (axes[0], "rouge2_sampling", "ΔROUGE-2 so với Student gốc — Temp Sampling (γ=1)"),
        (axes[1], "rouge2_greedy",   "ΔROUGE-2 so với Student gốc — Greedy Sampling"),
    ]:
        base_val = s_res[metric_key]
        for m_idx, key in enumerate(active_methods):
            style = styles[key]
            offsets = [i + (m_idx - (n_m - 1) / 2) * width for i in x_pos]
            deltas = []
            for f in fractions:
                matched = [r for r in runs if r["method"] == key and r["data_fraction"] == f]
                deltas.append(matched[0][metric_key] - base_val if matched else 0.0)

            bars = ax.bar(offsets, deltas, width=width * 0.92, label=style["label"], color=style["color"], edgecolor="black", linewidth=0.5, alpha=0.9)
            for bar, dval in zip(bars, deltas):
                va = "bottom" if dval >= 0 else "top"
                dy = 0.08 if dval >= 0 else -0.08
                ax.text(bar.get_x() + bar.get_width() / 2, dval + dy, f"{dval:+.1f}", ha="center", va=va, fontsize=8, fontweight="bold")

        ax.axhline(0.0, color="black", linewidth=1.0)
        ax.margins(y=0.18)
        ax.set_title(title, fontsize=11.2, fontweight="bold", pad=10)
        ax.set_xlabel("Tỷ lệ dữ liệu Distillation (XSum train)", fontsize=10)
        ax.set_ylabel(f"ΔROUGE-2 (gốc Student = {base_val:.1f})", fontsize=10)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"{f * 100:g}%" for f in fractions], fontsize=9.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="best", frameon=True, fontsize=8)

    fig.suptitle("So sánh mức cải thiện trực tiếp (ΔROUGE-2) so với Student SFT ban đầu", fontsize=13, fontweight="bold")
    fig.tight_layout()
    plots["2_improvement_over_student.png"] = _to_png_bytes(fig)

    # ==================================================================
    # BIỂU ĐỒ 3: Greedy vs Temp Sampling (γ=1) — Chứng minh Mode-Seeking
    # ==================================================================
    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=160)
    low_f, high_f = fractions[0], fractions[-1]
    compare_entries = [
        ("Teacher\n(Large)", t_res["rouge2_greedy"], t_res["rouge2_sampling"]),
        ("Student\n(Small SFT)", s_res["rouge2_greedy"], s_res["rouge2_sampling"]),
    ]
    for f_sel in ([low_f, high_f] if low_f != high_f else [high_f]):
        for key in active_methods:
            matched = [r for r in runs if r["method"] == key and r["data_fraction"] == f_sel]
            if matched:
                r = matched[0]
                compare_entries.append((f"{METHOD_STYLES[key]['short']}\n({f_sel * 100:g}%)", r["rouge2_greedy"], r["rouge2_sampling"]))

    xs = list(range(len(compare_entries)))
    w = 0.36
    greedy_vals = [e[1] for e in compare_entries]
    samp_vals = [e[2] for e in compare_entries]

    b1 = ax.bar([x - w / 2 for x in xs], greedy_vals, width=w, label="ROUGE-2 Greedy (γ→0)", color="#5C6BC0", edgecolor="black", linewidth=0.5)
    b2 = ax.bar([x + w / 2 for x in xs], samp_vals, width=w, label="ROUGE-2 Temp Sampling (γ=1)", color="#EF5350", edgecolor="black", linewidth=0.5)

    for x, gv, sv in zip(xs, greedy_vals, samp_vals):
        ax.text(x - w / 2, gv + 0.25, f"{gv:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#283593")
        ax.text(x + w / 2, sv + 0.25, f"{sv:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#B71C1C")
        gap = sv - gv
        ax.text(x, max(gv, sv) + 1.15, f"gap {gap:+.1f}", ha="center", va="bottom", fontsize=7.5, color="#444444")

    ax.set_title("Độ ổn định giữa Greedy và Temperature Sampling (γ=1): Mode-Seeking (JSD) giữ điểm sát Greedy", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_ylabel("Validation ROUGE-2", fontsize=10.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([e[0] for e in compare_entries], fontsize=8.8)
    ax.set_ylim(0, max(greedy_vals + samp_vals) * 1.22 + 1.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    fig.tight_layout()
    plots["3_sampling_vs_greedy_gap.png"] = _to_png_bytes(fig)

    # ==================================================================
    # BIỂU ĐỒ 4: So sánh đồng thời ROUGE-1, ROUGE-2, ROUGE-L (Temp γ=1)
    # ==================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=160, sharey=True)
    metric_specs = [
        ("rouge1_sampling", "ROUGE-1", "#42A5F5"),
        ("rougeL_sampling", "ROUGE-L", "#66BB6A"),
        ("rouge2_sampling", "ROUGE-2", "#EF5350"),
    ]
    for ax, f_sel, panel_title in [
        (axes[0], low_f,  f"Ít dữ liệu ({low_f * 100:g}% XSum train)"),
        (axes[1], high_f, f"Đủ dữ liệu ({high_f * 100:g}% XSum train)"),
    ]:
        rows_panel = [("Student\ngốc", s_res)]
        for key in active_methods:
            matched = [r for r in runs if r["method"] == key and r["data_fraction"] == f_sel]
            if matched:
                rows_panel.append((METHOD_STYLES[key]["short"], matched[0]))
        rows_panel.append(("Teacher\n(Large)", t_res))

        px = list(range(len(rows_panel)))
        mw = 0.25
        for m_i, (mkey, mlabel, mcolor) in enumerate(metric_specs):
            offs = [x + (m_i - 1) * mw for x in px]
            vals = [row[1][mkey] for row in rows_panel]
            bars = ax.bar(offs, vals, width=mw * 0.92, label=mlabel, color=mcolor, edgecolor="black", linewidth=0.4)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

        ax.set_title(panel_title, fontsize=11.5, fontweight="bold")
        ax.set_xticks(px)
        ax.set_xticklabels([row[0] for row in rows_panel], fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Validation Score (Temp Sampling γ=1)", fontsize=10.5)
    axes[0].margins(y=0.15)
    axes[1].legend(loc="upper left", frameon=True, fontsize=9)
    fig.suptitle("Xu hướng đồng nhất trên cả 3 chỉ số ROUGE-1, ROUGE-L và ROUGE-2", fontsize=12.8, fontweight="bold")
    fig.tight_layout()
    plots["4_rouge1_rouge2_rougel.png"] = _to_png_bytes(fig)

    # ==================================================================
    # BIỂU ĐỒ 5: Đường cong Training Loss (đã chuẩn hóa cùng thang đo + làm mượt)
    # ==================================================================
    n_frac = len(fractions)
    fig, axes = plt.subplots(1, n_frac, figsize=(4.4 * n_frac, 4.3), dpi=150, sharey=True)
    if n_frac == 1:
        axes = [axes]

    for ax, f in zip(axes, fractions):
        for key in active_methods:
            style = styles[key]
            matched = [r for r in runs if r["method"] == key and r["data_fraction"] == f]
            if not matched:
                continue
            hist = matched[0]["loss_history"]
            steps_x = [h["step"] for h in hist]
            raw_y = [h["loss"] for h in hist]
            smooth_y = _moving_average(raw_y, window=5)
            ax.plot(steps_x, raw_y, color=style["color"], alpha=0.22, linewidth=1.0)
            ax.plot(steps_x, smooth_y, label=style["label"], color=style["color"], linewidth=2.0)
        ax.set_title(f"Data = {f * 100:g}%", fontsize=11, fontweight="bold")
        ax.set_xlabel("Training Step")
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Normalized Divergence Loss")
    axes[-1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Training Loss Curves trên XSum (đã chuẩn hóa JSD về cùng thang đo KL)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    plots["5_training_loss_curves.png"] = _to_png_bytes(fig)

    return plots


def save_local_results(summary: dict, plots: dict[str, bytes], result_dir: Path) -> None:
    """Lưu summary.json, summary.csv, sample_predictions.txt và toàn bộ 5 biểu đồ PNG vào ./result/."""
    result_dir.mkdir(parents=True, exist_ok=True)

    # 1. JSON đầy đủ
    (result_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 2. CSV tổng hợp (có thêm cột ΔROUGE-2 so với Student gốc)
    t_res, s_res = summary["teacher_sft"], summary["student_sft"]
    with (result_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Model / Method", "Lambda", "Divergence", "Data Fraction", "Train Samples",
            "Steps", "ROUGE-2 (Temp γ=1)", "ΔR2 Temp", "ROUGE-2 (Greedy)", "ΔR2 Greedy",
            "ROUGE-1 (Temp)", "ROUGE-L (Temp)", "Time (s)",
        ])
        t_label = "Teacher (Pre-finetuned XSum)" if t_res.get("steps", 0) == 0 else "Teacher (Flan-T5-Large SFT)"
        writer.writerow([
            t_label, "-", "Pretrained" if t_res.get("steps", 0) == 0 else "CE", "100%", 204045, t_res["steps"],
            t_res["rouge2_sampling"], round(t_res["rouge2_sampling"] - s_res["rouge2_sampling"], 2),
            t_res["rouge2_greedy"], round(t_res["rouge2_greedy"] - s_res["rouge2_greedy"], 2),
            t_res["rouge1_sampling"], t_res["rougeL_sampling"], t_res["elapsed_sec"],
        ])
        writer.writerow([
            "Student gốc (Flan-T5-Small SFT)", "-", "CE", "100%", 204045, s_res["steps"],
            s_res["rouge2_sampling"], 0.0, s_res["rouge2_greedy"], 0.0,
            s_res["rouge1_sampling"], s_res["rougeL_sampling"], s_res["elapsed_sec"],
        ])
        for r in summary["distillation_runs"]:
            div_str = f"jsd({r['beta']:g})" if r["divergence"] == "jsd" else r["divergence"]
            writer.writerow([
                r["method"], r["lambda_on_policy"], div_str, f"{r['data_fraction'] * 100:g}%",
                r["num_train_samples"], r["steps"],
                r["rouge2_sampling"], round(r["rouge2_sampling"] - s_res["rouge2_sampling"], 2),
                r["rouge2_greedy"], round(r["rouge2_greedy"] - s_res["rouge2_greedy"], 2),
                r["rouge1_sampling"], r["rougeL_sampling"], r["elapsed_sec"],
            ])

    # 3. So sánh định tính các bản tóm tắt mẫu
    lines = ["=== SO SÁNH BẢN TÓM TẮT MẪU TRÊN XSUM VALIDATION ===\n"]
    all_entries = [
        ("Teacher (Flan-T5-Large XSum)", t_res["samples"]),
        ("Student gốc (Flan-T5-Small SFT)", s_res["samples"]),
    ] + [
        (f"{r['method']} (data={r['data_fraction'] * 100:g}%, R2_samp={r['rouge2_sampling']})", r["samples"])
        for r in summary["distillation_runs"]
    ]

    num_examples = min(5, len(t_res["samples"]))
    for idx in range(num_examples):
        doc = t_res["samples"][idx]["document"]
        ref = t_res["samples"][idx]["reference"]
        lines.append(f"\n{'=' * 78}\nBài báo #{idx + 1}: {doc}...\nTóm tắt chuẩn (Human): {ref}\n{'-' * 78}")
        for label, samples in all_entries:
            s = samples[idx]
            lines.append(
                f"[{label}]\n"
                f"  • Temp (γ=1) [R2={s['rouge2_sampling']:5.1f}]: {s['pred_sampling']}\n"
                f"  • Greedy     [R2={s['rouge2_greedy']:5.1f}]: {s['pred_greedy']}\n"
            )

    (result_dir / "sample_predictions.txt").write_text("\n".join(lines), encoding="utf-8")

    # 4. Lưu toàn bộ 5 biểu đồ PNG
    for fname, png_bytes in plots.items():
        (result_dir / fname).write_bytes(png_bytes)


def print_summary_table(summary: dict, result_dir: Path) -> None:
    """In bảng tổng hợp (kèm mức tăng Δ so với Student gốc) ra terminal."""
    t_res, s_res = summary["teacher_sft"], summary["student_sft"]

    print("\n" + "=" * 98)
    print(f"{'Phương pháp':<22} | {'Dữ liệu':<8} | {'λ':<4} | {'Div':<10} | {'R2 Temp':>8} ({'Δ':>6}) | {'R2 Greedy':>9} ({'Δ':>6})")
    print("-" * 98)
    t_mode = "Pre-FT" if t_res.get("steps", 0) == 0 else "CE"
    print(
        f"{'Teacher (Large XSum)':<22} | {'100%':<8} | {'-':<4} | {t_mode:<10} | "
        f"{t_res['rouge2_sampling']:>8.2f} ({t_res['rouge2_sampling'] - s_res['rouge2_sampling']:>+6.2f}) | "
        f"{t_res['rouge2_greedy']:>9.2f} ({t_res['rouge2_greedy'] - s_res['rouge2_greedy']:>+6.2f})"
    )
    print(
        f"{'Student (Small SFT)':<22} | {'100%':<8} | {'-':<4} | {'CE':<10} | "
        f"{s_res['rouge2_sampling']:>8.2f} ({0.0:>+6.2f}) | "
        f"{s_res['rouge2_greedy']:>9.2f} ({0.0:>+6.2f})"
    )
    print("-" * 98)
    for r in summary["distillation_runs"]:
        frac_str = f"{r['data_fraction'] * 100:g}%"
        div_str = f"jsd({r['beta']:g})" if r["divergence"] == "jsd" else r["divergence"]
        dt = r["rouge2_sampling"] - s_res["rouge2_sampling"]
        dg = r["rouge2_greedy"] - s_res["rouge2_greedy"]
        print(
            f"{r['method']:<22} | {frac_str:<8} | {r['lambda_on_policy']:<4.1f} | {div_str:<10} | "
            f"{r['rouge2_sampling']:>8.2f} ({dt:>+6.2f}) | {r['rouge2_greedy']:>9.2f} ({dg:>+6.2f})"
        )
    print("=" * 98)
    print(f"Đã xuất bảng kết quả và 5 biểu đồ so sánh vào: {result_dir.resolve()}")
