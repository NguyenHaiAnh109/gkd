"""
Chạy tái lập GKD trên bài toán XSum trực tiếp trên Kaggle (tối ưu cho GPU T4 x2 miễn phí!).

Thiết kế gọn nhẹ & an toàn tuyệt đối trong giới hạn 12 tiếng của Kaggle:
  1. Dùng Teacher ĐÃ FINE-TUNE SẴN trên XSum (`spacemanidol/flan-t5-large-6-4-xsum`, 783M)
     -> Tiết kiệm ~10 tiếng SFT Teacher! Chỉ mất ~4 phút đánh giá mốc Teacher.
  2. Chỉ SFT warm-start cho Student nhỏ (`google/flan-t5-small`, 77M) — mất ~15-20 phút.
  3. Bước 1 chạy SONG SONG (cuda:0 đo Teacher, cuda:1 SFT Student); Bước 2 chạy SONG SONG
     toàn bộ các job Distillation qua hàng đợi động 2 GPU (mỗi GPU 1 tiến trình cố định, không đụng VRAM).
  4. Tự động chọn `fp32 + Adafactor` trên T4/P100 (tránh lỗi NaN của T5 trên fp16),
     có cache từng job trong `work_dir` và xuất toàn bộ biểu đồ + CSV vào `/kaggle/working/result/`.

Tổng thời gian ước tính trên Kaggle GPU T4 x2 (đo từ tốc độ thực tế trên T4):
  - `--quick`: ~20–25 phút
  - Mặc định Trường hợp 2 (`sft_steps=1800`, `distill_steps=1000`, 12 job): ~7 – 7.5 tiếng (dư ~4.5h dưới mốc 12h!)

Cách chạy trong Kaggle Notebook:
  !pip install -q rouge-score
  !python run_kaggle.py --quick
  !python run_kaggle.py
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import queue
import traceback
from pathlib import Path

from gkd.config import (
    DEFAULT_FRACTIONS,
    DEFAULT_METHODS,
    STUDENT_NAME,
    TEACHER_NAME,
    resolve_method_config,
)
from gkd.reporting import print_summary_table, render_plots_bytes, save_local_results


# ==============================================================================
# 1. CÁC HÀM WORKER (MỖI GPU 1 TIẾN TRÌNH RIÊNG -> KHÔNG BAO GIỜ ĐỤNG VRAM)
# ==============================================================================

def _stage1_worker(task: dict) -> dict:
    """Thực thi tác vụ Bước 1: đánh giá Teacher fine-tune sẵn HOẶC SFT Student."""
    kind = task["kind"]
    kwargs = task["kwargs"]
    if kind == "eval_teacher":
        from gkd.trainer import evaluate_pretrained_teacher

        return evaluate_pretrained_teacher(**kwargs)
    if kind == "sft_student":
        from gkd.trainer import run_sft

        return run_sft(**kwargs)
    raise ValueError(f"Unknown stage1 task kind: {kind}")


def _distill_worker(kwargs: dict) -> dict:
    from gkd.trainer import run_distillation

    return run_distillation(**kwargs)


def _gpu_worker_loop(gpu_id: int, worker_fn, task_queue, result_queue) -> None:
    """Mỗi GPU (cuda:0, cuda:1) chạy đúng 1 tiến trình riêng, tự lấy job kế tiếp khi rảnh."""
    device = f"cuda:{gpu_id}"
    while True:
        item = task_queue.get()
        if item is None:
            break
        idx, payload = item
        try:
            if "kwargs" in payload:
                payload["kwargs"]["device"] = device
            else:
                payload["device"] = device
            res = worker_fn(payload)
            result_queue.put((idx, res, None))
        except Exception:
            result_queue.put((idx, None, traceback.format_exc()))


def _run_jobs_across_gpus(worker_fn, jobs: list[dict], num_gpus: int) -> list[dict]:
    """
    Chạy danh sách job:
      - 1 GPU (1x T4 / P100): chạy tuần tự ngay trong tiến trình chính.
      - >= 2 GPU (Kaggle T4 x2): mở đúng 1 tiến trình cố định cho mỗi GPU, lấy job động từ hàng đợi.
    """
    if num_gpus <= 1 or len(jobs) <= 1:
        device = "cuda:0" if num_gpus >= 1 else "cpu"
        results = []
        for payload in jobs:
            if "kwargs" in payload:
                payload["kwargs"]["device"] = device
            else:
                payload["device"] = device
            results.append(worker_fn(payload))
        return results

    ctx = mp.get_context("spawn")
    task_queue = ctx.Queue()
    result_queue = ctx.Queue()

    for idx, payload in enumerate(jobs):
        task_queue.put((idx, payload))
    num_workers = min(num_gpus, len(jobs))
    for _ in range(num_workers):
        task_queue.put(None)

    procs = [
        ctx.Process(target=_gpu_worker_loop, args=(gpu_id, worker_fn, task_queue, result_queue))
        for gpu_id in range(num_workers)
    ]
    for p in procs:
        p.start()

    ordered_results: list[dict | None] = [None] * len(jobs)
    errors = []
    received = 0
    while received < len(jobs):
        try:
            idx, res, err = result_queue.get(timeout=2.0)
        except queue.Empty:
            if not any(p.is_alive() for p in procs):
                raise RuntimeError("Worker GPU dừng bất thường trước khi trả kết quả (có thể bị OOM/kill).")
            continue
        received += 1
        if err is not None:
            errors.append((idx, err))
        else:
            ordered_results[idx] = res

    for p in procs:
        p.join()

    if errors:
        idx, err = errors[0]
        raise RuntimeError(f"Job #{idx} bị lỗi:\n{err}")

    return ordered_results  # type: ignore[return-value]


# ==============================================================================
# 2. THAM SỐ DÒNG LỆNH & ĐIỀU PHỐI CHÍNH
# ==============================================================================

def parse_args() -> argparse.Namespace:
    in_kaggle = Path("/kaggle/working").exists()
    default_work_dir = "/kaggle/working/gkd_cache" if in_kaggle else "kaggle_cache"
    default_result_dir = "/kaggle/working/result" if in_kaggle else "result"

    parser = argparse.ArgumentParser(description="Tái lập GKD trên XSum cho Kaggle dùng Teacher fine-tune sẵn.")
    parser.add_argument("--quick", action="store_true", help="Chế độ chạy thử nhanh (200 steps, 300 mẫu eval).")
    parser.add_argument("--teacher-model", type=str, default=TEACHER_NAME, help="HuggingFace ID của Teacher đã fine-tune XSum.")
    parser.add_argument("--fractions", type=str, default=DEFAULT_FRACTIONS, help="Tỷ lệ dữ liệu XSum train.")
    parser.add_argument("--methods", type=str, default=DEFAULT_METHODS, help="Các phương pháp cần so sánh.")
    parser.add_argument("--divergence", type=str, default="jsd", choices=["forward_kl", "reverse_kl", "jsd"])
    parser.add_argument("--beta", type=float, default=0.9, help="Hệ số beta cho JSD(beta).")
    parser.add_argument("--teacher-temp", type=float, default=0.1, help="Softmax temperature của Teacher.")
    parser.add_argument("--sft-steps", type=int, default=1800, help="Số bước SFT warm-start cho Student (77M).")
    parser.add_argument("--distill-steps", type=int, default=1000, help="Số bước Distillation cho mỗi cấu hình.")
    parser.add_argument("--batch-size", type=int, default=16, help="Effective batch size (16 tối ưu tốc độ trên T4).")
    parser.add_argument("--eval-samples", type=int, default=500, help="Số mẫu XSum validation đánh giá ROUGE.")
    parser.add_argument("--precision", type=str, default="auto", choices=["auto", "bf16", "fp32"])
    parser.add_argument("--work-dir", type=str, default=default_work_dir, help="Thư mục lưu checkpoint & cache.")
    parser.add_argument("--result-dir", type=str, default=default_result_dir, help="Thư mục xuất hình và CSV.")
    parser.add_argument("--force-retrain", action="store_true", help="Bỏ qua cache và train lại từ đầu.")
    return parser.parse_args()


def main():
    args = parse_args()

    import torch

    if args.quick:
        args.fractions = "0.005,0.05,1.0"
        args.methods = "supervised_kd,gkd_on_policy"
        args.sft_steps = 200
        args.distill_steps = 200
        args.eval_samples = 300
        print(">>> CHẾ ĐỘ QUICK TEST Kaggle: sft_steps=200, distill_steps=200, eval_samples=300")

    num_gpus = torch.cuda.device_count()
    print(f"Phát hiện {num_gpus} GPU CUDA:")
    for i in range(num_gpus):
        props = torch.cuda.get_device_properties(i)
        print(f"  - cuda:{i}: {props.name} ({props.total_memory / 1024**3:.1f} GB VRAM)")

    frac_list = [float(x.strip()) for x in args.fractions.split(",") if x.strip()]
    method_configs = [
        resolve_method_config(m.strip(), gkd_divergence=args.divergence, gkd_beta=args.beta)
        for m in args.methods.split(",")
        if m.strip()
    ]

    work_dir = Path(args.work_dir)
    teacher_slug = args.teacher_model.replace("/", "_")
    teacher_eval_cache = work_dir / "teacher_eval" / f"{teacher_slug}_eval{args.eval_samples}.json"
    student_dir = work_dir / "checkpoints" / f"xsum_flan_t5_small_sft_{args.sft_steps}"
    cache_dir = work_dir / "distill_cache" / f"{teacher_slug}_sft{args.sft_steps}"

    # ------------------------------------------------------------------
    # BƯỚC 1: Đánh giá Teacher fine-tune sẵn (cuda:0) + SFT Student 77M (cuda:1) SONG SONG!
    # ------------------------------------------------------------------
    print(f"\n=== BƯỚC 1/3: Đánh giá Teacher sẵn ({args.teacher_model}) & SFT Student ({STUDENT_NAME}) ===")
    stage1_jobs = [
        {
            "kind": "eval_teacher",
            "kwargs": {
                "teacher_model_name": args.teacher_model,
                "student_model_name": STUDENT_NAME,
                "eval_samples": args.eval_samples,
                "cache_path": teacher_eval_cache,
                "precision": args.precision,
                "force_reval": args.force_retrain,
            },
        },
        {
            "kind": "sft_student",
            "kwargs": {
                "model_name": STUDENT_NAME,
                "save_dir": student_dir,
                "steps": args.sft_steps,
                "batch_size": max(32, args.batch_size),
                "micro_batch_size": min(16, max(32, args.batch_size)),
                "lr": 1e-3,  # Đúng Phụ lục A.3 của paper cho T5-Small trên XSum
                "eval_samples": args.eval_samples,
                "precision": args.precision,
                "force_retrain": args.force_retrain,
            },
        },
    ]
    teacher_res, student_res = _run_jobs_across_gpus(_stage1_worker, stage1_jobs, num_gpus)
    print(f"  -> Teacher (Pre-FT XSum): R2_temp={teacher_res['rouge2_sampling']:.2f}, R2_greedy={teacher_res['rouge2_greedy']:.2f}")
    print(f"  -> Student (Small SFT)  : R2_temp={student_res['rouge2_sampling']:.2f}, R2_greedy={student_res['rouge2_greedy']:.2f}")

    # ------------------------------------------------------------------
    # BƯỚC 2: Chạy Distillation song song trên 2 GPU (dùng trực tiếp Teacher fine-tune sẵn)
    # ------------------------------------------------------------------
    print(f"\n=== BƯỚC 2/3: Distillation ({[c['method'] for c in method_configs]}) x Data ({frac_list}) ===")
    distill_jobs = []
    for f in frac_list:
        for cfg in method_configs:
            cache_name = f"{cfg['method']}_{cfg['divergence']}_b{cfg['beta']:g}_f{f:g}_s{args.distill_steps}_bs{args.batch_size}_t{args.teacher_temp:g}.json"
            distill_jobs.append(
                {
                    "teacher_source": args.teacher_model,
                    "student_dir": student_dir,
                    "method_name": cfg["method"],
                    "lambda_on_policy": cfg["lambda_on_policy"],
                    "data_fraction": f,
                    "divergence": cfg["divergence"],
                    "beta": cfg["beta"],
                    "teacher_temp": args.teacher_temp,
                    "steps": args.distill_steps,
                    "batch_size": args.batch_size,
                    "micro_batch_size": min(8, args.batch_size),
                    "lr": cfg["lr"],  # 1e-3 cho FKL/JSD, 3e-4 cho Reverse KL (Phụ lục A.3)
                    "eval_samples": args.eval_samples,
                    "cache_path": cache_dir / cache_name,
                    "precision": args.precision,
                    "force_retrain": args.force_retrain,
                }
            )

    distill_results = _run_jobs_across_gpus(_distill_worker, distill_jobs, num_gpus)
    distill_results.sort(key=lambda r: (r["data_fraction"], r["lambda_on_policy"], r["method"]))

    # ------------------------------------------------------------------
    # BƯỚC 3: Vẽ biểu đồ & Xuất toàn bộ kết quả vào ./result/
    # ------------------------------------------------------------------
    print("\n=== BƯỚC 3/3: Vẽ biểu đồ & xuất kết quả vào thư mục result/ ===")
    summary = {
        "config": {
            "platform": "kaggle",
            "num_gpus": num_gpus,
            "teacher": args.teacher_model,
            "student": STUDENT_NAME,
            "dataset": "EdinburghNLP/xsum",
            "gkd_divergence": args.divergence,
            "gkd_beta": args.beta,
            "teacher_temp": args.teacher_temp,
            "sft_steps": args.sft_steps,
            "distill_steps": args.distill_steps,
            "batch_size": args.batch_size,
            "eval_samples": args.eval_samples,
            "fractions": frac_list,
            "methods": [c["method"] for c in method_configs],
        },
        "teacher_sft": teacher_res,
        "student_sft": student_res,
        "distillation_runs": distill_results,
    }

    plots = render_plots_bytes(summary)
    out_path = Path(args.result_dir)
    save_local_results(summary, plots, out_path)
    print_summary_table(summary, out_path)


if __name__ == "__main__":
    main()
