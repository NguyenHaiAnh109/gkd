"""
Chạy tái lập GKD trên bài toán XSum trực tiếp trên Kaggle (hoặc máy cá nhân có GPU).

Đặc điểm nổi bật (đã tối ưu riêng cho Kaggle miễn phí 2× T4 / 1× P100 16GB):
  1. Tự động dùng `fp32 + Adafactor + gradient_checkpointing` trên T4/P100 (tránh hoàn toàn lỗi NaN của T5 trên fp16).
  2. Nếu bật chế độ GPU T4 x2 trên Kaggle, tự động chia job chạy SONG SONG trên cả 2 GPU (`cuda:0` và `cuda:1`).
  3. Lưu cache kết quả sau từng job vào `work_dir` -> lỡ hết 12h phiên Kaggle, chạy lại sẽ tự động chạy tiếp phần còn thiếu.
  4. Tự động xuất 3 biểu đồ PNG + CSV/JSON/sample_predictions.txt vào `./result/` (hoặc `/kaggle/working/result`).

Cách chạy trong 1 cell Kaggle Notebook:
  !pip install -q rouge-score
  !python run_kaggle.py --quick      # Chạy thử nhanh kiểm tra pipeline
  !python run_kaggle.py              # Chạy đầy đủ so sánh 0.5%, 5%, 25%, 100% dữ liệu XSum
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

def _sft_worker(kwargs: dict) -> dict:
    from gkd.trainer import run_sft

    return run_sft(**kwargs)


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
        idx, kw = item
        try:
            kw["device"] = device
            res = worker_fn(kw)
            result_queue.put((idx, res, None))
        except Exception:
            result_queue.put((idx, None, traceback.format_exc()))


def _run_jobs_across_gpus(worker_fn, job_kwargs_list: list[dict], num_gpus: int) -> list[dict]:
    """
    Chạy danh sách job:
      - 1 GPU (P100 / 1x T4): chạy tuần tự ngay trong tiến trình chính (dễ đọc log & debug).
      - >= 2 GPU (Kaggle T4 x2): mở đúng 1 tiến trình cố định cho mỗi GPU, lấy job động từ hàng đợi.
    """
    if num_gpus <= 1 or len(job_kwargs_list) <= 1:
        device = "cuda:0" if num_gpus >= 1 else "cpu"
        results = []
        for kw in job_kwargs_list:
            kw["device"] = device
            results.append(worker_fn(kw))
        return results

    ctx = mp.get_context("spawn")
    task_queue = ctx.Queue()
    result_queue = ctx.Queue()

    for idx, kw in enumerate(job_kwargs_list):
        task_queue.put((idx, kw))
    num_workers = min(num_gpus, len(job_kwargs_list))
    for _ in range(num_workers):
        task_queue.put(None)  # Tín hiệu dừng cho từng worker

    procs = [
        ctx.Process(target=_gpu_worker_loop, args=(gpu_id, worker_fn, task_queue, result_queue))
        for gpu_id in range(num_workers)
    ]
    for p in procs:
        p.start()

    ordered_results: list[dict | None] = [None] * len(job_kwargs_list)
    errors = []
    received = 0
    while received < len(job_kwargs_list):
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
    # Tự động phát hiện môi trường Kaggle để lưu vào /kaggle/working
    in_kaggle = Path("/kaggle/working").exists()
    default_work_dir = "/kaggle/working/gkd_cache" if in_kaggle else "kaggle_cache"
    default_result_dir = "/kaggle/working/result" if in_kaggle else "result"

    parser = argparse.ArgumentParser(description="Tái lập GKD trên XSum cho Kaggle (hỗ trợ 2x T4 / P100).")
    parser.add_argument("--quick", action="store_true", help="Chế độ chạy thử nhanh (250 steps, 300 mẫu eval).")
    parser.add_argument("--fractions", type=str, default=DEFAULT_FRACTIONS, help="Tỷ lệ dữ liệu XSum train.")
    parser.add_argument("--methods", type=str, default=DEFAULT_METHODS, help="Các phương pháp cần so sánh.")
    parser.add_argument("--divergence", type=str, default="jsd", choices=["forward_kl", "reverse_kl", "jsd"])
    parser.add_argument("--beta", type=float, default=0.9, help="Hệ số beta cho JSD(beta).")
    parser.add_argument("--teacher-temp", type=float, default=0.1, help="Softmax temperature của Teacher.")
    parser.add_argument("--sft-steps", type=int, default=1200, help="Số bước SFT warm-start (Teacher & Student).")
    parser.add_argument("--distill-steps", type=int, default=1200, help="Số bước Distillation cho mỗi cấu hình.")
    parser.add_argument("--batch-size", type=int, default=32, help="Effective batch size.")
    parser.add_argument("--eval-samples", type=int, default=1000, help="Số mẫu XSum validation đánh giá ROUGE.")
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
        args.sft_steps = 250
        args.distill_steps = 250
        args.eval_samples = 300
        print(">>> CHẾ ĐỘ QUICK TEST Kaggle: sft_steps=250, distill_steps=250, eval_samples=300")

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
    ckpt_dir = work_dir / "checkpoints"
    cache_dir = work_dir / "distill_cache"
    teacher_dir = ckpt_dir / f"xsum_flan_t5_large_sft_{args.sft_steps}"
    student_dir = ckpt_dir / f"xsum_flan_t5_small_sft_{args.sft_steps}"

    # ------------------------------------------------------------------
    # BƯỚC 1: SFT Warm-start Teacher (780M) & Student (77M)
    # (micro_batch_size=4 cho Large + Adafactor + checkpointing -> chỉ ~8GB VRAM trên T4/P100 16GB!)
    # ------------------------------------------------------------------
    print("\n=== BƯỚC 1/3: SFT Warm-start trên XSum (Flan-T5-Large & Flan-T5-Small) ===")
    sft_jobs = [
        {
            "model_name": TEACHER_NAME,
            "save_dir": teacher_dir,
            "steps": args.sft_steps,
            "batch_size": args.batch_size,
            "micro_batch_size": min(4, args.batch_size),
            "lr": 3e-4,
            "eval_samples": args.eval_samples,
            "precision": args.precision,
            "force_retrain": args.force_retrain,
        },
        {
            "model_name": STUDENT_NAME,
            "save_dir": student_dir,
            "steps": args.sft_steps,
            "batch_size": args.batch_size,
            "micro_batch_size": min(16, args.batch_size),
            "lr": 5e-4,
            "eval_samples": args.eval_samples,
            "precision": args.precision,
            "force_retrain": args.force_retrain,
        },
    ]
    teacher_res, student_res = _run_jobs_across_gpus(_sft_worker, sft_jobs, num_gpus)
    print(f"  -> Teacher (Large SFT): R2_temp={teacher_res['rouge2_sampling']:.2f}, R2_greedy={teacher_res['rouge2_greedy']:.2f}")
    print(f"  -> Student (Small SFT): R2_temp={student_res['rouge2_sampling']:.2f}, R2_greedy={student_res['rouge2_greedy']:.2f}")

    # ------------------------------------------------------------------
    # BƯỚC 2: Chạy Distillation qua các tỷ lệ dữ liệu & phương pháp
    # ------------------------------------------------------------------
    print(f"\n=== BƯỚC 2/3: Distillation ({[c['method'] for c in method_configs]}) x Data ({frac_list}) ===")
    distill_jobs = []
    for f in frac_list:
        for cfg in method_configs:
            cache_name = f"{cfg['method']}_{cfg['divergence']}_b{cfg['beta']:g}_f{f:g}_s{args.distill_steps}_t{args.teacher_temp:g}.json"
            distill_jobs.append(
                {
                    "teacher_dir": teacher_dir,
                    "student_dir": student_dir,
                    "method_name": cfg["method"],
                    "lambda_on_policy": cfg["lambda_on_policy"],
                    "data_fraction": f,
                    "divergence": cfg["divergence"],
                    "beta": cfg["beta"],
                    "teacher_temp": args.teacher_temp,
                    "steps": args.distill_steps,
                    "batch_size": args.batch_size,
                    "micro_batch_size": min(8, args.batch_size),  # An toàn tuyệt đối trên T4/P100 16GB
                    "lr": 5e-4,
                    "eval_samples": args.eval_samples,
                    "cache_path": cache_dir / teacher_dir.name / cache_name,
                    "precision": args.precision,
                    "force_retrain": args.force_retrain,
                }
            )

    distill_results = _run_jobs_across_gpus(_distill_worker, distill_jobs, num_gpus)
    distill_results.sort(key=lambda r: (r["data_fraction"], r["lambda_on_policy"], r["method"]))

    # ------------------------------------------------------------------
    # BƯỚC 3: Vẽ biểu đồ & Xuất kết quả vào ./result/
    # ------------------------------------------------------------------
    print("\n=== BƯỚC 3/3: Vẽ biểu đồ & xuất kết quả vào thư mục result/ ===")
    summary = {
        "config": {
            "platform": "kaggle",
            "num_gpus": num_gpus,
            "teacher": TEACHER_NAME,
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
