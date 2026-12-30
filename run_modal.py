"""
Chạy tái lập GKD trên bài toán XSum bằng Modal (GPU L4 có bf16 gốc, tiết kiệm & chạy song song).

  - Mặc định dùng Teacher đã fine-tune sẵn trên XSum (`spacemanidol/flan-t5-large-6-4-xsum`),
    bỏ qua bước SFT Teacher -> cực nhanh & tiết kiệm credit (~$1–$1.5 cho bản đầy đủ!).
  - Tự động cache cả Student SFT và từng job Distillation lên Modal Volume.
  - Xuất toàn bộ biểu đồ PNG + bảng số liệu vào thư mục cục bộ `./result/`.

Cách chạy:
  modal run run_modal.py --quick     # Chạy thử nhanh (~2-3 phút)
  modal run run_modal.py             # Chạy đầy đủ (0.5%, 5%, 25%, 100% dữ liệu XSum)
"""

from __future__ import annotations

from pathlib import Path

import modal

from gkd.config import (
    APP_NAME,
    DEFAULT_FRACTIONS,
    DEFAULT_METHODS,
    GPU_TYPE,
    STUDENT_NAME,
    TEACHER_NAME,
    VOL_PATH,
    VOLUME_NAME,
    resolve_method_config,
)
from gkd.reporting import print_summary_table, save_local_results

# ==============================================================================
# 1. CẤU HÌNH MODAL APP, IMAGE & VOLUME
# ==============================================================================

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.2.0",
        "transformers>=4.40.0",
        "datasets>=2.18.0",
        "accelerate>=0.28.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "rouge-score>=0.1.2",
        "matplotlib>=3.8.0",
    )
    .env(
        {
            "HF_HUB_CACHE": f"{VOL_PATH}/hf_hub_cache",
            "HF_DATASETS_CACHE": "/tmp/hf_datasets",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_python_source("gkd")
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


# ==============================================================================
# 2. CÁC TÁC VỤ CHẠY TRÊN CLOUD MODAL
# ==============================================================================

@app.function(image=image, gpu=GPU_TYPE, volumes={VOL_PATH: volume}, timeout=60 * 60)
def eval_teacher_job(
    teacher_model_name: str,
    eval_samples: int,
    force_reval: bool = False,
) -> dict:
    from gkd.trainer import evaluate_pretrained_teacher

    slug = teacher_model_name.replace("/", "_")
    cache_path = Path(VOL_PATH) / "teacher_eval" / f"{slug}_eval{eval_samples}.json"
    meta = evaluate_pretrained_teacher(
        teacher_model_name=teacher_model_name,
        student_model_name=STUDENT_NAME,
        eval_samples=eval_samples,
        cache_path=cache_path,
        force_reval=force_reval,
    )
    volume.commit()
    return meta


@app.function(image=image, gpu=GPU_TYPE, volumes={VOL_PATH: volume}, timeout=60 * 60)
def sft_job(
    model_name: str,
    save_subdir: str,
    steps: int,
    batch_size: int,
    micro_batch_size: int,
    lr: float,
    eval_samples: int,
    force_retrain: bool = False,
) -> dict:
    from gkd.trainer import run_sft

    save_dir = Path(VOL_PATH) / "checkpoints" / save_subdir
    meta = run_sft(
        model_name=model_name,
        save_dir=save_dir,
        steps=steps,
        batch_size=batch_size,
        micro_batch_size=micro_batch_size,
        lr=lr,
        eval_samples=eval_samples,
        force_retrain=force_retrain,
    )
    volume.commit()
    return meta


@app.function(image=image, gpu=GPU_TYPE, volumes={VOL_PATH: volume}, timeout=60 * 60 * 2)
def distill_job(
    teacher_model_name: str,
    student_subdir: str,
    method_name: str,
    lambda_on_policy: float,
    data_fraction: float,
    divergence: str,
    beta: float,
    teacher_temp: float,
    steps: int,
    batch_size: int,
    micro_batch_size: int,
    lr: float,
    eval_samples: int,
    force_retrain: bool = False,
) -> dict:
    from gkd.trainer import run_distillation

    student_dir = Path(VOL_PATH) / "checkpoints" / student_subdir
    if not student_dir.exists():
        volume.reload()

    teacher_slug = teacher_model_name.replace("/", "_")
    cache_name = f"{method_name}_{divergence}_b{beta:g}_f{data_fraction:g}_s{steps}_t{teacher_temp:g}.json"
    cache_path = Path(VOL_PATH) / "distill_cache" / f"{teacher_slug}_{student_subdir}" / cache_name

    result = run_distillation(
        teacher_source=teacher_model_name,
        student_dir=student_dir,
        method_name=method_name,
        lambda_on_policy=lambda_on_policy,
        data_fraction=data_fraction,
        divergence=divergence,
        beta=beta,
        teacher_temp=teacher_temp,
        steps=steps,
        batch_size=batch_size,
        micro_batch_size=micro_batch_size,
        lr=lr,
        eval_samples=eval_samples,
        cache_path=cache_path,
        force_retrain=force_retrain,
    )
    volume.commit()
    return result


@app.function(image=image, timeout=300)
def plot_job(summary: dict) -> dict[str, bytes]:
    from gkd.reporting import render_plots_bytes

    return render_plots_bytes(summary)


# ==============================================================================
# 3. ĐIỂM KHỞI CHẠY CỤC BỘ (`modal run run_modal.py`)
# ==============================================================================

@app.local_entrypoint()
def main(
    quick: bool = False,
    teacher_model: str = TEACHER_NAME,
    fractions: str = DEFAULT_FRACTIONS,
    methods: str = DEFAULT_METHODS,
    divergence: str = "jsd",
    beta: float = 0.9,
    teacher_temp: float = 0.1,
    sft_steps: int = 1800,
    distill_steps: int = 1000,
    batch_size: int = 32,
    eval_samples: int = 1000,
    force_retrain: bool = False,
    result_dir: str = "result",
):
    if quick:
        fractions = "0.005,0.05,1.0"
        methods = "supervised_kd,gkd_on_policy"
        sft_steps = 250
        distill_steps = 250
        eval_samples = 300
        print(">>> CHẾ ĐỘ QUICK TEST XSum: sft_steps=250, distill_steps=250, eval_samples=300")

    frac_list = [float(x.strip()) for x in fractions.split(",") if x.strip()]
    method_configs = [
        resolve_method_config(m.strip(), gkd_divergence=divergence, gkd_beta=beta)
        for m in methods.split(",")
        if m.strip()
    ]

    # BƯỚC 1: Đánh giá Teacher fine-tune sẵn & SFT Student (77M) SONG SONG
    print(f"\n=== BƯỚC 1/3: Đánh giá Teacher sẵn ({teacher_model}) & SFT Student ({STUDENT_NAME}) ===")
    student_subdir = f"xsum_flan_t5_small_sft_{sft_steps}"

    teacher_call = eval_teacher_job.spawn(
        teacher_model_name=teacher_model,
        eval_samples=eval_samples,
        force_reval=force_retrain,
    )
    student_call = sft_job.spawn(
        model_name=STUDENT_NAME,
        save_subdir=student_subdir,
        steps=sft_steps,
        batch_size=batch_size,
        micro_batch_size=min(16, batch_size),
        lr=1e-3,
        eval_samples=eval_samples,
        force_retrain=force_retrain,
    )
    teacher_res = teacher_call.get()
    student_res = student_call.get()
    print(f"  -> Teacher (Pre-FT XSum): R2_temp={teacher_res['rouge2_sampling']:.2f}, R2_greedy={teacher_res['rouge2_greedy']:.2f}")
    print(f"  -> Student (Small SFT)  : R2_temp={student_res['rouge2_sampling']:.2f}, R2_greedy={student_res['rouge2_greedy']:.2f}")

    # BƯỚC 2: Chạy Distillation song song qua các mức dữ liệu & phương pháp
    print(f"\n=== BƯỚC 2/3: Distillation ({[c['method'] for c in method_configs]}) x Data ({frac_list}) ===")
    calls = [
        distill_job.spawn(
            teacher_model_name=teacher_model,
            student_subdir=student_subdir,
            method_name=cfg["method"],
            lambda_on_policy=cfg["lambda_on_policy"],
            data_fraction=f,
            divergence=cfg["divergence"],
            beta=cfg["beta"],
            teacher_temp=teacher_temp,
            steps=distill_steps,
            batch_size=batch_size,
            micro_batch_size=min(16, batch_size),
            lr=cfg["lr"],
            eval_samples=eval_samples,
            force_retrain=force_retrain,
        )
        for f in frac_list
        for cfg in method_configs
    ]
    distill_results = [c.get() for c in calls]
    distill_results.sort(key=lambda r: (r["data_fraction"], r["lambda_on_policy"], r["method"]))

    # BƯỚC 3: Vẽ biểu đồ & xuất toàn bộ kết quả về ./result/
    print("\n=== BƯỚC 3/3: Vẽ biểu đồ & xuất kết quả vào thư mục result/ ===")
    summary = {
        "config": {
            "platform": "modal",
            "gpu": GPU_TYPE,
            "teacher": teacher_model,
            "student": STUDENT_NAME,
            "dataset": "EdinburghNLP/xsum",
            "gkd_divergence": divergence,
            "gkd_beta": beta,
            "teacher_temp": teacher_temp,
            "sft_steps": sft_steps,
            "distill_steps": distill_steps,
            "batch_size": batch_size,
            "eval_samples": eval_samples,
            "fractions": frac_list,
            "methods": [c["method"] for c in method_configs],
        },
        "teacher_sft": teacher_res,
        "student_sft": student_res,
        "distillation_runs": distill_results,
    }

    plots = plot_job.remote(summary)
    out_path = Path(result_dir)
    save_local_results(summary, plots, out_path)
    print_summary_table(summary, out_path)
