"""
Logic huấn luyện & đánh giá PyTorch thuần cho XSum (dùng chung cho cả Modal và Kaggle):
  1. `run_sft`          : SFT warm-start cho Teacher & Student trên XSum (có cache).
  2. `run_distillation` : Vòng lặp Algorithm 1 (GKD) tối ưu — gom `student.generate()` 1 lần
                          cho cả batch lớn rồi mới cắt micro-batch để backward (nhanh gấp ~3-4x).
  3. `evaluate_xsum`    : Tính ROUGE-1 / ROUGE-2 / ROUGE-L ở cả 2 chế độ:
                          • Temperature Sampling (γ=1) — khớp Hình 3 & Hình A.12 của paper
                          • Greedy Sampling            — khớp Hình 1 & Hình A.13 của paper

Hỗ trợ tự động chọn precision:
  - GPU đời mới hỗ trợ bf16 (A10G / L4 / A100 trên Modal) -> dùng bf16 autocast.
  - GPU cũ không có bf16 (T4 / P100 trên Kaggle)          -> tự động dùng fp32 + Adafactor
                                                             (tránh hoàn toàn lỗi NaN của T5 trên fp16).
"""

from __future__ import annotations

import contextlib
import json
import random
import time
from pathlib import Path

from gkd.config import MAX_INPUT_LEN, MAX_OUTPUT_LEN, XSUM_DROPOUT_RATE
from gkd.data import load_xsum_splits
from gkd.loss import compute_gkd_loss, shift_tokens_right


# ==============================================================================
# 1. TIỆN ÍCH CHUNG (Precision, Optimizer Adafactor, LR Scheduler)
# ==============================================================================

def get_autocast_context(device: str, precision: str = "auto"):
    """
    Trả về (autocast_context_factory, weight_dtype_for_frozen_teacher).
    - `precision="auto"`: dùng bf16 nếu GPU hỗ trợ gốc; ngược lại dùng fp32 (an toàn 100% cho T5 trên T4/P100).
    """
    import torch

    use_bf16 = False
    if device.startswith("cuda"):
        if precision == "bf16":
            use_bf16 = True
        elif precision == "auto":
            use_bf16 = torch.cuda.is_bf16_supported()

    if use_bf16:
        return (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)), torch.bfloat16
    return contextlib.nullcontext, torch.float32


def build_optimizer(model, lr: float, optimizer_name: str = "adafactor"):
    """
    Tạo optimizer. Mặc định dùng Adafactor đúng theo Phụ lục A.2 của paper:
      - Tốn VRAM trạng thái optimizer cực thấp (~100MB thay vì ~6GB như AdamW cho 780M) -> chạy mượt trên Kaggle 16GB.
      - Đặt `scale_parameter=False, relative_step=False, warmup_init=False` để dùng chung LR scheduler ngoài.
    """
    import torch
    from transformers.optimization import Adafactor

    if optimizer_name == "adafactor":
        return Adafactor(
            model.parameters(),
            lr=lr,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
            weight_decay=0.0,
        )
    if optimizer_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    raise ValueError(f"Optimizer không hợp lệ: {optimizer_name}")


def build_lr_scheduler(optimizer, total_steps: int):
    """Lịch học tuyến tính giống Bảng A.1: warmup 5% đầu, giữ phẳng, hạ về 0 ở 25% cuối."""
    import torch

    warmup_steps = max(1, int(0.05 * total_steps))
    cooldown_start = int(0.75 * total_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if step < cooldown_start:
            return 1.0
        remain = max(1, total_steps - cooldown_start)
        return max(0.0, float(total_steps - step) / float(remain))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ==============================================================================
# 2. ĐÁNH GIÁ XSUM BẰNG ROUGE (CẢ TEMPERATURE SAMPLING γ=1 & GREEDY)
# ==============================================================================

def _generate_and_score(
    model,
    tokenizer,
    val_items: list[dict],
    do_sample: bool,
    device: str,
    autocast_ctx,
    eval_batch_size: int = 32,
    eval_seed: int = 42,
) -> tuple[dict, list[dict]]:
    """Sinh tóm tắt trên tập validation XSum và tính ROUGE-1 / ROUGE-2 / ROUGE-L (thang 0..100)."""
    import torch
    from rouge_score import rouge_scorer

    if do_sample:
        torch.manual_seed(eval_seed)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(eval_seed)

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1_sum = r2_sum = rl_sum = 0.0
    samples = []

    model.eval()
    with torch.no_grad(), autocast_ctx():
        for i in range(0, len(val_items), eval_batch_size):
            batch = val_items[i : i + eval_batch_size]
            enc = tokenizer(
                [x["input"] for x in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_INPUT_LEN,
            ).to(device)

            gen_kwargs = {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "max_new_tokens": MAX_OUTPUT_LEN,
                "do_sample": do_sample,
            }
            if do_sample:
                gen_kwargs["temperature"] = 1.0

            gen_ids = model.generate(**gen_kwargs)
            preds = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

            for item, pred in zip(batch, preds):
                sc = scorer.score(item["target"], pred)
                r1_sum += sc["rouge1"].fmeasure * 100.0
                r2_sum += sc["rouge2"].fmeasure * 100.0
                rl_sum += sc["rougeL"].fmeasure * 100.0

                if len(samples) < 5:
                    samples.append(
                        {
                            "document": item["document"][:350],
                            "reference": item["target"],
                            "prediction": pred.strip(),
                            "rouge2": round(sc["rouge2"].fmeasure * 100.0, 2),
                        }
                    )

    n = max(1, len(val_items))
    metrics = {
        "rouge1": round(r1_sum / n, 2),
        "rouge2": round(r2_sum / n, 2),
        "rougeL": round(rl_sum / n, 2),
    }
    return metrics, samples


def evaluate_xsum(
    model,
    tokenizer,
    val_items: list[dict],
    device: str = "cuda",
    precision: str = "auto",
    eval_batch_size: int = 32,
) -> tuple[dict, list[dict]]:
    """
    Đánh giá song song cả 2 chế độ của paper trên cùng checkpoint:
      - `sampling`: Temperature sampling (γ=1) — khớp Hình 3 & Hình A.12
      - `greedy`  : Greedy decoding (γ->0)     — khớp Hình 1 & Hình A.13
    """
    autocast_ctx, _ = get_autocast_context(device, precision)

    sampling_metrics, sampling_samples = _generate_and_score(
        model, tokenizer, val_items, do_sample=True, device=device, autocast_ctx=autocast_ctx, eval_batch_size=eval_batch_size
    )
    greedy_metrics, greedy_samples = _generate_and_score(
        model, tokenizer, val_items, do_sample=False, device=device, autocast_ctx=autocast_ctx, eval_batch_size=eval_batch_size
    )

    # Gộp mẫu dự đoán để hiển thị cả bản sampling và greedy
    merged_samples = []
    for s_samp, s_greed in zip(sampling_samples, greedy_samples):
        merged_samples.append(
            {
                "document": s_samp["document"],
                "reference": s_samp["reference"],
                "pred_sampling": s_samp["prediction"],
                "rouge2_sampling": s_samp["rouge2"],
                "pred_greedy": s_greed["prediction"],
                "rouge2_greedy": s_greed["rouge2"],
            }
        )

    all_metrics = {
        "rouge2_sampling": sampling_metrics["rouge2"],
        "rouge1_sampling": sampling_metrics["rouge1"],
        "rougeL_sampling": sampling_metrics["rougeL"],
        "rouge2_greedy": greedy_metrics["rouge2"],
        "rouge1_greedy": greedy_metrics["rouge1"],
        "rougeL_greedy": greedy_metrics["rougeL"],
    }
    return all_metrics, merged_samples


# ==============================================================================
# 3. GIAI ĐOẠN 1A: ĐÁNH GIÁ TEACHER ĐÃ FINE-TUNE SẴN (KHÔNG CẦN TRAIN LẠI!)
# ==============================================================================

def evaluate_pretrained_teacher(
    teacher_model_name: str,
    student_model_name: str,
    eval_samples: int,
    cache_path: Path | None = None,
    device: str = "cuda",
    precision: str = "auto",
    seed: int = 42,
    force_reval: bool = False,
) -> dict:
    """
    Tải Teacher đã fine-tune sẵn trên XSum từ Hugging Face, kiểm tra khớp 100% tokenizer với Student,
    và đo ROUGE-2 làm đường mốc ngang (tiết kiệm ~10 tiếng SFT Teacher trên Kaggle T4).
    """
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    if device.startswith("cuda"):
        torch.cuda.set_device(device)

    _, val_items = load_xsum_splits(seed=seed, eval_samples=eval_samples)

    if cache_path is not None and cache_path.exists() and not force_reval:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("model_name") == teacher_model_name and cached.get("eval_count") == len(val_items):
            print(
                f"[CACHE] Dùng lại mốc Teacher ({teacher_model_name}) | "
                f"ROUGE-2 (Temp)={cached['rouge2_sampling']:.2f}, (Greedy)={cached['rouge2_greedy']:.2f}"
            )
            return cached

    t0 = time.time()
    _, teacher_dtype = get_autocast_context(device, precision)
    prec_label = "bf16" if teacher_dtype == torch.bfloat16 else "fp32"
    print(f"[TEACHER] Tải & đánh giá Teacher fine-tune sẵn: {teacher_model_name} trên {device} ({prec_label})...")

    teacher_tok = AutoTokenizer.from_pretrained(teacher_model_name)
    student_tok = AutoTokenizer.from_pretrained(student_model_name)
    # Kiểm tra điều kiện bắt buộc của GKD: Teacher và Student phải chung 100% bảng từ vựng
    if teacher_tok.get_vocab() != student_tok.get_vocab():
        raise ValueError(
            f"Tokenizer không khớp giữa Teacher ({teacher_model_name}) và Student ({student_model_name})! "
            "GKD yêu cầu Teacher & Student dùng chung tokenizer."
        )

    teacher = AutoModelForSeq2SeqLM.from_pretrained(teacher_model_name).to(device=device, dtype=teacher_dtype)
    teacher.eval()

    metrics, samples = evaluate_xsum(teacher, teacher_tok, val_items, device=device, precision=precision)
    elapsed = round(time.time() - t0, 1)
    print(
        f"[TEACHER DONE] {teacher_model_name} | "
        f"ROUGE-2 (Temp)={metrics['rouge2_sampling']:.2f}, (Greedy)={metrics['rouge2_greedy']:.2f} | Time={elapsed}s"
    )

    del teacher
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    meta = {
        "name": f"pretrained:{teacher_model_name}",
        "model_name": teacher_model_name,
        "steps": 0,  # Đã fine-tune sẵn từ Hugging Face
        "eval_count": len(val_items),
        **metrics,
        "elapsed_sec": elapsed,
        "loss_history": [],
        "samples": samples,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# ==============================================================================
# 4. GIAI ĐOẠN 1B: SFT WARM-START CHO STUDENT (HOẶC TEACHER NẾU CẦN)
# ==============================================================================

def run_sft(
    model_name: str,
    save_dir: Path,
    steps: int,
    batch_size: int,
    micro_batch_size: int,
    lr: float,
    eval_samples: int,
    device: str = "cuda",
    precision: str = "auto",
    optimizer_name: str = "adafactor",
    seed: int = 42,
    force_retrain: bool = False,
) -> dict:
    """Fine-tune SFT trên XSum (có cache vào `save_dir` để không mất công train lại)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    if device.startswith("cuda"):
        torch.cuda.set_device(device)

    meta_path = save_dir / "eval_meta.json"
    train_items, val_items = load_xsum_splits(seed=seed, eval_samples=eval_samples)

    if save_dir.exists() and meta_path.exists() and not force_retrain:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("steps") == steps and meta.get("eval_count") == len(val_items):
            print(
                f"[CACHE] Dùng lại SFT {save_dir.name} | "
                f"ROUGE-2 (Temp)={meta['rouge2_sampling']:.2f}, (Greedy)={meta['rouge2_greedy']:.2f}"
            )
            return meta

    torch.manual_seed(seed)
    random.seed(seed)
    t0 = time.time()

    autocast_ctx, _ = get_autocast_context(device, precision)
    grad_accum = max(1, batch_size // micro_batch_size)
    prec_label = "bf16" if autocast_ctx is not contextlib.nullcontext else "fp32"
    print(f"[SFT] {model_name} trên {device} ({prec_label}, {optimizer_name}) | steps={steps}, bs={batch_size} ({micro_batch_size}x{grad_accum}), lr={lr}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Đặt dropout_rate = 0.0 đúng theo Bảng A.1 (XSum) của paper để hội tụ mượt hơn cho mô hình nhỏ
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dropout_rate=XSUM_DROPOUT_RATE).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()

    optimizer = build_optimizer(model, lr=lr, optimizer_name=optimizer_name)
    scheduler = build_lr_scheduler(optimizer, steps)

    rng = random.Random(seed)
    loss_history = []
    log_every = max(1, steps // 10)

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(grad_accum):
            batch = rng.sample(train_items, min(micro_batch_size, len(train_items)))
            enc = tokenizer(
                [x["input"] for x in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_INPUT_LEN,
            ).to(device)
            labels = tokenizer(
                [x["target"] for x in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_OUTPUT_LEN,
            ).input_ids.to(device)
            labels[labels == tokenizer.pad_token_id] = -100

            with autocast_ctx():
                loss = model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    labels=labels,
                ).loss / grad_accum

            loss.backward()
            step_loss += float(loss.item())

        # Khuyến nghị chuẩn của HuggingFace/T5: Adafactor đã tự clip qua clip_threshold=1.0,
        # chỉ dùng clip_grad_norm_ ngoài khi chạy AdamW.
        if optimizer_name != "adafactor":
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % max(1, steps // 40) == 0 or step == steps:
            loss_history.append({"step": step, "loss": round(step_loss, 4)})
        if step % log_every == 0 or step == steps:
            print(f"  [SFT {save_dir.name}] step {step}/{steps} | loss={step_loss:.4f}")

    # Giải phóng optimizer và bật lại KV cache trước khi đánh giá ROUGE
    del optimizer, scheduler
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    metrics, samples = evaluate_xsum(model, tokenizer, val_items, device=device, precision=precision)
    elapsed = round(time.time() - t0, 1)
    print(
        f"[SFT DONE] {save_dir.name} | "
        f"ROUGE-2 (Temp)={metrics['rouge2_sampling']:.2f}, (Greedy)={metrics['rouge2_greedy']:.2f} | Time={elapsed}s"
    )

    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    meta = {
        "name": save_dir.name,
        "model_name": model_name,
        "steps": steps,
        "eval_count": len(val_items),
        **metrics,
        "elapsed_sec": elapsed,
        "loss_history": loss_history,
        "samples": samples,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# ==============================================================================
# 5. GIAI ĐOẠN 2: VÒNG LẶP CHÍNH GKD (ALGORITHM 1) TRÊN XSUM
# ==============================================================================

def run_distillation(
    teacher_source: str | Path,
    student_dir: Path,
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
    cache_path: Path | None = None,
    device: str = "cuda",
    precision: str = "auto",
    optimizer_name: str = "adafactor",
    seed: int = 42,
    force_retrain: bool = False,
) -> dict:
    """
    Cài đặt trực tiếp Algorithm 1 (Generalized Knowledge Distillation) trên XSum.

    Điểm tối ưu tốc độ mà vẫn giữ nguyên 100% toán học Algorithm 1:
      - Ở mỗi step, nếu chọn nhánh on-policy (u < λ), gọi `student.generate()` ĐÚNG 1 LẦN
        cho toàn bộ `batch_size` mẫu (thay vì gọi lặp lại theo từng micro-batch) -> nhanh hơn ~3-4x.
      - Sau đó mới chia thành từng lát `micro_batch_size` cho bước forward + backward để giữ VRAM thấp.
    """
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    if device.startswith("cuda"):
        torch.cuda.set_device(device)

    train_items, val_items = load_xsum_splits(seed=seed, eval_samples=eval_samples)
    num_train = max(batch_size, int(len(train_items) * data_fraction))
    sub_train = train_items[:num_train]

    # Nếu kết quả của job này đã có trong cache, trả về ngay (tiện khi resume trên Modal/Kaggle)
    if cache_path is not None and cache_path.exists() and not force_retrain:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("steps") == steps and cached.get("eval_count") == len(val_items):
            print(
                f"[CACHE] {method_name} ({data_fraction * 100:g}%) | "
                f"ROUGE-2 (Temp)={cached['rouge2_sampling']:.2f}, (Greedy)={cached['rouge2_greedy']:.2f}"
            )
            return cached

    torch.manual_seed(seed)
    random.seed(seed)
    t0 = time.time()

    autocast_ctx, teacher_dtype = get_autocast_context(device, precision)
    prec_label = "bf16" if teacher_dtype == torch.bfloat16 else "fp32"
    div_label = f"jsd({beta:g})" if divergence == "jsd" else divergence
    tag = f"{method_name} | data={data_fraction * 100:g}% ({num_train}) | λ={lambda_on_policy} | {div_label}"
    print(f"[DISTILL] {tag} trên {device} ({prec_label}, {optimizer_name}) | T_teacher={teacher_temp}, steps={steps}")

    tokenizer = AutoTokenizer.from_pretrained(student_dir)

    # Teacher đóng băng hoàn toàn (hỗ trợ cả model ID trên HuggingFace hoặc checkpoint local)
    teacher = AutoModelForSeq2SeqLM.from_pretrained(teacher_source).to(device=device, dtype=teacher_dtype)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = AutoModelForSeq2SeqLM.from_pretrained(student_dir, dropout_rate=XSUM_DROPOUT_RATE).to(device)
    if teacher.config.vocab_size != student.config.vocab_size:
        raise ValueError(
            f"Vocab size không khớp: Teacher={teacher.config.vocab_size}, Student={student.config.vocab_size}"
        )
    student.config.use_cache = True
    student.train()

    optimizer = build_optimizer(student, lr=lr, optimizer_name=optimizer_name)
    scheduler = build_lr_scheduler(optimizer, steps)

    rng = random.Random(seed)
    loss_history = []
    log_every = max(1, steps // 10)
    on_policy_count = 0

    for step in range(1, steps + 1):
        # Algorithm 1, dòng 4–5: rút u ~ Uniform(0, 1) chọn nhánh On-Policy hay Supervised
        use_on_policy = rng.random() < lambda_on_policy
        on_policy_count += int(use_on_policy)

        # Lấy đủ 1 batch lớn `batch_size` (ví dụ 32 mẫu)
        full_batch = rng.sample(sub_train, min(batch_size, len(sub_train)))
        full_enc = tokenizer(
            [x["input"] for x in full_batch],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_INPUT_LEN,
        ).to(device)

        if use_on_policy:
            # Algorithm 1, dòng 6: Student tự sinh chuỗi y ~ p_S(.|x) (temperature=1.0, KHÔNG backprop)
            # Gọi generate() 1 LẦN duy nhất cho cả batch 32 mẫu -> cực nhanh!
            student.eval()
            with torch.no_grad(), autocast_ctx():
                gen_ids = student.generate(
                    input_ids=full_enc["input_ids"],
                    attention_mask=full_enc["attention_mask"],
                    do_sample=True,
                    temperature=1.0,
                    min_new_tokens=1,
                    max_new_tokens=MAX_OUTPUT_LEN,
                )
            student.train()
            full_target_ids = gen_ids[:, 1:]  # Bỏ decoder_start_token_id ở cột 0
        else:
            # Algorithm 1, dòng 8: dùng chuỗi tóm tắt ground-truth (x, y) từ dataset
            full_target_ids = tokenizer(
                [x["target"] for x in full_batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_OUTPUT_LEN,
            ).input_ids.to(device)

        # Algorithm 1, dòng 10: chia nhỏ thành micro-batch để tính gradient tiết kiệm VRAM
        optimizer.zero_grad(set_to_none=True)
        total_n = full_enc["input_ids"].shape[0]
        step_loss = 0.0

        for start in range(0, total_n, micro_batch_size):
            end = min(start + micro_batch_size, total_n)
            chunk_weight = (end - start) / total_n
            enc_ids = full_enc["input_ids"][start:end]
            enc_mask = full_enc["attention_mask"][start:end]
            tgt_ids = full_target_ids[start:end]

            # Che token PAD, giữ toàn bộ token thật (kể cả EOS)
            mask = tgt_ids != tokenizer.pad_token_id
            dec_in_ids = shift_tokens_right(tgt_ids, student.config.decoder_start_token_id)

            with autocast_ctx():
                student_logits = student(
                    input_ids=enc_ids,
                    attention_mask=enc_mask,
                    decoder_input_ids=dec_in_ids,
                ).logits

                with torch.no_grad():
                    teacher_logits = teacher(
                        input_ids=enc_ids,
                        attention_mask=enc_mask,
                        decoder_input_ids=dec_in_ids,
                    ).logits

            chunk_loss = compute_gkd_loss(
                student_logits=student_logits,
                teacher_logits=teacher_logits,
                mask=mask,
                divergence=divergence,
                beta=beta,
                teacher_temp=teacher_temp,
                normalize_jsd=True,
            ) * chunk_weight

            chunk_loss.backward()
            step_loss += float(chunk_loss.item())

        if optimizer_name != "adafactor":
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % max(1, steps // 40) == 0 or step == steps:
            loss_history.append({"step": step, "loss": round(step_loss, 4)})
        if step % log_every == 0 or step == steps:
            print(f"  [{tag}] step {step}/{steps} | loss={step_loss:.4f}")

    # Giải phóng Teacher & Optimizer khỏi VRAM trước khi đánh giá ROUGE
    del teacher, optimizer, scheduler
    student.zero_grad(set_to_none=True)
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    metrics, samples = evaluate_xsum(student, tokenizer, val_items, device=device, precision=precision)
    elapsed = round(time.time() - t0, 1)
    print(
        f"[DISTILL DONE] {tag} | "
        f"ROUGE-2 (Temp)={metrics['rouge2_sampling']:.2f}, (Greedy)={metrics['rouge2_greedy']:.2f} | Time={elapsed}s"
    )

    result = {
        "method": method_name,
        "lambda_on_policy": lambda_on_policy,
        "divergence": divergence,
        "beta": beta,
        "data_fraction": data_fraction,
        "num_train_samples": num_train,
        "steps": steps,
        "on_policy_steps": on_policy_count,
        "eval_count": len(val_items),
        **metrics,
        "elapsed_sec": elapsed,
        "loss_history": loss_history,
        "samples": samples,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
