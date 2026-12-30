"""
Hàm toán học cốt lõi của GKD (Eq. 1 & Eq. 2 trong paper):
  - Forward KL : D_KL(P || Q)  (mode-covering — dùng cho baseline Supervised KD, Eq. 3)
  - Reverse KL : D_KL(Q || P)  (mode-seeking — ưu tiên token xác suất cao dưới Teacher)
  - JSD(beta)  : Generalized Jensen-Shannon Divergence, nội suy mượt giữa Forward KL (beta->0) và Reverse KL (beta->1)
                 (Paper dùng JSD(0.9) cho kết quả tốt nhất trên XSum trong Hình 2, 3 & A.12)
"""

from __future__ import annotations

import math


def shift_tokens_right(target_ids, decoder_start_token_id: int):
    """
    Dịch chuỗi đích sang phải 1 vị trí để tạo decoder_input_ids cho T5:
      target_ids        = [y_1, y_2, ..., y_L]
      decoder_input_ids = [START, y_1, ..., y_{L-1}]
    Nhờ đó logits[:, n] dự đoán chính xác phân bố p(. | y_{<n}, x) của token y_n.
    """
    shifted = target_ids.new_full(target_ids.shape, decoder_start_token_id)
    shifted[:, 1:] = target_ids[:, :-1]
    return shifted


def compute_gkd_loss(
    student_logits,
    teacher_logits,
    mask,
    divergence: str = "jsd",
    beta: float = 0.9,
    teacher_temp: float = 0.1,
):
    """
    Tính độ lệch mức token giữa Teacher (P) và Student (Q) theo Eq. (2):
      D(p_T || p_S)(y|x) = (1 / L_y) * sum_{n=1}^{L_y} D(p_T(.|y_{<n}, x) || p_S(.|y_{<n}, x))

    Lưu ý để kiểm tra tính đúng đắn:
      - Student temperature luôn giữ = 1.0 trong khi train (Mục 2).
      - Teacher logits đã được detached (`torch.no_grad()`), chia cho `teacher_temp`.
      - Tính trong không gian log (`log_softmax` + `logaddexp`) ở float32 để tránh tràn số.
    """
    import torch
    import torch.nn.functional as F

    log_q = F.log_softmax(student_logits.float(), dim=-1)
    log_p = F.log_softmax(teacher_logits.float() / teacher_temp, dim=-1)

    if divergence == "forward_kl":
        # D_KL(P || Q) = sum P * (log P - log Q)
        token_div = (log_p.exp() * (log_p - log_q)).sum(dim=-1)

    elif divergence == "reverse_kl":
        # D_KL(Q || P) = sum Q * (log Q - log P)
        token_div = (log_q.exp() * (log_q - log_p)).sum(dim=-1)

    elif divergence == "jsd":
        # Eq. (1): beta * KL(P || M) + (1 - beta) * KL(Q || M), với M = beta*P + (1 - beta)*Q
        log_beta = math.log(beta)
        log_one_minus_beta = math.log(1.0 - beta)
        log_m = torch.logaddexp(log_beta + log_p, log_one_minus_beta + log_q)

        kl_p_m = (log_p.exp() * (log_p - log_m)).sum(dim=-1)
        kl_q_m = (log_q.exp() * (log_q - log_m)).sum(dim=-1)
        token_div = beta * kl_p_m + (1.0 - beta) * kl_q_m

    else:
        raise ValueError(f"Divergence không hợp lệ: {divergence}")

    # Eq. (2): trung bình theo độ dài thật L_y của mỗi chuỗi, sau đó trung bình toàn batch
    mask_f = mask.float()
    seq_lens = mask_f.sum(dim=-1).clamp(min=1.0)
    per_seq_loss = (token_div * mask_f).sum(dim=-1) / seq_lens
    return per_seq_loss.mean()
