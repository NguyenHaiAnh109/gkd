"""
Hàm toán học cốt lõi của GKD (Eq. 1 & Eq. 2 trong paper — trang 3):
  - Forward KL : D_KL(P || Q)  (mode-covering — dùng cho baseline Supervised KD, Eq. 3)
  - Reverse KL : D_KL(Q || P)  (mode-seeking — ưu tiên các token xác suất cao dưới Teacher)
  - JSD(beta)  : Generalized Jensen-Shannon Divergence, nội suy mượt giữa Forward KL (beta->0)
                 và Reverse KL (beta->1).

Về hệ số chuẩn hóa `normalize_jsd=True` (bám sát định lý Huszár 2015 ở trang 3 paper):
  Paper chỉ ra:
      lim_{beta -> 0} D_JSD(beta)(P || Q) / beta       = D_KL(P || Q)   (Forward KL)
      lim_{beta -> 1} D_JSD(beta)(P || Q) / (1 - beta) = D_KL(Q || P)   (Reverse KL)
  Với beta = 0.9, giá trị gốc D_JSD(0.9) bị co nhỏ đi ~10 lần (hệ số 1 - beta = 0.1).
  Chia cho hằng số dương `min(beta, 1 - beta)` KHÔNG làm đổi nghiệm tối ưu (argmin giữ nguyên 100%),
  nhưng đưa độ lớn loss và gradient của JSD(0.9) về CÙNG THANG ĐO với Forward KL / Reverse KL.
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
    normalize_jsd: bool = True,
):
    """
    Tính độ lệch mức token giữa Teacher (P) và Student (Q) theo Eq. (2):
      D(p_T || p_S)(y|x) = (1 / L_y) * sum_{n=1}^{L_y} D(p_T(.|y_{<n}, x) || p_S(.|y_{<n}, x))

    Kiểm soát tính đúng đắn:
      - Student temperature luôn giữ = 1.0 trong khi train (Mục 2).
      - Teacher logits đã detached (`torch.no_grad()`), chia cho `teacher_temp`.
      - Toàn bộ phép tính log-space chạy ở float32 để không bao giờ bị NaN/tràn số.
      - Vị trí PAD (`mask == 0`) bị triệt tiêu hoàn toàn cả loss lẫn gradient.
    """
    import torch
    import torch.nn.functional as F

    log_q = F.log_softmax(student_logits.float(), dim=-1)
    log_p = F.log_softmax(teacher_logits.float() / teacher_temp, dim=-1)

    if divergence == "forward_kl":
        # D_KL(P || Q) = sum_v P(v) * (log P(v) - log Q(v))
        token_div = (log_p.exp() * (log_p - log_q)).sum(dim=-1)

    elif divergence == "reverse_kl":
        # D_KL(Q || P) = sum_v Q(v) * (log Q(v) - log P(v))
        token_div = (log_q.exp() * (log_q - log_p)).sum(dim=-1)

    elif divergence == "jsd":
        if not (0.0 < beta < 1.0):
            raise ValueError(f"beta của JSD phải thỏa 0 < beta < 1, nhận được: {beta}")
        # Eq. (1): beta * KL(P || M) + (1 - beta) * KL(Q || M), với M = beta*P + (1 - beta)*Q
        log_beta = math.log(beta)
        log_one_minus_beta = math.log(1.0 - beta)
        log_m = torch.logaddexp(log_beta + log_p, log_one_minus_beta + log_q)

        kl_p_m = (log_p.exp() * (log_p - log_m)).sum(dim=-1)
        kl_q_m = (log_q.exp() * (log_q - log_m)).sum(dim=-1)
        token_div = beta * kl_p_m + (1.0 - beta) * kl_q_m

        if normalize_jsd:
            # Chuẩn hóa theo giới hạn Huszár (2015) ở trang 3 paper để loss/grad cùng thang đo với KL
            token_div = token_div / min(beta, 1.0 - beta)

    else:
        raise ValueError(f"Divergence không hợp lệ: {divergence}")

    # Eq. (2): trung bình theo độ dài thật L_y của mỗi chuỗi, sau đó trung bình toàn batch
    mask_f = mask.float()
    seq_lens = mask_f.sum(dim=-1).clamp(min=1.0)
    per_seq_loss = (token_div * mask_f).sum(dim=-1) / seq_lens
    return per_seq_loss.mean()
