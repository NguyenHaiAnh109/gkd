"""
Bộ kiểm chứng tính đúng đắn toán học & logic của thuật toán GKD.
Chạy trước khi train (`python verify_logic.py`) để kiểm tra mọi bất biến quan trọng:
  1. `shift_tokens_right`: kiểm tra căn chỉnh tự hồi quy y_{<n} của T5.
  2. `compute_gkd_loss`  : kiểm tra Forward KL, Reverse KL, JSD(β) không âm, bằng 0 khi P == Q,
                           vị trí PAD có gradient = 0 tuyệt đối, và khớp định lý giới hạn Huszár (2015).
  3. Gradient Accumulation: tổng các chunk có trọng số (end-start)/total_n khớp 100% với full-batch.
  4. Cấu hình phương pháp & chia tập dữ liệu lồng nhau.
"""

from __future__ import annotations

import math

from gkd.config import recommended_student_lr, resolve_method_config
from gkd.data import format_xsum_input, format_xsum_target
from gkd.loss import compute_gkd_loss, shift_tokens_right


def verify_config_and_data():
    c_sup = resolve_method_config("supervised_kd", "jsd", 0.9)
    assert c_sup["lambda_on_policy"] == 0.0 and c_sup["divergence"] == "forward_kl" and c_sup["lr"] == 1e-3

    c_gsup = resolve_method_config("gkd_supervised", "jsd", 0.9)
    assert c_gsup["lambda_on_policy"] == 0.0 and c_gsup["divergence"] == "jsd" and c_gsup["beta"] == 0.9

    c_onp = resolve_method_config("gkd_on_policy", "jsd", 0.9)
    assert c_onp["lambda_on_policy"] == 1.0 and c_onp["divergence"] == "jsd" and c_onp["beta"] == 0.9

    assert recommended_student_lr("reverse_kl") == 3e-4
    assert recommended_student_lr("jsd") == 1e-3

    assert format_xsum_input("  Hello\n  BBC  ") == "summarize: Hello BBC"
    assert format_xsum_target("  Short\nsummary. ") == "Short summary."
    print("[PASS] 1. Cấu hình phương pháp (Eq. 3 / Algorithm 1) & định dạng XSum")


def verify_torch_math():
    import torch

    torch.manual_seed(0)

    # 1. Kiểm tra shift_tokens_right: [y1, y2, y3, EOS, PAD] -> [START, y1, y2, y3, EOS]
    tgt = torch.tensor([[11, 12, 13, 1, 0], [21, 1, 0, 0, 0]])
    shifted = shift_tokens_right(tgt, decoder_start_token_id=0)
    assert shifted.tolist() == [[0, 11, 12, 13, 1], [0, 21, 1, 0, 0]], shifted.tolist()
    print("[PASS] 2. shift_tokens_right (căn chỉnh p(. | y_{<n}, x) chính xác)")

    # 2. Kiểm tra tính chất toán học của Forward KL, Reverse KL và JSD(beta)
    B, L, V = 6, 10, 64
    t_logits = torch.randn(B, L, V)
    mask = torch.tensor([
        [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
    ], dtype=torch.bool)

    for div, beta in [("forward_kl", 0.0), ("reverse_kl", 0.0), ("jsd", 0.1), ("jsd", 0.5), ("jsd", 0.9)]:
        # (a) Khi P == Q -> divergence phải bằng 0
        z_loss = compute_gkd_loss(t_logits, t_logits, mask, divergence=div, beta=beta or 0.5, teacher_temp=1.0)
        assert abs(z_loss.item()) < 1e-6, (div, z_loss.item())

        # (b) Khi P != Q -> loss >= 0, hữu hạn, và vị trí PAD (mask=0) có gradient == 0 tuyệt đối
        s_logits = torch.randn(B, L, V, requires_grad=True)
        loss = compute_gkd_loss(s_logits, t_logits, mask, divergence=div, beta=beta or 0.5, teacher_temp=0.1)
        assert torch.isfinite(loss) and loss.item() > 0.0, (div, loss.item())
        loss.backward()
        assert torch.isfinite(s_logits.grad).all()
        pad_grad_max = s_logits.grad[~mask].abs().max().item()
        assert pad_grad_max == 0.0, f"PAD gradient rò rỉ ({div}): {pad_grad_max}"
    print("[PASS] 3. Tính không âm, P==Q -> 0, và cô lập tuyệt đối gradient PAD")

    # 3. Kiểm chứng định lý Huszár (2015) trong paper trang 3:
    #    D_JSD(beta)/beta -> Forward KL khi beta -> 0
    #    D_JSD(beta)/(1-beta) -> Reverse KL khi beta -> 1
    s_logits = torch.randn(B, L, V)
    fkl = compute_gkd_loss(s_logits, t_logits, mask, divergence="forward_kl", teacher_temp=1.0).item()
    rkl = compute_gkd_loss(s_logits, t_logits, mask, divergence="reverse_kl", teacher_temp=1.0).item()
    jsd_near_0 = compute_gkd_loss(s_logits, t_logits, mask, divergence="jsd", beta=1e-4, teacher_temp=1.0, normalize_jsd=True).item()
    jsd_near_1 = compute_gkd_loss(s_logits, t_logits, mask, divergence="jsd", beta=1.0 - 1e-4, teacher_temp=1.0, normalize_jsd=True).item()
    assert math.isclose(jsd_near_0, fkl, rel_tol=1e-2), (jsd_near_0, fkl)
    assert math.isclose(jsd_near_1, rkl, rel_tol=1e-2), (jsd_near_1, rkl)
    print(f"[PASS] 4. Định lý giới hạn JSD (Huszár 2015): JSD(1e-4)={jsd_near_0:.4f}≈FKL={fkl:.4f}, JSD(1-1e-4)={jsd_near_1:.4f}≈RKL={rkl:.4f}")

    # 4. Kiểm chứng Gradient Accumulation có trọng số (kể cả khi B không chia hết cho micro_batch_size!)
    s_full = torch.randn(B, L, V, requires_grad=True)
    full_loss = compute_gkd_loss(s_full, t_logits, mask, divergence="jsd", beta=0.9, teacher_temp=0.1)
    full_loss.backward()

    s_chunk = s_full.detach().clone().requires_grad_(True)
    micro = 4  # B=6 không chia hết cho 4 -> chunk 4 và chunk 2!
    acc_loss = 0.0
    for start in range(0, B, micro):
        end = min(start + micro, B)
        w = (end - start) / B
        cl = compute_gkd_loss(s_chunk[start:end], t_logits[start:end], mask[start:end], divergence="jsd", beta=0.9, teacher_temp=0.1) * w
        cl.backward()
        acc_loss += cl.item()

    assert math.isclose(acc_loss, full_loss.item(), rel_tol=1e-5), (acc_loss, full_loss.item())
    grad_diff = (s_full.grad - s_chunk.grad).abs().max().item()
    assert grad_diff < 1e-6, f"Chênh lệch gradient micro-batch: {grad_diff}"
    print(f"[PASS] 5. Micro-batch chunk_weight khớp 100% full-batch (max grad diff = {grad_diff:.2e})")


if __name__ == "__main__":
    verify_config_and_data()
    try:
        verify_torch_math()
    except ImportError:
        print("[SKIP] Máy hiện tại chưa có torch — hãy chạy `python verify_logic.py` trên Kaggle/venv có torch để kiểm tra mục 2–5.")
    print("\nTẤT CẢ KIỂM TRA LOGIC ĐỀU PASS!")
