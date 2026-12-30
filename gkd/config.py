"""
Cấu hình mặc định cho bài toán XSum (Mục 4.1, Hình 3 & Bảng A.1 của paper GKD — ICLR 2024).

Tất cả hằng số quan trọng đều gom tại đây để bạn dễ kiểm tra và điều chỉnh.
"""

APP_NAME = "gkd-flan-t5-xsum"
VOLUME_NAME = "gkd-flan-t5-xsum-vol"
VOL_PATH = "/vol"

# Teacher đã fine-tune sẵn trên XSum (từ google/flan-t5-large, chung tokenizer 32,128 với Flan-T5-Small)
# -> Bỏ qua hoàn toàn ~10 tiếng SFT Teacher trên Kaggle T4!
TEACHER_NAME = "spacemanidol/flan-t5-large-6-4-xsum"  # 783M params, đã fine-tune XSum
STUDENT_NAME = "google/flan-t5-small"                 # 77M params

# GPU mặc định trên Modal (L4 có bf16 gốc và tiết kiệm hơn A10G)
GPU_TYPE = "L4"

# Độ dài chuỗi XSum:
#   - MAX_INPUT_LEN = 384: giữ trọn phần nội dung chính bài báo BBC XSum, nhanh hơn ~40% so với 512 trên Kaggle T4
#   - MAX_OUTPUT_LEN = 64: đúng nguyên bản Bảng A.1 của paper
MAX_INPUT_LEN = 384
MAX_OUTPUT_LEN = 64

# Tỷ lệ dữ liệu mặc định khớp Hình 3 của paper: 0.5% (~1K), 5% (~10K), 25% (~50K), 100% (~204K)
DEFAULT_FRACTIONS = "0.005,0.05,0.25,1.0"

# Các phương pháp so sánh (khớp Hình 3 của paper):
#   - fixed_divergence != None -> luôn cố định divergence đó (Supervised KD luôn dùng Forward KL theo Eq. 3)
#   - fixed_divergence == None -> dùng divergence GKD người dùng chọn (mặc định JSD(0.9) theo Hình 2 & 3)
METHOD_SPECS = {
    "supervised_kd":  {"lambda": 0.0, "fixed_divergence": "forward_kl", "desc": "Supervised KD (λ=0, Forward KL — Eq. 3)"},
    "imit_kd":        {"lambda": 0.5, "fixed_divergence": "forward_kl", "desc": "ImitKD (λ=0.5, Forward KL)"},
    "gkd_supervised": {"lambda": 0.0, "fixed_divergence": None,         "desc": "GKD Supervised (λ=0, GKD div)"},
    "gkd_mixed":      {"lambda": 0.5, "fixed_divergence": None,         "desc": "GKD Mixed (λ=0.5, GKD div)"},
    "gkd_on_policy":  {"lambda": 1.0, "fixed_divergence": None,         "desc": "GKD On-Policy (λ=1.0, GKD div)"},
}

DEFAULT_METHODS = "supervised_kd,gkd_supervised,gkd_on_policy"


def resolve_method_config(method_name: str, gkd_divergence: str, gkd_beta: float) -> dict:
    """Trả về (lambda, divergence, beta) chính xác cho từng phương pháp."""
    if method_name not in METHOD_SPECS:
        raise ValueError(f"Method không hợp lệ: '{method_name}'. Chọn trong: {list(METHOD_SPECS.keys())}")
    spec = METHOD_SPECS[method_name]
    div = spec["fixed_divergence"] if spec["fixed_divergence"] is not None else gkd_divergence
    return {
        "method": method_name,
        "lambda_on_policy": spec["lambda"],
        "divergence": div,
        "beta": gkd_beta if div == "jsd" else 0.0,
    }
