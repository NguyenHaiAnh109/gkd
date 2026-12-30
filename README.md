# Tái lập GKD trên XSum (Flan-T5-Large XSum → Flan-T5-Small) — Kaggle & Modal

Dự án tái lập **Generalized Knowledge Distillation (GKD)** từ bài báo *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (ICLR 2024), bám sát **Mục 4.1, Hình 3 (Data Efficiency) & Bảng A.1** trên bộ dữ liệu tóm tắt tin tức **XSum**.

## Cấu trúc thư mục

```text
.
├── run_kaggle.py       # Chạy miễn phí trên Kaggle GPU T4 x2 (~3–4.5 tiếng trọn bộ!)
├── run_modal.py        # Chạy song song trên Modal GPU L4 (~15 phút)
├── gkd/
│   ├── config.py       # Hằng số mặc định (Teacher fine-tune sẵn, Student 77M, độ dài 384/64)
│   ├── data.py         # Tải EdinburghNLP/xsum, thêm tiền tố "summarize: ", chia tập con lồng nhau
│   ├── loss.py         # Toán học lõi GKD: shift_tokens_right + Forward KL / Reverse KL / JSD(β)
│   ├── trainer.py      # PyTorch thuần: đánh giá Teacher sẵn, SFT Student, Algorithm 1 GKD & ROUGE Eval
│   └── reporting.py    # Vẽ 3 biểu đồ PNG & xuất summary.csv / summary.json / sample_predictions.txt
├── requirements.txt
└── result/             # Thư mục xuất kết quả & biểu đồ sau khi chạy
```

## Thiết lập thí nghiệm (tối ưu cho Kaggle T4 x2)
- **Teacher (fine-tune sẵn trên XSum):** `spacemanidol/flan-t5-large-6-4-xsum` (783M, từ `google/flan-t5-large`, chung tokenizer 32.128 với Student) → **bỏ qua hoàn toàn ~10 tiếng SFT Teacher**, chỉ mất ~4 phút đánh giá mốc!
- **Student:** `google/flan-t5-small` (77M) — SFT warm-start 600 steps (~18 phút trên T4).
- **Optimizer:** `Adafactor` (đúng Phụ lục A.2 của paper) + `fp32` tự động trên T4 (không bao giờ lỗi `NaN` của T5 trên `fp16`).
- **So sánh hiệu quả dữ liệu** trên các mức `0.5%` (~1K), `5%` (~10K), `25%` (~50K), `100%` (~204K):
  1. **`supervised_kd`** (`λ = 0.0`, **Forward KL** — baseline Eq. 3)
  2. **`gkd_supervised`** (`λ = 0.0`, **JSD(0.9)** — tách riêng hiệu ứng divergence mode-seeking)
  3. **`gkd_on_policy`** (`λ = 1.0`, **JSD(0.9)** — student tự sinh chuỗi, không cần nhãn tóm tắt)
- **Đánh giá đồng thời 2 chế độ:** **ROUGE-2 Temperature Sampling (`γ=1`, Hình 3)** và **ROUGE-2 Greedy (`Hình 1`)**.

---

## Cách chạy trên Kaggle Notebook (Miễn phí \$0, chọn Accelerator: **GPU T4 x2**)

```python
# Cell 1: Lấy code mới nhất & cài rouge-score
!git clone https://github.com/<ten-user>/<ten-repo>.git
%cd <ten-repo>
!pip install -q rouge-score

# Cell 2: Chạy đầy đủ (~3–4.5 tiếng trên 2× T4, dư sức dưới hạn mức 12h của Kaggle!)
# Thêm `--work-dir /tmp/gkd_cache` nếu muốn tab Output chỉ chứa đúng thư mục result/ (~500 KB)
!python run_kaggle.py --work-dir /tmp/gkd_cache

# Cell 3: Xem ngay bảng & 3 biểu đồ kết quả
from IPython.display import Image, display
import pandas as pd

display(pd.read_csv("/kaggle/working/result/summary.csv"))
for img in ["data_scaling_rouge2.png", "rouge2_bar_comparison.png", "training_loss_curves.png"]:
    display(Image(filename=f"/kaggle/working/result/{img}"))
```

*(Đổi Teacher khác bất cứ lúc nào qua cờ `--teacher-model`, ví dụ `--teacher-model Slowin/flan-t5-large-finetuned-xsum`.)*

---

## Cách chạy trên Modal (nếu muốn chạy siêu nhanh trên GPU L4)

```bash
modal run run_modal.py --quick --result-dir result_xsum
modal run run_modal.py --result-dir result_xsum
```
