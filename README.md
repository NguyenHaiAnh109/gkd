# Tái lập GKD trên XSum (Flan-T5-Large XSum → Flan-T5-Small) — Kaggle & Modal

Dự án tái lập **Generalized Knowledge Distillation (GKD)** từ bài báo *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (ICLR 2024), bám sát **Mục 4.1, Hình 3, Bảng A.1 & Phụ lục A.3** trên bộ dữ liệu tóm tắt tin tức **XSum**.

## Cấu trúc thư mục

```text
.
├── verify_logic.py     # Kiểm chứng toán học & logic GKD (chạy 1 giây trước khi train!)
├── run_kaggle.py       # Chạy miễn phí trên Kaggle GPU T4 x2 (~7 tiếng trọn bộ nâng cao)
├── run_modal.py        # Chạy song song trên Modal GPU L4
├── gkd/
│   ├── config.py       # Hằng số mặc định (Teacher fine-tune sẵn, dropout=0.0, LR theo Phụ lục A.3)
│   ├── data.py         # Tải EdinburghNLP/xsum, tiền tố "summarize: ", tập con lồng nhau 0.5%–100%
│   ├── loss.py         # Toán học lõi GKD: Forward KL, Reverse KL, JSD(β) chuẩn hóa theo Huszár (2015)
│   ├── trainer.py      # PyTorch thuần: đánh giá Teacher sẵn, SFT Student, Algorithm 1 GKD & ROUGE Eval
│   └── reporting.py    # Vẽ 5 biểu đồ so sánh trực quan & xuất summary.csv / summary.json / sample_predictions.txt
└── result/             # Thư mục xuất kết quả & 5 biểu đồ sau khi chạy
```

## Thiết lập thí nghiệm (nâng cấp sát Bảng A.1 & Hình 3)
- **Teacher (fine-tune sẵn trên XSum):** `spacemanidol/flan-t5-large-6-4-xsum` (783M, Greedy ROUGE-2 ~19.4, chung tokenizer 32.128 với Student).
- **Student:** `google/flan-t5-small` (77M) — SFT warm-start **1.800 steps**, `dropout_rate = 0.0`, `lr = 1e-3` (đúng Bảng A.1 & Phụ lục A.3).
- **Optimizer:** `Adafactor` (đúng Phụ lục A.2, không clip grad norm ngoài xung đột với Adafactor) + `fp32` tự động trên T4.
- **Distillation:** **1.000 steps** trên 4 mức dữ liệu `0.5%`, `5%`, `25%`, `100%` × 3 phương pháp (`supervised_kd`, `gkd_supervised`, `gkd_on_policy`), với `JSD(0.9)` được chuẩn hóa bởi `1 / min(β, 1-β)` để cùng thang đo loss/gradient với KL.

---

## Cách chạy trên Kaggle Notebook (Miễn phí \$0, chọn **Accelerator: GPU T4 x2**)

```python
# Cell 1: Lấy code mới nhất, cài rouge-score & kiểm chứng logic toán học (1 giây)
!rm -rf /kaggle/working/gkd
!git clone https://github.com/NguyenHaiAnh109/gkd.git /kaggle/working/gkd
%cd /kaggle/working/gkd
!pip install -q rouge-score
!python verify_logic.py

# Cell 2: Chạy đầy đủ (~7 tiếng trên T4 x2, dưới hạn mức 12h của Kaggle)
!python run_kaggle.py --work-dir /tmp/gkd_cache

# Cell 3: Xem bảng số liệu & toàn bộ 5 biểu đồ so sánh
from IPython.display import Image, display
import pandas as pd

display(pd.read_csv("/kaggle/working/result/summary.csv"))
for img in [
    "1_data_scaling_rouge2.png",
    "2_improvement_over_student.png",
    "3_sampling_vs_greedy_gap.png",
    "4_rouge1_rouge2_rougel.png",
    "5_training_loss_curves.png",
]:
    display(Image(filename=f"/kaggle/working/result/{img}"))
```

## 5 biểu đồ tự động xuất vào `result/`
1. `1_data_scaling_rouge2.png`: Đường cong Data Efficiency (Temp Sampling `γ=1` giống Hình 3 & Greedy giống Hình 1).
2. `2_improvement_over_student.png`: Mức tăng trực tiếp `ΔROUGE-2` so với Student SFT gốc ở từng mức dữ liệu.
3. `3_sampling_vs_greedy_gap.png`: So sánh Greedy vs Temp Sampling (`γ=1`) và khoảng sụt giảm `gap` — chứng minh hiệu ứng Mode-Seeking của `JSD(0.9)`.
4. `4_rouge1_rouge2_rougel.png`: So sánh đồng thời `ROUGE-1`, `ROUGE-L`, `ROUGE-2` tại 0.5% vs 100% dữ liệu.
5. `5_training_loss_curves.png`: Đường cong Training Loss đã chuẩn hóa cùng thang đo (kèm trung bình trượt).
