# Tái lập GKD trên XSum (Flan-T5-Large → Flan-T5-Small) — Hỗ trợ Modal & Kaggle

Dự án tái lập **Generalized Knowledge Distillation (GKD)** từ bài báo *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (ICLR 2024), bám sát **Mục 4.1, Hình 3 (Data Efficiency) & Bảng A.1** trên bộ dữ liệu tóm tắt tin tức **XSum**.

## Cấu trúc thư mục (dễ đọc, tách rõ từng trách nhiệm)

```text
.
├── run_modal.py        # Chạy song song nhiều GPU A10G trên Modal (có Volume cache)
├── run_kaggle.py       # Chạy trực tiếp trên Kaggle (hỗ trợ 1× P100 hoặc song song 2× T4)
├── gkd/
│   ├── config.py       # Hằng số mặc định (Teacher/Student, độ dài 512/64, ánh xạ phương pháp)
│   ├── data.py         # Tải EdinburghNLP/xsum, thêm tiền tố "summarize: ", chia tập con lồng nhau
│   ├── loss.py         # Toán học lõi GKD: shift_tokens_right + Forward KL / Reverse KL / JSD(β)
│   ├── trainer.py      # PyTorch thuần: SFT + Algorithm 1 GKD (generate 1 lần/batch) + ROUGE Eval
│   └── reporting.py    # Vẽ 3 biểu đồ PNG & xuất summary.csv / summary.json / sample_predictions.txt
├── requirements.txt
└── result/             # Thư mục xuất kết quả & biểu đồ sau khi chạy
```

## Thiết lập thí nghiệm (khớp Hình 3 của Paper)
- **Teacher:** `google/flan-t5-large` (780M) — fine-tune SFT trên XSum
- **Student:** `google/flan-t5-small` (77M) — khởi tạo từ checkpoint SFT trên XSum
- **Optimizer:** `Adafactor` (đúng Phụ lục A.2 của paper — cực nhẹ VRAM cho cả Modal lẫn Kaggle 16GB)
- **So sánh hiệu quả dữ liệu** trên các mức `0.5%` (~1K), `5%` (~10K), `25%` (~50K), `100%` (~204K):
  1. **`supervised_kd`** (`λ = 0.0`, **Forward KL** — baseline kinh điển Eq. 3)
  2. **`gkd_supervised`** (`λ = 0.0`, **JSD(0.9)** — tách riêng tác động của hàm divergence mode-seeking)
  3. **`gkd_on_policy`** (`λ = 1.0`, **JSD(0.9)** — student tự sinh chuỗi, không cần nhãn tóm tắt)
  *(Ngoài ra hỗ trợ `imit_kd` và `gkd_mixed` qua cờ `--methods`.)*
- **Đánh giá đồng thời 2 chế độ:** **ROUGE-2 Temperature Sampling (`γ=1`, Hình 3)** và **ROUGE-2 Greedy (`Hình 1`)**.

---

## Cách 1: Chạy trên Modal

```bash
pip install modal
modal setup

# Chạy thử nhanh (~3–4 phút)
modal run run_modal.py --quick

# Chạy đầy đủ (0.5%, 5%, 25%, 100% dữ liệu XSum -> xuất vào ./result/)
modal run run_modal.py

# Nếu muốn giữ kết quả GSM8K cũ trong result/, đổi thư mục xuất:
modal run run_modal.py --result-dir result_xsum
```

---

## Cách 2: Chạy trên Kaggle Notebook (khuyên chọn Accelerator: **GPU T4 x2**)

1. Upload thư mục dự án (hoặc `git clone` repo của bạn) vào Kaggle.
2. Chạy trong cell Notebook:

```bash
!pip install -q rouge-score

# Chạy thử nhanh kiểm tra pipeline
!python run_kaggle.py --quick

# Chạy đầy đủ (tự động chia song song trên 2 GPU T4, tự lưu cache vào /kaggle/working/gkd_cache)
!python run_kaggle.py
```

- Code tự động nhận diện GPU **T4/P100** không có `bf16` và chuyển sang **`fp32 + Adafactor + gradient_checkpointing`** (tránh hoàn toàn lỗi `NaN` của T5 trên `fp16`).
- Kết quả xuất tự động vào `/kaggle/working/result/` (có thể bấm **Save Version → Save & Run All (Commit)** để chạy nền).

---

## Kết quả xuất ra trong `result/`
- `data_scaling_rouge2.png`: Biểu đồ đường ROUGE-2 theo tỷ lệ dữ liệu (2 khung: Temperature Sampling `γ=1` giống Hình 3 và Greedy giống Hình 1).
- `rouge2_bar_comparison.png`: Biểu đồ cột so sánh Teacher, Student gốc và toàn bộ cấu hình KD/GKD.
- `training_loss_curves.png`: Đường cong loss theo step ở từng mức dữ liệu.
- `summary.csv` & `summary.json`: Đầy đủ ROUGE-2 (Temp & Greedy), ROUGE-1, ROUGE-L, thời gian chạy và lịch sử loss.
- `sample_predictions.txt`: In trực tiếp bài báo, tóm tắt gốc và bản tóm tắt của từng mô hình để kiểm chứng trực quan.
