# LoRA baseline: so sánh 5 model phát hiện lỗ hổng Solidity

Mỗi model được fine-tune bằng LoRA thuần để phân loại một hàm là **Safe** hay **Vulnerable**. Các model được so sánh bằng **F1 trên tập test**.

Dataset dùng cố định là `Dataset/final-dataset-v12-train-dappscan-half.json`, chia theo trường `split` có sẵn: 1.116 mẫu train, 96 mẫu val, 112 mẫu test.

```
ExperienceModel/
├── Dataset.zip              giải nén ra Dataset/ chứa các file dữ liệu
├── Model/
│   ├── CodeBERT/            train.py + run_train.sh
│   ├── CodeT5/              train.py + run_train.sh
│   ├── CodeLlama-7B/        train.py + run_train.sh
│   ├── CodeLlama-13B/       train.py + run_train.sh
│   ├── Qwen2.5-Coder-14B/   train.py + run_train.sh
│   └── compare_results.py   bảng so sánh các model (đọc Results/)
└── Results/                 kết quả từng lần chạy, chia theo model
    └── <Model>/run_01, run_02, ... (chạy thử: dryrun_01, ...)/
        ├── train.log             log chính: cấu hình, tiến trình, metric từng epoch, kết quả test
        │                         (mỗi dòng ghi thời gian đã chạy [hh:mm:ss], không ghi ngày giờ thực tế)
        ├── console.log           output thô: cảnh báo thư viện, traceback nếu crash
        ├── metrics.json          toàn bộ metric + cấu hình
        ├── test_predictions.csv  P(vulnerable) và dự đoán cho từng mẫu test
        ├── model/                cấu hình adapter và tham số huấn luyện; trọng số adapter không đưa lên GitHub
        └── FAILED.txt            chỉ có khi lần chạy bị lỗi
```

## Quy trình

Hai script `sync_to_server.sh` và `fetch_results.sh` dùng để đồng bộ với GPU server không được đưa vào thư mục này.

**1. Đồng bộ lên server** (chạy trên Mac):

```bash
bash ~/Desktop/ExperienceModel/sync_to_server.sh
```

**2. SSH vào server và cài thư viện.** Bước cài chỉ cần làm một lần:

```bash
ssh <user>@<gpu-server>
cd ~/ExperienceModel/Model
pip install -r requirements.txt
```

**3. Train từng model.** Nên đi từ model nhỏ đến model lớn. Với mỗi model, chạy thử trước để kiểm tra, rồi mới chạy thật:

```bash
cd ~/ExperienceModel/Model/CodeBERT
bash run_train.sh --dry-run      # chạy thử vài phút (chưa tính thời gian tải model lần đầu): kiểm tra model, VRAM, pipeline
bash run_train.sh                # chạy thật
```

`run_train.sh` tự chạy nền nên thoát SSH vẫn không dừng train. Sau khi khởi chạy, script in ra:
- đường dẫn folder kết quả,
- lệnh để theo dõi log (`tail -f .../train.log`),
- PID để dừng train (`kill <PID>`).

Script không cho chạy chồng: nếu đang có một lần train khác, nó báo lỗi và không chạy.

Khi train xong, dòng cuối `train.log` sẽ có `HOÀN TẤT ... Test F1-macro = ...`. Đến lúc đó mới chuyển sang model tiếp theo:
`CodeBERT` → `CodeT5` → `CodeLlama-7B` → `CodeLlama-13B` → `Qwen2.5-Coder-14B`.

**4. Tải kết quả về** (chạy trên Mac):

```bash
bash ~/Desktop/ExperienceModel/fetch_results.sh                 # tất cả
bash ~/Desktop/ExperienceModel/fetch_results.sh CodeLlama-7B    # chỉ một model
```

**5. So sánh các model** (chạy trên Mac):

```bash
python3 ~/Desktop/ExperienceModel/Model/compare_results.py
```

Script lấy lần chạy thành công mới nhất của từng model, in bảng xếp hạng theo F1-macro, rồi ghi ra `Results/comparison.md` và `Results/comparison.csv`.

## Phương pháp

| | |
|---|---|
| Loss | CrossEntropy chuẩn. Không dùng focal loss, class weight, sampler cân bằng hay source weighting |
| Input | Nguyên văn code của hàm, không thêm prompt |
| LoRA | r=16, alpha=32, dropout=0.05, gắn vào mọi lớp linear trong attention và MLP. Classification head được train đầy đủ |
| Lịch train | Tối đa 10 epoch, cosine LR, warmup 10%, effective batch 16, seed 42 |
| Chọn model | Checkpoint có F1-macro cao nhất trên val, early stopping với patience = 3 |
| Đánh giá chính | **F1-macro trên test với threshold 0.5**. Kèm theo F1, precision và recall của lớp Vulnerable, accuracy, confusion matrix, tỉ lệ phát hiện theo SWC |
| Kết quả phụ | F1 trên test với threshold dò trên val, chỉ để tham khảo |

Năm file `train.py` giống hệt nhau, chỉ khác khối `MODEL_CONFIG` ở đầu file:

| Model | HF id | Cách train | MAX_LEN | Batch × accum | LR | GPU |
|---|---|---|---|---|---|---|
| CodeBERT | microsoft/codebert-base | LoRA | 512 | 16 × 1 | 5e-4 | 0 |
| CodeT5 | Salesforce/codet5-base | LoRA | 512 | 8 × 2 | 5e-4 | 0 |
| CodeLlama-7B | codellama/CodeLlama-7b-hf | QLoRA 4-bit | 1024 | 4 × 4 | 2e-4 | 0 |
| CodeLlama-13B | codellama/CodeLlama-13b-hf | QLoRA 4-bit | 1024 | 2 × 8 | 2e-4 | 0 + 1 (26/14 layer) |
| Qwen2.5-Coder-14B | Qwen/Qwen2.5-Coder-14B | QLoRA 4-bit | 1024 | 1 × 16 | 2e-4 | 0 + 1 (32/16 layer) |

CodeBERT và CodeT5 chỉ nhận tối đa 512 token, nên khoảng 10% mẫu (CodeBERT) và 4% mẫu (CodeT5) bị cắt bớt. Đây là giới hạn của chính các model này.

## Lưu ý

- **Lần chạy đầu của mỗi model sẽ tải model từ HuggingFace.** Tổng cộng khoảng 70 GB ổ đĩa: CodeLlama-7B khoảng 13 GB, CodeLlama-13B khoảng 26 GB, Qwen-14B khoảng 30 GB.
- **Nếu bị OOM:**
  - Đọc `console.log` và `train.log` trong folder của lần chạy đó.
  - Giảm `train_bs` và tăng `grad_accum` trong `MODEL_CONFIG` sao cho tích của chúng vẫn bằng 16.
  - Với 2 model chia GPU, có thể chỉnh `layers_on_gpu0`.
  - Sửa ở Mac rồi chạy lại `sync_to_server.sh`.
- **Giải phóng tài nguyên:** mỗi lần train là một tiến trình Python riêng. Khi tiến trình kết thúc (xong hay lỗi), toàn bộ VRAM/RAM của nó được trả lại, nên có thể chạy model tiếp theo ngay. Kiểm tra bằng `nvidia-smi`: không còn tiến trình `python3 -u train.py`. Model đã tải vẫn nằm trong cache HuggingFace (ổ đĩa), để lần sau không phải tải lại.
- **Dùng Python của môi trường khác:** `PYTHON=/đường/dẫn/python bash run_train.sh`.
- **Sửa phần chung:** nếu sửa phần chung của `train.py` (mọi thứ ngoài `MODEL_CONFIG`), hãy sửa giống nhau ở cả 5 file để kết quả còn so sánh được.
