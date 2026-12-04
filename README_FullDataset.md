# Huấn luyện trên tập dữ liệu đầy đủ: CodeLlama-13B và Qwen2.5-Coder-14B

Thư mục gốc `ExperienceModel` gồm hai phần.

- **Giai đoạn sàng lọc** (`Model/README.md`, các thư mục `run_01`): năm mô hình được tinh chỉnh LoRA trên một nửa DAppSCAN, gồm 1.116 / 96 / 112 mẫu.
- **Giai đoạn huấn luyện đầy đủ** (tài liệu này): hai mô hình tốt nhất ở vòng sàng lọc được huấn luyện lại trên toàn bộ tập dữ liệu gồm 10.356 hàm. Kết quả tương ứng với Bảng 4.5 của khóa luận.

## Kết quả

| Mô hình | Phương pháp | Macro-F1 (test) | F1 (hợp đồng thực tế) | Ngưỡng |
|---|---|---|---|---|
| CodeLlama-13B | QLoRA 4-bit | 0,888 | 0,776 | 0,525 |
| Qwen2.5-Coder-14B | QLoRA 4-bit, Focal Loss | 0,893 | 0,786 | 0,70 |

- **Tập test** gồm 1.049 hàm.
- **Tập hợp đồng thực tế** gồm 549 hàm. Đó là phần của tập test đến từ DAppSCAN (223 hàm) và iAudit/TrustLLM (326 hàm), tức là không tính 500 hàm tổng hợp của `kaggle_ds2`.

## Dữ liệu

Các file dữ liệu nằm trong `Dataset.zip`, giải nén ra thư mục `Dataset/`. File `Dataset/final-dataset-v12-train.json` chứa 10.356 hàm. Mỗi mẫu có trường `split` sẵn để chia tập.

| Tập | Số hàm |
|---|---|
| train | 8.246 |
| val | 1.061 |
| test | 1.049 |

| Nguồn | Số hàm |
|---|---|
| kaggle_ds2 | 4.600 |
| iaudit_trustllm | 3.111 |
| dappscan | 2.645 |

CodeLlama-13B được huấn luyện trên `Dataset/final-dataset-v11-train.json`, còn Qwen2.5-Coder-14B dùng `Dataset/final-dataset-v12-train.json`. Hai file có cùng 10.356 hàm, giống hệt nhau về mã nguồn, nhãn và tập chia. Bản v12 chỉ bổ sung các trường mô tả SWC và dòng lỗi như `swc_id`, `vulnerable_lines`. Vì vậy hai mô hình được huấn luyện và đánh giá trên cùng một tập test.

## Cấu trúc

```
Dataset.zip                                     chứa Dataset/final-dataset-v11-train.json (dùng cho CodeLlama-13B),
                                                final-dataset-v12-train.json (dùng cho Qwen) và bản một nửa DAppSCAN
Model/CodeLlama-13B/full_dataset/
└── train_codellama13b_v11.py                   script huấn luyện CodeLlama-13B v11
Model/Qwen2.5-Coder-14B/full_dataset/
├── train_qwen25_v13.py                         script huấn luyện Qwen v13
└── run_train.sh                                lệnh khởi chạy trên GPU server
Results/Qwen2.5-Coder-14B/full_dataset/
├── train.log                                   log huấn luyện đầy đủ, 05/10/2026 14:36 → 06/10/2026 03:21
├── threshold_config.json                       ngưỡng, metric test, cấu hình cuối
├── checkpoints/checkpoint-*/trainer_state.json lịch sử loss và metric validation theo từng epoch
├── model/                                      adapter_config.json, training_args.bin
└── inference_kaggle/                           log Kaggle khi nạp adapter để suy luận
    ├── llm-bscvm-v13-selftest_v1, v2           tự kiểm tra mô hình
    └── llm-bscvm-v13-server_v1 … v4            chạy API phục vụ hệ thống
Results/CodeLlama-13B/full_dataset/
├── train.log                                   log huấn luyện đầy đủ, 15/09/2026 11:02 → 21:07 (10 giờ 4 phút)
├── checkpoints/checkpoint-*/trainer_state.json lịch sử loss và metric validation theo từng epoch
├── threshold_config.json                       ngưỡng, metric val/test/thực tế, cấu hình huấn luyện
├── model/                                      adapter_config.json, training_args.bin
└── e2e_kaggle/                                 log Kaggle chạy E2E kiểm toán có nạp adapter 13B
```

Các file `*_log.json` là log thô tải từ Kaggle API. Mỗi phần tử là một dòng stdout hoặc stderr kèm thời điểm. Các file `*_notebook.html` là notebook đã chạy, lưu từ trang Kaggle.

## Đọc kết quả

**Qwen2.5-Coder-14B.** Trong `train.log`, phần "BENCHMARK TRÊN TEST SET" ở cuối file có các thông tin sau:

- Macro-F1 0,8932 tại ngưỡng 0,700.
- Ma trận nhầm lẫn TN=540, FP=50, FN=60, TP=399.
- Kết quả theo từng nguồn dữ liệu.
- Dòng `real_world_total` với n=549 và F1=0,7855.

Các con số trên trùng với `threshold_config.json`.

**CodeLlama-13B.** Trong `train.log`, phần TEST (n=1049) ở cuối file có các thông tin sau:

- Ngưỡng 0,525, chọn theo F1 trên tập validation (val F1 0,9159).
- Macro-F1 0,8877.
- Ma trận nhầm lẫn TN=532, FP=58, FN=58, TP=401.
- Kết quả theo từng nguồn dữ liệu.
- Dòng `real_world_total` với n=549 và F1=0,7759.

Các con số trên trùng với `threshold_config.json`. Tiêu đề phần TEST trong log ghi "CodeLlama-13B v10" do script dùng lại chuỗi in từ bản trước. Đường dẫn dataset nạp vào và thư mục lưu mô hình đều là bản v11.

## Giới hạn của bằng chứng

- **Nguồn gốc các file.** Cả hai mô hình được huấn luyện trên GPU server, trong thư mục `~/server_train`, không phải trên Kaggle. Log, script và `trainer_state.json` được tải trực tiếp từ thư mục đó về. Riêng `train_qwen25_v13.py` là bản trên server ngày 05/10/2026, đúng bản đã chạy: có line head phụ với trọng số 0,2.
- **Kaggle chỉ chứa bản sao để suy luận.** Kaggle dataset `thanhphuocjr/codellama-v11-13b-detector-final` (tải lên ngày 22/09/2026) và `thanhphuocjr/llm-bscvm-v13-adapter` chứa adapter đã huấn luyện, dùng cho các notebook suy luận và E2E.
- **Trọng số adapter và tokenizer không đặt trong repo này.** Các file này nặng hàng trăm MB đến khoảng 1 GB, vượt giới hạn 100 MB mỗi file của GitHub, và không cần để đối chiếu kết quả. Adapter Qwen2.5-Coder-14B v13, mô hình được chọn cho hệ thống, được công khai trên Hugging Face tại [ntpjr/qwen25-coder-14b-scvuln-v13](https://huggingface.co/ntpjr/qwen25-coder-14b-scvuln-v13). Thư mục `model/` chỉ giữ `adapter_config.json` và `training_args.bin` để cho thấy cấu hình đã dùng.
- **Địa chỉ IP công khai đã được che.** Đó là IP của các máy gọi vào API trong ba log `llm-bscvm-v13-server_v1, v3, v4`, được thay bằng `x.x.x.x`. Ngoài điểm này, các log được giữ nguyên.
