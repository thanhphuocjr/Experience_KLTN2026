# Log huấn luyện các mô hình phát hiện lỗ hổng

Thư mục này gom toàn bộ log huấn luyện của hai giai đoạn thực nghiệm ở Chương 4 của khóa luận. Các file đều là bản sao, bản gốc nằm trong `Results/<Model>/run_01` và `Results/<Model>/full_dataset`. Mọi lần chạy diễn ra trên GPU server gồm hai RTX 4070 Ti SUPER 16 GB.

## 1. Giai đoạn sàng lọc trên một nửa DAppSCAN (`SangLoc_NuaDAppSCAN/`)

- **Dữ liệu:** `Dataset/final-dataset-v12-train-dappscan-half.json` trong `Dataset.zip`, gồm 1.116 hàm train, 96 hàm val, 112 hàm test. Tập test có 72 hàm an toàn và 40 hàm có lỗ hổng.
- **Phương pháp:** cả năm mô hình được tinh chỉnh LoRA.
- **Bảng kết quả:** tương ứng Bảng 4.4.

| Mô hình | Macro-F1 | F1 lớp lỗi | Precision lớp lỗi | Recall lớp lỗi | Thời gian |
|---|---|---|---|---|---|
| Qwen2.5-Coder-14B | 0,607 | 0,547 | 0,473 | 0,650 | 1 giờ 24 phút |
| CodeLlama-13B | 0,569 | 0,458 | 0,442 | 0,475 | 1 giờ 5 phút |
| CodeBERT | 0,558 | 0,515 | 0,426 | 0,650 | 1 phút |
| CodeT5 | 0,538 | 0,485 | 0,407 | 0,600 | 4 phút |
| CodeLlama-7B | 0,526 | 0,505 | 0,403 | 0,675 | 17 phút |

Các chỉ số được tính trên tập test với ngưỡng 0,5. Mỗi thư mục mô hình gồm các file sau.

| File | Nội dung |
|---|---|
| `train.log` | log huấn luyện: cấu hình, tiến trình, metric từng epoch, kết quả test cuối |
| `console.log` | đầu ra thô của tiến trình, gồm cảnh báo thư viện |
| `repredict.log` | log của lần dự đoán lại tập test bằng adapter tốt nhất, giữ đúng thứ tự mẫu |
| `metrics.json` | metric cuối cùng sau khi dự đoán lại |
| `test_predictions.csv` | xác suất và nhãn dự đoán cho từng hàm test |

**Chênh lệch giữa `train.log` và `metrics.json`.** Kết quả test in ở cuối `train.log` có thể khác `metrics.json`, ví dụ Qwen 0,6172 so với 0,6070. Lý do là ở lần chạy đầu, thứ tự dự đoán bị lệch với thứ tự mẫu khi ghi file. Mỗi mô hình sau đó được dự đoán lại bằng chính adapter đã huấn luyện, như ghi trong `repredict.log`. Khóa luận dùng số liệu sau khi dự đoán lại. Bản cũ vẫn giữ trong `Results/<Model>/run_01/*.OLD_misaligned.*` để đối chiếu.

## 2. Giai đoạn huấn luyện đầy đủ (`HuanLuyen_DayDu/`)

- **Dữ liệu:** toàn bộ 10.356 hàm, gồm 8.246 hàm train, 1.061 hàm val, 1.049 hàm test.
- **Thử thách thêm:** ngoài tập test đầy đủ, mô hình còn được đánh giá trên phần dữ liệu thực tế gồm 549 hàm.
- **Bảng kết quả:** tương ứng Bảng 4.5 và 4.6.

| Mô hình | Thời gian chạy | Macro-F1 test | F1 dữ liệu thực tế | Ngưỡng |
|---|---|---|---|---|
| CodeLlama-13B (v11) | 15/09/2026, 11:02 → 21:07 | 0,888 | 0,776 | 0,525 |
| Qwen2.5-Coder-14B (v13) | 05/10/2026 14:36 → 06/10/2026 03:21 | 0,893 | 0,786 | 0,70 |

| File | Nội dung |
|---|---|
| `train.log` | log huấn luyện đầy đủ; phần TEST ở cuối file có ma trận nhầm lẫn, kết quả theo nguồn và dòng `real_world_total` |
| `threshold_config.json` | ngưỡng chọn trên tập val và metric cuối cùng, lưu cùng adapter |
| `trainer_state_checkpoint-*.json` | trạng thái của Hugging Face Trainer: loss và Macro-F1 trên val sau từng epoch, checkpoint tốt nhất |

Script huấn luyện tương ứng nằm ở `Model/<Model>/full_dataset/`. Mô tả chi tiết xem `README_FullDataset.md`.
