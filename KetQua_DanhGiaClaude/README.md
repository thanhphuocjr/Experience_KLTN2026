# Kết quả đánh giá Claude làm giám khảo trên 640 hàm Solodit

Thư mục này chứa kết quả thử dùng Claude làm giám khảo, gán nhãn Safe hoặc Vulnerable cho các hàm Solidity, rồi so với nhãn mẫu.

- **Nguồn:** Google Sheet "solodit_claude_judge_v1" trong thư mục Google Drive "KLTN 2026", tải về ngày 04/12/2026.
- `solodit_claude_judge_v1.xlsx` là bản gốc đầy đủ các tab.
- `csv/` chứa mỗi tab thành một file CSV, mã hóa UTF-8.

## Cách làm

- **Dữ liệu:** 640 hàm Solidity lấy từ bộ iAudit/Solodit. Nhãn mẫu có 345 hàm Vulnerable và 295 hàm Safe.
- **Chấm mù:** Claude chỉ đọc mã trong tab "Code chưa label", không xem nhãn mẫu.
- **Tiêu chí v1:** một hàm là Vulnerable khi có lỗ hổng khai thác được hoặc lỗi logic rõ ràng. Mỗi mẫu chỉ gồm một hoặc vài hàm, không có ngữ cảnh hợp đồng.

## Kết quả

| Chỉ số | Giá trị |
|---|---|
| Accuracy | 66,88% |
| Precision (Vulnerable) | 86,74% |
| Recall (Vulnerable) | 45,51% |
| F1 (Vulnerable) | 59,70% |
| Specificity (nhận đúng Safe) | 91,86% |
| Balanced accuracy | 68,69% |
| MCC | 0,414 |
| Mốc so sánh: đoán toàn bộ là Vulnerable | 53,91% |

| | Claude: Vulnerable | Claude: Safe |
|---|---|---|
| Mẫu: Vulnerable | 157 (TP) | 188 (FN) |
| Mẫu: Safe | 24 (FP) | 271 (TN) |

Claude ít báo nhầm hàm an toàn, nhưng bỏ sót nhiều hàm được gán nhãn lỗi. Lý do là nhãn mẫu dựa theo nguồn: mọi mẫu trích từ báo cáo audit đều là Vulnerable, kể cả lỗi mức Low/QA, còn Claude chỉ thấy một hàm, không có ngữ cảnh hợp đồng.

## Các tab

| CSV | Nội dung |
|---|---|
| `01_Code_chua_label` | mã của 640 hàm, đầu vào cho Claude |
| `02_Label_mau` | nhãn mẫu và `original_id` trong bộ dữ liệu gốc |
| `03_Claude_label` | nhãn Claude gán, kèm giải thích ngắn |
| `04_Ket_qua_so_sanh` | so sánh từng hàm (TP/TN/FP/FN) và bảng tổng hợp chỉ số |
