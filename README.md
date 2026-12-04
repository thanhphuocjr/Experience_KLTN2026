# Bằng chứng thực nghiệm của khóa luận

| Thư mục | Nội dung |
|---|---|
| `Logs_HuanLuyen/` | log huấn luyện: sàng lọc năm mô hình trên một nửa DAppSCAN và huấn luyện đầy đủ CodeLlama-13B, Qwen2.5-Coder-14B |
| `KetQua_ChayHeThong/` | kết quả chạy toàn hệ thống và đánh giá bước sửa lỗi |
| `KetQua_Ablation/` | ablation bước phát hiện (LLM / Static / RAG và các tổ hợp) trên 326 hàm iAudit thuộc tập test của bộ phát hiện |
| `KetQua_Fixer50/` | chấm tay bản sửa của Fixer trên 50 hàm lỗi có đáp án, lấy từ 326 hàm trên |
| `KetQua_DanhGiaClaude/` | kết quả thử Claude làm giám khảo trên 640 hàm Solodit |
| `Model/` | script huấn luyện của từng mô hình |
| `Results/` | đầu ra gốc của các lần chạy: log, metric, dự đoán, log Kaggle |
| `Dataset.zip` | dữ liệu huấn luyện, giải nén ra thư mục `Dataset/` |

Mỗi thư mục có README riêng. Giai đoạn huấn luyện đầy đủ được mô tả trong `README_FullDataset.md`, giai đoạn sàng lọc trong `Model/README.md`. Trọng số adapter của bộ phát hiện Qwen2.5-Coder-14B dùng trong hệ thống được công khai trên Hugging Face tại [ntpjr/qwen25-coder-14b-scvuln-v13](https://huggingface.co/ntpjr/qwen25-coder-14b-scvuln-v13), không đặt trong repo này vì vượt giới hạn dung lượng file của GitHub.

## Liên kết liên quan

- Mã nguồn hệ thống: [LLM-BSCVM-KLTN2026](https://github.com/thanhphuocjr/LLM-BSCVM-KLTN2026)
- Bộ dữ liệu: [SmartContractDataset_KLTN2026](https://huggingface.co/datasets/ntpjr/SmartContractDataset_KLTN2026)
- Adapter bộ phát hiện: [qwen25-coder-14b-scvuln-v13](https://huggingface.co/ntpjr/qwen25-coder-14b-scvuln-v13)
# Experience_KLTN2026
