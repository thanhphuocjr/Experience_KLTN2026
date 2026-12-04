# Đánh giá bước sửa lỗi (Fixer) trên 50 hàm có đáp án

Thư mục này chứa kết quả chấm tay các bản sửa mà hệ thống sinh ra cho 50 hàm có lỗ hổng thật. Mỗi bản sửa được so với bản sửa gốc trong báo cáo audit.

- `fixer50_cham_tay.xlsx` là file chấm tay, gồm 1 tab `Fixer50`.
- `fixer50_results.csv` là kết quả của đủ 50 hàm, gồm cả 13 hàm không có bản vá, kèm nhãn chấm tay.
- Đầu vào và đáp án nằm trên Hugging Face (`eval_iaudit_test326/fixer50_input.json`, `fixer50_ground_truth.json`).

## Dữ liệu

- **Nguồn:** 50 hàm Vulnerable lấy từ 326 hàm iAudit/TrustLLM thuộc tập test của bộ phát hiện. Đây cũng là tập dùng trong `KetQua_Ablation/`.
- **Đáp án đủ cả hàm (38 hàm):** chọn toàn bộ các hàm có đáp án là bản sửa của chính hàm đó.
- **Đáp án chỉ là một đoạn code (12 hàm):** chọn ngẫu nhiên với seed cố định trong số 34 hàm thuộc loại này.
- **Knowledge base:** giống với ablation (12.741 ca), không chứa code của 326 hàm test.

## Cấu hình chạy

Mỗi hàm chạy qua toàn bộ pipeline, từ Phase 0 đến Phase 6. Có ba điểm khác với cấu hình mặc định để tách riêng chất lượng của Fixer:

- **Verifier tắt:** bản sửa không được biên dịch hay kiểm tra lại, Fixer chỉ sửa 1 lần.
- **Advisor không loại finding:** mọi finding đều đi tới Fixer. Nhận định false positive của Advisor chỉ được ghi lại.
- **Không phát hiện thì không vá:** hàm mà bước phát hiện cho là Safe sẽ không có bản vá.

## Kết quả

| Kết quả | Số hàm | Tỉ lệ trên 50 |
|---|---|---|
| Không được phát hiện là có lỗi, nên không vá | 11 | 22% |
| Fixer trả về code giống hệt mã gốc, không có bản vá | 2 | 4% |
| Có bản vá, chấm tay **Đạt** | 2 | 4% |
| Có bản vá, chấm tay **Khắc phục một phần** | 2 | 4% |
| Có bản vá, chấm tay **Không đạt** | 33 | 66% |

Cả 4 hàm Đạt hoặc Khắc phục một phần đều thuộc nhóm có đáp án đủ cả hàm. Trong 37 bản vá, 33 bản bị chấm Không đạt.

## Cách chấm

Mỗi bản vá được đọc cùng với mã gốc, bản sửa trong báo cáo audit và mô tả nguyên nhân lỗi.

- **Đạt:** sửa đúng nguyên nhân, hành vi tương đương với bản sửa của audit. Cách viết có thể khác.
- **Khắc phục một phần:** đúng vị trí và hướng sửa, nhưng chưa chặn hết trường hợp mà bản sửa của audit chặn.
- **Không đạt:** các trường hợp còn lại.

Pipeline không biên dịch lại bản vá, nên mọi nhận định về tính đúng của bản vá là nhận định khi đọc mã.

## Các file

| File | Nội dung |
|---|---|
| `fixer50_cham_tay.xlsx` (tab `Fixer50`) | 37 hàm có bản vá: ID, code gốc, code sửa của audit (cột "Gợi ý code sửa"), code sửa của hệ thống (cột "Code sửa"), nhãn chấm (cột "Label") và giải thích |
| `fixer50_results.csv` | 50 hàm, mỗi hàm một dòng. `patch_status` là `patched`, `not_detected` hoặc `fix_failed`, kèm lý do trong `status_reason`. Các cột còn lại: SWC và đáp án gốc (`gt_*`), SWC hệ thống phát hiện, điểm fusion, xác suất của detector, nhận định của Advisor (`advisor_would_dismiss` ghi các finding mà Advisor lẽ ra đã loại), mã gốc, bản vá, thời gian chạy, và nhãn chấm tay (`manual_label`, `manual_note`; để trống với hàm không có bản vá) |
