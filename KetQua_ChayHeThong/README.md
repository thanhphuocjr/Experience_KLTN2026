# Kết quả chạy hệ thống: đánh giá bước sửa lỗi (Fixer)

Thư mục này chứa kết quả đánh giá bước sửa lỗi khi chạy toàn bộ hệ thống trên các hợp đồng SmartBugs-Wild.

- **Nguồn:** Google Sheet "Kết quả chạy hệ thống" trong thư mục Google Drive "KLTN 2026", tải về ngày 04/12/2026.
- `Ket_qua_chay_he_thong.xlsx` là bản gốc đầy đủ các tab.
- `csv/` chứa mỗi tab thành một file CSV, mã hóa UTF-8, để xem trực tiếp trên GitHub.

## Phạm vi

- **Đầu vào:** 2.628 hàm Solidity bị hệ thống cảnh báo lỗ hổng, thuộc 1.074 hợp đồng.
- **Lần 1:** sửa toàn bộ 2.628 hàm.
- **Lần 2:** chạy lại 632 hàm có lỗi thật mà lần 1 chưa đạt.

## Chỉ số chính

| Chỉ số | Số hàm | Tỉ lệ |
|---|---|---|
| Hàm có lỗi thật (cảnh báo đúng) | 1.897 / 2.628 | 72,2% |
| Sửa hết lỗi, không sinh lỗi mới, sau 2 lần | 1.438 / 1.897 | 75,8% |
| trong đó đạt ngay ở lần 1 | 1.265 | 66,7% |
| trong đó đạt nhờ lần 2 | 173 | 9,1% |
| Hàm có lỗi thật bị kém an toàn hơn mã gốc | 126 / 1.897 | 6,6% |
| Đầu ra của fixer không gây hại | 2.457 / 2.628 | 93,5% |

Hai con số 72,2% và 75,8% là kết quả được nêu trong phần tóm tắt và Chương 4 của khóa luận.

## Các tab

| CSV | Nội dung |
|---|---|
| `01_Tong_quan` | chỉ số chính, phễu kết quả, so sánh lần 1 với sau 2 lần |
| `02_Ket_qua_tung_ham` | kết quả cuối của từng hàm trong 2.628 hàm |
| `03_So_sanh_lan_1_lan_2` | so sánh trên 632 hàm chạy lại |
| `04_Tot_hon_nhung_con_loi` | hàm có bản sửa tốt hơn mã gốc nhưng còn lỗi |
| `05_Chua_dat_gay_hai` | hàm chưa sửa được và hàm bị fixer làm kém đi |
| `06_Theo_loai_lo_hong` | kết quả theo loại SWC |
| `07_Theo_nguon_phat_hien` | kết quả theo nguồn bằng chứng và xác suất của detector |
| `08_Theo_contract` | kết quả ở mức hợp đồng |
| `09_Chi_tiet_lan_1`, `10_Chi_tiet_lan_2` | đánh giá chi tiết từng hàm ở mỗi lần sửa |
| `11_Tieu_chi_phuong_phap` | tiêu chí chấm, cách chọn bản cuối, hạn chế của phép đánh giá |

## Phương pháp

Mỗi bản sửa được Claude đánh giá bằng cách đọc mã gốc, danh sách lỗ hổng được báo và bản sửa của hàm. Tiêu chí chi tiết nằm trong tab `11_Tieu_chi_phuong_phap`. Pipeline không biên dịch lại mã, nên nhận định về lỗi biên dịch là nhận định khi đọc mã.
