# Ablation study: đóng góp của từng kênh phát hiện

Thư mục này chứa kết quả ablation của bước phát hiện lỗ hổng (Phase 1). Mỗi tổ hợp của ba kênh LLM, Static và RAG được đánh giá trên cùng một tập hàm.

- `ablation_iaudit_test326.xlsx` chứa toàn bộ kết quả, gồm 3 tab.
- Tập 326 hàm và KB nằm trên Hugging Face (`eval_iaudit_test326/test326_ground_truth.json`, `knowledge_base/knowledge_base_no_iaudit_test326_dappscan.json`).

## Dữ liệu

- **Tập đánh giá:** 326 hàm iAudit/TrustLLM thuộc tập test của bộ phát hiện Qwen2.5-Coder-14B v13, gồm 129 hàm Vulnerable và 197 hàm Safe. Bộ phát hiện không thấy các hàm này khi huấn luyện.
- **Knowledge base của RAG:** 12.741 ca lỗi. Đây là KB gốc đã bỏ toàn bộ code của 326 hàm test (đối chiếu theo code), có bổ sung 1.030 hàm lỗi DAppSCAN. Vì vậy RAG không thể "tra ra đáp án".

## Cách làm

1. Mỗi hàm chạy qua ba kênh đúng một lần:
   - **Static:** Slither và các luật regex.
   - **RAG:** tìm ca lỗi gần nhất theo TF-IDF.
   - **LLM:** bộ phát hiện Qwen v13, ngưỡng 0,70.
2. Bảy cấu hình được tính lại bằng chính hàm hợp nhất (fusion) của hệ thống. Kênh bị tắt được xem là không hoạt động, và fusion tự chia lại trọng số theo luật sẵn có. Trọng số mặc định là LLM 0,65, Static 0,20, RAG 0,15, với ngưỡng tổng 0,5.
3. Không chỉnh tham số nào trên tập này.
4. Mỗi cấu hình được so với Full bằng bootstrap 2.000 lần (seed 42) để lấy khoảng tin cậy 95%, và bằng kiểm định McNemar chính xác trên các hàm mà hai cấu hình dự đoán khác nhau.

## Kết quả

| Cấu hình | Precision | Recall | F1 | FPR | MCC | ROC-AUC | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|
| LLM | 0,906 | 0,822 | 0,862 | 0,056 | 0,781 | 0,946 | 106 | 11 | 23 | 186 |
| Static | 0,613 | 0,295 | 0,398 | 0,122 | 0,215 | 0,634 | 38 | 24 | 91 | 173 |
| RAG | 0,582 | 0,248 | 0,348 | 0,117 | 0,172 | 0,583 | 32 | 23 | 97 | 174 |
| LLM + Static | 0,820 | 0,845 | 0,832 | 0,122 | 0,720 | 0,936 | 109 | 24 | 20 | 173 |
| LLM + RAG | 0,855 | 0,822 | 0,838 | 0,091 | 0,736 | 0,934 | 106 | 18 | 23 | 179 |
| Static + RAG | 0,582 | 0,357 | 0,442 | 0,168 | 0,216 | 0,638 | 46 | 33 | 83 | 164 |
| **Full (LLM + Static + RAG)** | 0,878 | 0,837 | 0,857 | 0,076 | 0,768 | 0,928 | 108 | 15 | 21 | 182 |

| So với Full | ΔF1 (CI 95%) | Full sai, cấu hình đúng | Full đúng, cấu hình sai | McNemar p |
|---|---|---|---|---|
| LLM | [−0,014; 0,022] | 4 | 2 | 0,69 |
| LLM + Static | [−0,052; 0,001] | 4 | 12 | 0,077 |
| LLM + RAG | [−0,039; −0,004] | 0 | 5 | 0,063 |
| Static, RAG, Static + RAG | thấp hơn rõ rệt | — | — | < 0,001 |

## Nhận xét

- **LLM là kênh chính.** Static và RAG một mình đều yếu, F1 dưới 0,45.
- **Full và LLM ngang nhau** (p = 0,69). So với LLM, Full tìm thêm 2 hàm lỗi nhờ Static nhưng báo nhầm thêm 4 hàm an toàn.
- **Bốn báo nhầm thêm của Full** đều có cùng một cơ chế. Ở mỗi hàm, RAG tìm thấy một ca DAppSCAN mức High/Critical có độ tương đồng ≥ 0,65, và luật sàn bằng chứng mạnh của fusion đẩy điểm hàm lên 0,65. Ba trong bốn hàm chỉ bị RAG báo. Hàm còn lại cũng bị Static báo.
- **LLM + Static** báo nhầm nhiều nhất trong các cấu hình có LLM (24 hàm). RAG trong Full giúp kéo số này xuống.
- **LLM + RAG** thấp hơn Full một cách nhất quán, CI của ΔF1 không chứa 0. Tuy nhiên p của McNemar là 0,063, vì chỉ có 5 hàm hai cấu hình dự đoán khác nhau: với 5 cặp lệch, kiểm định chính xác không thể cho p nhỏ hơn 0,0625.

## Các tab

| Tab | Nội dung |
|---|---|
| `Ablation` | metric của 7 cấu hình, kèm ghi chú về tập dữ liệu và tham số |
| `So với Full` | F1 có CI 95%, ΔF1 so với Full, số hàm đúng hơn hoặc sai hơn Full, p của McNemar |
| `Dự đoán từng hàm` | nhãn thật, dự đoán và điểm của từng cấu hình cho 326 hàm |
