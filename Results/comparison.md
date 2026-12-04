# So sánh LoRA baseline

Dataset: final-dataset-v12-train-dappscan-half.json | Test: 112 mẫu

Xếp hạng theo **F1-macro trên test** (threshold 0.5). F1-vuln = F1 của lớp Vulnerable.
Cột `F1-macro (th val)` dùng threshold dò trên val, chỉ để tham khảo.

| Hạng | Model | Size | F1-macro | F1-vuln | Accuracy | P-vuln | R-vuln | F1-macro (th val) | Best epoch | Train time | Peak VRAM (GB) | Lần chạy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Qwen2.5-Coder-14B | 14B | 0.6070 | 0.5474 | 0.6161 | 0.4727 | 0.6500 | 0.5848 (@0.64) | 5/8 | 1h19m | 11.9 | Qwen2.5-Coder-14B/run_01 |
| 2 | CodeLlama-13B | 13B | 0.5693 | 0.4578 | 0.5982 | 0.4419 | 0.4750 | 0.5818 (@0.69) | 6/9 | 1h04m | 10.9 | CodeLlama-13B/run_01 |
| 3 | CodeBERT | 125M | 0.5582 | 0.5149 | 0.5625 | 0.4262 | 0.6500 | 0.5805 (@0.74) | 3/6 | 0m | 4.8 | CodeBERT/run_01 |
| 4 | CodeT5 | 220M | 0.5384 | 0.4848 | 0.5446 | 0.4068 | 0.6000 | 0.5545 (@0.53) | 7/10 | 3m | 12.3 | CodeT5/run_01 |
| 5 | CodeLlama-7B | 7B | 0.5258 | 0.5047 | 0.5268 | 0.4030 | 0.6750 | 0.5771 (@0.69) | 1/4 | 13m | 7.5 | CodeLlama-7B/run_01 |

## Số mẫu Vulnerable phát hiện được theo SWC (test, threshold 0.5)

| SWC | Qwen2.5-Coder-14B | CodeLlama-13B | CodeBERT | CodeT5 | CodeLlama-7B |
|---|---|---|---|---|---|
| SWC-135-Code With No Effects | 5/11 | 3/11 | 7/11 | 4/11 | 5/11 |
| SWC-104-Unchecked Call Return Value | 4/5 | 3/5 | 5/5 | 5/5 | 5/5 |
| SWC-107-Reentrancy | 3/4 | 4/4 | 4/4 | 4/4 | 3/4 |
| SWC-100-Function Default Visibility | 3/3 | 2/3 | 0/3 | 2/3 | 3/3 |
| SWC-101-Integer Overflow and Underflow | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| SWC-105-Unprotected Ether Withdrawal | 2/2 | 2/2 | 2/2 | 1/2 | 2/2 |
| SWC-114-Transaction Order Dependence | 2/2 | 1/2 | 2/2 | 2/2 | 2/2 |
| SWC-102-Outdated Compiler Version | 1/1 | 0/1 | 0/1 | 1/1 | 1/1 |
| SWC-103-Floating Pragma | 0/1 | 0/1 | 0/1 | 0/1 | 1/1 |
| SWC-108-State Variable Default Visibility | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| SWC-110-Assert Violation | 0/1 | 0/1 | 1/1 | 0/1 | 0/1 |
| SWC-112-Delegatecall to Untrusted Callee | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
