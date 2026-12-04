#!/usr/bin/env bash
# Dự đoán lại val/test bằng adapter ĐÃ TRAIN (không train lại) để sửa test_predictions.csv + bảng SWC.
# Tự chạy NỀN, an toàn khi thoát SSH. Chạy trên server, đứng ở bất kỳ đâu:
#   bash repredict_all.sh                          # cả 5 model, lần chạy run_01
#   bash repredict_all.sh Qwen2.5-Coder-14B        # chỉ các model ghi trên dòng lệnh
#   RUN=run_02 bash repredict_all.sh CodeBERT      # lần chạy khác
# Log tổng: ExperienceModel/Results/repredict_all.log | log từng model: Results/<Model>/<run>/repredict.log
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
RUN="${RUN:-run_01}"
LOG="$(cd .. && pwd)/Results/repredict_all.log"

if [[ "${1:-}" != "--foreground" ]]; then
    # GPU chỉ đủ cho 1 việc tại một thời điểm
    RUNNING="$(pgrep -af '[t]rain\.py --run-dir|[r]epredict_test\.py|[r]epredict_all\.sh --foreground' || true)"
    if [[ -n "$RUNNING" ]]; then
        echo "❌ Đang có tiến trình train / dự đoán lại khác chạy:"
        echo "$RUNNING"
        echo "   Đợi nó chạy xong, hoặc dừng bằng: kill <PID>"
        exit 1
    fi
    mkdir -p "$(dirname "$LOG")"
    RUN="$RUN" PYTHON="$PYTHON" nohup bash "$0" --foreground "$@" > "$LOG" 2>&1 &
    echo "✅ Đã bắt đầu dự đoán lại (PID $!) — lần chạy: $RUN"
    echo "   Theo dõi : tail -f \"$LOG\""
    echo "   Dừng     : kill $!"
    exit 0
fi
shift

if [[ $# -gt 0 ]]; then
    MODELS=("$@")
else
    # model nhỏ trước để thấy kết quả sớm
    MODELS=(CodeBERT CodeT5 CodeLlama-7B CodeLlama-13B Qwen2.5-Coder-14B)
fi

OK=""
FAIL=""
for M in "${MODELS[@]}"; do
    echo ""
    echo "════════════════ $M / $RUN ════════════════"
    if "$PYTHON" -u repredict_test.py "$M" "$RUN"; then
        OK="$OK $M"
    else
        FAIL="$FAIL $M"
    fi
done

echo ""
echo "════════════════ TỔNG KẾT ════════════════"
echo "✅ Thành công:${OK:- (không có)}"
echo "❌ Lỗi      :${FAIL:- (không có)}"
echo "Xem chi tiết: Results/<Model>/$RUN/repredict.log"
