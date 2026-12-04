#!/usr/bin/env bash
# Train model của folder này (LoRA baseline) — tự chạy NỀN, an toàn khi thoát SSH.
#   bash run_train.sh             # train + đánh giá đầy đủ
#   bash run_train.sh --dry-run   # chạy thử nhanh (vài chục mẫu, 1 epoch)
# Kết quả mỗi lần chạy: ExperienceModel/Results/<Model>/run_XX/ (chạy thử: dryrun_XX/)
set -euo pipefail
cd "$(dirname "$0")"
MODEL_NAME="$(basename "$PWD")"
ROOT="$(cd ../.. && pwd)"
PYTHON="${PYTHON:-python3}"

# Không chạy chồng: GPU chỉ đủ cho 1 lần train tại một thời điểm
RUNNING="$(pgrep -af '[t]rain\.py --run-dir' || true)"
if [[ -n "$RUNNING" ]]; then
    echo "❌ Đang có tiến trình train khác chạy:"
    echo "$RUNNING"
    echo "   Đợi nó chạy xong, hoặc dừng bằng: kill <PID>"
    exit 1
fi

# Folder kết quả đánh số thứ tự lần chạy (không dùng ngày giờ): run_01, run_02, ... / dryrun_01, ...
PREFIX="run"
if [[ " $* " == *" --dry-run "* ]]; then
    PREFIX="dryrun"
fi
BASE="$ROOT/Results/$MODEL_NAME"
mkdir -p "$BASE"
N=1
while [[ -e "$BASE/$(printf '%s_%02d' "$PREFIX" "$N")" ]]; do
    N=$((N + 1))
done
RUN_DIR="$BASE/$(printf '%s_%02d' "$PREFIX" "$N")"
mkdir -p "$RUN_DIR"

nohup "$PYTHON" -u train.py --run-dir "$RUN_DIR" "$@" > "$RUN_DIR/console.log" 2>&1 &
PID=$!
echo "$PID" > "$RUN_DIR/pid.txt"

echo "✅ Đã bắt đầu train $MODEL_NAME (PID $PID) $*"
echo "   Kết quả  : $RUN_DIR"
echo "   Theo dõi : tail -f \"$RUN_DIR/train.log\""
echo "   Lỗi thô  : tail -n 50 \"$RUN_DIR/console.log\""
echo "   GPU      : watch -n 2 nvidia-smi"
echo "   Dừng     : kill $PID"
