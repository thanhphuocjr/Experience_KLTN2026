#!/usr/bin/env python3
"""
Dự đoán lại tập val/test bằng LoRA adapter ĐÃ TRAIN (không train lại).

Mục đích: sửa test_predictions.csv và bảng SWC của các lần chạy cũ. Ở các lần chạy đó,
group_by_length làm transformers 5.x xáo thứ tự mẫu cả khi predict → xác suất bị ghi vào
nhầm dòng (nhầm hàm). F1 / accuracy / confusion matrix trong log cũ vẫn đúng.

Script dùng lại chính các hàm trong Model/<Model>/train.py (nạp model, tokenize, metric) nên
kết quả mới được tính theo đúng quy trình cũ, chỉ khác là giữ đúng thứ tự mẫu.

Cách chạy (trên server GPU, đứng trong folder Model/):
    python3 repredict_test.py Qwen2.5-Coder-14B            # mặc định run_01
    python3 repredict_test.py Qwen2.5-Coder-14B run_02
Chạy nền cho cả 5 model: bash repredict_all.sh

Ghi vào Results/<Model>/<run>/:
    repredict.log                          — log của lần dự đoán lại
    test_predictions.csv                   — ĐÃ SỬA (bản cũ giữ lại: test_predictions.OLD_misaligned.csv)
    val_predictions.csv                    — mới: dự đoán từng mẫu val
    metrics.json                           — cập nhật val/test/SWC (bản cũ giữ lại: metrics.OLD_misaligned.json)
    model/inference_config.json            — cập nhật val_tuned_threshold nếu thay đổi
"""

import argparse
import importlib.util
import json
import logging
import shutil
import sys
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parent          # .../ExperienceModel/Model
PROJECT_ROOT = MODEL_ROOT.parent                      # .../ExperienceModel

# Nếu confusion matrix mới lệch so với log cũ nhiều hơn số mẫu này → coi là bất thường, KHÔNG ghi đè gì.
# Lệch nhỏ (vài mẫu sát ngưỡng 0.5) có thể xảy ra vì batch được ghép khác trước (padding + bf16).
MAX_ALLOWED_SHIFT = 3


def import_train_module(model_name):
    """Import Model/<model_name>/train.py (phải import TRƯỚC torch vì nó đặt CUDA_VISIBLE_DEVICES)."""
    path = MODEL_ROOT / model_name / "train.py"
    if not path.is_file():
        sys.exit(f"❌ Không thấy {path}")
    spec = importlib.util.spec_from_file_location(f"train_{model_name.replace('.', '_').replace('-', '_')}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "OrderedEvalTrainer"):
        sys.exit(f"❌ {path} chưa có bản sửa lỗi thứ tự (OrderedEvalTrainer). Chạy sync_to_server.sh từ máy Mac trước.")
    return mod


def setup_logging(T, run_dir):
    fmt = T.ElapsedFormatter("[%(elapsed)s] [%(levelname)s] %(message)s")
    T.logger.handlers.clear()
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    T.logger.addHandler(stream)
    fh = logging.FileHandler(run_dir / "repredict.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    T.logger.addHandler(fh)
    T.transformers.logging.set_verbosity_warning()
    return T.logger


def load_adapter(T, model, adapter_file, log):
    """Nạp trọng số LoRA + classification head đã train, rồi so lại từng tensor với file."""
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    saved = load_file(str(adapter_file))
    # truyền bản copy: PEFT đổi tên key ngay trong dict truyền vào
    res = set_peft_model_state_dict(model, dict(saved))
    unexpected = [k for k in getattr(res, "unexpected_keys", []) or [] if "lora_" in k or "modules_to_save" in k]
    if unexpected:
        raise RuntimeError(f"Key không khớp khi nạp adapter: {unexpected[:5]} ...")

    current = get_peft_model_state_dict(model)
    missing = sorted(set(saved) - set(current))
    if missing:
        raise RuntimeError(f"{len(missing)} tensor trong file không có trong model, vd: {missing[:3]}")
    differ = [k for k, v in saved.items()
              if not torch.equal(current[k].detach().to("cpu", dtype=v.dtype), v)]
    if differ:
        raise RuntimeError(f"{len(differ)} tensor nạp vào khác với file, vd: {differ[:3]}")
    log.info(f"Đã nạp adapter: {len(saved)} tensor, so khớp từng tensor với file → OK")


def cm(m):
    return (m["tn"], m["fp"], m["fn"], m["tp"])


def cm_shift(a, b):
    """Số mẫu tối thiểu phải đổi dự đoán để đi từ confusion matrix a sang b."""
    return sum(abs(x - y) for x, y in zip(cm(a), cm(b))) // 2


def write_predictions(path, items, probs, pred_main, pred_tuned):
    with open(path, "w", encoding="utf-8") as f:
        f.write("id,original_id,function_name,swc_id,label,prob_vuln,pred_at_0.5,pred_at_tuned\n")
        for r, p, a, b in zip(items, probs, pred_main, pred_tuned):
            fn = str(r.get("function_name", "")).replace(",", " ")
            f.write(f"{r.get('id', '')},{r.get('original_id', '')},{fn},{r.get('swc_id') or ''},"
                    f"{r['label']},{p:.6f},{a},{b}\n")


def backup_once(src, dst):
    """Giữ bản gốc của lần chạy cũ. Chạy lại script nhiều lần cũng không ghi đè bản gốc."""
    if src.is_file() and not dst.exists():
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description="Dự đoán lại val/test bằng adapter đã train (sửa lỗi thứ tự).")
    ap.add_argument("model", help="Tên folder model, vd Qwen2.5-Coder-14B")
    ap.add_argument("run", nargs="?", default="run_01", help="Lần chạy trong Results/<Model>/ (mặc định run_01)")
    args = ap.parse_args()

    run_dir = PROJECT_ROOT / "Results" / args.model / args.run
    model_dir = run_dir / "model"
    adapter_file = model_dir / "adapter_model.safetensors"
    for p in (run_dir / "metrics.json", adapter_file):
        if not p.is_file():
            sys.exit(f"❌ Không thấy {p}")

    T = import_train_module(args.model)    # import torch bên trong, sau khi đặt CUDA_VISIBLE_DEVICES

    log = setup_logging(T, run_dir)
    log.info(T.SEP)
    log.info(f"  DỰ ĐOÁN LẠI {args.model}/{args.run} bằng adapter đã train (giữ đúng thứ tự mẫu)")
    log.info(T.SEP)
    T.set_seed(T.SEED)

    with open(run_dir / "metrics.json", encoding="utf-8") as f:
        old = json.load(f)

    # ─── Data (cùng hàm, cùng file dataset như lúc train) ───
    data_path = T.find_data()
    if old.get("dataset") and old["dataset"] != data_path.name:
        sys.exit(f"❌ Lần chạy cũ dùng {old['dataset']}, hiện tại là {data_path.name}")
    splits = T.split_data(T.load_data(data_path))
    n_now = {k: len(v) for k, v in splits.items()}
    if old.get("n_samples") and old["n_samples"] != n_now:
        sys.exit(f"❌ Số mẫu khác lần chạy cũ: cũ {old['n_samples']} / nay {n_now}")

    # ─── Model: dựng giống hệt lúc train rồi nạp adapter đã lưu ───
    tokenizer = T.load_tokenizer()
    model = T.load_model(tokenizer)
    load_adapter(T, model, adapter_file, log)

    log.info("Tokenize:")
    val_ds = T.VulnDataset(splits["val"], tokenizer, "val")
    test_ds = T.VulnDataset(splits["test"], tokenizer, "test")

    tmp_dir = MODEL_ROOT / args.model / "_repredict_tmp"
    training_args = T.build_training_args(tmp_dir, len(val_ds), 1)   # chỉ để có cùng bf16 / eval batch size
    trainer = T.build_trainer(model, tokenizer, training_args, val_ds, val_ds)

    # ─── Dự đoán (predict_probs đã tự kiểm tra thứ tự nhãn khớp thứ tự dataset) ───
    th0 = T.DEFAULT_THRESHOLD
    val_probs, val_labels = T.predict_probs(trainer, val_ds)
    val_main = T.binary_metrics(val_labels, (val_probs >= th0).astype(int))
    tuned_th, _ = T.tune_threshold(val_labels, val_probs)

    test_probs, test_labels = T.predict_probs(trainer, test_ds)
    test_pred_main = (test_probs >= th0).astype(int)
    test_pred_tuned = (test_probs >= tuned_th).astype(int)
    test_main = T.binary_metrics(test_labels, test_pred_main)
    test_tuned = T.binary_metrics(test_labels, test_pred_tuned)
    val_pred_main = (val_probs >= th0).astype(int)
    val_pred_tuned = (val_probs >= tuned_th).astype(int)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # ─── So với số trong log cũ (phần này của log cũ là đúng) ───
    log.info(T.SEP)
    log.info("SO SÁNH VỚI KẾT QUẢ CŨ (confusion matrix TN/FP/FN/TP)")
    log.info(T.SEP)
    old_th = old.get("test_at_val_tuned_threshold", {}).get("threshold")
    shifts = {}
    for name, new_m, old_m in (("VAL  @0.5", val_main, old.get("val_at_0.5")),
                               ("TEST @0.5", test_main, old.get("test_at_0.5"))):
        if not old_m:
            continue
        shifts[name] = cm_shift(new_m, old_m)
        status = "KHỚP" if shifts[name] == 0 else f"LỆCH ≥{shifts[name]} mẫu"
        log.info(f"  {name}: cũ {cm(old_m)} | mới {cm(new_m)} → {status} "
                 f"(F1-macro cũ {old_m['f1_macro']:.4f} / mới {new_m['f1_macro']:.4f})")
    log.info(f"  Threshold dò trên val: cũ {old_th} | mới {tuned_th:.2f}")

    worst = max(shifts.values(), default=0)
    if worst > MAX_ALLOWED_SHIFT:
        log.error(f"❌ Lệch {worst} mẫu (> {MAX_ALLOWED_SHIFT}): bất thường, KHÔNG ghi đè file nào. "
                  f"Kiểm tra lại adapter / phiên bản thư viện.")
        sys.exit(1)
    if worst == 0:
        log.info("  ✅ Khớp hoàn toàn với log cũ → adapter nạp đúng, file mới đáng tin.")
    else:
        log.warning(f"  ⚠️  Lệch nhẹ {worst} mẫu: vài mẫu sát ngưỡng 0.5 đổi dự đoán do batch ghép khác "
                    f"trước (padding + bf16). Số mới được dùng để mọi file nhất quán với nhau.")

    # ─── Kết quả mới ───
    log.info(T.SEP)
    log.info("KẾT QUẢ (đúng thứ tự mẫu)")
    log.info(T.SEP)
    T.log_metrics_block(f"VAL  @ threshold {th0}", val_main)
    T.log_metrics_block(f"★ TEST @ threshold {th0} (KẾT QUẢ CHÍNH THỨC)", test_main)
    T.log_metrics_block(f"  TEST @ threshold {tuned_th:.2f} (dò trên val — tham khảo)", test_tuned)
    log.info(
        "Classification report (test, threshold 0.5):\n"
        + T.classification_report(test_labels, test_pred_main, labels=[0, 1],
                                  target_names=["Safe", "Vulnerable"], digits=4, zero_division=0)
    )
    swc_rows = T.per_swc_detection(splits["test"], test_pred_main)

    # ─── Ghi file (giữ bản cũ) ───
    backup_once(run_dir / "test_predictions.csv", run_dir / "test_predictions.OLD_misaligned.csv")
    backup_once(run_dir / "metrics.json", run_dir / "metrics.OLD_misaligned.json")

    write_predictions(run_dir / "test_predictions.csv", splits["test"], test_probs, test_pred_main, test_pred_tuned)
    write_predictions(run_dir / "val_predictions.csv", splits["val"], val_probs, val_pred_main, val_pred_tuned)

    old.update({
        "val_at_0.5": val_main,
        "test_at_0.5": test_main,
        "test_at_val_tuned_threshold": {"threshold": tuned_th, **test_tuned},
        "per_swc_test_recall": swc_rows,
        "repredict": {
            "note": "test/val dự đoán lại bằng adapter đã train, giữ đúng thứ tự mẫu "
                    "(sửa lỗi group_by_length xáo thứ tự khi predict). Bản cũ: metrics.OLD_misaligned.json",
            "cm_shift_vs_original": shifts,
            "matches_original": worst == 0,
        },
    })
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(old, f, indent=2, ensure_ascii=False)

    inf_cfg = model_dir / "inference_config.json"
    if inf_cfg.is_file():
        cfg = json.loads(inf_cfg.read_text(encoding="utf-8"))
        if cfg.get("val_tuned_threshold") != tuned_th:
            cfg["val_tuned_threshold"] = tuned_th
            inf_cfg.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    log.info(T.SEP)
    log.info(f"  ✅ XONG {args.model}/{args.run} — đã ghi test_predictions.csv, val_predictions.csv, metrics.json")
    log.info(f"     Bản cũ: test_predictions.OLD_misaligned.csv, metrics.OLD_misaligned.json")
    log.info(T.SEP)


if __name__ == "__main__":
    main()
