#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  Qwen2.5-Coder-14B — QLoRA 4-bit (chia 2 GPU)                                ║
║  LoRA baseline — Phân loại Safe / Vulnerable cấp hàm (Solidity, DAppSCAN)    ║
╚══════════════════════════════════════════════════════════════════════════════╝

BASELINE THUẦN LoRA (để so sánh công bằng giữa các model):
  • Loss: CrossEntropy chuẩn của AutoModelForSequenceClassification
  • KHÔNG focal loss, KHÔNG class weight, KHÔNG sampler cân bằng, KHÔNG source weighting
  • Input = nguyên văn code của hàm (không thêm prompt)
  • Chọn checkpoint tốt nhất theo F1-macro trên tập val, early stopping
  • Đánh giá chính thức trên tập test: F1-macro + F1 lớp Vulnerable (threshold 0.5)
  • Dataset: ExperienceModel/Dataset/final-dataset-v12-train-dappscan-half.json

Cả 5 folder model dùng CHUNG một file này; chỉ khối MODEL_CONFIG bên dưới là khác nhau.

Cách chạy (trên server GPU, đứng trong folder này):
    bash run_train.sh                  # train + đánh giá (chạy nền, an toàn khi thoát SSH)
    bash run_train.sh --dry-run        # chạy thử nhanh (vài chục mẫu, 1 epoch) để kiểm tra môi trường

Mỗi lần chạy ghi vào một folder riêng: ExperienceModel/Results/<Model>/run_XX/ (chạy thử: dryrun_XX/)
Log chỉ ghi THỜI GIAN ĐÃ CHẠY [hh:mm:ss], không ghi ngày/giờ thực tế.
    train.log              — log đầy đủ (cấu hình, tiến trình, metric từng epoch, kết quả test, lỗi nếu có)
    console.log            — output thô của tiến trình (cảnh báo thư viện, traceback nếu crash)
    metrics.json           — toàn bộ metric + cấu hình (compare_results.py đọc file này)
    test_predictions.csv   — xác suất / dự đoán cho từng mẫu test
    model/                 — LoRA adapter tốt nhất + tokenizer + inference_config.json
"""

import os
import sys
import json
import math
import time
import shutil
import random
import logging
import argparse
import collections
import inspect
from pathlib import Path

# ══════════════════════════════════════════════════════════════════════════════
# MODEL_CONFIG — PHẦN DUY NHẤT KHÁC NHAU GIỮA CÁC FOLDER
# ══════════════════════════════════════════════════════════════════════════════
MODEL_CONFIG = {
    "name": "Qwen2.5-Coder-14B",
    "hf_model": "Qwen/Qwen2.5-Coder-14B",   # bản base (cùng loại với CodeLlama base); bản Instruct: "Qwen/Qwen2.5-Coder-14B-Instruct"
    "size": "14B",
    "arch": "decoder",                 # decoder-only → head phân loại "score" trên token cuối
    "quantize_4bit": True,             # QLoRA: base model 4-bit NF4, LoRA train ở bf16
    "max_len": 1024,                   # bao phủ ~99.8% mẫu DAppSCAN
    "train_bs": 1,
    "grad_accum": 16,                  # effective batch = 16 (giống mọi model)
    "eval_bs": 2,
    "lr": 2e-4,                        # giữ giống CodeLlama để so sánh công bằng
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],   # tất cả linear trong attention + MLP
    "modules_to_save": ["score"],      # classification head train đầy đủ
    "optim": "paged_adamw_8bit",
    "max_grad_norm": 0.3,
    "gradient_checkpointing": True,
    "gpus": "0,1",                     # 14B + embedding 152k vocab → chia 2 GPU như bản v13 đã chạy ổn
    "layers_on_gpu0": 32,              # GPU 0: embed + 32/48 layer; GPU 1: 16 layer + norm + score
}

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS CHUNG — GIỐNG NHAU CHO MỌI MODEL
# ══════════════════════════════════════════════════════════════════════════════
SEED = 42
EPOCHS = 10
PATIENCE = 3                 # Early stopping: dừng nếu F1-macro val không tăng sau 3 epoch
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
LR_SCHEDULER = "cosine"
LOGGING_STEPS = 10
BEST_METRIC = "f1_macro"     # Metric chọn checkpoint tốt nhất trên val
DEFAULT_THRESHOLD = 0.5      # Threshold đánh giá chính thức (tương đương argmax)
THRESHOLD_GRID = [round(0.05 + 0.01 * i, 2) for i in range(91)]  # 0.05 → 0.95 (dò trên val, báo cáo phụ)
DATA_FILENAME = "final-dataset-v12-train-dappscan-half.json"     # nằm trong ExperienceModel/Dataset/
DRY_RUN_SIZES = {"train": 48, "val": 24, "test": 24}

LABEL2ID = {"Safe": 0, "Vulnerable": 1}
ID2LABEL = {0: "Safe", 1: "Vulnerable"}

# ══════════════════════════════════════════════════════════════════════════════
# ENV — phải đặt trước khi import torch
# ══════════════════════════════════════════════════════════════════════════════
os.environ.setdefault("CUDA_VISIBLE_DEVICES", MODEL_CONFIG["gpus"])
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
import transformers
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    PrinterCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent   # .../ExperienceModel
CFG = MODEL_CONFIG
SEP = "═" * 78

logger = logging.getLogger("train")
logger.setLevel(logging.INFO)
logger.propagate = False


# ══════════════════════════════════════════════════════════════════════════════
# 0. TIỆN ÍCH: LOG, ĐƯỜNG DẪN, THỜI GIAN
# ══════════════════════════════════════════════════════════════════════════════

def setup_paths(run_dir, dry_run):
    """
    Mọi kết quả của một lần chạy → ExperienceModel/Results/<Model>/run_XX/ (chạy thử: dryrun_XX/).
    Đánh số thứ tự lần chạy (không dùng ngày giờ). Checkpoint trung gian nằm tạm ở
    <folder model>/_checkpoints/ và bị xoá khi xong.
    """
    if run_dir is None:
        base = PROJECT_ROOT / "Results" / CFG["name"]
        prefix = "dryrun" if dry_run else "run"
        n = 1
        while (base / f"{prefix}_{n:02d}").exists():
            n += 1
        run_dir = base / f"{prefix}_{n:02d}"
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "run_dir": run_dir,
        "final": run_dir / "model",
        "checkpoints": SCRIPT_DIR / "_checkpoints",
    }
    shutil.rmtree(paths["checkpoints"], ignore_errors=True)   # dọn checkpoint sót lại từ lần chạy bị lỗi
    return paths


class ElapsedFormatter(logging.Formatter):
    """Mỗi dòng log bắt đầu bằng THỜI GIAN ĐÃ CHẠY [hh:mm:ss] (không ghi ngày/giờ thực tế)."""

    def format(self, record):
        secs = int(record.relativeCreated // 1000)
        h, rem = divmod(secs, 3600)
        m, s = divmod(rem, 60)
        record.elapsed = f"{h:02d}:{m:02d}:{s:02d}"
        return super().format(record)


def setup_logging(run_dir):
    """Log ra màn hình + file <run_dir>/train.log."""
    fmt = ElapsedFormatter("[%(elapsed)s] [%(levelname)s] %(message)s")
    logger.handlers.clear()
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    log_file = run_dir / "train.log"
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    transformers.logging.set_verbosity_warning()
    return log_file


def fmt_duration(seconds):
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


def log_gpu_memory(tag):
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        alloc = torch.cuda.memory_allocated(i) / 1024**3
        resv = torch.cuda.memory_reserved(i) / 1024**3
        logger.info(f"  [{tag}] GPU {i}: allocated={alloc:.2f}GB reserved={resv:.2f}GB")


def print_banner(data_path, n_splits, epochs, dry_run, run_dir):
    eff_bs = CFG["train_bs"] * CFG["grad_accum"]
    logger.info(SEP)
    logger.info(f"  {CFG['name']} — LoRA baseline (Safe / Vulnerable)" + ("   [DRY RUN]" if dry_run else ""))
    logger.info(SEP)
    logger.info(f"  Base model        : {CFG['hf_model']} ({CFG['arch']}, {CFG['size']})")
    logger.info(f"  Quantization      : {'4-bit NF4 (QLoRA)' if CFG['quantize_4bit'] else 'không (LoRA full precision)'}")
    logger.info(f"  Dataset           : {data_path}")
    logger.info(f"  Train/Val/Test    : {n_splits['train']} / {n_splits['val']} / {n_splits['test']}")
    logger.info(f"  MAX_LEN           : {CFG['max_len']} tokens")
    logger.info(f"  Batch             : {CFG['train_bs']} × grad_accum {CFG['grad_accum']} = {eff_bs} (effective)")
    logger.info(f"  Epochs            : {epochs} (early stopping patience={PATIENCE}, chọn best theo val {BEST_METRIC})")
    logger.info(f"  LR / scheduler    : {CFG['lr']} / {LR_SCHEDULER}, warmup {WARMUP_RATIO:.0%}, weight_decay {WEIGHT_DECAY}")
    logger.info(f"  Optimizer         : {CFG['optim']}, max_grad_norm {CFG['max_grad_norm']}")
    logger.info(f"  LoRA              : r={CFG['lora_r']} alpha={CFG['lora_alpha']} dropout={CFG['lora_dropout']}")
    logger.info(f"  LoRA targets      : {CFG['lora_targets']}")
    logger.info(f"  Train đầy đủ      : {CFG['modules_to_save']} (classification head)")
    logger.info(f"  Grad checkpointing: {CFG['gradient_checkpointing']}")
    logger.info(f"  CUDA_VISIBLE_DEVICES = {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            logger.info(
                f"    • GPU {i}: {torch.cuda.get_device_name(i)} — free {free / 1024**3:.1f} / {total / 1024**3:.1f} GB"
            )
    else:
        logger.warning("  ⚠️  Không thấy GPU CUDA — chỉ phù hợp để test pipeline với model nhỏ.")
    logger.info(f"  transformers {transformers.__version__} | torch {torch.__version__}")
    logger.info(f"  Kết quả lần chạy  : {run_dir}")
    logger.info(SEP)


# ══════════════════════════════════════════════════════════════════════════════
# 1. DATASET
# ══════════════════════════════════════════════════════════════════════════════

def find_data():
    """Dataset cố định: ExperienceModel/Dataset/final-dataset-v12-train-dappscan-half.json."""
    path = PROJECT_ROOT / "Dataset" / DATA_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"❌ Không tìm thấy dataset: {path}\n"
            f"   Kiểm tra đã đồng bộ folder Dataset/ lên server chưa (sync_to_server.sh)."
        )
    return path


def load_data(data_path):
    """Nạp JSON, chuẩn hoá nhãn về 0 (Safe) / 1 (Vulnerable)."""
    with open(data_path, encoding="utf-8") as f:
        raw_rows = json.load(f)
    rows = []
    for r in raw_rows:
        if not r.get("code"):
            continue
        label = r.get("label")
        if isinstance(label, str):
            label = int(label) if label.isdigit() else LABEL2ID.get(label)
        if label not in (0, 1):
            label = LABEL2ID.get(r.get("label_text", ""))
        if label not in (0, 1):
            continue
        r["label"] = int(label)
        rows.append(r)
    logger.info(f"Đã nạp {len(rows)} / {len(raw_rows)} mẫu hợp lệ từ {data_path.name}")
    return rows


def split_data(rows):
    """Chia theo trường 'split' có sẵn trong dataset (không chia lại → không rò rỉ)."""
    splits = {"train": [], "val": [], "test": []}
    for r in rows:
        splits.get(r.get("split", "train"), splits["train"]).append(r)
    logger.info("Phân bố các tập:")
    for name, items in splits.items():
        n_vuln = sum(r["label"] for r in items)
        logger.info(f"  {name:5s}: {len(items):5d} mẫu (Safe {len(items) - n_vuln:5d} / Vulnerable {n_vuln:5d})")
    if not splits["train"] or not splits["val"] or not splits["test"]:
        raise ValueError("Dataset phải có đủ 3 split train / val / test.")
    return splits


def dry_run_subset(splits):
    """Lấy một ít mẫu cân bằng nhãn mỗi split để chạy thử nhanh."""
    rng = random.Random(SEED)
    out = {}
    for name, items in splits.items():
        n = DRY_RUN_SIZES[name]
        by_label = {0: [r for r in items if r["label"] == 0], 1: [r for r in items if r["label"] == 1]}
        picked = []
        for lab in (0, 1):
            picked += rng.sample(by_label[lab], min(n // 2, len(by_label[lab])))
        rng.shuffle(picked)
        out[name] = picked
    logger.info("DRY RUN — dùng tập con: " + ", ".join(f"{k}={len(v)}" for k, v in out.items()))
    return out


class VulnDataset(torch.utils.data.Dataset):
    """Tokenize code của hàm (cắt ở MAX_LEN), trả input_ids / attention_mask / labels."""

    def __init__(self, items, tokenizer, name):
        self.items = items
        texts = [r["code"].strip() for r in items]
        self.labels = [int(r["label"]) for r in items]
        self.enc = tokenizer(texts, truncation=True, max_length=CFG["max_len"])
        full_lens = [len(x) for x in tokenizer(texts, truncation=False)["input_ids"]]
        n_trunc = sum(1 for n in full_lens if n > CFG["max_len"])
        if full_lens:
            logger.info(
                f"  {name:5s}: {len(items)} mẫu | token median={int(np.median(full_lens))} "
                f"max={max(full_lens)} | bị cắt (> {CFG['max_len']}): {n_trunc} ({100 * n_trunc / len(items):.1f}%)"
            )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "labels": self.labels[idx],
        }


# ══════════════════════════════════════════════════════════════════════════════
# 2. TOKENIZER & MODEL + LoRA
# ══════════════════════════════════════════════════════════════════════════════

def load_tokenizer():
    try:
        tokenizer = AutoTokenizer.from_pretrained(CFG["hf_model"])
    except (TypeError, ValueError) as e:
        # CodeT5 (RobertaTokenizer + extra_id tokens) lỗi khi load trên transformers 5.x → load lại không kèm danh sách special token phụ
        logger.warning(f"Load tokenizer lỗi ({type(e).__name__}: {e}) → thử lại với additional_special_tokens=[]")
        tokenizer = AutoTokenizer.from_pretrained(CFG["hf_model"], additional_special_tokens=[])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    logger.info(
        f"Tokenizer: vocab={len(tokenizer)} pad={tokenizer.pad_token!r}({tokenizer.pad_token_id}) "
        f"eos={tokenizer.eos_token!r} bos={tokenizer.bos_token!r}"
    )
    return tokenizer


def _dtype_kwarg(dtype):
    """transformers >= 4.56 dùng `dtype`, bản cũ dùng `torch_dtype`."""
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def split_device_map(hf_model, layers_on_gpu0):
    """
    Device map tường minh cho decoder (Llama / Qwen2) chia layer qua 2 GPU:
    GPU 0: embedding + `layers_on_gpu0` layer đầu; GPU 1: các layer còn lại + norm + score.
    Dùng map tường minh để accelerate không ước lượng sai kích thước model 4-bit rồi đẩy sang CPU.
    """
    config = AutoConfig.from_pretrained(hf_model)
    config.num_labels = 2
    with torch.device("meta"):
        skeleton = AutoModelForSequenceClassification.from_config(config)
    n_layers = config.num_hidden_layers
    base_name = skeleton.base_model_prefix  # "model"
    base = getattr(skeleton, base_name)
    device_map = {}
    for child, _ in base.named_children():
        if child == "layers":
            for i in range(n_layers):
                device_map[f"{base_name}.layers.{i}"] = 0 if i < layers_on_gpu0 else 1
        elif "embed" in child or "rotary" in child:
            device_map[f"{base_name}.{child}"] = 0
        else:
            device_map[f"{base_name}.{child}"] = 1
    for child, _ in skeleton.named_children():
        if child != base_name:
            device_map[child] = 1
    del skeleton
    return device_map


def build_device_map():
    n_gpus = torch.cuda.device_count()
    if n_gpus >= 2 and CFG.get("layers_on_gpu0"):
        dm = split_device_map(CFG["hf_model"], CFG["layers_on_gpu0"])
        n0 = sum(1 for k, v in dm.items() if ".layers." in k and v == 0)
        n1 = sum(1 for k, v in dm.items() if ".layers." in k and v == 1)
        logger.info(f"Chia model qua 2 GPU: GPU 0 = embed + {n0} layers | GPU 1 = {n1} layers + norm + head")
        return dm
    logger.info("Nạp toàn bộ model vào GPU 0.")
    return {"": 0}


def load_model(tokenizer):
    on_cuda = torch.cuda.is_available()
    kwargs = {"num_labels": 2, "id2label": ID2LABEL, "label2id": LABEL2ID}

    if CFG["arch"] == "decoder":
        if CFG["quantize_4bit"]:
            if not on_cuda:
                raise RuntimeError("QLoRA 4-bit cần GPU CUDA + bitsandbytes.")
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        if on_cuda:
            kwargs["device_map"] = build_device_map()
            kwargs.update(_dtype_kwarg(torch.bfloat16))
        kwargs["attn_implementation"] = "sdpa"

    logger.info(f"Đang nạp base model {CFG['hf_model']} ...")
    t0 = time.time()
    model = AutoModelForSequenceClassification.from_pretrained(CFG["hf_model"], **kwargs)
    logger.info(f"Nạp xong sau {fmt_duration(time.time() - t0)}")

    model.config.pad_token_id = tokenizer.pad_token_id
    if CFG["arch"] == "decoder":
        model.config.use_cache = False
        if CFG["quantize_4bit"]:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=CFG["gradient_checkpointing"],
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        elif CFG["gradient_checkpointing"]:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=CFG["lora_r"],
        lora_alpha=CFG["lora_alpha"],
        lora_dropout=CFG["lora_dropout"],
        bias="none",
        # truyền bản copy: PEFT tự thêm phần tử vào list modules_to_save, không để nó sửa CFG
        target_modules=CFG["lora_targets"] if isinstance(CFG["lora_targets"], str) else list(CFG["lora_targets"]),
        modules_to_save=list(CFG["modules_to_save"]),
    )
    model = get_peft_model(model, lora_config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"Tham số train được: {trainable:,} / {total:,} ({100 * trainable / total:.3f}%)")
    if trainable == 0:
        raise RuntimeError("LoRA không gắn được vào module nào — kiểm tra lại lora_targets.")
    log_gpu_memory("sau khi nạp model")
    return model


# ══════════════════════════════════════════════════════════════════════════════
# 3. METRICS
# ══════════════════════════════════════════════════════════════════════════════

def probs_from_logits(logits):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim == 3:   # phòng trường hợp model trả thêm chiều thừa
        logits = logits[:, -1, :]
    logits = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(logits)
    return exp[:, 1] / exp.sum(axis=-1)


def binary_metrics(labels, preds):
    """F1-macro (chỉ số chính) + precision/recall/F1 của lớp Vulnerable + confusion matrix."""
    labels = np.asarray(labels).astype(int)
    preds = np.asarray(preds).astype(int)
    p_m, r_m, f_m, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    p_v, r_v, f_v, _ = precision_recall_fscore_support(
        labels, preds, average="binary", pos_label=1, zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision_macro": float(p_m),
        "recall_macro": float(r_m),
        "f1_macro": float(f_m),
        "precision_vuln": float(p_v),
        "recall_vuln": float(r_v),
        "f1_vuln": float(f_v),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def compute_metrics(eval_pred):
    """Gọi mỗi epoch trên tập val (threshold 0.5)."""
    preds = eval_pred.predictions
    if isinstance(preds, (tuple, list)):
        preds = preds[0]
    probs = probs_from_logits(preds)
    m = binary_metrics(eval_pred.label_ids, (probs >= DEFAULT_THRESHOLD).astype(int))
    return {k: m[k] for k in (
        "accuracy", "precision_macro", "recall_macro", "f1_macro", "precision_vuln", "recall_vuln", "f1_vuln"
    )}


def tune_threshold(labels, probs):
    """Dò threshold tối ưu F1-macro trên VAL (không đụng test). Chỉ là kết quả phụ."""
    best = None
    for th in THRESHOLD_GRID:
        m = binary_metrics(labels, (probs >= th).astype(int))
        key = (m["f1_macro"], m["f1_vuln"], -abs(th - DEFAULT_THRESHOLD))
        if best is None or key > best[0]:
            best = (key, th, m)
    return best[1], best[2]


def log_metrics_block(title, m):
    logger.info(f"  {title}")
    logger.info(
        f"    F1-macro={m['f1_macro']:.4f} | F1-vuln={m['f1_vuln']:.4f} | Acc={m['accuracy']:.4f} | "
        f"P-macro={m['precision_macro']:.4f} | R-macro={m['recall_macro']:.4f}"
    )
    logger.info(
        f"    Vulnerable: P={m['precision_vuln']:.4f} R={m['recall_vuln']:.4f} | "
        f"TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# 4. CALLBACKS — LOG TIẾN TRÌNH
# ══════════════════════════════════════════════════════════════════════════════

class ProgressLogCallback(TrainerCallback):
    """Ghi tiến trình gọn gàng vào log: step, %, loss, lr, thời gian, ETA và metric val mỗi epoch."""

    def on_train_begin(self, args, state, control, **kwargs):
        self.t0 = time.time()
        logger.info(f"Bắt đầu train: {state.max_steps} optimizer steps")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        elapsed = time.time() - self.t0
        if "loss" in logs:
            step, total = state.global_step, max(1, state.max_steps)
            eta = elapsed / max(1, step) * (total - step)
            logger.info(
                f"[train] epoch {state.epoch:5.2f} | step {step:5d}/{total} ({100 * step / total:5.1f}%) | "
                f"loss {logs['loss']:.4f} | lr {logs.get('learning_rate', 0):.2e} | "
                f"đã chạy {fmt_duration(elapsed)} | ETA ~{fmt_duration(eta)}"
            )
        elif "eval_f1_macro" in logs:
            logger.info(
                f"[val  ] epoch {state.epoch:5.2f} | loss {logs.get('eval_loss', float('nan')):.4f} | "
                f"F1-macro {logs['eval_f1_macro']:.4f} | F1-vuln {logs['eval_f1_vuln']:.4f} | "
                f"Acc {logs['eval_accuracy']:.4f} | best F1-macro đến giờ: "
                f"{max(logs['eval_f1_macro'], state.best_metric or 0):.4f}"
            )
            log_gpu_memory(f"epoch {state.epoch:.0f}")


class ClearCacheCallback(TrainerCallback):
    """Giải phóng cache CUDA quanh mỗi lần đánh giá / cuối epoch (giảm phân mảnh VRAM)."""

    def on_evaluate(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def on_epoch_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ══════════════════════════════════════════════════════════════════════════════
# 5. TRAINING ARGUMENTS (tương thích transformers 4.x và 5.x)
# ══════════════════════════════════════════════════════════════════════════════

def build_training_args(output_dir, n_train, epochs):
    on_cuda = torch.cuda.is_available()
    steps_per_epoch = math.ceil(n_train / (CFG["train_bs"] * CFG["grad_accum"]))
    total_steps = steps_per_epoch * epochs
    kwargs = {
        "output_dir": str(output_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": CFG["train_bs"],
        "per_device_eval_batch_size": CFG["eval_bs"],
        "gradient_accumulation_steps": CFG["grad_accum"],
        "learning_rate": CFG["lr"],
        "weight_decay": WEIGHT_DECAY,
        "warmup_steps": int(math.ceil(WARMUP_RATIO * total_steps)),
        "lr_scheduler_type": LR_SCHEDULER,
        "optim": CFG["optim"] if on_cuda else "adamw_torch",
        "max_grad_norm": CFG["max_grad_norm"],
        "bf16": bool(on_cuda and torch.cuda.is_bf16_supported()),
        "use_cpu": not on_cuda,
        "gradient_checkpointing": CFG["gradient_checkpointing"],
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": BEST_METRIC,
        "greater_is_better": True,
        "save_total_limit": 1,
        "save_only_model": True,
        "logging_strategy": "steps",
        "logging_steps": LOGGING_STEPS,
        "logging_first_step": True,
        "disable_tqdm": True,
        "group_by_length": True,   # gom mẫu dài/ngắn gần nhau → ít padding, train nhanh hơn
        "report_to": "none",
        "seed": SEED,
        "data_seed": SEED,
        "remove_unused_columns": False,
        "dataloader_num_workers": 0,
    }

    params = inspect.signature(TrainingArguments.__init__).parameters
    supported = set(params) - {"self"}
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        if "eval_strategy" not in supported and "evaluation_strategy" in supported:
            kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
        if "group_by_length" not in supported and "train_sampling_strategy" in supported:
            kwargs.pop("group_by_length")
            kwargs["train_sampling_strategy"] = "group_by_length"
        dropped = sorted(k for k in kwargs if k not in supported)
        for k in dropped:
            kwargs.pop(k)
        if dropped:
            logger.warning(f"TrainingArguments không hỗ trợ (bỏ qua): {', '.join(dropped)}")
    if "logging_dir" in supported:
        # mặc định của transformers 4.x là runs/<ngày giờ>_<hostname> (bị lưu vào training_args.bin) → đặt cố định
        kwargs["logging_dir"] = str(Path(output_dir) / "runs")
    logger.info(f"Steps/epoch ≈ {steps_per_epoch} | Tổng ≈ {total_steps} | Warmup = {kwargs.get('warmup_steps')}")
    return TrainingArguments(**kwargs)


class OrderedEvalTrainer(Trainer):
    """
    group_by_length chỉ dùng khi TRAIN. Khi evaluate/predict luôn giữ ĐÚNG THỨ TỰ của dataset.
    Lý do: transformers 5.x áp dụng group_by_length cho cả evaluate/predict (LengthGroupedSampler,
    xáo ngẫu nhiên) → dự đoán không khớp thứ tự splits["test"] → test_predictions.csv và bảng SWC
    bị gán nhầm mẫu (metric tổng vẫn đúng vì label_ids bị xáo cùng thứ tự).
    """

    def _get_eval_sampler(self, eval_dataset, *args, **kwargs):
        if eval_dataset is None:
            return None
        return torch.utils.data.SequentialSampler(eval_dataset)


def build_trainer(model, tokenizer, args, train_ds, val_ds):
    trainer_kwargs = {
        "model": model,
        "args": args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "data_collator": DataCollatorWithPadding(tokenizer),
        "compute_metrics": compute_metrics,
        "callbacks": [
            EarlyStoppingCallback(early_stopping_patience=PATIENCE),
            ProgressLogCallback(),
            ClearCacheCallback(),
        ],
    }
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = OrderedEvalTrainer(**trainer_kwargs)
    trainer.remove_callback(PrinterCallback)   # tránh in trùng dict log; ProgressLogCallback đã log
    if hasattr(trainer.args, "_n_gpu"):
        trainer.args._n_gpu = 1               # không bọc DataParallel (model 1 GPU hoặc đã tự chia layer)
    return trainer


def predict_probs(trainer, dataset):
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    out = trainer.predict(dataset)
    preds = out.predictions[0] if isinstance(out.predictions, (tuple, list)) else out.predictions
    labels = np.asarray(out.label_ids).astype(int)
    # Dự đoán phải theo đúng thứ tự dataset, nếu không file CSV / bảng SWC sẽ gán nhầm mẫu
    if not np.array_equal(labels, np.asarray(dataset.labels, dtype=int)):
        raise RuntimeError("Thứ tự dự đoán không khớp thứ tự dataset (eval sampler đang xáo mẫu?).")
    return probs_from_logits(preds), labels


def epoch_history(log_history):
    history, last_loss = [], None
    for h in log_history:
        if "loss" in h:
            last_loss = h["loss"]
        if "eval_f1_macro" in h:
            history.append({
                "epoch": round(float(h["epoch"]), 2),
                "train_loss": last_loss,
                "val_loss": h.get("eval_loss"),
                "val_accuracy": h["eval_accuracy"],
                "val_precision_macro": h["eval_precision_macro"],
                "val_recall_macro": h["eval_recall_macro"],
                "val_f1_macro": h["eval_f1_macro"],
                "val_f1_vuln": h["eval_f1_vuln"],
            })
    return history


# ══════════════════════════════════════════════════════════════════════════════
# 6. PHÂN TÍCH THÊM: THEO SWC
# ══════════════════════════════════════════════════════════════════════════════

def per_swc_detection(items, preds):
    """Tỉ lệ phát hiện (recall) trên tập test cho từng loại SWC của mẫu Vulnerable."""
    stats = collections.defaultdict(lambda: [0, 0])
    for r, p in zip(items, preds):
        if r["label"] != 1:
            continue
        key = r.get("swc_category") or r.get("swc_id") or "unknown"
        stats[key][0] += 1
        stats[key][1] += int(p == 1)
    rows = [
        {"swc": k, "n": n, "detected": d, "recall": d / n}
        for k, (n, d) in sorted(stats.items(), key=lambda kv: (-kv[1][0], kv[0]))
    ]
    logger.info("Tỉ lệ phát hiện theo SWC trên test (threshold 0.5):")
    for r in rows:
        logger.info(f"    {r['swc'][:58]:58s} {r['detected']:3d}/{r['n']:<3d} recall={r['recall']:.2f}")
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# 7. MAIN
# ══════════════════════════════════════════════════════════════════════════════


def parse_args():
    ap = argparse.ArgumentParser(description=f"LoRA baseline train — {MODEL_CONFIG['name']}")
    ap.add_argument("--dry-run", action="store_true",
                    help="Chạy thử nhanh với ít mẫu, 1 epoch (kết quả vào folder dryrun_XX)")
    ap.add_argument("--run-dir", default=None,
                    help="Folder ghi kết quả (run_train.sh tự truyền). Mặc định: Results/<Model>/run_XX/")
    return ap.parse_args()


def run(args, paths):
    start = time.time()
    set_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    # ─── 1. Data ───
    data_path = find_data()
    rows = load_data(data_path)
    splits = split_data(rows)
    if args.dry_run:
        splits = dry_run_subset(splits)
    epochs = 1 if args.dry_run else EPOCHS
    print_banner(data_path, {k: len(v) for k, v in splits.items()}, epochs, args.dry_run, paths["run_dir"])

    # ─── 2. Model ───
    tokenizer = load_tokenizer()
    model = load_model(tokenizer)
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)

    # ─── 3. Tokenize ───
    logger.info("Tokenize các tập:")
    train_ds = VulnDataset(splits["train"], tokenizer, "train")
    val_ds = VulnDataset(splits["val"], tokenizer, "val")
    test_ds = VulnDataset(splits["test"], tokenizer, "test")

    # ─── 4. Train ───
    training_args = build_training_args(paths["checkpoints"], len(train_ds), epochs)
    trainer = build_trainer(model, tokenizer, training_args, train_ds, val_ds)
    logger.info(SEP)
    logger.info("BẮT ĐẦU HUẤN LUYỆN")
    logger.info(SEP)
    train_start = time.time()
    trainer.train()
    train_time = time.time() - train_start

    history = epoch_history(trainer.state.log_history)
    best_entry = max(history, key=lambda h: h["val_f1_macro"]) if history else None
    logger.info(SEP)
    logger.info(f"KẾT QUẢ TỪNG EPOCH TRÊN VAL (thời gian train: {fmt_duration(train_time)})")
    logger.info("  epoch | train_loss | val_loss | val_acc | val_P_macro | val_R_macro | val_F1_macro | val_F1_vuln")
    for h in history:
        mark = "  ← best" if best_entry is not None and h is best_entry else ""
        tl = f"{h['train_loss']:.4f}" if h["train_loss"] is not None else "   -  "
        logger.info(
            f"  {h['epoch']:5.1f} | {tl:>10s} | {h['val_loss']:.4f} | {h['val_accuracy']:.4f} | "
            f"{h['val_precision_macro']:.4f}      | {h['val_recall_macro']:.4f}      | "
            f"{h['val_f1_macro']:.4f}       | {h['val_f1_vuln']:.4f}{mark}"
        )
    logger.info(f"  Checkpoint tốt nhất: epoch {best_entry['epoch'] if best_entry else '-'} "
                f"(val F1-macro={trainer.state.best_metric})")

    # ─── 5. Đánh giá (model đã được nạp lại checkpoint tốt nhất) ───
    logger.info(SEP)
    logger.info("ĐÁNH GIÁ VỚI CHECKPOINT TỐT NHẤT")
    logger.info(SEP)
    val_probs, val_labels = predict_probs(trainer, val_ds)
    val_main = binary_metrics(val_labels, (val_probs >= DEFAULT_THRESHOLD).astype(int))
    log_metrics_block(f"VAL  @ threshold {DEFAULT_THRESHOLD}", val_main)
    tuned_th, val_tuned = tune_threshold(val_labels, val_probs)
    log_metrics_block(f"VAL  @ threshold tối ưu trên val = {tuned_th:.2f}", val_tuned)

    test_probs, test_labels = predict_probs(trainer, test_ds)
    test_pred_main = (test_probs >= DEFAULT_THRESHOLD).astype(int)
    test_pred_tuned = (test_probs >= tuned_th).astype(int)
    test_main = binary_metrics(test_labels, test_pred_main)
    test_tuned = binary_metrics(test_labels, test_pred_tuned)
    logger.info("")
    log_metrics_block(f"★ TEST @ threshold {DEFAULT_THRESHOLD} (KẾT QUẢ CHÍNH THỨC)", test_main)
    log_metrics_block(f"  TEST @ threshold {tuned_th:.2f} (dò trên val — tham khảo)", test_tuned)
    logger.info(
        "Classification report (test, threshold 0.5):\n"
        + classification_report(test_labels, test_pred_main, labels=[0, 1],
                                target_names=["Safe", "Vulnerable"], digits=4, zero_division=0)
    )
    swc_rows = per_swc_detection(splits["test"], test_pred_main)

    peak_vram = {}
    if torch.cuda.is_available():
        peak_vram = {f"gpu{i}": round(torch.cuda.max_memory_allocated(i) / 1024**3, 2)
                     for i in range(torch.cuda.device_count())}
        logger.info(f"Peak VRAM (process này): {peak_vram}")

    # ─── 6. Lưu model + kết quả vào Results/<Model>/run_XX/ ───
    logger.info(SEP)
    logger.info("LƯU MODEL & KẾT QUẢ")
    logger.info(SEP)
    run_dir = paths["run_dir"]
    paths["final"].mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(paths["final"]))
    tokenizer.save_pretrained(str(paths["final"]))
    with open(paths["final"] / "inference_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "base_model": CFG["hf_model"],
            "max_len": CFG["max_len"],
            "default_threshold": DEFAULT_THRESHOLD,
            "val_tuned_threshold": tuned_th,
            "id2label": ID2LABEL,
            "quantize_4bit": CFG["quantize_4bit"],
        }, f, indent=2, ensure_ascii=False)

    with open(run_dir / "test_predictions.csv", "w", encoding="utf-8") as f:
        f.write("id,original_id,function_name,swc_id,label,prob_vuln,pred_at_0.5,pred_at_tuned\n")
        for r, p, a, b in zip(splits["test"], test_probs, test_pred_main, test_pred_tuned):
            fn = str(r.get("function_name", "")).replace(",", " ")
            f.write(f"{r.get('id', '')},{r.get('original_id', '')},{fn},{r.get('swc_id') or ''},"
                    f"{r['label']},{p:.6f},{a},{b}\n")

    total_time = time.time() - start
    metrics = {
        "model_name": CFG["name"],
        "hf_model": CFG["hf_model"],
        "size": CFG["size"],
        "arch": CFG["arch"],
        "dry_run": args.dry_run,
        "run_dir": run_dir.name,
        "dataset": data_path.name,
        "n_samples": {k: len(v) for k, v in splits.items()},
        "primary_metric": "test_at_0.5.f1_macro",
        "test_at_0.5": test_main,
        "test_at_val_tuned_threshold": {"threshold": tuned_th, **test_tuned},
        "val_at_0.5": val_main,
        "best_epoch": best_entry["epoch"] if best_entry else None,
        "epochs_run": history[-1]["epoch"] if history else None,
        "epoch_history": history,
        "per_swc_test_recall": swc_rows,
        "train_time_sec": round(train_time, 1),
        "total_time_sec": round(total_time, 1),
        "peak_vram_gb": peak_vram,
        "hyperparams": {
            **{k: v for k, v in CFG.items() if k not in ("name", "hf_model", "size", "arch")},
            "epochs_max": epochs, "patience": PATIENCE, "warmup_ratio": WARMUP_RATIO,
            "weight_decay": WEIGHT_DECAY, "lr_scheduler": LR_SCHEDULER, "seed": SEED,
            "effective_batch_size": CFG["train_bs"] * CFG["grad_accum"],
        },
        "env": {"transformers": transformers.__version__, "torch": torch.__version__,
                "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                if torch.cuda.is_available() else []},
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    shutil.rmtree(paths["checkpoints"], ignore_errors=True)
    logger.info(f"Đã xoá checkpoint trung gian: {paths['checkpoints']}")

    logger.info(SEP)
    logger.info(f"  HOÀN TẤT {CFG['name']} — tổng thời gian {fmt_duration(total_time)}")
    logger.info(f"  ★ Test F1-macro = {test_main['f1_macro']:.4f} | F1-vuln = {test_main['f1_vuln']:.4f} "
                f"| Acc = {test_main['accuracy']:.4f} (threshold 0.5)")
    logger.info(f"  Kết quả: {run_dir}")
    logger.info(SEP)


def main():
    args = parse_args()
    paths = setup_paths(args.run_dir, args.dry_run)
    setup_logging(paths["run_dir"])
    try:
        run(args, paths)
    except BaseException:
        # Ghi lỗi (vd. CUDA OOM, Ctrl+C) vào train.log để xem được sau khi tải Results về
        logger.exception(f"❌ {CFG['name']} DỪNG VÌ LỖI (traceback bên dưới). Kết quả dở dang: {paths['run_dir']}")
        (paths["run_dir"] / "FAILED.txt").write_text(
            "Lần chạy bị lỗi. Xem train.log / console.log.\n",
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    main()
