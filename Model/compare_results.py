#!/usr/bin/env python3
"""
So sánh kết quả các model: đọc ExperienceModel/Results/<Model>/run_XX/metrics.json.
Với mỗi model lấy lần chạy THÀNH CÔNG MỚI NHẤT (số XX lớn nhất có metrics.json).

    python3 compare_results.py            # kết quả thật
    python3 compare_results.py --dry-run  # kết quả chạy thử

In bảng ra màn hình và ghi Results/comparison.md + Results/comparison.csv.
Xếp hạng theo F1-macro trên tập test (threshold 0.5).
"""
import argparse
import csv
import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "Results"


def load_results(dry_run):
    out = []
    if not RESULTS_DIR.is_dir():
        return out
    prefix = "dryrun_" if dry_run else "run_"
    for model_dir in sorted(p for p in RESULTS_DIR.iterdir() if p.is_dir()):
        runs = sorted(
            (r for r in model_dir.iterdir()
             if r.is_dir() and r.name.startswith(prefix) and r.name[len(prefix):].isdigit()
             and (r / "metrics.json").is_file()),
            key=lambda r: int(r.name[len(prefix):]),
        )
        if runs:   # số thứ tự lớn nhất = lần chạy mới nhất
            with open(runs[-1] / "metrics.json", encoding="utf-8") as fh:
                m = json.load(fh)
            m["_run"] = f"{model_dir.name}/{runs[-1].name}"
            out.append(m)
    return out


def fmt_time(sec):
    m = int(sec // 60)
    return f"{m // 60}h{m % 60:02d}m" if m >= 60 else f"{m}m"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    results = load_results(args.dry_run)
    if not results:
        print(f"Chưa có kết quả nào trong {RESULTS_DIR} (cần Results/<Model>/<lần chạy>/metrics.json).")
        return
    results.sort(key=lambda r: r["test_at_0.5"]["f1_macro"], reverse=True)

    datasets = {r["dataset"] for r in results}
    header = ["Hạng", "Model", "Size", "F1-macro", "F1-vuln", "Accuracy", "P-vuln", "R-vuln",
              "F1-macro (th val)", "Best epoch", "Train time", "Peak VRAM (GB)", "Lần chạy"]
    rows = []
    for i, r in enumerate(results, 1):
        t, tt = r["test_at_0.5"], r["test_at_val_tuned_threshold"]
        vram = sum(r.get("peak_vram_gb", {}).values()) if r.get("peak_vram_gb") else 0
        rows.append([
            i, r["model_name"], r["size"],
            f"{t['f1_macro']:.4f}", f"{t['f1_vuln']:.4f}", f"{t['accuracy']:.4f}",
            f"{t['precision_vuln']:.4f}", f"{t['recall_vuln']:.4f}",
            f"{tt['f1_macro']:.4f} (@{tt['threshold']:.2f})",
            f"{r['best_epoch']:.0f}/{r['epochs_run']:.0f}" if r.get("best_epoch") else "-",
            fmt_time(r["train_time_sec"]), f"{vram:.1f}", r["_run"],
        ])

    # Bảng recall theo SWC (top SWC theo số mẫu trong test)
    swc_n, swc_recall = {}, {}
    for r in results:
        for s in r.get("per_swc_test_recall", []):
            swc_n[s["swc"]] = max(swc_n.get(s["swc"], 0), s["n"])
            swc_recall[(s["swc"], r["model_name"])] = f"{s['detected']}/{s['n']}"
    top_swc = sorted(swc_n, key=lambda k: (-swc_n[k], k))[:12]
    model_names = [r["model_name"] for r in results]

    lines = [
        "# So sánh LoRA baseline" + (" (DRY RUN)" if args.dry_run else ""),
        "",
        f"Dataset: {', '.join(sorted(datasets))} | Test: {results[0]['n_samples']['test']} mẫu",
        "",
        "Xếp hạng theo **F1-macro trên test** (threshold 0.5). F1-vuln = F1 của lớp Vulnerable.",
        "Cột `F1-macro (th val)` dùng threshold dò trên val, chỉ để tham khảo.",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ] + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]

    if top_swc:
        lines += [
            "",
            "## Số mẫu Vulnerable phát hiện được theo SWC (test, threshold 0.5)",
            "",
            "| SWC | " + " | ".join(model_names) + " |",
            "|---|" + "|".join("---" for _ in model_names) + "|",
        ] + [
            f"| {s} | " + " | ".join(swc_recall.get((s, m), "-") for m in model_names) + " |"
            for s in top_swc
        ]

    if len(datasets) > 1:
        lines += ["", f"⚠️ Các model được train trên dataset KHÁC NHAU: {sorted(datasets)} — không so sánh trực tiếp được."]

    text = "\n".join(lines)
    print(text)
    suffix = "_dryrun" if args.dry_run else ""
    (RESULTS_DIR / f"comparison{suffix}.md").write_text(text + "\n", encoding="utf-8")
    with open(RESULTS_DIR / f"comparison{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"\nĐã ghi: {RESULTS_DIR / f'comparison{suffix}.md'} và comparison{suffix}.csv")


if __name__ == "__main__":
    main()
