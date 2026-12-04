#!/usr/bin/env python3
"""实测这台机器的训练吞吐，推算完整 epoch 需要多久。

用法：
  python ops/bench.py                          # 默认测 pretrain 配置（seq 340）
  python ops/bench.py --seq-len 768            # 测 SFT 配置
  python ops/bench.py --batches 8,16,24,32     # 指定要试的 batch
"""
import argparse
import os
import sys
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM  # noqa: E402

VOCAB = 6400


def matmul_tflops(n=4096, iters=5):
    out = {}
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        try:
            a = torch.randn(n, n, dtype=dt, device="cuda")
            b = torch.randn(n, n, dtype=dt, device="cuda")
            for _ in range(2):
                a @ b
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(iters):
                a @ b
            torch.cuda.synchronize()
            dt_s = (time.time() - t0) / iters
            out[str(dt).replace("torch.", "")] = 2 * n ** 3 / dt_s / 1e12
            del a, b
        except Exception:
            out[str(dt).replace("torch.", "")] = 0.0
        torch.cuda.empty_cache()
    return out


def time_steps(model, opt, ids, steps):
    times = []
    for i in range(steps + 2):
        if i == 2:
            torch.cuda.synchronize()
            t0 = time.time()
        out = model(ids, labels=ids)
        (out.loss / 1).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if i >= 2:
            torch.cuda.synchronize()
            now = time.time()
            times.append(now - (t0 if i == 2 else prev))
        prev = time.time()
    return sum(times) / len(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-len", type=int, default=340)
    ap.add_argument("--batches", type=str, default="8,16,24,32")
    ap.add_argument("--steps", type=int, default=6)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA 不可用，无法测速。先跑 ops/check_env.py")
        sys.exit(1)

    p = torch.cuda.get_device_properties(0)
    print()
    print("=" * 62)
    print(f"设备：{p.name}  {p.total_memory / 1024 ** 3:.1f} GB")
    print(f"torch {torch.__version__}  CUDA {torch.version.cuda}")
    print("=" * 62)

    print()
    print("矩阵乘基准（越大越说明算力被充分利用）：")
    for name, val in matmul_tflops().items():
        print(f"  {name:10s} {val:6.2f} TFLOPS")

    print()
    print(f"训练步实测（seq_len={args.seq_len}，含 forward+backward+AdamW）：")
    print(f"  {'batch':>6} {'s/it':>8} {'token/s':>10} {'峰值显存':>9}")
    results = {}
    for bs in [int(x) for x in args.batches.split(",") if x.strip()]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8)
            model = MiniMindForCausalLM(cfg).to("cuda").train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
            ids = torch.randint(0, VOCAB, (bs, args.seq_len), device="cuda")
            dt = time_steps(model, opt, ids, args.steps)
            tok_s = bs * args.seq_len / dt
            peak = torch.cuda.max_memory_allocated() / 1024 ** 3
            results[bs] = tok_s
            print(f"  {bs:>6} {dt:>8.2f} {tok_s:>10.0f} {peak:>8.1f}G")
            del model, opt, ids, out
        except torch.cuda.OutOfMemoryError:
            print(f"  {bs:>6} {'OOM':>8}")
        except Exception as exc:  # noqa: BLE001
            print(f"  {bs:>6} 失败：{type(exc).__name__}")
        torch.cuda.empty_cache()

    if not results:
        print()
        print("所有 batch 都失败，请先检查环境。")
        sys.exit(1)

    best_bs = max(results, key=lambda b: results[b])
    best = results[best_bs]
    print()
    print("=" * 62)
    print(f"最佳：batch={best_bs}  {best:.0f} token/s")

    data = os.path.join(ROOT, "dataset", "pretrain_t2t_mini.jsonl")
    if os.path.exists(data):
        size = os.path.getsize(data)
        with open(data, "rb") as fh:
            head = [fh.readline() for _ in range(2000)]
        avg = sum(len(x) for x in head) / max(len(head), 1)
        samples = size / max(avg, 1)
        tokens = samples * args.seq_len
        hours = tokens / best / 3600
        print(f"预训练数据：约 {samples / 1e4:.0f} 万条样本，约 {tokens / 1e8:.2f} 亿 token/epoch")
        print(f"预计 pretrain 1 epoch：约 {hours:.1f} 小时（按 batch={best_bs} 满载估算）")
        print(f"默认 epochs=2：约 {hours * 2:.1f} 小时")
    else:
        print("未找到 dataset/pretrain_t2t_mini.jsonl，跳过耗时推算（先 bash ops/fetch_data.sh）")
    print("=" * 62)
    print()


if __name__ == "__main__":
    main()
