#!/usr/bin/env python3
"""MiniMind 环境自检：确认这台机器可以开始训练。

用法：python ops/check_env.py
退出码 0 = 可以开始训练；1 = 有阻塞项需要先解决。
"""
import importlib.metadata as meta
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OK, WARN, FAIL, INFO = "[ OK ]", "[WARN]", "[FAIL]", "[INFO]"
problems, warnings = [], []


def row(tag, msg):
    print(f"{tag} {msg}")


def title(text):
    print()
    print("=" * 62)
    print(text)
    print("=" * 62)


title("MiniMind 环境自检 · RTX 4060 Laptop 8GB 预设")
print(f"仓库目录：{ROOT}")

# ---------- 1. 系统 ----------
title("1. 系统与 Python")
row(OK, f"Python {sys.version.split()[0]}  ({sys.executable})")
if sys.version_info < (3, 9):
    problems.append("Python 版本过低，需要 >=3.9（推荐 3.10）")
    row(FAIL, "Python 版本过低，需要 >=3.9")
print(f"{INFO} 平台：{sys.platform}  CPU 核心：{os.cpu_count()}")

# ---------- 2. PyTorch / CUDA ----------
title("2. PyTorch 与 GPU")
try:
    import torch
except Exception as exc:  # noqa: BLE001
    row(FAIL, f"无法 import torch：{exc}")
    print("   → 先执行 bash ops/setup.sh，或 pip install torch --index-url https://download.pytorch.org/whl/cu124")
    sys.exit(1)

row(OK, f"torch {torch.__version__}  (CUDA 编译版本: {torch.version.cuda})")
if not torch.cuda.is_available():
    problems.append("torch.cuda.is_available() 为 False")
    row(FAIL, "CUDA 不可用：装了 CPU 版 torch，或驱动/WSL 没透传 GPU")
    print("   → 重装 CUDA 版：pip install torch --index-url https://download.pytorch.org/whl/cu124")
else:
    idx = torch.cuda.current_device()
    p = torch.cuda.get_device_properties(idx)
    vram = p.total_memory / 1024 ** 3
    row(OK, f"GPU: {p.name}  {vram:.1f} GB  算力 {p.major}.{p.minor}  SM {p.multi_processor_count}")
    try:
        drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        row(OK, f"NVIDIA 驱动 {drv}")
    except Exception:
        row(WARN, "无法读取驱动版本（不影响训练）")
    if torch.cuda.is_bf16_supported():
        row(OK, "支持原生 bfloat16（仓库默认 dtype 可用）")
    else:
        warnings.append("GPU 不支持原生 bf16，训练会自动回退 float16")
        row(WARN, "不支持原生 bfloat16，将回退 float16")
    if vram < 7.0:
        problems.append(f"显存仅 {vram:.1f} GB，低于 7GB")
        row(FAIL, f"显存 {vram:.1f} GB 偏小（建议 >=7GB 可用）")
    elif vram < 11:
        row(WARN, f"显存 {vram:.1f} GB：pretrain 用 batch 16~24，SFT 用 8~12；OOM 就减半并加倍 accumulation_steps")
    gib = shutil.disk_usage(ROOT)
    row(OK, f"磁盘剩余 {gib.free / 1024 ** 3:.0f} GB（数据+权重约需 15 GB）")

# ---------- 3. 依赖包 ----------
title("3. 关键依赖")
need = ["transformers", "datasets", "tokenizers", "numpy", "pyarrow", "sentencepiece", "einops"]
for pkg in need:
    try:
        row(OK, f"{pkg} {meta.version(pkg)}")
    except meta.PackageNotFoundError:
        problems.append(f"缺少依赖包 {pkg}")
        row(FAIL, f"{pkg} 未安装")
optional = ["trl", "modelscope", "streamlit", "wandb", "swanlab"]
for pkg in optional:
    try:
        row(INFO, f"{pkg} {meta.version(pkg)}（可选）")
    except meta.PackageNotFoundError:
        print(f"{INFO} {pkg} 未安装（可选，不影响训练）")

# ---------- 4. 仓库文件 ----------
title("4. 仓库文件")
files = [
    ("model/tokenizer.json", "Tokenizer"),
    ("model/tokenizer_config.json", "Tokenizer 配置"),
    ("model/model_minimind.py", "模型定义"),
    ("dataset/lm_dataset.py", "数据集代码"),
    ("trainer/train_pretrain.py", "预训练脚本"),
    ("trainer/train_full_sft.py", "SFT 脚本"),
]
for rel, name in files:
    path = os.path.join(ROOT, rel)
    if os.path.exists(path):
        row(OK, name)
    else:
        problems.append(f"缺少文件 {rel}")
        row(FAIL, f"缺少 {rel}")

# ---------- 5. 数据 ----------
title("5. 训练数据")
expect = {"pretrain_t2t_mini.jsonl": 1241, "sft_t2t_mini.jsonl": 1739,
          "pretrain_t2t.jsonl": 8275, "sft_t2t.jsonl": 14096}
found = 0
for name, mb in expect.items():
    path = os.path.join(ROOT, "dataset", name)
    if os.path.exists(path):
        found += 1
        size = os.path.getsize(path) / 1024 ** 2
        ratio = size / mb
        if 0.9 <= ratio <= 1.02:
            row(OK, f"{name}  {size:.0f} MB")
        else:
            warnings.append(f"{name} 大小异常（{size:.0f} MB，预期约 {mb} MB），可能下载不完整")
            row(WARN, f"{name} {size:.0f} MB（预期约 {mb} MB，疑似未下完，重跑 fetch_data.sh 可续传）")
    else:
        print(f"{INFO} {name} 不存在（可选）")
if not (os.path.exists(os.path.join(ROOT, "dataset", "pretrain_t2t_mini.jsonl"))
        and os.path.exists(os.path.join(ROOT, "dataset", "sft_t2t_mini.jsonl"))):
    problems.append("mini 组合数据缺失")
    row(FAIL, "缺少 mini 组合数据 → bash ops/fetch_data.sh")

# ---------- 6. 结论 ----------
title("结论")
if problems:
    print("还差这些才能开始训练：")
    for p in problems:
        print(f"  - {p}")
elif warnings:
    print("可以开始训练，但有需要注意的地方：")
    for w in warnings:
        print(f"  - {w}")
else:
    print("全部通过，可以直接开始训练。")
    print()
    print("下一步：  python ops/run.py pretrain")
    print("监控：    python ops/monitor.py --log logs/pretrain_*.log")
print()
sys.exit(1 if problems else 0)
