#!/usr/bin/env bash
# ============================================================
# MiniMind 训练机环境安装（WSL2 / Ubuntu 22.04+）
# 目标机型：天选5  RTX 4060 Laptop 8GB
# 用法：bash ops/setup.sh
# 可覆盖：ENV_NAME=minimind PY_VER=3.10 TORCH_CHANNEL=cu124 PIP_MIRROR=...
# ============================================================
set -euo pipefail

ENV_NAME="${ENV_NAME:-minimind}"
PY_VER="${PY_VER:-3.10}"
TORCH_CHANNEL="${TORCH_CHANNEL:-cu124}"
PIP_MIRROR="${PIP_MIRROR:-https://mirrors.aliyun.com/pypi/simple}"
MAMBA_ROOT="${MAMBA_ROOT:-$HOME/micromamba}"

say() { echo; echo "==> $*"; }
die() { echo; echo "[错误] $*" >&2; exit 1; }

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
echo "仓库目录：$REPO_ROOT"

# ---------- 0. 前置检查 ----------
say "步骤 0/5 检查 GPU 是否透传进 WSL"
command -v nvidia-smi >/dev/null 2>&1 || die "找不到 nvidia-smi。请确认：① 在 WSL2 的 Ubuntu 里执行；② Windows 已安装 NVIDIA 驱动。"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# ---------- 1. micromamba ----------
say "步骤 1/5 准备 micromamba（装在用户目录，不需要 sudo）"
if ! command -v micromamba >/dev/null 2>&1; then
  mkdir -p "$HOME/.local/bin"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$HOME/.local/bin" --strip-components=1 bin/micromamba
  export PATH="$HOME/.local/bin:$PATH"
fi
export MAMBA_ROOT_PREFIX="$MAMBA_ROOT"
grep -q "MAMBA_ROOT_PREFIX" "$HOME/.bashrc" 2>/dev/null || echo "export MAMBA_ROOT_PREFIX=\$HOME/micromamba" >> "$HOME/.bashrc"
grep -q ".local/bin" "$HOME/.bashrc" 2>/dev/null || echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$HOME/.bashrc"
micromamba shell init -s bash -r "$MAMBA_ROOT" >>/dev/null 2>&1 || true
echo "micromamba: $(command -v micromamba)"

# ---------- 2. python 环境 ----------
say "步骤 2/5 创建 python 环境：$ENV_NAME (python $PY_VER)"
if [ -d "$MAMBA_ROOT/envs/$ENV_NAME" ]; then
  echo "环境已存在，跳过创建"
else
  micromamba create -y -n "$ENV_NAME" -c conda-forge "python=$PY_VER" pip
fi

# ---------- 3. PyTorch ----------
say "步骤 3/5 安装 PyTorch（${TORCH_CHANNEL} 轮子）"
micromamba run -n "$ENV_NAME" python -m pip install --upgrade pip -i "$PIP_MIRROR"
micromamba run -n "$ENV_NAME" python -m pip install torch --index-url "https://download.pytorch.org/whl/$TORCH_CHANNEL"

# ---------- 4. 仓库依赖 ----------
say "步骤 4/5 安装仓库依赖（约 3GB，几分钟）"
micromamba run -n "$ENV_NAME" python -m pip install -r requirements.txt -i "$PIP_MIRROR"

# ---------- 5. 自检 ----------
say "步骤 5/5 环境自检"
micromamba run -n "$ENV_NAME" python ops/check_env.py || true

echo
echo "============================================================"
echo "安装结束。接下来的顺序："
echo "  1) 激活环境（新开终端时也需要）："
echo "       micromamba activate $ENV_NAME"
echo "  2) 下载 mini 数据（约 3GB）：bash ops/fetch_data.sh"
echo "  3) 冒烟验证（约 5 分钟）：bash ops/smoke_test.sh"
echo "  4) 正式训练：python ops/run.py pretrain   然后   python ops/run.py sft"
echo "  5) 另开一个终端监控：python ops/monitor.py --log logs/pretrain_*.log"
echo "============================================================"
