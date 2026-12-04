#!/usr/bin/env bash
# ============================================================
# 下载 MiniMind 训练数据
#   默认：mini 组合（pretrain_t2t_mini.jsonl + sft_t2t_mini.jsonl，约 3GB）
#   FULL=1：完整数据（pretrain_t2t.jsonl + sft_t2t.jsonl，约 10GB）
#   MIRROR=hf|hf-mirror|modelscope  默认 hf，下载不动就换 hf-mirror
# 用法：bash ops/fetch_data.sh
# ============================================================
set -euo pipefail

MIRROR="${MIRROR:-hf}"
FULL="${FULL:-0}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="$REPO_ROOT/dataset"
mkdir -p "$DATA_DIR"

case "$MIRROR" in
  hf)         BASE="https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/main" ;;
  hf-mirror)  BASE="https://hf-mirror.com/datasets/jingyaogong/minimind_dataset/resolve/main" ;;
  modelscope) BASE="https://modelscope.cn/datasets/gongjy/minimind_dataset/resolve/master" ;;
  *) echo "[错误] MIRROR 只能是 hf / hf-mirror / modelscope，当前：$MIRROR" >&2; exit 1 ;;
esac

FILES="pretrain_t2t_mini.jsonl sft_t2t_mini.jsonl"
if [ "$FULL" = "1" ]; then
  FILES="$FILES pretrain_t2t.jsonl sft_t2t.jsonl"
fi

echo "镜像：$MIRROR"
echo "目录：$DATA_DIR"
echo "文件：$FILES"
echo

for f in $FILES; do
  target="$DATA_DIR/$f"
  echo "---- $f"
  if [ -f "$target" ]; then
    echo "已存在（$(du -h "$target" | cut -f1)），尝试断点续传"
  fi
  curl -L --fail --retry 5 --retry-delay 3 --connect-timeout 20 -C - -o "$target" "$BASE/$f" || {
    echo "[失败] $f 下载中断。"
    echo "  可换镜像重试：MIRROR=hf-mirror bash ops/fetch_data.sh"
    echo "  或：MIRROR=modelscope bash ops/fetch_data.sh"
    exit 1
  }
  echo "完成：$f  大小 $(du -h "$target" | cut -f1)"
done

echo
echo "数据就绪。当前占用："
du -h "$DATA_DIR"/*.jsonl 2>/dev/null || true
