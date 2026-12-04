#!/usr/bin/env bash
# ============================================================
# 冒烟测试：用各 400/200 条样本跑几十步，验证整条链路能跑通。
# 约 5~10 分钟，结束后会生成约 1GB 检查点（可删）。
# 用法：bash ops/smoke_test.sh
# ============================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

[ -f dataset/pretrain_t2t_mini.jsonl ] || { echo "缺少数据，先执行：bash ops/fetch_data.sh"; exit 1; }
[ -f dataset/sft_t2t_mini.jsonl ] || { echo "缺少数据，先执行：bash ops/fetch_data.sh"; exit 1; }

mkdir -p /tmp/mm_smoke logs
head -400 dataset/pretrain_t2t_mini.jsonl > /tmp/mm_smoke/pretrain_tiny.jsonl
head -200 dataset/sft_t2t_mini.jsonl > /tmp/mm_smoke/sft_tiny.jsonl
echo "小样本：/tmp/mm_smoke/pretrain_tiny.jsonl  /tmp/mm_smoke/sft_tiny.jsonl"

echo
echo "===== 冒烟 1/2：预训练 50 步（bs=8） ====="
python ops/run.py pretrain   --data-path /tmp/mm_smoke/pretrain_tiny.jsonl   --batch-size 8 --epochs 1 --log-interval 10 --save-interval 100000

echo
echo "===== 冒烟 2/2：SFT 25 步（bs=4, seq=768） ====="
python ops/run.py sft   --data-path /tmp/mm_smoke/sft_tiny.jsonl   --batch-size 4 --epochs 1 --log-interval 5 --save-interval 100000

echo
echo "冒烟通过。检查产物："
ls -lh out checkpoints 2>/dev/null || true
echo
echo "确认无误后清掉冒烟权重再开始正式训练："
echo "  rm -rf out checkpoints logs"
