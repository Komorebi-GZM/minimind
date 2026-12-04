#!/usr/bin/env bash
# ============================================================
# 训练完成后一键链：eval → GGUF 导出 → ollama 导入
# 用法：bash ops/finish.sh
# 可覆盖：WEIGHT=full_sft HIDDEN_SIZE=768 LAYERS=8 USE_MOE=0
#         OLLAMA_MODEL=minimind-26m LLAMA_CPP_DIR=~/llama.cpp GGUF_OUTTYPE=f16
# 前置：训练已产出 out/<WEIGHT>_<HIDDEN_SIZE>[_moe].pth；
#       GGUF 转换需要 llama.cpp（git clone https://github.com/ggerganov/llama.cpp，
#       依赖见其 requirements: pip install gguf torch transformers）；
#       ollama 未安装时只做提示，不阻断前两步。
# 每步日志落 logs/finish_<时间>_<步骤>.log，失败即退出、不静默。
# ============================================================
set -euo pipefail

WEIGHT="${WEIGHT:-full_sft}"
HIDDEN_SIZE="${HIDDEN_SIZE:-768}"
LAYERS="${LAYERS:-8}"
USE_MOE="${USE_MOE:-0}"
OLLAMA_MODEL="${OLLAMA_MODEL:-minimind-26m}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
GGUF_OUTTYPE="${GGUF_OUTTYPE:-f16}"
EVAL_INPUT="${EVAL_INPUT:-0}"

say() { echo; echo "==> $*"; }
die() { echo; echo "[错误] $*" >&2; exit 1; }

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
TS="$(date +%Y%m%d_%H%M%S)"
LOGDIR="$REPO_ROOT/logs"
mkdir -p "$LOGDIR"
step_log() { echo "$LOGDIR/finish_${TS}_$1.log"; }
run_logged() { # run_logged <步骤名> <命令...>：输出同时进屏幕和日志
  local name="$1"; shift
  "$@" 2>&1 | tee "$(step_log "$name")"
}

MOE_SUFFIX=""
[ "$USE_MOE" = "1" ] && MOE_SUFFIX="_moe"
CKPT="$REPO_ROOT/out/${WEIGHT}_${HIDDEN_SIZE}${MOE_SUFFIX}.pth"

# ---------- 0. 前置检查 ----------
say "步骤 0/4 检查权重与环境"
[ -f "$CKPT" ] || {
  echo "未找到 $CKPT。out/ 目录内容："
  ls -lh "$REPO_ROOT/out" 2>/dev/null || echo "（out/ 不存在）"
  die "请先完成训练（python ops/run.py sft），或用 WEIGHT=... HIDDEN_SIZE=... 指定权重"
}
echo "权重：$CKPT ($(du -h "$CKPT" | cut -f1))"

PYTHON=python
if command -v micromamba >/dev/null 2>&1 && micromamba env list 2>/dev/null | grep -q minimind; then
  PYTHON="micromamba run -n minimind python"
fi
echo "python: $PYTHON"

# ---------- 1. eval ----------
say "步骤 1/4 eval_llm.py 对话测试（自动模式）"
# eval_llm.py 启动时读 stdin 选 [0]自动/[1]手动，这里喂 0 走自动 8 问
run_logged eval bash -c "printf '%s\n' '$EVAL_INPUT' | $PYTHON eval_llm.py \
  --load_from model \
  --save_dir out \
  --weight '$WEIGHT' \
  --hidden_size '$HIDDEN_SIZE' \
  --num_hidden_layers '$LAYERS' \
  --use_moe '$USE_MOE'" \
  || die "eval 失败，见 $(step_log eval)"

# ---------- 2. torch → transformers → GGUF ----------
say "步骤 2/4 转换为 transformers 格式并导出 GGUF"
HF_DIR="$REPO_ROOT/out/${WEIGHT}_${HIDDEN_SIZE}${MOE_SUFFIX}_hf"
rm -rf "$HF_DIR"
$PYTHON - "$CKPT" "$HF_DIR" "$HIDDEN_SIZE" "$LAYERS" "$USE_MOE" 2>&1 | tee "$(step_log to_hf)" <<'PYEOF' || die "torch→transformers 转换失败，见 $(step_log to_hf)"
import sys, os
ckpt, hf_dir, hidden, layers, use_moe = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] == "1"
root = os.getcwd()  # finish.sh 已 cd 到仓库根目录
sys.path.insert(0, root)
import importlib.util
spec = importlib.util.spec_from_file_location("convert_model", os.path.join(root, "scripts", "convert_model.py"))
cm = importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)
from model.model_minimind import MiniMindConfig
cm.lm_config = MiniMindConfig(hidden_size=hidden, num_hidden_layers=layers, max_seq_len=8192, use_moe=use_moe)
os.chdir(os.path.join(root, "scripts"))  # convert_model 内部按 scripts/ 相对路径（../model/）找 tokenizer
cm.convert_torch2transformers_minimind(ckpt, hf_dir)
PYEOF
echo "transformers 格式：$HF_DIR"

if [ -d "$LLAMA_CPP_DIR" ] && [ -f "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" ]; then
  GGUF_FILE="$REPO_ROOT/out/${WEIGHT}_${HIDDEN_SIZE}${MOE_SUFFIX}_${GGUF_OUTTYPE}.gguf"
  run_logged to_gguf $PYTHON "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" \
    "$HF_DIR" --outtype "$GGUF_OUTTYPE" --outfile "$GGUF_FILE" \
    || die "GGUF 转换失败，见 $(step_log to_gguf)"
  echo "GGUF：$GGUF_FILE ($(du -h "$GGUF_FILE" | cut -f1))"
else
  GGUF_FILE=""
  say "未找到 llama.cpp（$LLAMA_CPP_DIR/convert_hf_to_gguf.py），跳过 GGUF 与 ollama 导入"
  echo "安装方法："
  echo "  git clone https://github.com/ggerganov/llama.cpp $LLAMA_CPP_DIR"
  echo "  pip install -r $LLAMA_CPP_DIR/requirements.txt"
  echo "  然后重跑：LLAMA_CPP_DIR=$LLAMA_CPP_DIR bash ops/finish.sh"
fi

# ---------- 3. ollama Modelfile + create ----------
say "步骤 3/4 生成 Modelfile 并导入 ollama"
if [ -z "${GGUF_FILE:-}" ]; then
  echo "没有 GGUF 文件，跳过 ollama 导入（先装 llama.cpp 重跑即可）"
elif ! command -v ollama >/dev/null 2>&1; then
  say "ollama 未安装，跳过导入（前两步结果不受影响）"
  echo "安装命令："
  echo "  curl -fsSL https://ollama.com/install.sh | sh        # Linux/WSL2"
  echo "  或从 https://ollama.com/download 下载 Windows/macOS 版"
  echo "装好后执行："
  echo "  ollama create $OLLAMA_MODEL -f $REPO_ROOT/out/Modelfile"
else
  MODEFILE="$REPO_ROOT/out/Modelfile"
  {
    echo "FROM $GGUF_FILE"
    echo "PARAMETER temperature 0.85"
    echo "PARAMETER top_p 0.95"
    echo "PARAMETER num_ctx 2048"
  } > "$MODEFILE"
  echo "Modelfile：$MODEFILE"
  run_logged ollama_create ollama create "$OLLAMA_MODEL" -f "$MODEFILE" \
    || die "ollama create 失败（ollama 服务没起来？先运行 ollama serve），见 $(step_log ollama_create)"
  say "完成！试一试：ollama run $OLLAMA_MODEL"
fi

# ---------- 4. 汇总 ----------
say "步骤 4/4 产物汇总"
ls -lh "$HF_DIR" 2>/dev/null | head -5 || true
[ -n "${GGUF_FILE:-}" ] && ls -lh "$GGUF_FILE" || true
echo "本次日志：$(ls "$LOGDIR"/finish_${TS}_*.log 2>/dev/null | tr '\n' ' ')"
