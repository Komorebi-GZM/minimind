#!/usr/bin/env python3
"""训练启动器：套用 RTX 4060 8GB 预设参数、统一日志、自动断点续训。

用法：
  python ops/run.py pretrain                 # 从零预训练（默认 epochs=2）
  python ops/run.py sft                      # 预训练权重上做 SFT
  python ops/run.py lora                     # 小数据 LoRA
  python ops/run.py pretrain --dry-run       # 只打印命令
  python ops/run.py pretrain --batch-size 16 --accumulation-steps 15
  python ops/run.py pretrain --extra "--use_wandb"

日志写到 logs/<stage>_<时间>.log，可另开终端：
  python ops/monitor.py --log logs/pretrain_xxx.log
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CFG_PATH = os.environ.get(
    "OPS_CONFIG",
    os.path.join(ROOT, "ops", os.environ.get("OPS_PROFILE", "config_4060.json")),
)
STAGES = {
    "pretrain": "train_pretrain.py",
    "sft": "train_full_sft.py",
    "lora": "train_lora.py",
}
FLAG_MAP = [
    ("batch_size", "--batch_size"),
    ("accumulation_steps", "--accumulation_steps"),
    ("max_seq_len", "--max_seq_len"),
    ("epochs", "--epochs"),
    ("num_workers", "--num_workers"),
    ("learning_rate", "--learning_rate"),
    ("data_path", "--data_path"),
    ("from_weight", "--from_weight"),
]


def load_config():
    with open(CFG_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def build_command(stage, cfg, opts):
    script = os.path.join(ROOT, "trainer", STAGES[stage])
    cmd = [sys.executable, "-u", script,
           "--device", opts.device,
           "--save_dir", "../out",
           "--from_resume", "0" if opts.no_resume else "1"]
    for key, flag in FLAG_MAP:
        val = getattr(opts, key, None)
        if val is not None:
            if key == "data_path":
                val = os.path.abspath(str(val))
            cmd += [flag, str(val)]
        elif key in cfg:
            val = cfg[key]
            if key == "data_path":
                val = os.path.abspath(os.path.join(ROOT, "dataset", os.path.basename(str(val))))
            cmd += [flag, str(val)]
    if opts.extra:
        cmd += opts.extra.split()
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--accumulation-steps", type=int)
    ap.add_argument("--max-seq-len", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--data-path")
    ap.add_argument("--save-interval", type=int)
    ap.add_argument("--log-interval", type=int)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--extra", default="", help="原样追加给训练脚本的参数")
    ap.add_argument("--dry-run", action="store_true")
    opts = ap.parse_args()

    cfg = load_config().get(opts.stage, {})
    cmd = build_command(opts.stage, cfg, opts)
    if opts.save_interval:
        cmd += ["--save_interval", str(opts.save_interval)]
    if opts.log_interval:
        cmd += ["--log_interval", str(opts.log_interval)]

    data_path = cmd[cmd.index("--data_path") + 1] if "--data_path" in cmd else None
    print()
    print("=" * 62)
    print(f"阶段：{opts.stage}    设备：{opts.device}")
    if data_path:
        if os.path.exists(data_path):
            print(f"数据：{data_path}  ({os.path.getsize(data_path) / 1024 ** 2:.0f} MB)")
        else:
            print(f"数据：{data_path}  [不存在]")
            print("  → 先执行：bash ops/fetch_data.sh")
    print(f"预计耗时：{cfg.get('estimate_hours_per_epoch', '未知')} / epoch")
    print("=" * 62)
    print(" ".join(cmd))
    print("=" * 62)

    if opts.dry_run:
        return

    if data_path and not os.path.exists(data_path):
        sys.exit(1)

    logs = os.path.join(ROOT, "logs")
    os.makedirs(logs, exist_ok=True)
    log_path = os.path.join(logs, f"{opts.stage}_{time.strftime('%Y%m%d_%H%M%S')}.log")
    print(f"日志：{log_path}")
    print("另一个终端监控：python ops/monitor.py --log " + os.path.relpath(log_path, ROOT))
    print("（Ctrl+C 会中断训练；重启本命令会自动从最近检查点续训）")
    print()

    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(" ".join(cmd) + "\n")
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=os.path.join(ROOT, "trainer"),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                fh.write(line)
                fh.flush()
        except KeyboardInterrupt:
            proc.terminate()
            print("\n已中断（检查点仍在 checkpoints/）")
        code = proc.wait()
    mins = (time.time() - t0) / 60
    print()
    print("=" * 62)
    print(f"结束：退出码 {code}，耗时 {mins:.1f} 分钟")
    print("=" * 62)
    sys.exit(code)


if __name__ == "__main__":
    main()
