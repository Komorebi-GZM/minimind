#!/usr/bin/env python3
"""训练监控：实时 loss / 吞吐 / 显存 / 温度 / ETA，跑完可选通知或关机。

用法：
  python ops/monitor.py --log logs/pretrain_20261204_2210.log
  python ops/monitor.py --log logs/pretrain_*.log --batch-size 24 --seq-len 340
  python ops/monitor.py --log logs/sft.log --on-finish shutdown

--on-finish 可选：none（默认，只打印） / notify（桌面通知） / shutdown（60 秒后关机）
"""
import argparse
import glob
import os
import subprocess
import sys
import time


def parse(line):
    if "Epoch:[" not in line or "loss:" not in line:
        return None
    try:
        i = line.index("Epoch:[") + 7
        j = line.index("](")
        k = line.index("),")
        ep = line[i:j]
        st = line[j + 2:k]
        loss = float(line.split("loss: ")[1].split(",")[0])
        lr = line.split("lr: ")[1].split(",")[0].strip()
        return ep, st, loss, lr
    except Exception:
        return None


def gpu_line():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip()
        if not out:
            return ""
        util, used, total, temp, power = [x.strip() for x in out.split(",")]
        return f"GPU {util}%  显存 {used}/{total} MB  {temp}C  {power}W"
    except Exception:
        return ""


def finish_hook(mode, log_path):
    msg = f"训练看起来已经结束：{log_path}"
    print(msg)
    if mode == "notify":
        for cmd in (["notify-send", "MiniMind 训练结束", msg],
                    ["powershell.exe", "-c", f"Write-Host '{msg}'"]):
            try:
                subprocess.run(cmd, timeout=10)
                break
            except Exception:
                continue
    elif mode == "shutdown":
        print("60 秒后关机，取消请执行：shutdown /a （Windows）或 sudo shutdown -c")
        for cmd in (["powershell.exe", "-c", "shutdown /s /t 60"], ["shutdown", "-h", "+1"]):
            try:
                subprocess.run(cmd, timeout=10)
                return
            except Exception:
                continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seq-len", type=int, default=340)
    ap.add_argument("--idle-minutes", type=float, default=10.0)
    ap.add_argument("--on-finish", choices=["none", "notify", "shutdown"], default="none")
    args = ap.parse_args()

    matches = sorted(glob.glob(args.log))
    if not matches:
        print(f"找不到日志：{args.log}")
        sys.exit(1)
    log_path = matches[-1]
    print(f"监控：{log_path}")
    print("=" * 70)

    pos = 0
    last_change = time.time()
    last_print = 0.0
    prev_step = None
    prev_time = None
    speeds = []
    total_steps = None
    epoch_done = None

    while True:
        if not os.path.exists(log_path):
            time.sleep(2)
            continue
        with open(log_path, "r", encoding="utf-8", errors="ignore") as fh:
            fh.seek(pos)
            chunk = fh.read()
            pos = fh.tell()
        if chunk:
            last_change = time.time()
        for line in chunk.splitlines():
            parsed = parse(line)
            if not parsed:
                continue
            ep, st, loss, lr = parsed
            cur, tot = st.split("/")
            ep_cur, ep_tot = ep.split("/")
            if tot.isdigit():
                total_steps = int(tot)
            now = time.time()
            tok_s = None
            if prev_step is not None and now > prev_time:
                dstep = int(cur) - prev_step
                dt = now - prev_time
                if dstep > 0:
                    tok_s = args.batch_size * args.seq_len * dstep / dt
                    speeds.append(tok_s)
                    speeds = speeds[-20:]
            prev_step, prev_time = int(cur), now
            eta = ""
            if speeds and total_steps:
                remain = total_steps - int(cur) + (int(ep_tot) - int(ep_cur)) * total_steps
                avg = sum(speeds) / len(speeds)
                if avg > 0:
                    eta = f"  ETA {remain * args.batch_size * args.seq_len / avg / 3600:.1f}h"
            speed_txt = f"{tok_s:6.0f} tok/s" if tok_s else "   ...      "
            if now - last_print > 2:
                print(f"epoch {ep_cur}/{ep_tot}  step {cur:>6}/{tot}  loss {loss:.4f}  lr {lr}  {speed_txt}{eta}")
                last_print = now
        if time.time() - last_change > 60 * args.idle_minutes:
            print()
            print(gpu_line())
            finish_hook(args.on_finish, log_path)
            return
        time.sleep(2)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
        print("监控退出（训练不受影响）")
