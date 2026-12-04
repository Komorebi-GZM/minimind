# ============================================================
# MiniMind 训练快捷入口（RTX 4060 Laptop 8GB / WSL2 Ubuntu）
# 需要先跑过一次 make setup（或已有 micromamba 环境 %ENV%）
# ============================================================
ENV ?= minimind
MM  := micromamba run -n $(ENV)
LOG := $(shell ls -t logs/*.log 2>/dev/null | head -1)

.PHONY: help setup check data bench smoke pretrain sft finish monitor clean

help:
	@echo "make setup      安装环境（micromamba + torch cu124 + 依赖 + 自检）"
	@echo "make check      环境自检"
	@echo "make data       下载 mini 训练数据（约 3GB）"
	@echo "make bench      实测吞吐并推算每 epoch 耗时"
	@echo "make smoke      冒烟测试（各几十步，验证链路）"
	@echo "make pretrain   预训练（自动续训）"
	@echo "make sft        指令微调（基于 pretrain 权重）"
	@echo "make finish     训练后一键链：eval + GGUF 导出 + ollama 导入"
	@echo "make monitor    监控最近一个训练日志"
	@echo "make clean      清理权重/检查点/日志"

setup:
	bash ops/setup.sh

check:
	$(MM) python ops/check_env.py

data:
	bash ops/fetch_data.sh

bench:
	$(MM) python ops/bench.py

smoke:
	bash ops/smoke_test.sh

pretrain:
	$(MM) python ops/run.py pretrain

sft:
	$(MM) python ops/run.py sft

finish:
	bash ops/finish.sh

monitor:
	$(MM) python ops/monitor.py --log "$(LOG)"

clean:
	rm -rf out checkpoints logs ops/__pycache__
	@echo "已清理 out/ checkpoints/ logs/"
