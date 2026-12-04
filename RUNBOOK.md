# MiniMind 本地训练 Runbook（天选5 · RTX 4060 Laptop 8GB）

> 这份文档只讲**非训练类工作**：环境、数据、自检、测速、启动、监控、排错。
> 训练代码一行未改，`ops/` 里全是新增文件，方便以后 `git pull upstream`。

---

## 0. 机器定位与预期

| 项 | 值 |
|---|---|
| 训练机 | 天选5 / RTX 4060 Laptop **8GB** / WSL2 Ubuntu |
| 模型 | minimind-3 Dense **64M**（dim 768 / 8 层 / vocab 6400） |
| 数据 | `pretrain_t2t_mini.jsonl` 1.24GB + `sft_t2t_mini.jsonl` 1.74GB |
| 预期速度 | 约 **3.5~4.5 万 token/s**（140W 满血 4060） |
| 预期耗时 | pretrain **4~5 小时/epoch**，SFT **3~4 小时/epoch**，全流程 1 epoch 约 8~10 小时 |
| 显存 | pretrain bs24·seq340 约 5~6GB；SFT bs12·seq768 约 5~6GB |

对比参考：同样的 pretrain，MacBook Air M2（16GB）实测约 **160 小时/epoch**，差 30 倍。

---

## 1. 一次性准备（约 20 分钟，取决于网速）

```bash
git clone https://github.com/Komorebi-GZM/minimind.git
cd minimind

# 1.1 装环境（micromamba + python3.10 + torch cu124 + 依赖）
bash ops/setup.sh

# 1.2 新开一个终端（让 .bashrc 生效），激活环境
micromamba activate minimind

# 1.3 下载 mini 数据（约 3GB，支持断点续传）
bash ops/fetch_data.sh
# 下载不动就换镜像：
#   MIRROR=hf-mirror bash ops/fetch_data.sh
#   MIRROR=modelscope bash ops/fetch_data.sh

# 1.4 自检（必须全绿再往下）
python ops/check_env.py

# 1.5 实测这台机器的真实速度，顺便验证显存上限
python ops/bench.py
```

`check_env.py` 通过的标准：GPU 识别为 RTX 4060 Laptop、显存 8.0GB、原生 bf16 支持、依赖齐全、两份 mini 数据都在。
`bench.py` 会给出各 batch 的 token/s、峰值显存，以及 **pretrain 1 epoch 预计小时数**——以它为准，别信任何文档里的估算（包括这份）。

---

## 2. 冒烟测试（约 5~10 分钟）

```bash
bash ops/smoke_test.sh
```

用 400/200 条样本各跑几十步，验证「数据读取 → 前向 → 反向 → 保存」整条链路。
看到 loss 从 9 左右往下掉就说明正常。结束后会生成约 1GB 检查点，正式训练前清掉：

```bash
rm -rf out checkpoints logs
```

---

## 3. 正式训练

```bash
# 3.1 预训练（从零，默认 2 epoch，自动从检查点续训）
python ops/run.py pretrain

# 3.2 指令微调（基于 out/pretrain_768.pth）
python ops/run.py sft
```

`ops/run.py` 做的事情：读 `ops/config_4060.json` 的 8GB 预设 → 拼参数 → 命令写进 `logs/<阶段>_<时间>.log` → 同时打印到屏幕 → 退出码透传。
**Ctrl+C 中断没关系**，重跑同一条命令会自动 `--from_resume 1` 从最近检查点继续。

常用覆盖参数：

```bash
python ops/run.py pretrain --batch-size 16 --accumulation-steps 15   # 显存不够时
python ops/run.py pretrain --epochs 1                                 # 只要 1 epoch
python ops/run.py pretrain --extra "--use_wandb"                      # 加 wandb/swanlab
python ops/run.py pretrain --dry-run                                  # 只看命令
```

产物体积：`out/pretrain_768.pth` ≈ 137MB；`checkpoints/` 里每次保存 ≈ 790MB（续训用），磁盘建议留 15GB。

---

## 4. 监控

另开一个终端（**不要**在训练那个终端里按 Ctrl+Z）：

```bash
python ops/monitor.py --log logs/pretrain_*.log
# 跑完自动关机：
python ops/monitor.py --log logs/pretrain_*.log --on-finish shutdown
# 跑完桌面通知：
python ops/monitor.py --log logs/pretrain_*.log --on-finish notify
```

输出：epoch/step、loss、lr、当前 token/s、ETA，以及 GPU 利用率/显存/温度/功耗。
判断是否正常：GPU 利用率应长期 >80%，温度 75~87℃，功耗接近 TGP。

---

## 5. 训练之后

### 5.0 一键 finish（推荐）

```bash
bash ops/finish.sh
```

一口气做完三件事：① 用最新 `out/full_sft_768.pth` 跑 `eval_llm.py` 对话测试（自动模式 8 问）→ ② torch 权重转 transformers 格式再转 GGUF → ③ 生成 `out/Modelfile` 并 `ollama create`，之后直接 `ollama run minimind-26m`。

前置条件：
- 训练已产出 `out/<WEIGHT>_<HIDDEN_SIZE>[_moe].pth`（默认找 `out/full_sft_768.pth`）；
- GGUF 转换需要 llama.cpp（默认找 `~/llama.cpp`，没有时前两步照常、只跳过 GGUF/ollama）：
  ```bash
  git clone https://github.com/ggerganov/llama.cpp ~/llama.cpp
  pip install -r ~/llama.cpp/requirements.txt
  ```
- ollama 未安装时同样只跳过第③步并给出安装命令，不会中断。

常用覆盖（环境变量）：

```bash
WEIGHT=pretrain bash ops/finish.sh                 # 测其他阶段权重
OLLAMA_MODEL=my-mm bash ops/finish.sh              # 自定义 ollama 模型名
LLAMA_CPP_DIR=/path/to/llama.cpp bash ops/finish.sh
HIDDEN_SIZE=512 LAYERS=8 bash ops/finish.sh        # 非默认结构（MoE 另加 USE_MOE=1）
```

每步日志写到 `logs/finish_<时间>_<步骤>.log`，任何一步失败立即退出、不静默。

### 5.1 手动分步

```bash
# 对话测试（在仓库根目录，权重放 ./out/）
python eval_llm.py --weight full_sft

# 转成 transformers 格式（方便 vllm / ollama / HF）
python scripts/convert_model.py

# transformers 格式直接推理
python eval_llm.py --load_from ./minimind-out
```

其他阶段（可选，8GB 也能跑）：

```bash
cd trainer && python train_lora.py        # LoRA，小数据几十分钟
cd trainer && python train_dpo.py         # DPO，需 dpo.jsonl
cd trainer && python train_grpo.py        # GRPO，rollout 会明显更慢
```

---

## 6. 参数 / 显存对照（8GB 用）

| 阶段 | batch | accum | seq | 约显存 | 说明 |
|---|---|---|---|---|---|
| pretrain（默认） | 24 | 10 | 340 | 5~6GB | 等效 batch 240 |
| pretrain（紧） | 32 | 8 | 340 | 7GB+ | 关掉浏览器后可以试 |
| pretrain（保守） | 16 | 15 | 340 | 3~4GB | 有任何 OOM 就用这组 |
| SFT（默认） | 12 | 2 | 768 | 5~6GB | 等效 24 |
| SFT（保守） | 8 | 3 | 768 | 4GB | |
| LoRA | 8 | 2 | 768 | 3~4GB | |

原则：**OOM 就 batch 减半、accumulation 翻倍**，等效 batch 不变，训练动力学基本不变。

---

## 7. 排错

**CUDA out of memory**
1. 关浏览器/微信/游戏（Windows 上它们会占显存）
2. 按上表降一档参数
3. 确认没有别的训练进程在跑：`nvidia-smi`

**速度明显偏慢（< 2 万 token/s）**
1. 必须**插电** + Armoury Crate 切「增强/性能」模式（否则 4060 只有 60~80W）
2. 散热垫高，别放床上，温度压住 87℃ 以下
3. `--num_workers 4`（config 已是 4；在 WSL2 上别开太高）
4. 加 `--extra "--use_compile 1"`，首次会多编译 1~2 分钟（若报错就去掉）

**下载卡住/失败**

```bash
MIRROR=hf-mirror bash ops/fetch_data.sh
MIRROR=modelscope bash ops/fetch_data.sh
```

脚本用 `curl -C -` 续传，中断了直接重跑同一条命令。

**nvidia-smi 在 WSL 里报错**
1. Windows 侧更新 NVIDIA 驱动（不要装 Linux 驱动）
2. `wsl --update` 后重启 WSL（PowerShell: `wsl --shutdown`）
3. 确认在 WSL2 而不是 WSL1

**训练中断/断电**
检查点会写到 `checkpoints/`，重跑同一命令自动续训；跨不同 GPU 数量也能恢复。

**想直接在 Windows 原生跑**
可以，仓库对 Windows 有兼容处理，但要加 `--num_workers 0`，且速度一般略低于 WSL2。推荐 WSL2。

**合盖/睡眠导致中断**
`powercfg /change standby-timeout-ac 0`，电源选项里把「合盖」设为「不采取操作」（Windows 侧设置）。

---

## 8. `ops/` 目录说明

| 文件 | 作用 |
|---|---|
| `setup.sh` | WSL2 一键装环境：micromamba、python3.10、torch cu124、仓库依赖，最后自动自检 |
| `check_env.py` | 环境自检：GPU/显存/bf16/依赖/数据/磁盘，输出「能不能开始训练」 |
| `fetch_data.sh` | 下载 mini 数据，支持 hf / hf-mirror / modelscope 三个源和断点续传 |
| `bench.py` | 实测矩阵乘与训练步吞吐，推算 pretrain 单 epoch 耗时 |
| `run.py` | 训练启动器：套 8GB 预设参数、写日志、自动续训 |
| `monitor.py` | 实时 loss/token-s/ETA/GPU 监控，跑完可通知或关机 |
| `smoke_test.sh` | 小样本冒烟，验证整条链路 |
| `finish.sh` | 训练后一键链：eval → GGUF 导出 → ollama 导入（`make finish`） |
| `config_4060.json` | 8GB 预设参数（batch/accum/seq/lr），改这里即可改默认行为 |

---

## 9. 与上游同步

```bash
git remote add upstream https://github.com/jingyaogong/minimind.git
git fetch upstream
git merge upstream/master
```

`ops/` 与上游无冲突（全是新增文件），合并很干净。
