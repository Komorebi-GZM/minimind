# 训练档位矩阵（一般化方案）

> **2026-12-18 T4 实机实测已回填**：吞吐饱和点、真实耗时、接力纪律见下文「T4 实测回填」一节；数值以该节为准。

run.py 默认读 `config_4060.json`；换机器不改代码，只换环境变量：

```bash
OPS_PROFILE=config_t4.json python ops/run.py pretrain   # Colab T4
OPS_CONFIG=/path/to/my.json python ops/run.py pretrain  # 任意自定义档
```

## 档位总表

| 档位 | 硬件 | 等效 batch | workers | 单 epoch（pretrain） | 适用 |
|---|---|---|---|---|---|
| `config_4060.json` | RTX 4060 Laptop 8GB（WSL2/Win） | 24×10=240 | 4 | 4~5h | 主力训练机，长时间跑 |
| `config_t4.json` | Colab 免费 T4：16GB VRAM / 2 vCPU / ~12.7GB RAM | 64×4=240 | 1 | 2~3h | 免费 GPU，试水/加速一轮 |
| 自定义 | 任何机器 | 建议 240 | 按核数 | — | 复制一份 json 改数即可 |

## Colab T4 注意事项（实测口径：FP32 8.1 / FP16 Tensor 65 TFLOPS）

1. **无原生 BF16**：训练脚本用 FP16 amp；若上游改用 bf16，在 T4 上显式换回 fp16。
2. **CPU 是瓶颈不是显存**：2 核 → `num_workers=1`（0 也行），等效 batch 靠大 batch×低 accum 补齐，保证与 4060 档梯度噪声一致。
3. **RAM 仅 ~12.7GB**：数据集用 `_mini` 版即可；`fetch_data.sh` 后确认 jsonl 体量，超 3GB 换 mini。
4. **会话随时断**（最长 ~12h 且闲置会掉）：
   - 每 epoch 结束必落 checkpoint（脚本默认行为）
   - 断了重连后 `from_weight` 指向最新 checkpoint 续训，不要从头跑
   - **重要产物（checkpoint/GGUF/日志）跑完立刻拷 Google Drive 或下载**，会话回收即清空
5. **显存余量大**（26M 模型 16GB 卡）：不必省，把 batch 拉满是省时间的正道；但别顺手把 max_seq_len 也放大——那是 RAM/时长杀手。
6. Colab TPU v5e-1 档**不做**：仅 JAX/XLA 路线，PyTorch-CUDA 工程不通用，矩阵吞吐优势换不来一个能跑的 minimind。

## 决策树

```
有整段时间 + 本机空闲 → 4060（config_4060.json）
只能零碎时间 / 想先看曲线 → Colab T4（config_t4.json）
两者都在跑 → 互斥纪律：4060 训练期间不跑 Strata/推理占卡
```

## T4 实测回填（2026-12-18，hidden=768 / layers=8 / 63.91M 参数 / FP16 AMP）

**吞吐实测**（T4 14.56 GiB 可用显存，均无 OOM）：

| 阶段 | 采纳配置 | 峰值显存 | token/s | 说明 |
|---|---|---|---|---|
| pretrain (seq 340) | **48×5** | 8.38 GB | 23,900 | 64×1 显存 10.86GB 但吞吐反而略低——**饱和点在 48** |
| sft (seq 768) | **16×2** | 6.55 GB | 21,790 | 32×1 要 12.13GB 且更慢——**饱和点在 16** |
| lora | 16×1 | — | — | 全程 <1h，无压力 |

**真实耗时**（按 mini 数据集实测条数推算，原估算低估 2-3×）：

- pretrain 1 epoch ≈ **6.5-7.5h**（约 159.5 万条 × 340 ≈ 5.4 亿 token）
- sft 1 epoch ≈ **6-7h**（约 57.4 万条 × 768 ≈ 4.4 亿 token）
- pretrain+sft 合计 12.5-14.5h > 单会话可承受——**必须跨会话接力**

**接力纪律（免费 T4 硬前提）**：

1. Colab 预装依赖全过检测（transformers 5.x / torch 2.14 / numpy 2.4），**不跑 requirements.txt**
2. `--save-interval 500`（约 8 分钟一档）：比 250 折中——Drive 单文件写 700MB 的 resume.pth 太慢，250 频率会吃掉训练时间；断线最多返工 8 分钟。**Drive 上只保留最近 2 份 checkpoint**
3. **先挂 Drive，再软链 `checkpoints/` 和 `out/` 进去**——落盘直达 Drive，会话被回收不丢进度
4. 断线重连：`--from_resume 1` 从最新 checkpoint 接力；拉回 4060 也用同一份 checkpoint（跨机兼容）
5. **权重永不进 git**：resume.pth（含 AdamW 双优化器状态）单文件 >700MB，触发 GitHub 100MB 拦截。git 只存代码/配置/日志；权重只走 Drive 或本机
6. 单次会话控制在 ~2 小时内主动收工，避免撞动态回收后的冷却期；数据集下载用 HTTP Range 抽样先验体量，别耗 GPU 时间

