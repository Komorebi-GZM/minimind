# 训练档位矩阵（一般化方案）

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
