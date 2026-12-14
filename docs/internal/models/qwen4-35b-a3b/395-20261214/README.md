# Radeon 8060S 上 Qwen4 的解码预取与性能瓶颈

2026 年 12 月 14 日，Gufo Turbo 预取当前解码实际读取的权重后，单流纯解码提高 15.4%，达到 84.52 token/s。MTP 提高 9.1%，仍低于目标。Prefill 变化小于 0.3%。Turbo 的数值校验仍有失败，不能据此批准默认启用。

| 指标（token/s） | 基线 | 修改后 | 目标 | 修改后距目标 |
| --- | ---: | ---: | ---: | ---: |
| 纯解码 tg128 | 73.23 | 84.52 | 80 | +4.52 |
| HTTP MTP 解码 | 109.48 | 119.48 | 130 | −10.52 |
| Prefill pp2048 | 3695.74 | 3685.82 | 4500 | −814.18 |

## 对照条件与逐轮记录

AMD Ryzen AI Max+ 395，Radeon 8060S gfx1151，128 GB 统一内存，Linux x86-64 7.0.0-44，TheRock ROCm 7.14.1，CMake 3.28.3，Rust 1.100.1。使用同一份 unsloth Qwen4-35B-A3B UD-Q4_K_M 双分片，32.77 GiB，MTP 读取相同第一分片。仅构建 Qwen4 扩展。

- [基线 a0d32c36](https://github.com/BaiYingInfra/learn-gufo/commit/a0d32c36145b61a2259f3b4b2fa249db766b8401) 和 [修改版 d245bb89](https://github.com/BaiYingInfra/learn-gufo/commit/d245bb89d09702da67c42707baea6023a540f77f) 使用相同 release 配置。表内均启用 `GUFO_DENSE_Q4K=1`，不挂分析器，不计模型加载时间。
- 每次重启进程，按修改版、基线、基线、修改版顺序测试。CLI 各 4 次取均值。HTTP 使用单会话 32768 上下文、约 518 token 合成输入、贪心生成 512 token。每次第 1 轮预热，第 2、3 轮取均值，最后两组等权。结果只覆盖这套工作负载。
- 实际采纳计数在所有配对中相同。热态分别为 281/406 和 299/424。所有 CLI 输出 token 哈希及同轮 HTTP 输出文本哈希一致。CLI 记录省略生成文本，JSONL 的 content 和 reasoning 字段保存 SHA-256。

| 顺序 | CLI | pp2048 | tg128 | HTTP | MTP 热态两轮 |
| --- | --- | ---: | ---: | --- | --- |
| 1 | [修改](fix-141254.txt) | 3688.98 | 84.44 | [记录](fix-141254.jsonl) | 117.10 / 121.60 |
| 2 | [基线](base-141334.txt) | 3693.87 | 73.57 | [记录](base-141334.jsonl) | 107.18 / 112.12 |
| 3 | [基线](base-141416.txt) | 3697.61 | 72.89 | [记录](base-141416.jsonl) | 106.94 / 111.68 |
| 4 | [修改](fix-141458.txt) | 3682.65 | 84.59 | [记录](fix-141458.jsonl) | 117.41 / 121.81 |

## 推理阶段的耗时

[硬件微基准](peak.txt)的连续读为 237.03 GB/s，FP16 WMMA 为 55.29 TFLOPS。它们用于比较同机上限，未直接测量模型每个算子的 DRAM 流量。

[基线分阶段跟踪](kernels.txt)先剔除加载、暖机或前缀，再对 GPU 内核区间取并集算忙碌率。每段首行是阶段、发射数、跨度 ms、忙碌 ms、忙碌率百分比。后续各行为内核、次数、累计 ms、占跨度百分比。多流重叠会让分项总和超过 100%。rocprofv3 下 Gufo 自动关闭解码跨流重叠，跟踪不能代替正常运行的计时。

| 范围 | GPU 忙碌率 | 主要开销 |
| --- | ---: | --- |
| pp2048 第二遍 | 98.27% | 稠密 GEMM 45.61%，专家 gate/up 17.01%，W8A8 12.26%，专家 down 10.23% |
| 纯解码 32 token | 89.29% | 专家矩阵向量乘 26.59%，稠密 Q4_K 25.35%，层间混合 16.54% |
| HTTP MTP 128 token | 89.37% | 分组专家 gate/up 与 down 共 34.27%，稠密 Q4_K 17.78%，层间混合 12.40% |

纯解码每个 token 约 487 次内核发射。普通运行的后台流仍预取原始权重，Turbo 随后读取另一块压缩缓冲区。两路预取现在共享地址和长度计算，每 256 个权重对应 144 字节，向下对齐到 16 字节，避免照搬原始尺寸。关闭重叠测得 81.66，保留重叠但关闭后台预取测得 83.43，改读压缩权重测得 84.78，同轮原版 73.90 token/s。

Prefill 需要将 2048 token 耗时从约 556 ms 降至 455 ms。即使消除全部 GPU 空隙也填不平差距。MTP 要从每个输出 token 8.37 ms 降至 7.69 ms，后续首先检查分组专家的有效行数、重复读取和每个验证批次的开销。

## 实验取舍

[独立对照记录](experiments.txt)中，未保留以下变体。

- 将 HC 混合内核的 96 个工作组改成 64 / 128，纯解码分别为 70.36 / 73.40。SSM 投影改用 LDS 或缩小 K 分块后，Prefill 分别为 3710.20 / 3662.27，未显示稳定收益。两组均分别更改仅走纯解码和仅走 Prefill 的路径。
- 增加 HC 预读深度、调整 SSM 行分组并让双行专家计算重用片段的组合测得 73.01 / 3714.41。HTTP 输出哈希发生变化，且有并行编译干扰，不能归因到单个算子，整组撤回。
- 专家 gate/up 的 LDS 编译器屏障从每个 token tile 一次改为每两个一次，pp2048 六轮均值 3679.78，对照 3687.57。同一实验二进制将单会话 MTP 置信度门槛从 0.75 调高到 0.85，热态 114.64 / 115.20，且输出变动，未保留。
- 关闭 Turbo 的单组对照中，纯解码 63.53 → 63.75，Prefill 3685.95 → 3678.16，哈希一致。默认配置没有观察到明显提速。

## 复测

在两个提交的仓库根分别执行。先提供 TheRock ROCm 的 PATH、LD_LIBRARY_PATH、ROCM_PATH 与系统依赖，MODEL 指向第一分片。各版本单独使用构建目录，GPU 测试串行执行。

```bash
cmake --preset release -B build/release -DGUFO_EXTENSIONS=qwen4_35b_a3b \
  -DGUFO_ENABLE_NPU=OFF -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
  -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build/release --target gufo -j 20
export GUFO_DENSE_Q4K=1
bin=build/release/gufo
"$bin" bench -m "$MODEL" --speculative off -p 2048 -n 128 -r 4 --verbose
python3 "$EVIDENCE/bench_mtp.py" "$bin" "$MODEL"
"$bin" bench -m "$MODEL" --speculative off --validate-prefill 1024 -p 2048 -n 0
python3 tests/functional/run.py --output <新目录> --baseline <基线报告目录> \
  --sampling-preset provider --suite structured -- "$bin" serve --sessions 1 llm \
  --model "$MODEL" --context 32768 --speculative mtp --mtp-model "$MODEL"
```

EVIDENCE 指向本文所在目录的绝对路径。使用[复测脚本](bench_mtp.py)复核修改版，得到[热态 116.86 / 121.59 及相同哈希](replay.jsonl)。[模型分片校验值](model-sha256.txt)可用于确认权重。

基线用 `tools/bench/build.sh gfx1151_peak` 构建独立微基准。用 `python3 tools/prof/prof.py run -o pp --` 和 `-o ar` 分别跟踪单次 `bench -p 2048 -n 0` 与 `bench -p 0 -n 32`，均关闭投机。HTTP 用 `rocprofv3 --kernel-trace -d http -o prof --` 包装服务端可执行文件，传入复测脚本并加 `--rounds 2 --tokens 128`。用 [profile_summary.py](profile_summary.py) 读取三份数据库的共同父目录。原始数据库本机留存，见[校验值](trace-sha256.txt)。额外的 mtp 目录是合成 CLI 负载，未计入 HTTP 数据。

## 数值与功能验证

`--validate-prefill 1024` 比较同一前缀逐 token 和批量执行的末位 logits。要求所有值有限，参考首选排名不大于 3，RMSE 不高于 1.12，余弦不低于 0.979，最大绝对误差不高于 5。以下测试的参考首选均排第一。

| 配置 | RMSE | 余弦 | 最大误差 | 判定 |
| --- | ---: | ---: | ---: | --- |
| 默认，两个版本 | 0.361948 | 0.996032 | 2.97740 | 通过 |
| Turbo，两个版本 | 0.968989 | 0.973114 | 6.15288 | 未通过 |
| 修改版默认，关闭输出筛选 | 0.385376 | 0.996502 | 2.04454 | 通过 |
| 修改版 Turbo，关闭输出筛选 | 1.038380 | 0.976540 | 5.45692 | 未通过 |

Turbo 只把 Q8_0/BF16 稠密权重重新量化为 Q4_K 用于逐 token 解码，批量 Prefill 保留原始权重。两条路径的差异在修改前已存在。关闭输出筛选（`GUFO_DISABLE_OUTPUT_SKETCH=1`）仍未消除偏差；单独关闭一组影子权重也仍失败：

| 关闭的影子（修改版 Turbo） | RMSE | 余弦 | 最大误差 | 判定 |
| --- | ---: | ---: | ---: | --- |
| 注意力 attn_qkv/attn_out | 0.908895 | 0.973013 | 5.61585 | 未通过 |
| 混合器 hc_attn/hc_ffn | 0.960418 | 0.970777 | 6.01462 | 未通过 |
| 共享专家 shexp_gate/up/down | 0.967467 | 0.974110 | 5.49639 | 未通过 |

偏差不集中在单一组权重，而是多组 Q8_0/BF16→Q4_K 重量化损失的叠加。隔离变体通过删除 `device_model.cpp` 中对应 `shadow()` 调用后重新构建。建议对数值一致性有要求的任务继续使用默认模式。

结构化输出套件（`tests/functional/run.py --suite structured`，Turbo 开启、MTP 单会话）在基线/修改版各 4 轮交替运行中功能全部通过，草稿计数均为 787/523。计时按每请求 5% 与 10 ms 判定：首个并发请求约 160 ms 的排队和启动耗时膨胀在未改动的基线自对照中同样出现，修改版独有的小项波动未在后续轮次复现，两版均有个别一次性小项超差。计时保持 inconclusive，没有可归因于修改的回归。原始报告本机留存，见[校验值](functional-sha256.txt)。

CPU 属性测试 `qwen4exp.weight_source` 检查两种权重类型、不同尺寸、影子权重有无、解码路径及边界上限共 1120 组组合，另测空权重。要求选择正确的缓冲区，按 16 字节读取且不越过实际分配或预算。
