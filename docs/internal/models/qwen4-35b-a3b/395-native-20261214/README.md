# 8060S 上保留 Qwen4 原始权重的解码复测

2026 年 12 月 14 日，移除 Turbo 的 Q8_0/BF16 到 Q4_K 二次量化及其环境变量入口。保留 GGUF 原有量化、输出筛选和 MTP 策略。普通解码提高约 1.3%，三项目标均未达到。

| 单流 token/s | 旧版默认 | 新版 | 目标 |
| --- | ---: | ---: | ---: |
| tg128 | 63.35 | 64.14 | 80 |
| HTTP MTP | 96.19 | 96.28 | 130 |
| pp2048 | 3668.15 | 3664.27 | 4500 |

同一台 Linux x86-64 Ryzen AI Max+ 395、Radeon 8060S、ROCm 7.14.1，使用[双分片 UD-Q4_K_M](../395-20261214/model-sha256.txt)。基线 fix 为 6a565fe8 的默认路径，新版 tuned 为 5bb8b1f2。按新版、旧版、旧版、新版顺序重启，CLI 每组 4 次，HTTP 每组单会话 32K，518 token 输入，生成 512 token，去掉首轮后取均值。预填充和 MTP 未见稳定提速。

## 瓶颈与改动

[旧版纯解码跟踪](ar.txt)按最后 32 次输出划分，用 [profile.py](profile.py) 统计。Q8 稠密矩阵向量乘占时间跨度的 34.9%，专家计算占 20.2%，HC 混合占 16.1%。分析器影响并发，吞吐采用未挂分析器的结果。

[预取扫描](sweep.txt)每行配置依次为工作组数、下一投影、混合器和输出投影预取量（KiB）。8 组偏慢，48 和 64 组没有超过 32 组。最终只对隐藏宽度 2048、HC 秩 256 的解码调整工作组数，保持预取字节数和累加顺序不变。预填充跳过此路径。

## 回归与复测

新旧 1024 token 校验的 RMSE 均为 0.361948，余弦 0.996032，最大误差 2.9774，首选 token 排名为 1。16 次 tg128 输出哈希一致。HTTP 同轮输出、推理字段哈希、提议和接受数均一致。

普通解码和 MTP 各 8 题，新旧逐字一致。每种模式严格通过 3 题（排序、JSON、15123 token 检索）。算术、SQL、逻辑有额外文字，Python 推演截断，排除字母 a 的题遗漏过滤 pear。两版都未通过整套严格判分。

在 Gufo 根目录设 B 为本目录、M 为第一分片、G 为对应版本可执行文件。旧版测试前清除 GUFO_DENSE_Q4K。新版另带旧开关值 1 做 1024 token 校验。

```bash
unset GUFO_DENSE_Q4K
"$G" bench -m "$M" --speculative off -p 2048 -n 128 -r 4 --verbose
"$G" bench -m "$M" --speculative off --validate-prefill 1024 -p 2048 -n 128 -r 2 --verbose
python3 "$B/bench_mtp.py" "$G" "$M"
for mode in off mtp; do
  python3 "$B/check_native.py" "$G" "$M" --mode "$mode" --reference "$B/fix-$mode.jsonl"
done
python3 "$B/compare.py"
```

check_native.py 对答案与格式严格判分，任一错误即返回非零。compare.py 独立检查归档的输出一致性。短测无法证明所有任务能力等价。本次未验收分发包。
