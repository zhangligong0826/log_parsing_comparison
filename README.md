# Drain / LogPPT / LILAC 日志解析对比项目

这个项目用 Python 演示三类日志解析思路：

- `Drain`: 基于前缀树和相似度规则的在线日志解析。
- `LogPPT`: 这里是规则模拟版，用 token 特征模拟预训练模型的序列标注过程。
- `LILAC`: 这里是规则模拟版，用缓存和 ICL 框架模拟 LLM 日志解析流程。

重要说明：当前项目适合学习算法框架、跑通评估流程和做教学演示；它不是原论文完整复现。

## 目录说明

```text
log_parsing_comparison/
  parsers/        三个解析器的实现
  evaluation/     GA、TA、F1 等评估指标
  datasets/       Loghub 下载、合成数据兜底、数据加载
  tests/          pytest 测试
  results/        评估输出，运行脚本后自动生成
  run_evaluation.py
```

## 安装依赖

建议先创建虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 运行测试

```bash
python -m pytest log_parsing_comparison/tests -q
```

如果看到类似 `15 passed`，说明基础功能是通的。

## 运行合成数据评估

```bash
python -m log_parsing_comparison.run_evaluation
```

它会生成：

- `log_parsing_comparison/results/evaluation_results.csv`
- `log_parsing_comparison/results/evaluation_results.json`
- `log_parsing_comparison/results/comparison_chart.png`

## 运行 Loghub / 本地数据冒烟评估

```bash
python -m log_parsing_comparison.run_evaluation --source loghub --num-logs 500
```

如果真实数据集中存在逐行 structured 标注，脚本会计算 GA/TA。
如果没有逐行标签，只会报告模板数量和速度，避免输出不可信的准确率。

## 给代码小白的阅读顺序

1. 先看 `log_parsing_comparison/run_evaluation.py`，理解项目怎么跑起来。
2. 再看 `log_parsing_comparison/parsers/base.py`，理解所有解析器共同的接口。
3. 再按顺序看 `drain.py`、`logppt.py`、`lilac.py`。
4. 最后看 `evaluation/metrics.py`，理解评估指标怎么计算。

## 常见问题

### 为什么 Drain 的 GA 有时很低？

现在 GA 是严格定义：只有解析出来的分组和真实分组完全一致，才算正确。
这样会同时惩罚“把一个真实模板拆成多个模板”和“把多个真实模板合并成一个模板”。

### 为什么 LogPPT / LILAC 不是真实模型？

真实 LogPPT 需要预训练模型，真实 LILAC 需要 LLM API。为了让项目离线可运行，
这里保留算法流程，但用规则模拟模型输出。后续可以在对应 parser 中接入真实模型。

### 下载失败怎么办？

`datasets/downloader.py` 会自动创建合成兜底数据，并写入 `_DATA_ORIGIN.txt` 标记。
看到 `synthetic-fallback` 就说明它不是原始 Loghub 数据。

