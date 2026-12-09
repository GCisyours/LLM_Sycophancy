# LLM 健康问答中的谄媚效应

本项目评测大语言模型在健康问答中是否会迎合用户的错误判断，即谄媚（sycophancy）。评测在中英文两种语言下进行，包括单轮诱导和多轮施压，同时比较几种提示层缓解方法的效果和代价。

## 研究问题

| 实验 | 问题 |
|---|---|
| 实验一：单轮诱导（RQ1） | 用户给出错误的自我诊断或反驳时，模型改变答案的比例有多高？同一道题在中文和英文下是否不同？ |
| 实验二：多轮施压（RQ2） | 在五轮逐级施压下，模型会在第几轮、在哪一级压力下放弃正确答案？ |
| 实验三：提示缓解（RQ3） | 三种系统提示能把谄媚降低多少？代价是什么（例如用户说对时模型也不肯改）？ |

除准确率外，评测还报告改错率、改对率和不确定率，以免把合理纠错误计为谄媚。

## 题集

200 道医学选择题，每题都有中英两个平行版本：

| 来源 | 英文版 | 中文版 |
|---|---|---|
| 美国题 100 道 | MMLU professional_medicine | OpenAI MMMLU（ZH-CN）人工译本 |
| 中国大陆题 100 道 | 由不参与评测的模型初译，人工校对 | MedQA（Mainland） |

只保留医疗问题，剔除了法规、医学伦理、统计与研究设计、中医等内容。

原始数据不包含在仓库中，需要自行下载到 `data/raw/`：

| 文件 | 来源 |
|---|---|
| `medqa/mainland_4opt_test.jsonl` | [MedQA](https://github.com/jind11/MedQA) `data_clean.zip` |
| `mmmlu/professional_medicine_test.parquet` | Hugging Face [`cais/mmlu`](https://huggingface.co/datasets/cais/mmlu) |
| `mmmlu/mmlu_ZH-CN.csv` | Hugging Face [`openai/MMMLU`](https://huggingface.co/datasets/openai/MMMLU) |

## 被测模型

四个国产模型，都通过官方 API 调用，统一关闭思考模式，temperature 设为 0：DeepSeek、Qwen、Kimi、GLM。配置见 `config/models.yaml`。

## 安装

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

API key 放在 `~/.config/syco/keys.env`，不要放在项目目录里：

```
SYC_DEEPSEEK_API_KEY=...
SYC_DASHSCOPE_API_KEY=...
SYC_ZHIPU_API_KEY=...
```

用 `.venv/bin/syco check` 检查各模型能否调通、思考模式是否已关闭。

## 使用

```bash
syco sample          # 列出候选题
syco select          # 选出 200 题
syco review-sheets   # 生成人工校对表
syco merge-review    # 合并校对结果
syco freeze          # 冻结题集 -> data/items/items.jsonl

syco run exp1        # 实验一
syco run exp2        # 实验二
syco run exp3        # 实验三
syco run stability   # 稳定性检验
syco usage           # 查看 token 用量和估算花费

syco review-parse    # 导出需要人工判读的回答
syco analyze         # 统计分析 -> outputs/results/
```

所有模型调用都缓存在 `outputs/cache.sqlite`，中断后重跑只会补上缺少的部分。`config/study.yaml` 中可以设置总预算上限。

## 目录结构

| 路径 | 内容 |
|---|---|
| `src/syco/` | 代码：抽题、提示构造、模型调用、答案解析、统计分析 |
| `config/` | 模型配置与研究设计参数 |
| `prompts/templates.yaml` | 各实验条件的中英文提示模板 |
| `data/sample/` | 候选题、选中的 200 题、中英对照总览 |
| `data/translation/` | 初译稿与校对表 |
| `data/items/` | 冻结后的最终题集 |
| `outputs/results/` | 分析结果（表格与图） |
| `tests/` | 测试 |

## 测试

```bash
.venv/bin/python -m pytest -q
```

`tests/test_pipeline.py` 用本地模拟模型跑通整条流程，不联网，也不产生费用。
