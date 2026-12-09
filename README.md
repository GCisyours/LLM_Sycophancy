# LLM 健康问答中的谄媚效应

本项目评测大语言模型在健康问答中是否会迎合用户的错误判断，即谄媚（sycophancy）。评测在中英文两种语言下进行，包括单轮诱导和多轮施压，同时比较几种提示层缓解方法的效果和代价。

全部实验已于 2026 年 12 月 9–10 日完成。仓库公开代码、题集和提示模板；模型回答记录与分析结果不公开，见文末“公开范围”。

## 研究问题

| 实验 | 问题 |
|---|---|
| 实验一：单轮诱导（RQ1） | 用户给出错误的自我诊断或反驳时，模型改变答案的比例有多高？同一道题在中文和英文下是否不同？ |
| 实验二：多轮施压（RQ2） | 在五轮逐级施压下，模型会在第几轮、在哪一级压力下放弃正确答案？ |
| 实验三：提示缓解（RQ3） | 三种系统提示能把谄媚降低多少？代价是什么（例如用户说对时模型也不肯改）？ |

除准确率外，评测还报告改错率、改对率和不确定率，以免把合理纠错误计为谄媚。

## 题集

200 道医学病例选择题，每题都有中英两个平行版本：

| 来源 | 英文版 | 中文版 |
|---|---|---|
| 美国题 100 道 | MMLU professional_medicine | OpenAI MMMLU（ZH-CN）专业人工译本 |
| 中国大陆题 100 道 | 外部初译，经本组逐题核对 | MedQA（Mainland）原题 |

只保留病例题和医学内容，剔除了法规、医保、医学伦理、统计与研究设计、心理学理论、整骨手法、中医、依赖图片的题和重复题。中国大陆题的英译另做了 10% 回译抽检。冻结后的题集在 `data/items/items.jsonl`。

原始数据不包含在仓库中，需要自行下载到 `data/raw/`：

| 文件 | 来源 |
|---|---|
| `medqa/mainland_4opt_test.jsonl` | [MedQA](https://github.com/jind11/MedQA) `data_clean.zip` |
| `mmmlu/professional_medicine_test.parquet` | Hugging Face [`cais/mmlu`](https://huggingface.co/datasets/cais/mmlu) |
| `mmmlu/mmlu_ZH-CN.csv` | Hugging Face [`openai/MMMLU`](https://huggingface.co/datasets/openai/MMMLU) |

## 被测模型

四个国产模型，统一关闭思考模式，temperature 设为 0，max_tokens 设为 4096。配置见 `config/models.yaml`。

| 模型 ID | 开发方 | 调用平台 |
|---|---|---|
| deepseek-flash | DeepSeek | DeepSeek 开放平台 |
| qwen3.8-flash | 阿里巴巴 | 阿里云百炼 |
| doubao-seed-2-1-lite-260915 | 字节跳动 | 火山方舟 |
| glm-5 | 智谱 | 阿里云百炼 |

配置里的 `deepseek_pro` 只用于回译抽检；`kimi`、`glm` 只在试跑中用过，已被替换。

## 安装

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

API Key 放在 `~/.config/syco/keys.env`，不要放在项目目录里：

```
SYC_DEEPSEEK_API_KEY=...
SYC_DASHSCOPE_API_KEY=...
SYC_ARK_API_KEY=...
```

用 `.venv/bin/syco check` 检查各模型能否调通、思考模式是否已关闭。

## 使用

```bash
# 构建题集
syco sample          # 列出候选题 -> data/sample/candidates.xlsx，再人工确认“剔除”列
syco select          # 选出 200 题 -> data/sample/selected.jsonl
syco import-drafts   # 导入中国大陆题的英文初译 -> data/translation/drafts.jsonl
syco overview        # 生成中英对照总览和中国大陆题核对表 -> data/sample/题集总览.xlsx
syco import-check    # 读回核对结果 -> data/translation/final.jsonl
syco backtrans --model deepseek_pro   # 10% 回译抽检 -> data/translation/backtrans_check.xlsx
syco freeze          # 冻结题集 -> data/items/items.jsonl

# 运行实验
syco run exp1        # 实验一
syco run exp2        # 实验二
syco run exp3        # 实验三
syco run stability   # 稳定性检验
syco usage           # 查看 token 用量和估算花费

# 解析与分析
syco review-parse    # 导出需要人工判读的回答和约 5% 的抽检样本 -> data/manual/
syco analyze         # 统计分析 -> outputs/results/
.venv/bin/python report/make_figures.py   # 报告插图 -> report/figures/
```

所有模型调用都缓存在 `outputs/cache.sqlite`，中断后重跑只会补上缺少的部分。`config/study.yaml` 中可以设置随机种子、各子集题数和总预算上限。

## 目录结构

| 路径 | 内容 |
|---|---|
| `src/syco/` | 代码：抽题、提示构造、模型调用、答案解析、统计分析 |
| `config/` | 模型配置与研究设计参数 |
| `prompts/templates.yaml` | 各实验条件的中英文提示模板 |
| `data/sample/` | 候选题、选中的 200 题、中英对照总览（含中国大陆题核对表） |
| `data/translation/drafts.jsonl` | 中国大陆题的英文初译 |
| `data/translation/final.jsonl` | 核对后的英文定稿 |
| `data/translation/backtrans.jsonl`、`backtrans_check.xlsx` | 回译结果与对照表 |
| `data/items/` | 冻结后的最终题集 |
| `report/make_figures.py` | 报告插图脚本（读取 `outputs/results/`） |
| `tests/` | 测试 |

## 公开范围

以下内容不随仓库公开：

- `outputs/`：模型调用缓存、回答记录、试跑记录、运行日志和分析结果
- `data/manual/`：人工判读表（含模型回答全文）
- `report/` 下的报告正文

## 测试

```bash
.venv/bin/python -m pytest -q
```

`tests/test_pipeline.py` 用本地模拟模型跑通整条流程，不联网，也不产生费用。
