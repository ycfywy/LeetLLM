# LeetLLM - AI 版 LeetCode

LeetLLM 是一个面向 **AI / LLM / 多模态 / 强化学习算法手撕题** 的个人练习平台。整体体验参考 LeetCode：题库列表、题目详情、左侧题面、右侧 Python 编辑器、运行测试、通过记录。

当前题库已扩展到 **400+ 道**，并保证每个主要主题至少 20 道题。

## 功能特性

- **题库页**：按分类、难度筛选题目，展示通过状态。
- **答题页**：左侧题目描述，右侧 Monaco Editor 编写 Python 代码。
- **在线运行**：后端用 Python 子进程运行测试用例，支持 `numpy`、`torch`、`torch.nn`、`torch.nn.functional`。
- **个人进度**：通过的题目会记录在本地 `backend/data/progress.json`。
- **内置大题库**：覆盖 LLM 架构、MoE、RLHF、GRPO、DAPO、GSPO、RAG、多模态、量化部署等方向。

## 快速启动

### 1. 安装后端依赖

```bash
cd backend
pip install -r requirements.txt
```

### 2. 启动后端

```bash
cd backend
python3 main.py
```

后端默认运行在：

```text
http://localhost:8000
```

### 3. 安装前端依赖

```bash
cd frontend
npm install
```

### 4. 启动前端

```bash
cd frontend
npm run dev
```

前端默认运行在：

```text
http://localhost:5173
```

## 项目结构

```text
leetllm/
├── README.md
├── backend/
│   ├── main.py                         # FastAPI 入口
│   ├── requirements.txt                 # Python 依赖
│   ├── routers/
│   │   ├── problems.py                  # 题目列表、题目详情、分类 API
│   │   ├── runner.py                    # 代码运行与测试用例校验
│   │   └── progress.py                  # 个人通过记录 API
│   ├── problem_bank/
│   │   ├── __init__.py
│   │   ├── problems.py                  # 汇总所有题目
│   │   ├── numpy_problems.py            # NumPy 基础题
│   │   ├── pytorch_problems.py          # PyTorch 张量题
│   │   ├── nn_problems.py               # 神经网络组件题
│   │   ├── attention_problems.py        # Attention 题
│   │   ├── loss_problems.py             # 损失函数题
│   │   ├── transformer_problems.py      # Transformer 组件题
│   │   ├── misc_problems.py             # 指标、DataLoader、基础 RL/NLP 等
│   │   ├── llm_problems.py              # LLM 架构与高效推理题
│   │   ├── moe_problems.py              # MoE 路由、负载均衡、专家聚合题
│   │   ├── generation_training_problems.py # 生成采样、LoRA、梯度裁剪题
│   │   ├── multimodal_problems.py       # ViT、CLIP、多模态融合题
│   │   ├── llm_training_problems.py     # SFT / Causal LM / QKV / RoPE Cache 题
│   │   ├── rlhf_problems.py             # DPO、PPO、GAE、GRPO 基础题
│   │   ├── rlhf_advanced_problems.py    # PPO/GRPO/DAPO/GSPO 扩展题
│   │   ├── rag_quant_problems.py        # RAG、BM25、MMR、量化题
│   │   └── expansion_problems.py        # 批量扩展题库，保证每主题 >= 20 题
│   └── data/
│       └── progress.json                # 自动生成，记录个人做题进度
└── frontend/
    ├── package.json
    ├── vite.config.js
    ├── index.html
    └── src/
        ├── main.jsx                     # React 入口
        ├── App.jsx                      # 路由入口
        ├── api.js                       # 前端 API 封装
        ├── index.css                    # LeetCode 风格样式
        └── pages/
            ├── ProblemList.jsx          # 题库列表页
            └── ProblemDetail.jsx        # 题目详情 / 编辑器 / 测试结果页
```

## 技术栈

- **前端**：React + Vite + Monaco Editor + React Markdown
- **后端**：FastAPI + Pydantic + Uvicorn
- **代码执行**：Python 子进程 + 临时文件 + 超时控制
- **AI 依赖**：NumPy、PyTorch
- **题库形式**：Python dict/list 静态题库
- **进度记录**：本地 JSON 文件

## 题目分类

当前前端支持这些分类：

- `numpy_basics`：NumPy 基础
- `pytorch_tensors`：PyTorch 张量
- `neural_networks`：神经网络
- `attention`：注意力机制
- `loss_functions`：损失函数
- `transformer`：Transformer
- `optimizers`：优化器
- `metrics`：评估指标
- `data_processing`：数据预处理
- `reinforcement_learning`：强化学习
- `nlp`：NLP
- `llm_architecture`：LLM 架构
- `efficient_inference`：高效推理
- `moe`：MoE
- `generation`：生成采样
- `alignment_training`：训练微调
- `multimodal`：多模态
- `llm_training`：LLM 训练
- `rlhf_alignment`：RLHF 对齐
- `rag`：RAG 检索
- `quantization`：量化部署

## 重点新增内容

### LLM 架构

包含：

- `RMSNorm`
- `SwiGLU`
- `RoPE`
- `Causal Mask`
- `ALiBi`
- `QKV Projection`
- `Attention 维度拆分与合并`
- `RoPE cos/sin cache`

### 高效推理

包含：

- `KV Cache`
- `GQA / MQA repeat_kv`
- `cache 拼接`
- `prefill / decode` 相关基础操作

### MoE

包含：

- `Top-k Router`
- `Load Balancing Loss`
- `Expert Capacity Mask`
- `MoE Forward Dispatch / Combine`

### 生成采样

包含：

- `Temperature Softmax`
- `Top-k Filtering`
- `Top-p / Nucleus Sampling`
- `Repetition Penalty`

### RLHF / 强化学习

包含：

- `DPO Loss`
- `PPO Clipped Loss`
- `PPO Value Loss`
- `Entropy Bonus`
- `GAE`
- `GRPO Group Advantage`
- `GRPO Token-Level Policy Loss`
- `GRPO KL Estimator`
- `Dr.GRPO 长度无偏归一化`
- `DAPO Token-Level Loss`
- `DAPO Dynamic Sampling`
- `DAPO Asymmetric Clipping`
- `GSPO Sequence Ratio`
- `GSPO Sequence-Level Loss`
- `Q-Learning`
- `SARSA`
- `REINFORCE`
- `N-step Return`

### 多模态

包含：

- `ViT Patchify`
- `Patch Embedding`
- `CLIP Contrastive Loss`
- `Cross Attention Fusion`
- `图文检索 Recall@K`

### RAG / 量化

包含：

- `Cosine Top-k Retrieval`
- `BM25`
- `MMR Rerank`
- `Int8 Quantization`
- `Per-Channel Weight Quantization`

## API 简介

### 获取题目列表

```http
GET /api/problems/
```

可选参数：

```text
category=<category>
difficulty=<easy|medium|hard>
```

### 获取题目详情

```http
GET /api/problems/{problem_id}
```

### 获取分类

```http
GET /api/problems/categories
```

### 运行代码

```http
POST /api/run/
```

请求体：

```json
{
  "problem_id": "llm-002",
  "code": "import torch\n..."
}
```

### 获取个人进度

```http
GET /api/progress/
```

### 标记通过

```http
POST /api/progress/solve
```

请求体：

```json
{
  "problem_id": "llm-002"
}
```

## 如何新增题目

题目都放在 `backend/problem_bank/` 下。推荐按主题新增到对应文件，例如：

- LLM 架构题：`llm_problems.py`
- RLHF 题：`rlhf_problems.py` 或 `rlhf_advanced_problems.py`
- 多模态题：`multimodal_problems.py`
- RAG / 量化题：`rag_quant_problems.py`

一个题目的基本结构如下：

```python
{
    "id": "llm-xxx",
    "title": "实现某个模块",
    "category": "llm_architecture",
    "difficulty": "medium",
    "tags": ["llm", "torch"],
    "description": """## 题目描述

说明要实现什么、输入输出是什么。
""",
    "starter_code": """import torch

def your_function(x):
    pass
""",
    "test_cases": [
        {
            "input": """x = torch.randn(2, 3)
result = your_function(x)
""",
            "validation": """assert result.shape == x.shape
""",
            "description": "基本形状验证",
        },
    ],
}
```

新增后需要在 `backend/problem_bank/problems.py` 里导入并追加到 `PROBLEMS`。

## 如何运行校验

### 后端题库导入检查

```bash
cd backend
python3 -c "from problem_bank import PROBLEMS; print(len(PROBLEMS))"
```

### 后端语法检查

```bash
cd backend
python3 -m py_compile problem_bank/*.py routers/*.py
```

### 前端构建检查

```bash
cd frontend
npm run build
```

## 代码运行机制

用户提交的代码会在后端 `runner.py` 中被拼接为临时 Python 文件：

1. 注入基础依赖：`numpy`、`torch`、`torch.nn`、`torch.nn.functional`
2. 插入用户代码
3. 插入测试输入
4. 执行验证逻辑
5. 返回每个测试用例是否通过

每个测试用例最多运行 30 秒，超时会返回失败。

> 注意：当前是个人本地使用版本，代码执行没有做强沙箱隔离，不建议开放公网给不可信用户使用。

## 进度记录

通过记录保存在：

```text
backend/data/progress.json
```

格式类似：

```json
{
  "solved": {
    "llm-002": {
      "solved_at": "2026-05-25T15:00:00",
      "attempts": 1
    }
  }
}
```

## 常用开发命令

```bash
# 启动后端
cd backend && python3 main.py

# 启动前端
cd frontend && npm run dev

# 构建前端
cd frontend && npm run build

# 查看题目总数
cd backend && python3 -c "from problem_bank import PROBLEMS; print(len(PROBLEMS))"
```
