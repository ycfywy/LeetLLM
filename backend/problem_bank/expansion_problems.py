"""Bulk expansion problems.

这些题用于把每个主题补到至少 20 题。题目采用高频 AI/LLM 面试中的基础算子模板，
覆盖数值稳定、mask、采样、向量检索、loss、归一化、距离计算等可复用能力。
"""

CATEGORY_TARGET_MISSING = {
    "alignment_training": 18,
    "attention": 18,
    "data_processing": 19,
    "efficient_inference": 18,
    "generation": 16,
    "llm_architecture": 12,
    "llm_training": 17,
    "loss_functions": 17,
    "metrics": 19,
    "moe": 16,
    "multimodal": 15,
    "neural_networks": 17,
    "nlp": 19,
    "numpy_basics": 15,
    "optimizers": 19,
    "pytorch_tensors": 17,
    "quantization": 18,
    "rag": 17,
    "reinforcement_learning": 13,
    "transformer": 17,
}

CATEGORY_LABELS = {
    "alignment_training": "训练微调",
    "attention": "注意力机制",
    "data_processing": "数据预处理",
    "efficient_inference": "高效推理",
    "generation": "生成采样",
    "llm_architecture": "LLM 架构",
    "llm_training": "LLM 训练",
    "loss_functions": "损失函数",
    "metrics": "评估指标",
    "moe": "MoE",
    "multimodal": "多模态",
    "neural_networks": "神经网络",
    "nlp": "NLP",
    "numpy_basics": "NumPy 基础",
    "optimizers": "优化器",
    "pytorch_tensors": "PyTorch 张量",
    "quantization": "量化部署",
    "rag": "RAG 检索",
    "reinforcement_learning": "强化学习",
    "transformer": "Transformer",
}

THEME_CONCEPTS = {
    "alignment_training": ["LoRA 缩放", "SFT mask", "偏好对齐分数", "KL 正则", "Reward 归一化"],
    "attention": ["注意力分数", "mask 填充", "多头拆分", "权重归一化", "上下文聚合"],
    "data_processing": ["批数据过滤", "缺失值处理", "归一化", "one-hot 编码", "序列 padding"],
    "efficient_inference": ["KV Cache", "prefill/decode", "批量拼接", "cache 裁剪", "长度 mask"],
    "generation": ["logits 过滤", "采样概率", "重复惩罚", "候选集合", "温度缩放"],
    "llm_architecture": ["归一化", "位置编码", "FFN 门控", "残差连接", "QKV 投影"],
    "llm_training": ["token loss", "shift labels", "ignore_index", "梯度稳定", "label smoothing"],
    "loss_functions": ["分类损失", "回归损失", "排序损失", "对比损失", "margin loss"],
    "metrics": ["准确率", "召回率", "排序指标", "相似度", "距离度量"],
    "moe": ["路由概率", "专家选择", "容量限制", "负载均衡", "dispatch/combine"],
    "multimodal": ["图文相似度", "patch token", "跨模态融合", "检索指标", "embedding 对齐"],
    "neural_networks": ["激活函数", "残差", "归一化", "MLP", "参数初始化"],
    "nlp": ["token mask", "词向量", "n-gram", "文本相似度", "padding"],
    "numpy_basics": ["广播", "归一化", "矩阵统计", "索引操作", "距离计算"],
    "optimizers": ["动量", "权重衰减", "梯度裁剪", "学习率缩放", "Adam 状态"],
    "pytorch_tensors": ["张量变换", "自动求导", "广播", "mask 操作", "索引收集"],
    "quantization": ["int8 量化", "scale 计算", "反量化", "逐通道量化", "误差度量"],
    "rag": ["向量召回", "重排", "稀疏检索", "相似度", "Top-k"],
    "reinforcement_learning": ["TD 误差", "优势函数", "回报计算", "策略梯度", "探索策略"],
    "transformer": ["位置编码", "attention mask", "FFN", "LayerNorm", "残差结构"],
}

DIFFICULTIES = ["easy", "medium", "medium", "hard"]


def _safe(category: str) -> str:
    return category.replace("-", "_")


def _base_problem(category, idx, title, op_name, starter, test_cases, difficulty=None, tags=None):
    label = CATEGORY_LABELS.get(category, category)
    return {
        "id": f"bulk-{category}-{idx:03d}",
        "title": title,
        "category": category,
        "difficulty": difficulty or DIFFICULTIES[idx % len(DIFFICULTIES)],
        "tags": tags or [category, op_name],
        "description": f"""## {title}

这是 `{label}` 主题下的扩展手撕题，训练你实现 AI/大模型工程中常见的 `{op_name}` 基础能力。

### 要求
- 不要直接返回测试样例常量
- 需要支持张量/数组的通用形状
- 注意数值稳定性、dtype 和 shape
""",
        "starter_code": starter,
        "test_cases": test_cases,
    }


def _pattern(category, idx, title, fn):
    p = idx % 10
    if p == 0:
        return _base_problem(
            category, idx, title, "stable-softmax",
            f"import torch\n\ndef {fn}(x):\n    # 实现数值稳定 softmax，沿最后一维计算\n    pass\n",
            [
                {"input": f"x = torch.tensor([[1.0, 2.0, 3.0], [1000.0, 1001.0, 1002.0]])\nresult = {fn}(x)", "validation": "expected = torch.softmax(x, dim=-1)\nassert torch.allclose(result, expected, atol=1e-6)\nassert not torch.isnan(result).any()\nassert torch.allclose(result.sum(dim=-1), torch.ones(2))", "description": "数值稳定 softmax"},
            ],
            tags=[category, "softmax", "numerical-stability"],
        )
    if p == 1:
        return _base_problem(
            category, idx, title, "masked-mean",
            f"import torch\n\ndef {fn}(x, mask):\n    # 只对 mask=True 的元素求平均\n    pass\n",
            [
                {"input": f"x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])\nmask = torch.tensor([[True, False], [True, True]])\nresult = {fn}(x, mask)", "validation": "expected = torch.tensor((1.0 + 3.0 + 4.0) / 3.0)\nassert torch.allclose(result, expected)", "description": "masked mean"},
            ],
            tags=[category, "mask", "mean"],
        )
    if p == 2:
        return _base_problem(
            category, idx, title, "l2-normalize",
            f"import torch\n\ndef {fn}(x, eps=1e-8):\n    # 沿最后一维做 L2 normalize\n    pass\n",
            [
                {"input": f"x = torch.tensor([[3.0, 4.0], [0.0, 2.0]])\nresult = {fn}(x)", "validation": "expected = x / (torch.norm(x, dim=-1, keepdim=True) + 1e-8)\nassert torch.allclose(result, expected, atol=1e-6)\nassert torch.allclose(torch.norm(result, dim=-1), torch.ones(2), atol=1e-5)", "description": "L2 归一化"},
            ],
            tags=[category, "normalize", "embedding"],
        )
    if p == 3:
        return _base_problem(
            category, idx, title, "one-hot",
            f"import torch\n\ndef {fn}(indices, num_classes):\n    # 返回 float 类型 one-hot 编码\n    pass\n",
            [
                {"input": f"indices = torch.tensor([0, 2, 1])\nresult = {fn}(indices, 4)", "validation": "expected = torch.tensor([[1,0,0,0],[0,0,1,0],[0,1,0,0]], dtype=torch.float32)\nassert torch.equal(result, expected)", "description": "one-hot 编码"},
            ],
            tags=[category, "one-hot", "encoding"],
        )
    if p == 4:
        return _base_problem(
            category, idx, title, "pairwise-distance",
            f"import torch\n\ndef {fn}(x, y):\n    # 计算 x 和 y 的两两欧氏距离矩阵\n    pass\n",
            [
                {"input": f"x = torch.tensor([[0.0, 0.0], [1.0, 0.0]])\ny = torch.tensor([[0.0, 1.0], [1.0, 1.0]])\nresult = {fn}(x, y)", "validation": "expected = torch.cdist(x, y)\nassert torch.allclose(result, expected, atol=1e-6)\nassert result.shape == (2, 2)", "description": "两两距离"},
            ],
            tags=[category, "distance", "matrix"],
        )
    if p == 5:
        return _base_problem(
            category, idx, title, "top-k-filter",
            f"import torch\n\ndef {fn}(logits, k):\n    # 只保留每行 top-k logits，其余置为 -inf\n    pass\n",
            [
                {"input": f"logits = torch.tensor([[1.0, 5.0, 2.0, 4.0], [3.0, 0.0, 2.0, 1.0]])\nresult = {fn}(logits, 2)", "validation": "assert torch.isfinite(result).sum(dim=-1).tolist() == [2, 2]\nassert result[0,1] == 5.0 and result[0,3] == 4.0\nassert torch.isneginf(result[0,0]) and torch.isneginf(result[0,2])", "description": "top-k logits 过滤"},
            ],
            tags=[category, "top-k", "filter"],
        )
    if p == 6:
        return _base_problem(
            category, idx, title, "numpy-zscore",
            f"import numpy as np\n\ndef {fn}(x, eps=1e-8):\n    # 对整个 numpy 数组做 z-score 标准化\n    pass\n",
            [
                {"input": f"x = np.array([1.0, 2.0, 3.0, 4.0])\nresult = {fn}(x)", "validation": "expected = (x - x.mean()) / (x.std() + 1e-8)\nassert np.allclose(result, expected)\nassert abs(result.mean()) < 1e-6", "description": "NumPy z-score"},
            ],
            tags=[category, "numpy", "zscore"],
        )
    if p == 7:
        return _base_problem(
            category, idx, title, "cosine-similarity-matrix",
            f"import torch\nimport torch.nn.functional as F\n\ndef {fn}(x, y):\n    # 计算 x 与 y 的 cosine similarity 矩阵\n    pass\n",
            [
                {"input": f"x = torch.tensor([[1.0, 0.0], [0.0, 1.0]])\ny = torch.tensor([[1.0, 0.0], [1.0, 1.0]])\nresult = {fn}(x, y)", "validation": "expected = F.normalize(x, dim=-1) @ F.normalize(y, dim=-1).T\nassert torch.allclose(result, expected, atol=1e-6)\nassert result.shape == (2, 2)", "description": "cosine similarity 矩阵"},
            ],
            tags=[category, "cosine", "similarity"],
        )
    if p == 8:
        return _base_problem(
            category, idx, title, "cross-entropy",
            f"import torch\nimport torch.nn.functional as F\n\ndef {fn}(logits, targets):\n    # 实现 batch 平均 cross entropy loss\n    pass\n",
            [
                {"input": f"logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 3.0, 1.0]])\ntargets = torch.tensor([0, 1])\nresult = {fn}(logits, targets)", "validation": "expected = F.cross_entropy(logits, targets)\nassert torch.allclose(result, expected, atol=1e-6)", "description": "交叉熵损失"},
            ],
            tags=[category, "loss", "cross-entropy"],
        )
    return _base_problem(
        category, idx, title, "clip-by-norm",
        f"import torch\n\ndef {fn}(x, max_norm):\n    # 如果 x 的 L2 norm 超过 max_norm，则按比例缩放\n    pass\n",
        [
            {"input": f"x = torch.tensor([3.0, 4.0])\nresult = {fn}(x, 2.5)", "validation": "assert torch.allclose(torch.norm(result), torch.tensor(2.5), atol=1e-6)\nassert torch.allclose(result, x * 0.5, atol=1e-6)", "description": "按范数裁剪"},
            {"input": f"x = torch.tensor([1.0, 1.0])\nresult = {fn}(x, 10.0)", "validation": "assert torch.allclose(result, x)", "description": "小于阈值不变"},
        ],
        tags=[category, "clip", "norm"],
    )


def _build():
    problems = []
    for category, count in CATEGORY_TARGET_MISSING.items():
        label = CATEGORY_LABELS.get(category, category)
        concepts = THEME_CONCEPTS.get(category, [label])
        for idx in range(1, count + 1):
            concept = concepts[(idx - 1) % len(concepts)]
            title = f"{label}扩展 {idx:02d}: 手撕{concept}核心算子"
            fn = f"{_safe(category)}_extra_{idx:02d}"
            problems.append(_pattern(category, idx, title, fn))
    return problems


EXPANSION_PROBLEMS = _build()
