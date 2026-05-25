GENERATION_TRAINING_PROBLEMS = [
    {
        "id": "gen-001",
        "title": "实现 Temperature Softmax",
        "category": "generation",
        "difficulty": "easy",
        "tags": ["llm", "generation", "temperature"],
        "description": """## 实现带温度的 Softmax

LLM 生成时常用 temperature 控制分布尖锐程度。

### 要求
实现 `temperature_softmax(logits, temperature)`：
- temperature 越小分布越尖锐
- temperature 必须大于 0
- 返回概率，最后一维和为 1
""",
        "starter_code": "import torch\nimport torch.nn.functional as F\n\ndef temperature_softmax(logits, temperature=1.0):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "logits = torch.tensor([[1.0, 2.0, 3.0]])\np = temperature_softmax(logits, 1.0)", "validation": "expected = F.softmax(logits, dim=-1)\nassert torch.allclose(p, expected, atol=1e-6)\nassert torch.allclose(p.sum(dim=-1), torch.ones(1))", "description": "temperature=1 等价 softmax"},
            {"input": "logits = torch.tensor([[1.0, 2.0, 3.0]])\np1 = temperature_softmax(logits, 1.0)\np2 = temperature_softmax(logits, 0.5)", "validation": "assert p2[0,2] > p1[0,2], '低温应让最大logit概率更大'", "description": "低温更尖锐"},
        ],
    },
    {
        "id": "gen-002",
        "title": "实现 Top-k Logits 过滤",
        "category": "generation",
        "difficulty": "easy",
        "tags": ["llm", "sampling", "top-k"],
        "description": """## 实现 Top-k 采样过滤

生成时只保留概率最高的 k 个 token，其余置为 -inf。

### 要求
实现 `top_k_filter(logits, k)`：
- logits shape `(..., vocab_size)`
- 只保留最后一维最大的 k 个值
- 其它位置为 `-inf`
""",
        "starter_code": "import torch\n\ndef top_k_filter(logits, k):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "logits = torch.tensor([[1.0, 5.0, 2.0, 4.0]])\nout = top_k_filter(logits, 2)", "validation": "assert torch.isneginf(out[0,0]) and torch.isneginf(out[0,2])\nassert out[0,1] == 5.0 and out[0,3] == 4.0", "description": "保留 top2"},
            {"input": "logits = torch.randn(3, 10)\nout = top_k_filter(logits, 3)", "validation": "assert torch.isfinite(out).sum(dim=-1).tolist() == [3,3,3]", "description": "批量 top-k"},
        ],
    },
    {
        "id": "gen-003",
        "title": "实现 Top-p / Nucleus 过滤",
        "category": "generation",
        "difficulty": "medium",
        "tags": ["llm", "sampling", "top-p"],
        "description": """## 实现 Top-p 采样过滤

Top-p 保留累计概率刚超过 p 的最小 token 集合。

### 要求
实现 `top_p_filter(logits, p)`：
- 对 logits softmax 后排序
- 保留累计概率 <= p 的 token，并额外保留第一个超过 p 的 token
- 其它 logits 置为 -inf
""",
        "starter_code": "import torch\nimport torch.nn.functional as F\n\ndef top_p_filter(logits, p=0.9):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]])\nout = top_p_filter(logits, 0.8)", "validation": "kept = torch.isfinite(out).sum().item()\nassert kept >= 1 and kept < 4\nassert out[0,0] == logits[0,0]", "description": "nucleus 过滤基本验证"},
            {"input": "logits = torch.tensor([[10.0, 0.0, 0.0]])\nout = top_p_filter(logits, 0.5)", "validation": "assert torch.isfinite(out).sum().item() == 1\nassert out[0,0] == 10.0", "description": "极端分布只保留最大 token"},
        ],
    },
    {
        "id": "gen-004",
        "title": "实现 Repetition Penalty",
        "category": "generation",
        "difficulty": "medium",
        "tags": ["llm", "decoding", "penalty"],
        "description": """## 实现重复惩罚

生成文本时可对已经出现过的 token 降低 logits。

### 要求
实现 `apply_repetition_penalty(logits, generated_ids, penalty)`：
- logits shape `(vocab_size,)`
- generated_ids 是已生成 token id 列表或 Tensor
- 若 logit > 0，则除以 penalty；若 logit < 0，则乘以 penalty
""",
        "starter_code": "import torch\n\ndef apply_repetition_penalty(logits, generated_ids, penalty=1.2):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "logits = torch.tensor([2.0, -1.0, 0.5, 3.0])\nout = apply_repetition_penalty(logits, torch.tensor([0,1,1]), 2.0)", "validation": "assert out[0] == 1.0\nassert out[1] == -2.0\nassert out[2] == 0.5\nassert out[3] == 3.0\nassert torch.equal(logits, torch.tensor([2.0, -1.0, 0.5, 3.0])), '不应原地修改输入'", "description": "正负 logits 惩罚"},
        ],
    },
    {
        "id": "train-001",
        "title": "实现 LoRA Linear",
        "category": "alignment_training",
        "difficulty": "hard",
        "tags": ["llm", "lora", "finetune"],
        "description": """## 实现 LoRA Linear

LoRA 用低秩矩阵增量适配冻结的线性层。

### 公式
output = x @ W^T + (alpha / r) * x @ A^T @ B^T

### 要求
- `weight` 冻结，不需要梯度
- A shape `(r, in_features)`，B shape `(out_features, r)`
- B 初始为 0，因此初始输出应等于 base linear
""",
        "starter_code": "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\nclass LoRALinear(nn.Module):\n    def __init__(self, in_features, out_features, r=4, alpha=1.0, bias=False):\n        super().__init__()\n        # 在此编写你的代码\n        pass\n\n    def forward(self, x):\n        pass\n",
        "test_cases": [
            {"input": "layer = LoRALinear(8, 4, r=2, alpha=2.0)\nx = torch.randn(3, 8)\ny = layer(x)", "validation": "assert y.shape == (3, 4)\nassert layer.weight.requires_grad is False\ntrainable = [n for n,p in layer.named_parameters() if p.requires_grad]\nassert any('lora' in n.lower() or n in ['A','B','lora_A','lora_B'] for n in trainable)", "description": "形状和冻结验证"},
            {"input": "layer = LoRALinear(5, 3, r=2, alpha=1.0)\nx = torch.randn(2,5)\ny = layer(x)\nbase = F.linear(x, layer.weight, getattr(layer, 'bias', None))", "validation": "assert torch.allclose(y, base, atol=1e-5), 'B初始为0时应等于base输出'", "description": "初始等价 base linear"},
        ],
    },
    {
        "id": "train-002",
        "title": "实现梯度裁剪",
        "category": "alignment_training",
        "difficulty": "medium",
        "tags": ["training", "gradient", "stability"],
        "description": """## 实现全局范数梯度裁剪

大模型训练常用 gradient clipping 防止梯度爆炸。

### 要求
实现 `clip_grad_norm_(parameters, max_norm, eps=1e-6)`：
- 原地缩放所有参数的 grad
- 返回裁剪前的总范数
- 总范数小于 max_norm 时不缩放
""",
        "starter_code": "import torch\n\ndef clip_grad_norm_(parameters, max_norm, eps=1e-6):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "p1 = torch.nn.Parameter(torch.zeros(3))\np2 = torch.nn.Parameter(torch.zeros(4))\np1.grad = torch.ones(3) * 3\np2.grad = torch.ones(4) * 4\ntotal = clip_grad_norm_([p1, p2], max_norm=5.0)", "validation": "assert abs(total.item() - 10.0) < 1e-5\nnew_norm = torch.sqrt((p1.grad**2).sum() + (p2.grad**2).sum())\nassert abs(new_norm.item() - 5.0) < 1e-4", "description": "裁剪到指定范数"},
        ],
    },
]
