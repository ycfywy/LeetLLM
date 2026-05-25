LLM_TRAINING_PROBLEMS = [
    {
        "id": "llm-train-001",
        "title": "实现 Causal LM / SFT Loss",
        "category": "llm_training",
        "difficulty": "medium",
        "tags": ["llm", "sft", "causal-lm", "loss"],
        "description": """## 实现 Causal LM / SFT Loss

Decoder-only LLM 训练时用当前位置 logits 预测下一个 token。

### 要求
实现 `causal_lm_loss(logits, labels, ignore_index=-100)`：
- logits shape `(batch, seq_len, vocab_size)`
- labels shape `(batch, seq_len)`
- 使用 `logits[:, :-1, :]` 预测 `labels[:, 1:]`
- 忽略 label 为 `ignore_index` 的位置
- 返回平均 cross entropy loss
""",
        "starter_code": "import torch\nimport torch.nn.functional as F\n\ndef causal_lm_loss(logits, labels, ignore_index=-100):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "torch.manual_seed(0)\nlogits = torch.randn(2, 5, 10)\nlabels = torch.randint(0, 10, (2, 5))\nloss = causal_lm_loss(logits, labels)", "validation": "expected = F.cross_entropy(logits[:, :-1, :].reshape(-1, 10), labels[:, 1:].reshape(-1))\nassert torch.allclose(loss, expected, atol=1e-6)", "description": "shift 后 CE 对齐"},
            {"input": "torch.manual_seed(1)\nlogits = torch.randn(1, 4, 6)\nlabels = torch.tensor([[1, 2, -100, 4]])\nloss = causal_lm_loss(logits, labels, ignore_index=-100)", "validation": "expected = F.cross_entropy(logits[:, :-1, :].reshape(-1, 6), labels[:, 1:].reshape(-1), ignore_index=-100)\nassert torch.allclose(loss, expected, atol=1e-6)", "description": "ignore_index 验证"},
        ],
    },
    {
        "id": "llm-train-002",
        "title": "实现 Padding Labels Mask",
        "category": "llm_training",
        "difficulty": "easy",
        "tags": ["llm", "padding", "ignore-index"],
        "description": """## 实现 Padding Labels Mask

SFT 训练时 padding token 不应参与 loss。

### 要求
实现 `mask_padding_labels(input_ids, pad_token_id, ignore_index=-100)`：
- 返回 labels 副本
- 所有等于 pad_token_id 的位置替换为 ignore_index
- 不应原地修改输入
""",
        "starter_code": "import torch\n\ndef mask_padding_labels(input_ids, pad_token_id, ignore_index=-100):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "ids = torch.tensor([[1,2,0,0],[3,4,5,0]])\nlabels = mask_padding_labels(ids, pad_token_id=0)", "validation": "expected = torch.tensor([[1,2,-100,-100],[3,4,5,-100]])\nassert torch.equal(labels, expected)\nassert torch.equal(ids, torch.tensor([[1,2,0,0],[3,4,5,0]])), '不应原地修改输入'", "description": "padding 替换验证"},
        ],
    },
    {
        "id": "llm-train-003",
        "title": "实现 QKV Projection",
        "category": "llm_architecture",
        "difficulty": "easy",
        "tags": ["llm", "attention", "qkv"],
        "description": """## 实现 QKV Projection

Self-Attention 中 Q/K/V 通常由同一个输入分别线性投影得到。

### 要求
实现 `QKVProjection`：
- 三个线性层：q_proj/k_proj/v_proj
- 输入 `(B, S, D)`，输出 `(q, k, v)`，形状都为 `(B, S, D)`
""",
        "starter_code": "import torch\nimport torch.nn as nn\n\nclass QKVProjection(nn.Module):\n    def __init__(self, dim):\n        super().__init__()\n        # 在此编写你的代码\n        pass\n\n    def forward(self, x):\n        pass\n",
        "test_cases": [
            {"input": "proj = QKVProjection(32)\nx = torch.randn(2, 5, 32)\nq, k, v = proj(x)", "validation": "assert q.shape == k.shape == v.shape == (2, 5, 32)\nassert len(list(proj.parameters())) == 6", "description": "Q/K/V 形状和参数"},
            {"input": "proj = QKVProjection(16)\nx = torch.randn(3, 4, 16, requires_grad=True)\nq,k,v = proj(x)\n(q+k+v).sum().backward()", "validation": "assert x.grad is not None\nassert all(p.grad is not None for p in proj.parameters())", "description": "梯度验证"},
        ],
    },
    {
        "id": "llm-train-004",
        "title": "实现 Attention 多头拆分与合并",
        "category": "llm_architecture",
        "difficulty": "medium",
        "tags": ["llm", "attention", "shape"],
        "description": """## 实现多头维度变换

MHA 需要在 `[B, S, D]` 和 `[B, H, S, Dh]` 之间转换。

### 要求
- `split_heads(x, num_heads)`：`(B,S,D)` -> `(B,H,S,D/H)`
- `merge_heads(x)`：`(B,H,S,Dh)` -> `(B,S,H*Dh)`
- 保持元素顺序正确
""",
        "starter_code": "import torch\n\ndef split_heads(x, num_heads):\n    # 在此编写你的代码\n    pass\n\ndef merge_heads(x):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "x = torch.randn(2, 5, 32)\ny = split_heads(x, 4)\nz = merge_heads(y)", "validation": "assert y.shape == (2, 4, 5, 8)\nassert z.shape == x.shape\nassert torch.allclose(z, x)", "description": "拆分合并可逆"},
            {"input": "x = torch.arange(1*2*4).reshape(1,2,4)\ny = split_heads(x, 2)", "validation": "expected = torch.tensor([[[[0,1],[4,5]], [[2,3],[6,7]]]])\nassert torch.equal(y, expected)", "description": "元素顺序验证"},
        ],
    },
    {
        "id": "llm-train-005",
        "title": "预计算 RoPE cos/sin Cache",
        "category": "llm_architecture",
        "difficulty": "medium",
        "tags": ["llm", "rope", "cache"],
        "description": """## 预计算 RoPE cos/sin Cache

RoPE 通常预先计算不同位置的 cos/sin，推理时直接查表。

### 要求
实现 `precompute_rope_cache(seq_len, dim, base=10000)`：
- dim 为偶数
- 返回 `(cos, sin)`，shape 都为 `(seq_len, dim // 2)`
- 位置 0: cos 全 1，sin 全 0
""",
        "starter_code": "import torch\n\ndef precompute_rope_cache(seq_len, dim, base=10000):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "cos, sin = precompute_rope_cache(4, 8)", "validation": "assert cos.shape == (4, 4) and sin.shape == (4, 4)\nassert torch.allclose(cos[0], torch.ones(4))\nassert torch.allclose(sin[0], torch.zeros(4))", "description": "shape 和位置0验证"},
            {"input": "cos, sin = precompute_rope_cache(16, 32)", "validation": "assert torch.allclose(cos * cos + sin * sin, torch.ones_like(cos), atol=1e-5)", "description": "三角恒等式验证"},
        ],
    },
    {
        "id": "llm-train-006",
        "title": "实现 Label Smoothing Loss",
        "category": "llm_training",
        "difficulty": "medium",
        "tags": ["training", "loss", "regularization"],
        "description": """## 实现 Label Smoothing Cross Entropy

Label smoothing 可缓解模型过度自信。

### 要求
实现 `label_smoothing_loss(logits, targets, smoothing)`：
- targets 为类别下标 `(N,)`
- 正确类别概率为 `1 - smoothing`
- 其余类别均分 `smoothing / (num_classes - 1)`
- 返回 batch 平均 loss
""",
        "starter_code": "import torch\nimport torch.nn.functional as F\n\ndef label_smoothing_loss(logits, targets, smoothing=0.1):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "logits = torch.tensor([[2.0, 0.0, -1.0]])\ntargets = torch.tensor([0])\nloss = label_smoothing_loss(logits, targets, smoothing=0.0)", "validation": "expected = F.cross_entropy(logits, targets)\nassert torch.allclose(loss, expected, atol=1e-6)", "description": "smoothing=0 等价 CE"},
            {"input": "torch.manual_seed(0)\nlogits = torch.randn(5, 4)\ntargets = torch.tensor([0,1,2,3,1])\nloss = label_smoothing_loss(logits, targets, 0.2)", "validation": "assert loss.item() > 0\nassert not torch.isnan(loss)", "description": "稳定性验证"},
        ],
    },
]
