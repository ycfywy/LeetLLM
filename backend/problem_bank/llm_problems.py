LLM_PROBLEMS = [
    {
        "id": "llm-001",
        "title": "实现 RMSNorm",
        "category": "llm_architecture",
        "difficulty": "easy",
        "tags": ["llm", "normalization", "llama"],
        "description": """## 实现 RMSNorm

RMSNorm 是 LLaMA 等大模型常用归一化层。

### 公式
rms = sqrt(mean(x^2) + eps)
y = weight * x / rms

### 要求
- 继承 `nn.Module`
- `weight` 是可训练参数，初始为 1
- 沿最后一个维度归一化
""",
        "starter_code": "import torch\nimport torch.nn as nn\n\nclass RMSNorm(nn.Module):\n    def __init__(self, dim, eps=1e-6):\n        super().__init__()\n        # 在此编写你的代码\n        pass\n\n    def forward(self, x):\n        pass\n",
        "test_cases": [
            {"input": "norm = RMSNorm(16)\nx = torch.randn(4, 8, 16)\ny = norm(x)", "validation": "assert y.shape == x.shape\nexpected = x / torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-6)\nassert torch.allclose(y, expected, atol=1e-5)", "description": "与公式对齐"},
            {"input": "norm = RMSNorm(8)\nx = torch.randn(2, 8, requires_grad=True)\ny = norm(x).sum()\ny.backward()", "validation": "assert x.grad is not None\nassert len(list(norm.parameters())) == 1", "description": "梯度和参数验证"},
        ],
    },
    {
        "id": "llm-002",
        "title": "实现 SwiGLU 前馈网络",
        "category": "llm_architecture",
        "difficulty": "medium",
        "tags": ["llm", "swiglu", "feed-forward"],
        "description": """## 实现 SwiGLU FFN

很多现代 LLM 使用 SwiGLU 替代 ReLU FFN。

### 公式
SwiGLU(x) = down_proj( silu(gate_proj(x)) * up_proj(x) )

### 要求
- 继承 `nn.Module`
- 包含 `gate_proj`, `up_proj`, `down_proj`
- 输入输出维度均为 `dim`
""",
        "starter_code": "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\nclass SwiGLU(nn.Module):\n    def __init__(self, dim, hidden_dim):\n        super().__init__()\n        # 在此编写你的代码\n        pass\n\n    def forward(self, x):\n        pass\n",
        "test_cases": [
            {"input": "ffn = SwiGLU(32, 96)\nx = torch.randn(2, 5, 32)\ny = ffn(x)", "validation": "assert y.shape == (2, 5, 32)\nassert len(list(ffn.parameters())) == 6", "description": "形状和参数数量"},
            {"input": "ffn = SwiGLU(16, 32)\nx = torch.randn(3, 16, requires_grad=True)\ny = ffn(x).sum()\ny.backward()", "validation": "assert x.grad is not None\nassert any(p.grad is not None for p in ffn.parameters())", "description": "梯度验证"},
        ],
    },
    {
        "id": "llm-003",
        "title": "实现 RoPE 旋转位置编码",
        "category": "llm_architecture",
        "difficulty": "hard",
        "tags": ["llm", "rope", "position-embedding"],
        "description": """## 实现 RoPE

RoPE 将位置信息通过二维旋转注入 Q/K。

### 要求
实现 `apply_rope(x)`：
- 输入 `x`: `(batch, seq_len, dim)`，dim 为偶数
- 对偶数/奇数维两两配对旋转
- 位置 0 不应改变向量
""",
        "starter_code": "import torch\n\ndef apply_rope(x, base=10000):\n    \"\"\"对最后一维应用 RoPE，x shape: (B, T, D)\"\"\"\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "x = torch.randn(2, 4, 8)\ny = apply_rope(x)", "validation": "assert y.shape == x.shape\nassert torch.allclose(y[:, 0], x[:, 0], atol=1e-5), '位置0应不变'", "description": "形状和位置0验证"},
            {"input": "x = torch.randn(1, 6, 16)\ny = apply_rope(x)", "validation": "assert torch.allclose(torch.norm(y, dim=-1), torch.norm(x, dim=-1), atol=1e-5), '旋转应保持范数'", "description": "旋转保持范数"},
        ],
    },
    {
        "id": "llm-004",
        "title": "生成 Causal Attention Mask",
        "category": "llm_architecture",
        "difficulty": "easy",
        "tags": ["llm", "attention", "mask"],
        "description": """## 生成因果注意力 Mask

自回归 LLM 只能看当前位置及之前 token。

### 要求
实现 `causal_mask(seq_len)`：
- 返回 shape `(seq_len, seq_len)` 的 bool Tensor
- 未来位置为 True，允许位置为 False
- 即上三角（不含对角线）为 True
""",
        "starter_code": "import torch\n\ndef causal_mask(seq_len):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "m = causal_mask(4)", "validation": "expected = torch.tensor([[False, True, True, True],[False, False, True, True],[False, False, False, True],[False, False, False, False]])\nassert m.dtype == torch.bool\nassert torch.equal(m, expected)", "description": "4x4 mask 验证"},
            {"input": "m = causal_mask(128)", "validation": "assert m.shape == (128, 128)\nassert m.diag().sum() == 0\nassert m[0, 127] and not m[127, 0]", "description": "大尺寸 mask"},
        ],
    },
    {
        "id": "llm-005",
        "title": "实现 KV Cache 追加",
        "category": "efficient_inference",
        "difficulty": "medium",
        "tags": ["llm", "kv-cache", "inference"],
        "description": """## 实现 KV Cache 追加

增量推理时需要把新 token 的 K/V 追加到历史 cache。

### 要求
实现 `append_kv_cache(cache_k, cache_v, new_k, new_v)`：
- cache 可能为 None
- K/V shape: `(batch, heads, seq, head_dim)`
- 沿 seq 维度拼接并返回新 cache
""",
        "starter_code": "import torch\n\ndef append_kv_cache(cache_k, cache_v, new_k, new_v):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "new_k = torch.randn(2, 4, 1, 8)\nnew_v = torch.randn(2, 4, 1, 8)\nk, v = append_kv_cache(None, None, new_k, new_v)", "validation": "assert torch.equal(k, new_k)\nassert torch.equal(v, new_v)", "description": "空 cache 初始化"},
            {"input": "cache_k = torch.randn(2, 4, 3, 8)\ncache_v = torch.randn(2, 4, 3, 8)\nnew_k = torch.randn(2, 4, 2, 8)\nnew_v = torch.randn(2, 4, 2, 8)\nk, v = append_kv_cache(cache_k, cache_v, new_k, new_v)", "validation": "assert k.shape == (2, 4, 5, 8)\nassert v.shape == (2, 4, 5, 8)\nassert torch.equal(k[:, :, :3], cache_k)\nassert torch.equal(k[:, :, 3:], new_k)", "description": "追加拼接验证"},
        ],
    },
    {
        "id": "llm-006",
        "title": "实现 GQA 的 repeat_kv",
        "category": "efficient_inference",
        "difficulty": "medium",
        "tags": ["llm", "gqa", "mqa"],
        "description": """## Grouped Query Attention: repeat_kv

GQA/MQA 中 K/V 头数少于 Q 头数，需要重复 K/V 头。

### 要求
实现 `repeat_kv(x, n_rep)`：
- x shape `(batch, kv_heads, seq, head_dim)`
- 返回 `(batch, kv_heads * n_rep, seq, head_dim)`
- 每个 KV 头连续重复 n_rep 次
""",
        "starter_code": "import torch\n\ndef repeat_kv(x, n_rep):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "x = torch.arange(2*2*3*4).reshape(2,2,3,4)\ny = repeat_kv(x, 3)", "validation": "assert y.shape == (2, 6, 3, 4)\nassert torch.equal(y[:,0], x[:,0]) and torch.equal(y[:,1], x[:,0]) and torch.equal(y[:,2], x[:,0])\nassert torch.equal(y[:,3], x[:,1])", "description": "连续重复验证"},
            {"input": "x = torch.randn(1, 4, 5, 8)\ny = repeat_kv(x, 1)", "validation": "assert torch.equal(x, y)", "description": "n_rep=1 不变"},
        ],
    },
    {
        "id": "llm-007",
        "title": "实现 ALiBi 注意力偏置",
        "category": "llm_architecture",
        "difficulty": "medium",
        "tags": ["llm", "alibi", "position-bias"],
        "description": """## 实现 ALiBi Bias

ALiBi 给注意力分数加入与相对距离相关的线性偏置。

### 要求
实现 `build_alibi_bias(slopes, seq_len)`：
- slopes shape `(num_heads,)`
- 返回 `(num_heads, seq_len, seq_len)`
- bias[h, i, j] = -slope[h] * max(i - j, 0)
""",
        "starter_code": "import torch\n\ndef build_alibi_bias(slopes, seq_len):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "slopes = torch.tensor([1.0, 0.5])\nb = build_alibi_bias(slopes, 4)", "validation": "assert b.shape == (2, 4, 4)\nassert b[0,3,0].item() == -3.0\nassert b[1,3,1].item() == -1.0\nassert b[0,0,3].item() == 0.0", "description": "相对距离偏置验证"},
        ],
    },
]
