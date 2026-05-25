TRANSFORMER_PROBLEMS = [
    {
        "id": "transformer-001",
        "title": "实现位置编码 (Positional Encoding)",
        "category": "transformer",
        "difficulty": "medium",
        "tags": ["pytorch", "transformer"],
        "description": """## 正弦余弦位置编码

### 定义
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

### 要求
- 继承 nn.Module
- 使用 register_buffer（不可训练）
- forward: 将位置编码加到输入上

### 示例
```python
pe = PositionalEncoding(d_model=512, max_len=100)
x = torch.zeros(1, 10, 512)
output = pe(x)  # 纯位置编码
```
""",
        "starter_code": "import torch\\nimport torch.nn as nn\\nimport math\\n\\nclass PositionalEncoding(nn.Module):\\n    def __init__(self, d_model, max_len=5000):\\n        super().__init__()\\n        # 在此编写你的代码\\n        pass\\n\\n    def forward(self, x):\\n        pass\\n",
        "test_cases": [
            {
                "input": "pe = PositionalEncoding(d_model=64, max_len=100)\\nx = torch.zeros(2, 10, 64)\\noutput = pe(x)",
                "validation": "assert output.shape == (2, 10, 64)\\nassert output.abs().max() <= 1.0 + 1e-5, '值应在[-1,1]'",
                "description": "形状和范围验证",
            },
            {
                "input": "pe = PositionalEncoding(d_model=64, max_len=100)\\nx = torch.zeros(1, 20, 64)\\noutput = pe(x)",
                "validation": "pos0 = output[0, 0, :]\\npos1 = output[0, 1, :]\\nassert not torch.allclose(pos0, pos1), '不同位置编码应不同'",
                "description": "位置区分性验证",
            },
            {
                "input": "pe = PositionalEncoding(d_model=64, max_len=100)\\ntrainable = sum(p.numel() for p in pe.parameters())",
                "validation": "assert trainable == 0, '位置编码不应有可训练参数'",
                "description": "非可训练验证",
            },
        ],
    },
    {
        "id": "transformer-002",
        "title": "实现 Layer Normalization",
        "category": "transformer",
        "difficulty": "medium",
        "tags": ["pytorch", "normalization"],
        "description": """## Layer Normalization

### 定义
LN(x) = gamma * (x - mean) / sqrt(var + eps) + beta

沿最后一个维度计算均值和方差。

### 要求
- 可学习的 gamma 和 beta
- 每个样本独立归一化

### 示例
```python
ln = MyLayerNorm(64)
x = torch.randn(2, 10, 64)
output = ln(x)  # 每个 (10,64) 中最后维度归一化
```
""",
        "starter_code": "import torch\\nimport torch.nn as nn\\n\\nclass MyLayerNorm(nn.Module):\\n    def __init__(self, normalized_shape, eps=1e-5):\\n        super().__init__()\\n        # 在此编写你的代码\\n        pass\\n\\n    def forward(self, x):\\n        pass\\n",
        "test_cases": [
            {
                "input": "ln = MyLayerNorm(64)\\nx = torch.randn(2, 10, 64)\\noutput = ln(x)",
                "validation": "assert output.shape == (2, 10, 64)\\nmean = output.mean(dim=-1)\\nassert torch.allclose(mean, torch.zeros_like(mean), atol=1e-4)",
                "description": "归一化效果验证",
            },
            {
                "input": "ln = MyLayerNorm(32)\\nx = torch.randn(4, 32, requires_grad=True)\\noutput = ln(x)\\noutput.sum().backward()",
                "validation": "assert x.grad is not None\\nparams = list(ln.parameters())\\nassert len(params) == 2, '应有2个参数'",
                "description": "梯度和参数验证",
            },
        ],
    },
    {
        "id": "transformer-003",
        "title": "实现 Feed-Forward Network",
        "category": "transformer",
        "difficulty": "easy",
        "tags": ["pytorch", "transformer", "ffn"],
        "description": """## Transformer FFN

### 结构
FFN(x) = Linear(GELU(Linear(x)))

即: x → Linear(d_model, d_ff) → GELU → Linear(d_ff, d_model)

### 要求
- 继承 nn.Module
- d_ff 通常为 4 * d_model

### 示例
```python
ffn = FeedForward(d_model=512, d_ff=2048)
x = torch.randn(2, 10, 512)
output = ffn(x)  # (2, 10, 512)
```
""",
        "starter_code": "import torch\\nimport torch.nn as nn\\n\\nclass FeedForward(nn.Module):\\n    def __init__(self, d_model, d_ff=None):\\n        super().__init__()\\n        if d_ff is None:\\n            d_ff = 4 * d_model\\n        # 在此编写你的代码\\n        pass\\n\\n    def forward(self, x):\\n        pass\\n",
        "test_cases": [
            {
                "input": "ffn = FeedForward(d_model=64, d_ff=256)\\nx = torch.randn(2, 10, 64)\\noutput = ffn(x)",
                "validation": "assert output.shape == (2, 10, 64)",
                "description": "输出形状验证",
            },
            {
                "input": "ffn = FeedForward(d_model=32)\\nx = torch.randn(1, 5, 32)\\noutput = ffn(x)\\noutput.sum().backward()",
                "validation": "params = list(ffn.parameters())\\nassert any(p.grad is not None for p in params)",
                "description": "梯度流验证",
            },
        ],
    },
]
