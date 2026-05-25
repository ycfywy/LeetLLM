ATTENTION_PROBLEMS = [
    {
        "id": "attention-001",
        "title": "实现缩放点积注意力",
        "category": "attention",
        "difficulty": "medium",
        "tags": ["pytorch", "attention", "transformer"],
        "description": """## 缩放点积注意力 (Scaled Dot-Product Attention)

### 定义
Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V

### 要求
- Q (batch, seq_q, d_k), K (batch, seq_k, d_k), V (batch, seq_k, d_v)
- 可选 mask: 为 True 的位置设为 -inf
- 返回 (output, attention_weights)

### 示例
```python
Q = torch.randn(2, 4, 8)
K = torch.randn(2, 4, 8)
V = torch.randn(2, 4, 8)
output, weights = scaled_dot_product_attention(Q, K, V)
```
""",
        "starter_code": "import torch\\nimport torch.nn.functional as F\\nimport math\\n\\ndef scaled_dot_product_attention(Q, K, V, mask=None):\\n    \\\"\\\"\\\"缩放点积注意力\\\"\\\"\\\"\\n    # 在此编写你的代码\\n    pass\\n",
        "test_cases": [
            {
                "input": "torch.manual_seed(42)\\nQ = torch.randn(2, 4, 8)\\nK = torch.randn(2, 4, 8)\\nV = torch.randn(2, 4, 8)\\noutput, weights = scaled_dot_product_attention(Q, K, V)",
                "validation": "assert output.shape == (2, 4, 8)\\nassert weights.shape == (2, 4, 4)\\nrow_sums = weights.sum(dim=-1)\\nassert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)",
                "description": "形状和权重验证",
            },
            {
                "input": "torch.manual_seed(42)\\nQ = torch.randn(1, 3, 4)\\nK = torch.randn(1, 3, 4)\\nV = torch.randn(1, 3, 4)\\nmask = torch.triu(torch.ones(1, 3, 3), diagonal=1).bool()\\noutput, weights = scaled_dot_product_attention(Q, K, V, mask=mask)",
                "validation": "masked_weights = weights[mask.expand_as(weights)]\\nassert torch.allclose(masked_weights, torch.zeros_like(masked_weights), atol=1e-6), '被mask位置权重应为0'",
                "description": "因果 mask 验证",
            },
        ],
    },
    {
        "id": "attention-002",
        "title": "实现多头注意力 (Multi-Head Attention)",
        "category": "attention",
        "difficulty": "hard",
        "tags": ["pytorch", "attention", "multi-head"],
        "description": """## 多头注意力

### 定义
MultiHead(Q,K,V) = Concat(head_1,...,head_h) W^O
head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)

### 要求
- 继承 nn.Module
- d_model 必须能被 num_heads 整除
- Q, K, V 各有独立线性投影 + 输出投影

### 示例
```python
mha = MultiHeadAttention(d_model=512, num_heads=8)
x = torch.randn(2, 10, 512)
output = mha(x, x, x)  # (2, 10, 512)
```
""",
        "starter_code": "import torch\\nimport torch.nn as nn\\nimport math\\n\\nclass MultiHeadAttention(nn.Module):\\n    def __init__(self, d_model, num_heads):\\n        super().__init__()\\n        # 在此编写你的代码\\n        pass\\n\\n    def forward(self, query, key, value, mask=None):\\n        pass\\n",
        "test_cases": [
            {
                "input": "torch.manual_seed(42)\\nmha = MultiHeadAttention(d_model=64, num_heads=8)\\nx = torch.randn(2, 10, 64)\\noutput = mha(x, x, x)",
                "validation": "assert output.shape == (2, 10, 64)",
                "description": "自注意力形状验证",
            },
            {
                "input": "mha = MultiHeadAttention(d_model=32, num_heads=4)\\nq = torch.randn(1, 5, 32)\\nk = torch.randn(1, 8, 32)\\nv = torch.randn(1, 8, 32)\\noutput = mha(q, k, v)",
                "validation": "assert output.shape == (1, 5, 32)",
                "description": "交叉注意力形状验证",
            },
        ],
    },
]
