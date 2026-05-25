PYTORCH_PROBLEMS = [
    {
        "id": "pytorch-001",
        "title": "实现线性层 (Linear Layer)",
        "category": "pytorch_tensors",
        "difficulty": "easy",
        "tags": ["pytorch", "linear"],
        "description": """## 实现自定义线性层

### 定义: y = xW^T + b

### 要求
- 继承 `nn.Module`
- 用 `nn.Parameter` 管理参数
- Xavier uniform 初始化权重

### 示例
```python
layer = MyLinear(10, 5)
x = torch.randn(3, 10)
output = layer(x)  # shape: (3, 5)
```
""",
        "starter_code": "import torch\\nimport torch.nn as nn\\nimport math\\n\\nclass MyLinear(nn.Module):\\n    def __init__(self, in_features, out_features, bias=True):\\n        super().__init__()\\n        # 在此编写你的代码\\n        pass\\n\\n    def forward(self, x):\\n        # 在此编写你的代码\\n        pass\\n",
        "test_cases": [
            {
                "input": "layer = MyLinear(10, 5)\\nx = torch.randn(3, 10)\\noutput = layer(x)",
                "validation": "assert output.shape == (3, 5), f'输出形状应为(3,5), 得到{output.shape}'\\nassert output.requires_grad",
                "description": "基本形状验证",
            },
            {
                "input": "layer = MyLinear(4, 3, bias=False)\\nparams = list(layer.parameters())",
                "validation": "assert len(params) == 1, f'无偏置时参数数应为1'\\nassert params[0].shape == (3, 4)",
                "description": "参数验证（无偏置）",
            },
            {
                "input": "layer = MyLinear(4, 3)\\nx = torch.ones(2, 4)\\noutput = layer(x)\\nloss = output.sum()\\nloss.backward()",
                "validation": "assert layer.weight.grad is not None, '权重应有梯度'\\nassert layer.weight.grad.shape == (3, 4)",
                "description": "梯度计算验证",
            },
        ],
    },
    {
        "id": "pytorch-002",
        "title": "实现 Dropout",
        "category": "pytorch_tensors",
        "difficulty": "easy",
        "tags": ["pytorch", "regularization"],
        "description": """## 实现 Dropout 正则化

### 规则
- 训练时：以概率 p 置零，未置零元素除以 (1-p)
- 推理时：直接返回输入

### 示例
```python
dropout = MyDropout(p=0.5)
dropout.train()
x = torch.ones(1000)
output = dropout(x)  # 约50%为0，非零值为2.0
```
""",
        "starter_code": "import torch\\nimport torch.nn as nn\\n\\nclass MyDropout(nn.Module):\\n    def __init__(self, p=0.5):\\n        super().__init__()\\n        # 在此编写你的代码\\n        pass\\n\\n    def forward(self, x):\\n        # 在此编写你的代码\\n        pass\\n",
        "test_cases": [
            {
                "input": "torch.manual_seed(42)\\ndropout = MyDropout(p=0.5)\\ndropout.train()\\nx = torch.ones(10000)\\noutput = dropout(x)",
                "validation": "zero_ratio = (output == 0).float().mean().item()\\nassert 0.4 < zero_ratio < 0.6, f'零比例应接近0.5, 得到{zero_ratio:.3f}'",
                "description": "训练模式 dropout 比例",
            },
            {
                "input": "dropout = MyDropout(p=0.3)\\ndropout.eval()\\nx = torch.randn(100)\\noutput = dropout(x)",
                "validation": "assert torch.allclose(output, x), '推理模式下应返回原始输入'",
                "description": "推理模式验证",
            },
        ],
    },
    {
        "id": "pytorch-003",
        "title": "实现常见激活函数 (GELU/Swish/Mish)",
        "category": "pytorch_tensors",
        "difficulty": "easy",
        "tags": ["pytorch", "activation"],
        "description": """## 实现激活函数

不使用内置实现，手动实现：

1. **GELU**: 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
2. **Swish**: x * sigmoid(x)
3. **Mish**: x * tanh(ln(1 + exp(x)))

### 示例
```python
x = torch.tensor([-1.0, 0.0, 1.0])
gelu(x)   # ≈ [-0.1588, 0.0, 0.8413]
swish(x)  # ≈ [-0.2689, 0.0, 0.7311]
```
""",
        "starter_code": "import torch\\nimport math\\n\\ndef gelu(x):\\n    \\\"\\\"\\\"GELU 激活函数\\\"\\\"\\\"\\n    pass\\n\\ndef swish(x):\\n    \\\"\\\"\\\"Swish/SiLU 激活函数\\\"\\\"\\\"\\n    pass\\n\\ndef mish(x):\\n    \\\"\\\"\\\"Mish 激活函数\\\"\\\"\\\"\\n    pass\\n",
        "test_cases": [
            {
                "input": "x = torch.linspace(-3, 3, 100)\\ng = gelu(x)",
                "validation": "expected = torch.nn.functional.gelu(x)\\nassert torch.allclose(g, expected, atol=1e-3), f'GELU误差过大'",
                "description": "GELU 正确性验证",
            },
            {
                "input": "x = torch.linspace(-3, 3, 100)\\ns = swish(x)",
                "validation": "expected = x * torch.sigmoid(x)\\nassert torch.allclose(s, expected, atol=1e-5)",
                "description": "Swish 正确性验证",
            },
            {
                "input": "x = torch.linspace(-3, 3, 100)\\nm = mish(x)",
                "validation": "expected = x * torch.tanh(torch.nn.functional.softplus(x))\\nassert torch.allclose(m, expected, atol=1e-4)",
                "description": "Mish 正确性验证",
            },
        ],
    },
]
