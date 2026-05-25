NN_PROBLEMS = [
    {
        "id": "nn-001",
        "title": "实现两层 MLP",
        "category": "neural_networks",
        "difficulty": "easy",
        "tags": ["pytorch", "mlp"],
        "description": """## 实现两层 MLP

### 结构
输入 → Linear(in, hidden) → ReLU → Linear(hidden, out)

### 示例
```python
mlp = TwoLayerMLP(784, 256, 10)
x = torch.randn(32, 784)
output = mlp(x)  # shape: (32, 10)
```
""",
        "starter_code": "import torch\\nimport torch.nn as nn\\n\\nclass TwoLayerMLP(nn.Module):\\n    def __init__(self, input_dim, hidden_dim, output_dim):\\n        super().__init__()\\n        # 在此编写你的代码\\n        pass\\n\\n    def forward(self, x):\\n        pass\\n",
        "test_cases": [
            {
                "input": "mlp = TwoLayerMLP(784, 256, 10)\\nx = torch.randn(32, 784)\\noutput = mlp(x)",
                "validation": "assert output.shape == (32, 10)",
                "description": "输出形状验证",
            },
            {
                "input": "mlp = TwoLayerMLP(4, 8, 2)\\nx = torch.randn(1, 4)\\noutput = mlp(x)\\nloss = output.sum()\\nloss.backward()",
                "validation": "params = list(mlp.parameters())\\nassert len(params) == 4, '应有4个参数'\\nfor p in params:\\n    assert p.grad is not None",
                "description": "参数和梯度验证",
            },
        ],
    },
    {
        "id": "nn-002",
        "title": "实现残差块 (Residual Block)",
        "category": "neural_networks",
        "difficulty": "medium",
        "tags": ["pytorch", "resnet"],
        "description": """## 实现 ResNet 残差块

### 结构
```
input → Conv3x3 → BN → ReLU → Conv3x3 → BN → (+) → ReLU → output
  |                                              ↑
  └──────── shortcut (1x1 conv if needed) ───────┘
```

### 要求
- 3x3卷积 padding=1 保持尺寸
- 通道数不同时 shortcut 用 1x1 卷积
""",
        "starter_code": "import torch\\nimport torch.nn as nn\\n\\nclass ResidualBlock(nn.Module):\\n    def __init__(self, in_channels, out_channels):\\n        super().__init__()\\n        # 在此编写你的代码\\n        pass\\n\\n    def forward(self, x):\\n        pass\\n",
        "test_cases": [
            {
                "input": "block = ResidualBlock(64, 64)\\nx = torch.randn(2, 64, 16, 16)\\noutput = block(x)",
                "validation": "assert output.shape == (2, 64, 16, 16)",
                "description": "同通道形状验证",
            },
            {
                "input": "block = ResidualBlock(32, 64)\\nx = torch.randn(2, 32, 16, 16)\\noutput = block(x)",
                "validation": "assert output.shape == (2, 64, 16, 16)",
                "description": "不同通道形状验证",
            },
            {
                "input": "block = ResidualBlock(64, 64)\\nx = torch.randn(1, 64, 8, 8, requires_grad=True)\\noutput = block(x)\\noutput.sum().backward()",
                "validation": "assert x.grad is not None, '梯度应能通过残差连接回传'",
                "description": "残差梯度验证",
            },
        ],
    },
    {
        "id": "nn-003",
        "title": "实现 GAN 生成器和判别器",
        "category": "neural_networks",
        "difficulty": "hard",
        "tags": ["pytorch", "gan"],
        "description": """## 实现 GAN 组件

### Generator
z (batch, latent_dim) → Linear→BN→ReLU → Linear→BN→ReLU → Linear→Tanh → (batch, data_dim)

### Discriminator
x (batch, data_dim) → Linear→LeakyReLU(0.2) → Linear→LeakyReLU(0.2) → Linear→Sigmoid → (batch, 1)

隐藏层维度均为 128。
""",
        "starter_code": "import torch\\nimport torch.nn as nn\\n\\nclass Generator(nn.Module):\\n    def __init__(self, latent_dim, data_dim):\\n        super().__init__()\\n        pass\\n    def forward(self, z):\\n        pass\\n\\nclass Discriminator(nn.Module):\\n    def __init__(self, data_dim):\\n        super().__init__()\\n        pass\\n    def forward(self, x):\\n        pass\\n",
        "test_cases": [
            {
                "input": "G = Generator(100, 784)\\nz = torch.randn(32, 100)\\nfake = G(z)",
                "validation": "assert fake.shape == (32, 784)\\nassert fake.min() >= -1.0 - 1e-5\\nassert fake.max() <= 1.0 + 1e-5",
                "description": "生成器输出验证",
            },
            {
                "input": "D = Discriminator(784)\\nx = torch.randn(32, 784)\\nscore = D(x)",
                "validation": "assert score.shape == (32, 1)\\nassert score.min() >= 0\\nassert score.max() <= 1",
                "description": "判别器输出验证",
            },
            {
                "input": "G = Generator(64, 100)\\nD = Discriminator(100)\\nz = torch.randn(16, 64)\\nfake = G(z)\\nscore = D(fake)\\nloss = -torch.log(score).mean()\\nloss.backward()",
                "validation": "g_grads = [p.grad for p in G.parameters() if p.grad is not None]\\nassert len(g_grads) > 0, '生成器应有梯度'",
                "description": "端到端梯度验证",
            },
        ],
    },
]
