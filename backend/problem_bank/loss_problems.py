LOSS_PROBLEMS = [
    {
        "id": "loss-001",
        "title": "实现交叉熵损失",
        "category": "loss_functions",
        "difficulty": "medium",
        "tags": ["pytorch", "loss"],
        "description": """## 实现交叉熵损失

### 定义
CE(x, y) = -x_y + log(sum(exp(x_j)))

### 要求
- 输入：logits (N, C), targets (N,)
- 输出：标量损失（batch 平均）
- 需要数值稳定

### 示例
```python
logits = torch.tensor([[2.0, 1.0, 0.1]])
targets = torch.tensor([0])
loss = cross_entropy_loss(logits, targets)  # ≈ 0.4170
```
""",
        "starter_code": "import torch\\n\\ndef cross_entropy_loss(logits, targets):\\n    \\\"\\\"\\\"计算交叉熵损失\\\"\\\"\\\"\\n    # 在此编写你的代码\\n    pass\\n",
        "test_cases": [
            {
                "input": "logits = torch.tensor([[2.0, 1.0, 0.1]])\\ntargets = torch.tensor([0])\\nloss = cross_entropy_loss(logits, targets)",
                "validation": "expected = torch.nn.functional.cross_entropy(logits, targets)\\nassert torch.allclose(loss, expected, atol=1e-4)",
                "description": "单样本交叉熵",
            },
            {
                "input": "torch.manual_seed(42)\\nlogits = torch.randn(32, 10)\\ntargets = torch.randint(0, 10, (32,))\\nloss = cross_entropy_loss(logits, targets)",
                "validation": "expected = torch.nn.functional.cross_entropy(logits, targets)\\nassert torch.allclose(loss, expected, atol=1e-4)",
                "description": "批量交叉熵",
            },
            {
                "input": "logits = torch.tensor([[100.0, 0.0, 0.0]])\\ntargets = torch.tensor([0])\\nloss = cross_entropy_loss(logits, targets)",
                "validation": "assert not torch.isnan(loss)\\nassert not torch.isinf(loss)\\nassert loss.item() < 0.01",
                "description": "数值稳定性测试",
            },
        ],
    },
    {
        "id": "loss-002",
        "title": "实现 Focal Loss",
        "category": "loss_functions",
        "difficulty": "hard",
        "tags": ["pytorch", "loss", "object-detection"],
        "description": """## 实现 Focal Loss

解决类别不平衡问题的损失函数。

### 定义
FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)

### 要求
- 输入：logits (N, C), targets (N,), alpha, gamma
- gamma=0, alpha=1 时退化为标准 CE

### 示例
```python
loss = focal_loss(logits, targets, alpha=0.25, gamma=2.0)
```
""",
        "starter_code": "import torch\\nimport torch.nn.functional as F\\n\\ndef focal_loss(logits, targets, alpha=0.25, gamma=2.0):\\n    \\\"\\\"\\\"计算 Focal Loss\\\"\\\"\\\"\\n    # 在此编写你的代码\\n    pass\\n",
        "test_cases": [
            {
                "input": "logits = torch.tensor([[2.0, 0.5, 0.3], [0.1, 0.2, 3.0]])\\ntargets = torch.tensor([0, 2])\\nloss = focal_loss(logits, targets, alpha=1.0, gamma=0.0)",
                "validation": "expected = F.cross_entropy(logits, targets)\\nassert torch.allclose(loss, expected, atol=1e-4), 'gamma=0,alpha=1应等于CE'",
                "description": "退化为交叉熵验证",
            },
            {
                "input": "logits = torch.tensor([[10.0, 0.0, 0.0], [0.0, 0.0, 10.0]])\\ntargets = torch.tensor([0, 2])\\nloss_focal = focal_loss(logits, targets, alpha=0.25, gamma=2.0)",
                "validation": "loss_ce = F.cross_entropy(logits, targets)\\nassert loss_focal < loss_ce, '易分样本focal loss应小于CE'",
                "description": "易分样本权重降低",
            },
        ],
    },
    {
        "id": "loss-003",
        "title": "实现 Triplet Loss",
        "category": "loss_functions",
        "difficulty": "medium",
        "tags": ["pytorch", "loss", "metric-learning"],
        "description": """## 实现 Triplet Loss

用于度量学习的三元组损失。

### 定义
L = max(d(anchor, positive) - d(anchor, negative) + margin, 0)

其中 d 为欧氏距离。

### 要求
- 输入：anchor, positive, negative 嵌入向量 (N, D)
- margin 默认 1.0
- 返回 batch 平均损失

### 示例
```python
anchor = torch.randn(32, 128)
positive = anchor + 0.1 * torch.randn(32, 128)  # 相似
negative = torch.randn(32, 128)  # 不相似
loss = triplet_loss(anchor, positive, negative, margin=1.0)
```
""",
        "starter_code": "import torch\\n\\ndef triplet_loss(anchor, positive, negative, margin=1.0):\\n    \\\"\\\"\\\"计算 Triplet Loss\\\"\\\"\\\"\\n    # 在此编写你的代码\\n    pass\\n",
        "test_cases": [
            {
                "input": "anchor = torch.tensor([[1.0, 0.0]])\\npositive = torch.tensor([[1.0, 0.1]])\\nnegative = torch.tensor([[0.0, 1.0]])\\nloss = triplet_loss(anchor, positive, negative, margin=1.0)",
                "validation": "expected = torch.nn.functional.triplet_margin_loss(anchor, positive, negative, margin=1.0)\\nassert torch.allclose(loss, expected, atol=1e-4)",
                "description": "基本三元组损失",
            },
            {
                "input": "anchor = torch.tensor([[0.0, 0.0]])\\npositive = torch.tensor([[10.0, 0.0]])\\nnegative = torch.tensor([[0.1, 0.0]])\\nloss = triplet_loss(anchor, positive, negative, margin=1.0)",
                "validation": "# positive比negative更远,加上margin后应为正值被clamp为该正值\nassert loss.item() > 0, '此情况损失应大于0'",
                "description": "正距离大于负距离",
            },
            {
                "input": "torch.manual_seed(0)\\nanchor = torch.randn(16, 64)\\npositive = anchor + 0.01 * torch.randn(16, 64)\\nnegative = torch.randn(16, 64)\\nloss = triplet_loss(anchor, positive, negative, margin=1.0)",
                "validation": "assert not torch.isnan(loss)\\nassert loss.item() >= 0, '损失应非负'",
                "description": "批量计算验证",
            },
        ],
    },
]
