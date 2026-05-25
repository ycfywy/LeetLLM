MOE_PROBLEMS = [
    {
        "id": "moe-001",
        "title": "实现 MoE Top-k Router",
        "category": "moe",
        "difficulty": "medium",
        "tags": ["moe", "router", "top-k"],
        "description": """## 实现 MoE Top-k Router

MoE 层会为每个 token 选择 top-k 个专家。

### 要求
实现 `topk_router(logits, k)`：
- logits shape `(tokens, num_experts)`
- 返回 `(indices, weights)`
- indices 为 top-k expert 下标
- weights 是 top-k logits 经过 softmax 后的概率，行和为 1
""",
        "starter_code": "import torch\nimport torch.nn.functional as F\n\ndef topk_router(logits, k):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "logits = torch.tensor([[1.0, 3.0, 2.0], [5.0, 1.0, 0.0]])\nidx, w = topk_router(logits, 2)", "validation": "assert idx.shape == (2, 2)\nassert w.shape == (2, 2)\nassert torch.equal(idx[0], torch.tensor([1, 2]))\nassert torch.allclose(w.sum(dim=-1), torch.ones(2))", "description": "top-k 路由验证"},
        ],
    },
    {
        "id": "moe-002",
        "title": "实现 MoE 负载均衡损失",
        "category": "moe",
        "difficulty": "hard",
        "tags": ["moe", "load-balance", "aux-loss"],
        "description": """## 实现 MoE Load Balancing Loss

为避免 token 都路由到少数专家，需要辅助负载均衡损失。

### 要求
实现 `load_balance_loss(router_probs, expert_indices, num_experts)`：
- router_probs shape `(tokens, num_experts)`
- expert_indices shape `(tokens,)`，每个 token 选中的 top-1 专家
- loss = num_experts * sum(mean_prob_per_expert * fraction_tokens_per_expert)
""",
        "starter_code": "import torch\n\ndef load_balance_loss(router_probs, expert_indices, num_experts):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "probs = torch.tensor([[0.8,0.2],[0.7,0.3],[0.1,0.9],[0.2,0.8]])\nidx = torch.tensor([0,0,1,1])\nloss = load_balance_loss(probs, idx, 2)", "validation": "expected = 2 * ((0.45 * 0.5) + (0.55 * 0.5))\nassert torch.allclose(loss, torch.tensor(expected), atol=1e-6)", "description": "均衡损失公式验证"},
            {"input": "probs = torch.ones(8, 4) / 4\nidx = torch.tensor([0,1,2,3,0,1,2,3])\nloss = load_balance_loss(probs, idx, 4)", "validation": "assert torch.allclose(loss, torch.tensor(1.0), atol=1e-6), '完全均衡时loss应为1'", "description": "完全均衡情况"},
        ],
    },
    {
        "id": "moe-003",
        "title": "实现专家容量裁剪 Mask",
        "category": "moe",
        "difficulty": "medium",
        "tags": ["moe", "capacity", "mask"],
        "description": """## 实现 Expert Capacity Mask

MoE 训练中每个专家通常有容量上限，超过容量的 token 会被 drop。

### 要求
实现 `capacity_mask(expert_indices, num_experts, capacity)`：
- expert_indices shape `(tokens,)`
- 返回 bool mask，表示每个 token 是否保留
- 对每个专家，只保留出现顺序中的前 capacity 个 token
""",
        "starter_code": "import torch\n\ndef capacity_mask(expert_indices, num_experts, capacity):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "idx = torch.tensor([0,0,1,0,1,1,0])\nmask = capacity_mask(idx, num_experts=2, capacity=2)", "validation": "expected = torch.tensor([True, True, True, False, True, False, False])\nassert torch.equal(mask, expected)", "description": "按专家容量裁剪"},
            {"input": "idx = torch.tensor([0,1,2])\nmask = capacity_mask(idx, 3, 10)", "validation": "assert torch.equal(mask, torch.tensor([True, True, True]))", "description": "容量足够时全保留"},
        ],
    },
    {
        "id": "moe-004",
        "title": "实现简化 MoE 前向聚合",
        "category": "moe",
        "difficulty": "hard",
        "tags": ["moe", "expert", "dispatch"],
        "description": """## 实现简化 MoE Forward

给定 token、专家模块、路由结果，把每个 token 送入 top-k 专家并按权重加权求和。

### 要求
实现 `moe_forward(x, experts, indices, weights)`：
- x shape `(tokens, dim)`
- experts 是 `nn.ModuleList`
- indices/weights shape `(tokens, k)`
- 输出 shape `(tokens, dim)`
""",
        "starter_code": "import torch\nimport torch.nn as nn\n\ndef moe_forward(x, experts, indices, weights):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "experts = nn.ModuleList([nn.Linear(4,4,bias=False) for _ in range(2)])\nwith torch.no_grad():\n    experts[0].weight.copy_(torch.eye(4))\n    experts[1].weight.copy_(2*torch.eye(4))\nx = torch.ones(3,4)\nidx = torch.tensor([[0,1],[1,0],[0,0]])\nw = torch.tensor([[0.75,0.25],[1.0,0.0],[0.5,0.5]])\ny = moe_forward(x, experts, idx, w)", "validation": "expected = torch.stack([torch.ones(4)*1.25, torch.ones(4)*2.0, torch.ones(4)*1.0])\nassert torch.allclose(y, expected, atol=1e-6)", "description": "多专家加权聚合"},
        ],
    },
]
