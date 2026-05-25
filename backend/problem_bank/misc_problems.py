MISC_PROBLEMS = [
    {
        "id": "optimizer-001",
        "title": "实现 SGD 优化器（带动量）",
        "category": "optimizers",
        "difficulty": "medium",
        "tags": ["pytorch", "optimizer"],
        "description": """## 实现带动量的 SGD

### 更新规则
v = momentum * v_prev + gradient
theta = theta - lr * v

### 要求
- 实现 step() 和 zero_grad()
- 支持 momentum 参数

### 示例
```python
optimizer = MySGD(model.parameters(), lr=0.01, momentum=0.9)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```
""",
        "starter_code": "import torch\\nimport torch.nn as nn\\n\\nclass MySGD:\\n    def __init__(self, params, lr=0.01, momentum=0.0):\\n        self.params = list(params)\\n        self.lr = lr\\n        self.momentum = momentum\\n        # 在此编写你的代码\\n        pass\\n\\n    def zero_grad(self):\\n        pass\\n\\n    def step(self):\\n        pass\\n",
        "test_cases": [
            {
                "input": "torch.manual_seed(42)\\nmodel = nn.Linear(10, 1)\\noptimizer = MySGD(model.parameters(), lr=0.1, momentum=0.0)\\nx = torch.randn(5, 10)\\ny = torch.randn(5, 1)\\nloss = ((model(x) - y)**2).mean()\\nloss.backward()\\nold_w = model.weight.data.clone()\\noptimizer.step()",
                "validation": "expected = old_w - 0.1 * model.weight.grad\\nassert torch.allclose(model.weight.data, expected, atol=1e-5), '无动量SGD更新不正确'",
                "description": "无动量 SGD 验证",
            },
            {
                "input": "torch.manual_seed(42)\\nmodel = nn.Linear(5, 1)\\noptimizer = MySGD(model.parameters(), lr=0.01, momentum=0.9)\\nx = torch.randn(10, 5)\\ny = torch.randn(10, 1)\\nlosses = []\\nfor _ in range(50):\\n    optimizer.zero_grad()\\n    loss = ((model(x)-y)**2).mean()\\n    losses.append(loss.item())\\n    loss.backward()\\n    optimizer.step()",
                "validation": "assert losses[-1] < losses[0], '损失应下降'",
                "description": "收敛性验证",
            },
        ],
    },
    {
        "id": "metrics-001",
        "title": "实现分类评估指标",
        "category": "metrics",
        "difficulty": "easy",
        "tags": ["numpy", "metrics"],
        "description": """## 实现二分类评估指标

实现 Accuracy, Precision, Recall, F1 Score。

### 定义
- Accuracy = (TP+TN) / (TP+TN+FP+FN)
- Precision = TP / (TP+FP)
- Recall = TP / (TP+FN)
- F1 = 2*P*R / (P+R)

### 示例
```python
y_true = np.array([1, 1, 0, 1, 0, 0, 1, 0])
y_pred = np.array([1, 0, 0, 1, 0, 1, 1, 0])
metrics = classification_metrics(y_true, y_pred)
```
""",
        "starter_code": "import numpy as np\\n\\ndef classification_metrics(y_true, y_pred):\\n    \\\"\\\"\\\"返回dict: accuracy, precision, recall, f1\\\"\\\"\\\"\\n    # 在此编写你的代码\\n    pass\\n",
        "test_cases": [
            {
                "input": "y_true = np.array([1,1,0,1,0,0,1,0])\\ny_pred = np.array([1,0,0,1,0,1,1,0])\\nmetrics = classification_metrics(y_true, y_pred)",
                "validation": "assert abs(metrics['accuracy'] - 0.75) < 1e-5\\nassert abs(metrics['precision'] - 0.75) < 1e-5\\nassert abs(metrics['recall'] - 0.75) < 1e-5\\nassert abs(metrics['f1'] - 0.75) < 1e-5",
                "description": "基本指标计算",
            },
            {
                "input": "y_true = np.array([1,1,1,1,1])\\ny_pred = np.array([1,1,1,1,1])\\nmetrics = classification_metrics(y_true, y_pred)",
                "validation": "assert metrics['accuracy'] == 1.0\\nassert metrics['f1'] == 1.0",
                "description": "完美预测",
            },
        ],
    },
    {
        "id": "data-001",
        "title": "实现 Mini-Batch DataLoader",
        "category": "data_processing",
        "difficulty": "easy",
        "tags": ["python", "data"],
        "description": """## 实现 Mini-Batch 数据加载器

### 要求
- 支持 batch_size 和 shuffle
- 实现 __iter__ 和 __len__
- 最后一个不完整 batch 也要返回

### 示例
```python
loader = DataLoader(X, y, batch_size=3, shuffle=False)
for batch_X, batch_y in loader:
    print(batch_X.shape)
```
""",
        "starter_code": "import numpy as np\\n\\nclass DataLoader:\\n    def __init__(self, X, y, batch_size=32, shuffle=True):\\n        # 在此编写你的代码\\n        pass\\n\\n    def __iter__(self):\\n        pass\\n\\n    def __next__(self):\\n        pass\\n\\n    def __len__(self):\\n        pass\\n",
        "test_cases": [
            {
                "input": "X = np.arange(10).reshape(10,1).astype(float)\\ny = np.arange(10).astype(float)\\nloader = DataLoader(X, y, batch_size=3, shuffle=False)\\nbatches = list(loader)",
                "validation": "assert len(batches) == 4\\nassert batches[0][0].shape == (3,1)\\nassert batches[-1][0].shape == (1,1)",
                "description": "batch 大小验证",
            },
            {
                "input": "np.random.seed(42)\\nX = np.arange(100).reshape(100,1).astype(float)\\ny = np.arange(100).astype(float)\\nloader = DataLoader(X, y, batch_size=10, shuffle=True)\\nb1 = [bx.copy() for bx, _ in loader]\\nb2 = [bx.copy() for bx, _ in loader]",
                "validation": "assert not np.allclose(b1[0], b2[0]), 'shuffle后顺序应不同'",
                "description": "Shuffle 验证",
            },
        ],
    },
    {
        "id": "rl-001",
        "title": "实现 Epsilon-Greedy 策略",
        "category": "reinforcement_learning",
        "difficulty": "easy",
        "tags": ["numpy", "reinforcement-learning"],
        "description": """## Epsilon-Greedy 探索策略

### 规则
- 概率 ε: 随机选动作（探索）
- 概率 1-ε: 选 Q 值最大的动作（利用）

### 要求
- epsilon_greedy(q_values, epsilon) → action index
- EpsilonGreedyAgent 类: select_action, update, decay_epsilon

### 示例
```python
q_values = np.array([1.0, 2.0, 0.5, 3.0])
action = epsilon_greedy(q_values, epsilon=0.1)
# 90% 概率返回 3
```
""",
        "starter_code": "import numpy as np\\n\\ndef epsilon_greedy(q_values, epsilon):\\n    \\\"\\\"\\\"Epsilon-Greedy 动作选择\\\"\\\"\\\"\\n    pass\\n\\nclass EpsilonGreedyAgent:\\n    def __init__(self, n_actions, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01, lr=0.1):\\n        self.q_values = np.zeros(n_actions)\\n        self.epsilon = epsilon\\n        self.epsilon_decay = epsilon_decay\\n        self.epsilon_min = epsilon_min\\n        self.lr = lr\\n        # 在此编写你的代码\\n        pass\\n\\n    def select_action(self):\\n        pass\\n\\n    def update(self, action, reward):\\n        \\\"\\\"\\\"Q(a) = Q(a) + lr*(reward - Q(a))\\\"\\\"\\\"\\n        pass\\n\\n    def decay_epsilon(self):\\n        pass\\n",
        "test_cases": [
            {
                "input": "np.random.seed(42)\\nq_values = np.array([1.0, 5.0, 2.0, 0.5])\\nactions = [epsilon_greedy(q_values, epsilon=0.0) for _ in range(100)]",
                "validation": "assert all(a == 1 for a in actions), 'epsilon=0时应总选最大Q值动作(index 1)'",
                "description": "纯利用验证",
            },
            {
                "input": "np.random.seed(42)\\nagent = EpsilonGreedyAgent(n_actions=4, epsilon=1.0, epsilon_decay=0.9, epsilon_min=0.01)\\nfor _ in range(10):\\n    agent.decay_epsilon()",
                "validation": "assert agent.epsilon < 1.0, 'epsilon应已衰减'\\nassert agent.epsilon >= agent.epsilon_min, '不应低于最小值'",
                "description": "epsilon 衰减验证",
            },
            {
                "input": "agent = EpsilonGreedyAgent(n_actions=3, epsilon=0.0, lr=0.1)\\nagent.update(1, 10.0)",
                "validation": "assert agent.q_values[1] == 1.0, f'更新后Q(1)应为0+0.1*(10-0)=1.0, 得到{agent.q_values[1]}'",
                "description": "Q值更新验证",
            },
        ],
    },
    {
        "id": "nlp-001",
        "title": "实现词嵌入和余弦相似度",
        "category": "nlp",
        "difficulty": "easy",
        "tags": ["pytorch", "nlp", "embedding"],
        "description": """## 词嵌入与余弦相似度

### Part 1: 余弦相似度
cos_sim(a, b) = (a·b) / (||a|| * ||b||)

### Part 2: WordEmbedding 类
- 使用 nn.Embedding
- lookup(indices) → embeddings
- similarity(idx1, idx2) → cosine similarity

### 示例
```python
model = WordEmbedding(vocab_size=100, embed_dim=32)
emb = model.lookup(torch.tensor([0, 5, 10]))  # (3, 32)
sim = model.similarity(0, 0)  # 1.0
```
""",
        "starter_code": "import torch\\nimport torch.nn as nn\\n\\ndef cosine_similarity(a, b):\\n    \\\"\\\"\\\"两个向量的余弦相似度\\\"\\\"\\\"\\n    pass\\n\\nclass WordEmbedding(nn.Module):\\n    def __init__(self, vocab_size, embed_dim):\\n        super().__init__()\\n        pass\\n\\n    def lookup(self, indices):\\n        pass\\n\\n    def similarity(self, idx1, idx2):\\n        pass\\n",
        "test_cases": [
            {
                "input": "a = torch.tensor([1.0, 0.0, 0.0])\\nb = torch.tensor([1.0, 0.0, 0.0])\\nsim = cosine_similarity(a, b)",
                "validation": "assert abs(sim - 1.0) < 1e-5, '相同向量相似度应为1'",
                "description": "相同向量",
            },
            {
                "input": "a = torch.tensor([1.0, 0.0])\\nb = torch.tensor([0.0, 1.0])\\nsim = cosine_similarity(a, b)",
                "validation": "assert abs(sim) < 1e-5, '正交向量相似度应为0'",
                "description": "正交向量",
            },
            {
                "input": "torch.manual_seed(42)\\nmodel = WordEmbedding(vocab_size=100, embed_dim=32)\\nemb = model.lookup(torch.tensor([0, 5, 10]))",
                "validation": "assert emb.shape == (3, 32)\\nsim = model.similarity(0, 0)\\nassert abs(sim - 1.0) < 1e-4, '自身相似度应为1'",
                "description": "嵌入查找和自相似度",
            },
        ],
    },
]
