RLHF_PROBLEMS = [
    {
        "id": "rlhf-001",
        "title": "实现 DPO Loss",
        "category": "rlhf_alignment",
        "difficulty": "hard",
        "tags": ["rlhf", "dpo", "preference"],
        "description": """## 实现 DPO Loss

DPO 使用偏好数据直接优化策略模型。

### 公式
loss = -log sigmoid(beta * ((pi_w - pi_l) - (ref_w - ref_l)))

### 要求
实现 `dpo_loss(policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps, beta)`，返回 batch 平均 loss。
""",
        "starter_code": "import torch\nimport torch.nn.functional as F\n\ndef dpo_loss(policy_chosen_logps, policy_rejected_logps, ref_chosen_logps, ref_rejected_logps, beta=0.1):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "pc = torch.tensor([2.0, 1.0])\npr = torch.tensor([0.0, 0.5])\nrc = torch.tensor([1.0, 1.0])\nrr = torch.tensor([0.0, 0.0])\nloss = dpo_loss(pc, pr, rc, rr, beta=1.0)", "validation": "expected = -F.logsigmoid(((pc-pr)-(rc-rr))).mean()\nassert torch.allclose(loss, expected, atol=1e-6)", "description": "DPO 公式验证"},
            {"input": "pc = torch.tensor([5.0])\npr = torch.tensor([0.0])\nrc = torch.tensor([0.0])\nrr = torch.tensor([0.0])\nloss_good = dpo_loss(pc, pr, rc, rr, beta=1.0)\nloss_bad = dpo_loss(pr, pc, rc, rr, beta=1.0)", "validation": "assert loss_good < loss_bad", "description": "偏好方向验证"},
        ],
    },
    {
        "id": "rlhf-002",
        "title": "实现 PPO Clipped Policy Loss",
        "category": "rlhf_alignment",
        "difficulty": "hard",
        "tags": ["rlhf", "ppo", "policy-gradient"],
        "description": """## 实现 PPO Clipped Policy Loss

PPO 用 clipping 限制新旧策略更新幅度。

### 公式
ratio = exp(new_logprob - old_logprob)
loss = -mean(min(ratio*A, clip(ratio,1-eps,1+eps)*A))
""",
        "starter_code": "import torch\n\ndef ppo_clipped_loss(new_logprobs, old_logprobs, advantages, clip_eps=0.2):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "new = torch.log(torch.tensor([1.2, 0.7]))\nold = torch.log(torch.tensor([1.0, 1.0]))\nadv = torch.tensor([1.0, -1.0])\nloss = ppo_clipped_loss(new, old, adv, clip_eps=0.2)", "validation": "ratio = torch.exp(new-old)\nexpected = -torch.min(ratio*adv, torch.clamp(ratio,0.8,1.2)*adv).mean()\nassert torch.allclose(loss, expected)", "description": "PPO clipped 公式验证"},
        ],
    },
    {
        "id": "rlhf-003",
        "title": "实现 GAE Advantage",
        "category": "rlhf_alignment",
        "difficulty": "medium",
        "tags": ["rlhf", "gae", "advantage"],
        "description": """## 实现 GAE

Generalized Advantage Estimation 用反向递推计算优势。

### 要求
实现 `compute_gae(rewards, values, gamma, lam)`：
- rewards shape `(T,)`
- values shape `(T + 1,)`，最后一个为 bootstrap value
- delta_t = r_t + gamma * V_{t+1} - V_t
- A_t = delta_t + gamma * lam * A_{t+1}
""",
        "starter_code": "import torch\n\ndef compute_gae(rewards, values, gamma=0.99, lam=0.95):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "rewards = torch.tensor([1.0, 1.0, 1.0])\nvalues = torch.tensor([0.5, 0.5, 0.5, 0.0])\nadv = compute_gae(rewards, values, gamma=1.0, lam=1.0)", "validation": "expected = torch.tensor([2.5, 1.5, 0.5])\nassert torch.allclose(adv, expected, atol=1e-6)", "description": "gamma=lam=1 退化为 Monte Carlo"},
            {"input": "rewards = torch.randn(5)\nvalues = torch.randn(6)\nadv = compute_gae(rewards, values)", "validation": "assert adv.shape == (5,)\nassert not torch.isnan(adv).any()", "description": "形状和稳定性"},
        ],
    },
    {
        "id": "rlhf-004",
        "title": "实现 GRPO 组内 Advantage 标准化",
        "category": "rlhf_alignment",
        "difficulty": "medium",
        "tags": ["rlhf", "grpo", "deepseek"],
        "description": """## 实现 GRPO Group Advantage

GRPO 对同一 prompt 的多个 response 做组内 reward 标准化。

### 要求
实现 `group_advantages(rewards, group_size, eps=1e-8)`：
- rewards shape `(num_groups * group_size,)`
- 每组独立计算 `(r - mean) / (std + eps)`
- 返回同 shape advantage
""",
        "starter_code": "import torch\n\ndef group_advantages(rewards, group_size, eps=1e-8):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "r = torch.tensor([1.0, 2.0, 3.0, 10.0, 10.0, 10.0])\nadv = group_advantages(r, group_size=3)", "validation": "assert torch.allclose(adv[:3].mean(), torch.tensor(0.0), atol=1e-6)\nassert torch.allclose(adv[3:], torch.zeros(3), atol=1e-6)", "description": "组内标准化"},
        ],
    },
    {
        "id": "rlhf-005",
        "title": "实现 KL Penalty",
        "category": "rlhf_alignment",
        "difficulty": "medium",
        "tags": ["rlhf", "kl", "regularization"],
        "description": """## 实现策略 KL Penalty

对齐训练常用 KL 约束，避免策略偏离参考模型过远。

### 要求
实现 `kl_penalty(policy_logprobs, ref_logprobs, mask=None)`：
- 输入为选中 token 的 logprob，shape 任意但相同
- 近似 KL 使用 `policy_logprobs - ref_logprobs`
- 若提供 mask，只对 mask=True 的位置平均
""",
        "starter_code": "import torch\n\ndef kl_penalty(policy_logprobs, ref_logprobs, mask=None):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "p = torch.tensor([[1.0, 2.0], [3.0, 4.0]])\nr = torch.tensor([[0.5, 1.0], [1.0, 2.0]])\nmask = torch.tensor([[True, False], [True, True]])\nkl = kl_penalty(p, r, mask)", "validation": "expected = torch.tensor([0.5, 2.0, 2.0]).mean()\nassert torch.allclose(kl, expected)", "description": "带 mask 平均"},
        ],
    },
    {
        "id": "rlhf-006",
        "title": "实现 Pairwise Reward Ranking Loss",
        "category": "rlhf_alignment",
        "difficulty": "easy",
        "tags": ["rlhf", "reward-model", "ranking"],
        "description": """## 实现 Reward Model 排序损失

Reward Model 训练时希望 chosen 的 reward 高于 rejected。

### 公式
loss = -logsigmoid(chosen_reward - rejected_reward)
""",
        "starter_code": "import torch\nimport torch.nn.functional as F\n\ndef pairwise_ranking_loss(chosen_rewards, rejected_rewards):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "c = torch.tensor([2.0, 3.0])\nr = torch.tensor([1.0, 0.0])\nloss = pairwise_ranking_loss(c, r)", "validation": "expected = -F.logsigmoid(c-r).mean()\nassert torch.allclose(loss, expected)", "description": "排序损失公式"},
            {"input": "good = pairwise_ranking_loss(torch.tensor([5.0]), torch.tensor([0.0]))\nbad = pairwise_ranking_loss(torch.tensor([0.0]), torch.tensor([5.0]))", "validation": "assert good < bad", "description": "chosen 更大损失更小"},
        ],
    },
]
