RLHF_ADVANCED_PROBLEMS = [
    {
        "id": "rlhf-adv-001",
        "title": "实现 PPO Value Loss",
        "category": "rlhf_alignment",
        "difficulty": "easy",
        "tags": ["ppo", "value-loss", "actor-critic"],
        "description": """## 实现 PPO Value Loss

PPO 中 value model 用于拟合 return。

### 要求
实现 `ppo_value_loss(values, returns, mask=None)`：
- 使用 MSE: `(values - returns)^2`
- 若提供 mask，只对 mask=True 的位置平均
""",
        "starter_code": "import torch\n\ndef ppo_value_loss(values, returns, mask=None):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "v = torch.tensor([1.0, 2.0, 4.0])\nr = torch.tensor([1.0, 0.0, 1.0])\nloss = ppo_value_loss(v, r)", "validation": "expected = ((v-r)**2).mean()\nassert torch.allclose(loss, expected)", "description": "MSE value loss"},
            {"input": "v = torch.tensor([[1.0, 2.0], [4.0, 8.0]])\nr = torch.zeros_like(v)\nmask = torch.tensor([[True, False], [True, True]])\nloss = ppo_value_loss(v, r, mask)", "validation": "expected = torch.tensor([1.0, 16.0, 64.0]).mean()\nassert torch.allclose(loss, expected)", "description": "带 mask 平均"},
        ],
    },
    {
        "id": "rlhf-adv-002",
        "title": "实现 Policy Entropy Bonus",
        "category": "rlhf_alignment",
        "difficulty": "easy",
        "tags": ["ppo", "entropy", "exploration"],
        "description": """## 实现策略熵

PPO/RLHF 中熵奖励用于鼓励探索、防止策略过早坍缩。

### 要求
实现 `policy_entropy(logits, mask=None)`：
- logits shape `(..., num_actions)`
- entropy = `-sum(p * log(p))`
- 若提供 mask，对有效位置平均
""",
        "starter_code": "import torch\nimport torch.nn.functional as F\n\ndef policy_entropy(logits, mask=None):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "logits = torch.zeros(2, 4)\nent = policy_entropy(logits)", "validation": "assert torch.allclose(ent, torch.log(torch.tensor(4.0))), '均匀4类熵应为log(4)'", "description": "均匀分布熵"},
            {"input": "logits = torch.tensor([[[0.0,0.0],[10.0,0.0]], [[0.0,0.0],[0.0,0.0]]])\nmask = torch.tensor([[True, False], [True, True]])\nent = policy_entropy(logits, mask)", "validation": "assert ent > 0\nassert not torch.isnan(ent)", "description": "带 mask 熵"},
        ],
    },
    {
        "id": "rlhf-adv-003",
        "title": "实现 PPO Total Loss 组合",
        "category": "rlhf_alignment",
        "difficulty": "medium",
        "tags": ["ppo", "loss", "rlhf"],
        "description": """## 实现 PPO 总损失组合

PPO 总损失通常由 policy loss、value loss 和 entropy bonus 组合。

### 公式
`total = policy_loss + vf_coef * value_loss - ent_coef * entropy`
""",
        "starter_code": "import torch\n\ndef ppo_total_loss(policy_loss, value_loss, entropy, vf_coef=0.5, ent_coef=0.01):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "total = ppo_total_loss(torch.tensor(2.0), torch.tensor(4.0), torch.tensor(10.0), vf_coef=0.5, ent_coef=0.1)", "validation": "assert torch.allclose(total, torch.tensor(3.0))", "description": "组合公式验证"},
        ],
    },
    {
        "id": "rlhf-adv-004",
        "title": "从 Logits 中 Gather 动作 LogProb",
        "category": "rlhf_alignment",
        "difficulty": "easy",
        "tags": ["ppo", "logprob", "gather"],
        "description": """## Gather 动作 LogProb

RLHF 中通常需要取出模型对实际生成 token 的 log probability。

### 要求
实现 `gather_log_probs(logits, actions)`：
- logits shape `(B, T, V)`
- actions shape `(B, T)`
- 返回每个 action 的 logprob，shape `(B, T)`
""",
        "starter_code": "import torch\nimport torch.nn.functional as F\n\ndef gather_log_probs(logits, actions):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "logits = torch.tensor([[[1.0, 2.0], [3.0, 0.0]]])\nactions = torch.tensor([[1, 0]])\nlogps = gather_log_probs(logits, actions)", "validation": "expected = F.log_softmax(logits, dim=-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)\nassert torch.allclose(logps, expected)", "description": "gather logprob 验证"},
        ],
    },
    {
        "id": "rlhf-adv-005",
        "title": "实现 Masked Mean",
        "category": "rlhf_alignment",
        "difficulty": "easy",
        "tags": ["mask", "utility", "rlhf"],
        "description": """## 实现 Masked Mean

变长 response 训练时需要只在有效 token 上求均值。

### 要求
实现 `masked_mean(x, mask, dim=None, eps=1e-8)`。
""",
        "starter_code": "import torch\n\ndef masked_mean(x, mask, dim=None, eps=1e-8):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "x = torch.tensor([[1.0,2.0],[3.0,4.0]])\nmask = torch.tensor([[True, False], [True, True]])\ny = masked_mean(x, mask)", "validation": "assert torch.allclose(y, torch.tensor((1+3+4)/3))", "description": "全局 masked mean"},
            {"input": "x = torch.tensor([[1.0,2.0],[3.0,4.0]])\nmask = torch.tensor([[True, False], [False, True]])\ny = masked_mean(x, mask, dim=1)", "validation": "assert torch.allclose(y, torch.tensor([1.0, 4.0]))", "description": "按维度 masked mean"},
        ],
    },
    {
        "id": "rlhf-adv-006",
        "title": "实现 Response Sequence LogProb",
        "category": "rlhf_alignment",
        "difficulty": "medium",
        "tags": ["rlhf", "sequence-logprob", "mask"],
        "description": """## 实现序列 LogProb

DPO/GRPO/GSPO 常需要把 token-level logprob 聚合成 response-level 分数。

### 要求
实现 `sequence_logprob(token_logprobs, mask, average=False)`：
- token_logprobs shape `(B, T)`
- mask shape `(B, T)`
- 默认返回有效 token 的 logprob sum
- average=True 时返回按长度平均的 logprob
""",
        "starter_code": "import torch\n\ndef sequence_logprob(token_logprobs, mask, average=False, eps=1e-8):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "lp = torch.tensor([[-1.0,-2.0,-3.0], [-4.0,-5.0,-6.0]])\nmask = torch.tensor([[True, True, False], [True, False, False]])\ns = sequence_logprob(lp, mask)", "validation": "assert torch.allclose(s, torch.tensor([-3.0, -4.0]))", "description": "序列求和"},
            {"input": "lp = torch.tensor([[-1.0,-3.0]])\nmask = torch.tensor([[True, True]])\ns = sequence_logprob(lp, mask, average=True)", "validation": "assert torch.allclose(s, torch.tensor([-2.0]))", "description": "长度平均"},
        ],
    },
    {
        "id": "rlhf-adv-007",
        "title": "实现 GRPO Token-Level Policy Loss",
        "category": "rlhf_alignment",
        "difficulty": "hard",
        "tags": ["grpo", "policy-loss", "rlvr"],
        "description": """## 实现 GRPO Token-Level Policy Loss

GRPO 使用组内相对 advantage，不需要 value model。

### 要求
实现 `grpo_policy_loss(new_logps, old_logps, advantages, mask, clip_eps)`：
- ratio = exp(new_logps - old_logps)
- per-token surrogate 使用 PPO clipping
- advantages shape 可为 `(B,)`，需 broadcast 到 token 维
- 对有效 token 求平均并取负号
""",
        "starter_code": "import torch\n\ndef grpo_policy_loss(new_logps, old_logps, advantages, mask, clip_eps=0.2):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "new = torch.log(torch.tensor([[1.2,0.9],[0.7,1.0]]))\nold = torch.zeros_like(new)\nadv = torch.tensor([1.0, -1.0])\nmask = torch.tensor([[True, True], [True, False]])\nloss = grpo_policy_loss(new, old, adv, mask, 0.2)", "validation": "ratio = torch.exp(new-old)\nadv2 = adv[:, None]\nobj = torch.min(ratio*adv2, torch.clamp(ratio,0.8,1.2)*adv2)\nexpected = -(obj[mask]).mean()\nassert torch.allclose(loss, expected)", "description": "GRPO token loss 公式"},
        ],
    },
    {
        "id": "rlhf-adv-008",
        "title": "实现 GRPO KL 近似估计器",
        "category": "rlhf_alignment",
        "difficulty": "medium",
        "tags": ["grpo", "kl", "reference-model"],
        "description": """## 实现 GRPO KL 近似项

常见 GRPO 实现使用非负 KL 估计：`exp(ref_logp - policy_logp) - (ref_logp - policy_logp) - 1`。

### 要求
实现 `grpo_kl(policy_logps, ref_logps, mask=None)`，返回平均 KL。
""",
        "starter_code": "import torch\n\ndef grpo_kl(policy_logps, ref_logps, mask=None):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "p = torch.tensor([[1.0, 2.0]])\nr = torch.tensor([[1.0, 1.0]])\nkl = grpo_kl(p, r)", "validation": "diff = r-p\nexpected = (torch.exp(diff)-diff-1).mean()\nassert torch.allclose(kl, expected)\nassert kl >= 0", "description": "KL 估计公式"},
            {"input": "p = torch.tensor([[1.0, 2.0],[3.0,4.0]])\nr = p.clone()\nmask = torch.tensor([[True, False],[True, True]])\nkl = grpo_kl(p, r, mask)", "validation": "assert torch.allclose(kl, torch.tensor(0.0))", "description": "相同分布 KL 为 0"},
        ],
    },
    {
        "id": "rlhf-adv-009",
        "title": "实现 Dr.GRPO 长度无偏归一化",
        "category": "rlhf_alignment",
        "difficulty": "medium",
        "tags": ["grpo", "dr-grpo", "length-bias"],
        "description": """## 实现 Dr.GRPO 风格归一化

为缓解长度偏差，可不用当前 response 长度做分母，而用固定 `max_response_len` 归一化。

### 要求
实现 `dr_grpo_loss(per_token_loss, mask, max_response_len)`：
- per_token_loss shape `(B, T)`
- 只累加 mask=True 的位置
- loss = sum(masked loss) / (B * max_response_len)
""",
        "starter_code": "import torch\n\ndef dr_grpo_loss(per_token_loss, mask, max_response_len):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "losses = torch.tensor([[1.0,2.0,3.0],[4.0,5.0,6.0]])\nmask = torch.tensor([[True, True, False],[True, False, False]])\nloss = dr_grpo_loss(losses, mask, max_response_len=3)", "validation": "expected = torch.tensor((1+2+4)/(2*3))\nassert torch.allclose(loss, expected)", "description": "固定长度归一化"},
        ],
    },
    {
        "id": "rlhf-adv-010",
        "title": "实现 DAPO Token-Level Loss",
        "category": "rlhf_alignment",
        "difficulty": "hard",
        "tags": ["dapo", "grpo", "token-level"],
        "description": """## 实现 DAPO Token-Level Loss

DAPO 强调 token-level policy gradient loss 和动态采样等策略。

### 要求
实现 `dapo_token_loss(new_logps, old_logps, token_advantages, mask, clip_eps)`：
- token_advantages shape `(B, T)`
- 使用 PPO clipped objective
- 只对有效 token 平均
""",
        "starter_code": "import torch\n\ndef dapo_token_loss(new_logps, old_logps, token_advantages, mask, clip_eps=0.2):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "new = torch.log(torch.tensor([[1.2,0.7,1.0]]))\nold = torch.zeros_like(new)\nadv = torch.tensor([[1.0,-1.0,2.0]])\nmask = torch.tensor([[True, True, False]])\nloss = dapo_token_loss(new, old, adv, mask, 0.2)", "validation": "ratio = torch.exp(new-old)\nobj = torch.min(ratio*adv, torch.clamp(ratio,0.8,1.2)*adv)\nexpected = -obj[mask].mean()\nassert torch.allclose(loss, expected)", "description": "DAPO token loss 公式"},
        ],
    },
    {
        "id": "rlhf-adv-011",
        "title": "实现 DAPO Dynamic Sampling 过滤",
        "category": "rlhf_alignment",
        "difficulty": "medium",
        "tags": ["dapo", "dynamic-sampling", "rlvr"],
        "description": """## 实现 DAPO 动态采样过滤

若同一 prompt 的一组 response 奖励全相同，则该组 advantage 为 0，训练信号弱，可过滤。

### 要求
实现 `dynamic_sampling_mask(rewards, group_size, eps=1e-8)`：
- rewards shape `(num_groups * group_size,)`
- 返回每条样本的 bool mask
- 只保留组内 std > eps 的组
""",
        "starter_code": "import torch\n\ndef dynamic_sampling_mask(rewards, group_size, eps=1e-8):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "r = torch.tensor([1.0,1.0,1.0, 0.0,1.0,0.0])\nmask = dynamic_sampling_mask(r, group_size=3)", "validation": "expected = torch.tensor([False,False,False, True,True,True])\nassert torch.equal(mask, expected)", "description": "过滤无区分度组"},
        ],
    },
    {
        "id": "rlhf-adv-012",
        "title": "实现 DAPO Asymmetric Clipping",
        "category": "rlhf_alignment",
        "difficulty": "medium",
        "tags": ["dapo", "clip-higher", "policy-loss"],
        "description": """## 实现非对称 Clipping

部分 DAPO 风格实现会使用不同的下界/上界 clip 范围。

### 要求
实现 `asymmetric_clipped_objective(ratio, advantages, eps_low, eps_high)`：
- clipped_ratio = clamp(ratio, 1-eps_low, 1+eps_high)
- 返回 min(ratio*A, clipped_ratio*A)
""",
        "starter_code": "import torch\n\ndef asymmetric_clipped_objective(ratio, advantages, eps_low=0.2, eps_high=0.28):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "ratio = torch.tensor([1.5, 0.5, 1.1])\nadv = torch.tensor([1.0, -1.0, 2.0])\nobj = asymmetric_clipped_objective(ratio, adv, eps_low=0.2, eps_high=0.3)", "validation": "expected = torch.min(ratio*adv, torch.clamp(ratio,0.8,1.3)*adv)\nassert torch.allclose(obj, expected)", "description": "非对称 clipping 公式"},
        ],
    },
    {
        "id": "rlhf-adv-013",
        "title": "实现 GSPO Sequence Ratio",
        "category": "rlhf_alignment",
        "difficulty": "medium",
        "tags": ["gspo", "sequence-level", "importance-ratio"],
        "description": """## 实现 GSPO 序列级 Ratio

GSPO 将 token-level 概率比聚合到 sequence-level，降低 token-level 噪声。

### 要求
实现 `sequence_ratio(new_logps, old_logps, mask, average=True)`：
- 先计算每个 token 的 log ratio
- 按 mask 聚合到序列
- average=True 时使用平均 log ratio
- 返回 `exp(sequence_log_ratio)`
""",
        "starter_code": "import torch\n\ndef sequence_ratio(new_logps, old_logps, mask, average=True, eps=1e-8):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "new = torch.log(torch.tensor([[2.0, 4.0, 8.0]]))\nold = torch.log(torch.tensor([[1.0, 2.0, 8.0]]))\nmask = torch.tensor([[True, True, False]])\nr = sequence_ratio(new, old, mask, average=False)", "validation": "assert torch.allclose(r, torch.tensor([4.0]))", "description": "序列 log ratio 求和"},
            {"input": "new = torch.log(torch.tensor([[2.0, 8.0]]))\nold = torch.log(torch.tensor([[1.0, 2.0]]))\nmask = torch.tensor([[True, True]])\nr = sequence_ratio(new, old, mask, average=True)", "validation": "assert torch.allclose(r, torch.tensor([torch.sqrt(torch.tensor(8.0))]))", "description": "平均 log ratio"},
        ],
    },
    {
        "id": "rlhf-adv-014",
        "title": "实现 GSPO Sequence-Level Clipped Loss",
        "category": "rlhf_alignment",
        "difficulty": "hard",
        "tags": ["gspo", "sequence-level", "clip"],
        "description": """## 实现 GSPO 序列级裁剪损失

GSPO 使用 sequence-level ratio 与 response-level advantage 做 clipped objective。

### 要求
实现 `gspo_loss(seq_ratio, advantages, clip_eps)`：
`loss = -mean(min(seq_ratio*A, clip(seq_ratio)*A))`
""",
        "starter_code": "import torch\n\ndef gspo_loss(seq_ratio, advantages, clip_eps=0.2):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "ratio = torch.tensor([1.5, 0.7, 1.0])\nadv = torch.tensor([1.0, -1.0, 2.0])\nloss = gspo_loss(ratio, adv, 0.2)", "validation": "expected = -torch.min(ratio*adv, torch.clamp(ratio,0.8,1.2)*adv).mean()\nassert torch.allclose(loss, expected)", "description": "GSPO loss 公式"},
        ],
    },
    {
        "id": "rlhf-adv-015",
        "title": "根据 Response Lengths 生成 Mask",
        "category": "rlhf_alignment",
        "difficulty": "easy",
        "tags": ["mask", "sequence", "rlhf"],
        "description": """## 根据长度生成 Response Mask

RLHF 训练中 response 长度不同，需要生成有效 token mask。

### 要求
实现 `lengths_to_mask(lengths, max_len=None)`：
- lengths shape `(B,)`
- 返回 bool mask `(B, max_len)`
""",
        "starter_code": "import torch\n\ndef lengths_to_mask(lengths, max_len=None):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "lengths = torch.tensor([2, 4, 1])\nmask = lengths_to_mask(lengths)", "validation": "expected = torch.tensor([[True,True,False,False],[True,True,True,True],[True,False,False,False]])\nassert torch.equal(mask, expected)", "description": "长度转 mask"},
        ],
    },
    {
        "id": "rl-basic-001",
        "title": "实现 Discounted Returns",
        "category": "reinforcement_learning",
        "difficulty": "easy",
        "tags": ["rl", "return", "discount"],
        "description": """## 实现折扣回报

### 公式
G_t = r_t + gamma * G_{t+1}

### 要求
实现 `discounted_returns(rewards, gamma)`，返回每个时间步的回报。
""",
        "starter_code": "import torch\n\ndef discounted_returns(rewards, gamma=0.99):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "r = torch.tensor([1.0, 1.0, 1.0])\nG = discounted_returns(r, gamma=1.0)", "validation": "assert torch.allclose(G, torch.tensor([3.0,2.0,1.0]))", "description": "gamma=1"},
            {"input": "r = torch.tensor([1.0, 1.0])\nG = discounted_returns(r, gamma=0.5)", "validation": "assert torch.allclose(G, torch.tensor([1.5,1.0]))", "description": "折扣验证"},
        ],
    },
    {
        "id": "rl-basic-002",
        "title": "实现 REINFORCE Policy Gradient Loss",
        "category": "reinforcement_learning",
        "difficulty": "medium",
        "tags": ["rl", "reinforce", "policy-gradient"],
        "description": """## 实现 REINFORCE Loss

### 公式
loss = -mean(log_prob(action) * return)

### 要求
实现 `reinforce_loss(action_logprobs, returns)`。
""",
        "starter_code": "import torch\n\ndef reinforce_loss(action_logprobs, returns):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "lp = torch.tensor([-1.0, -2.0])\nret = torch.tensor([3.0, 4.0])\nloss = reinforce_loss(lp, ret)", "validation": "expected = -(lp * ret).mean()\nassert torch.allclose(loss, expected)", "description": "REINFORCE 公式"},
        ],
    },
    {
        "id": "rl-basic-003",
        "title": "实现 Q-Learning 更新",
        "category": "reinforcement_learning",
        "difficulty": "easy",
        "tags": ["rl", "q-learning", "td"],
        "description": """## 实现 Q-Learning 单步更新

### 公式
Q(s,a) ← Q(s,a) + alpha * (reward + gamma * max_a' Q(s',a') - Q(s,a))
""",
        "starter_code": "import numpy as np\n\ndef q_learning_update(Q, state, action, reward, next_state, alpha=0.1, gamma=0.99):\n    # 在此编写你的代码，原地更新 Q 并返回 Q\n    pass\n",
        "test_cases": [
            {"input": "Q = np.zeros((2,3))\nQ[1] = np.array([1.0, 2.0, 3.0])\nout = q_learning_update(Q, 0, 1, reward=1.0, next_state=1, alpha=0.5, gamma=1.0)", "validation": "assert abs(out[0,1] - 2.0) < 1e-8\nassert out is Q", "description": "Q-learning 更新"},
        ],
    },
    {
        "id": "rl-basic-004",
        "title": "实现 SARSA 更新",
        "category": "reinforcement_learning",
        "difficulty": "easy",
        "tags": ["rl", "sarsa", "td"],
        "description": """## 实现 SARSA 单步更新

### 公式
Q(s,a) ← Q(s,a) + alpha * (reward + gamma * Q(s',a') - Q(s,a))
""",
        "starter_code": "import numpy as np\n\ndef sarsa_update(Q, state, action, reward, next_state, next_action, alpha=0.1, gamma=0.99):\n    # 在此编写你的代码，原地更新 Q 并返回 Q\n    pass\n",
        "test_cases": [
            {"input": "Q = np.zeros((2,3))\nQ[1,2] = 4.0\nout = sarsa_update(Q, 0, 1, reward=1.0, next_state=1, next_action=2, alpha=0.5, gamma=1.0)", "validation": "assert abs(out[0,1] - 2.5) < 1e-8\nassert out is Q", "description": "SARSA 更新"},
        ],
    },
    {
        "id": "rl-basic-005",
        "title": "实现 N-step Return",
        "category": "reinforcement_learning",
        "difficulty": "medium",
        "tags": ["rl", "n-step", "return"],
        "description": """## 实现 N-step Return

### 公式
G_t^{(n)} = r_t + gamma*r_{t+1} + ... + gamma^{n-1}r_{t+n-1} + gamma^n V(s_{t+n})

### 要求
实现 `n_step_return(rewards, bootstrap_value, gamma, n)`。
""",
        "starter_code": "import torch\n\ndef n_step_return(rewards, bootstrap_value, gamma=0.99, n=None):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "r = torch.tensor([1.0, 1.0, 1.0])\nG = n_step_return(r, bootstrap_value=torch.tensor(10.0), gamma=1.0, n=2)", "validation": "assert torch.allclose(G, torch.tensor(12.0))", "description": "2-step return"},
            {"input": "r = torch.tensor([1.0, 2.0, 3.0])\nG = n_step_return(r, bootstrap_value=torch.tensor(0.0), gamma=1.0, n=None)", "validation": "assert torch.allclose(G, torch.tensor(6.0))", "description": "n=None 使用全部奖励"},
        ],
    },
    {
        "id": "rl-basic-006",
        "title": "实现 Advantage Whitening",
        "category": "reinforcement_learning",
        "difficulty": "easy",
        "tags": ["rl", "advantage", "normalization"],
        "description": """## 实现 Advantage Whitening

PPO/GRPO 训练常对 advantage 标准化。

### 要求
实现 `whiten(advantages, mask=None, eps=1e-8)`：
- 减均值、除标准差
- 若提供 mask，只用有效位置统计，且无效位置输出 0
""",
        "starter_code": "import torch\n\ndef whiten(advantages, mask=None, eps=1e-8):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "a = torch.tensor([1.0,2.0,3.0])\nw = whiten(a)", "validation": "assert torch.allclose(w.mean(), torch.tensor(0.0), atol=1e-6)\nassert torch.allclose(w.std(unbiased=False), torch.tensor(1.0), atol=1e-6)", "description": "全量标准化"},
            {"input": "a = torch.tensor([1.0,2.0,100.0])\nmask = torch.tensor([True, True, False])\nw = whiten(a, mask)", "validation": "assert w[2].item() == 0.0\nassert torch.allclose(w[:2].mean(), torch.tensor(0.0), atol=1e-6)", "description": "带 mask 标准化"},
        ],
    },
]
