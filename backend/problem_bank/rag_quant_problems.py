RAG_QUANT_PROBLEMS = [
    {
        "id": "rag-001",
        "title": "实现 Cosine Similarity 检索 Top-k",
        "category": "rag",
        "difficulty": "easy",
        "tags": ["rag", "retrieval", "embedding"],
        "description": """## 实现向量检索 Top-k

RAG 常用 query embedding 与文档 embedding 的余弦相似度做召回。

### 要求
实现 `retrieve_topk(query, docs, k)`：
- query shape `(dim,)`
- docs shape `(num_docs, dim)`
- 使用 cosine similarity
- 返回 `(indices, scores)`，按相似度从高到低排序
""",
        "starter_code": "import torch\nimport torch.nn.functional as F\n\ndef retrieve_topk(query, docs, k):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "q = torch.tensor([1.0, 0.0])\ndocs = torch.tensor([[1.0,0.0],[0.0,1.0],[0.8,0.2]])\nidx, scores = retrieve_topk(q, docs, 2)", "validation": "assert idx.tolist() == [0, 2]\nassert scores[0] >= scores[1]", "description": "余弦检索排序"},
        ],
    },
    {
        "id": "rag-002",
        "title": "实现 MMR 多样性重排",
        "category": "rag",
        "difficulty": "hard",
        "tags": ["rag", "rerank", "mmr"],
        "description": """## 实现 MMR 重排

MMR 在相关性和多样性之间折中，避免检索结果重复。

### 公式
score = lambda * sim(query, doc) - (1-lambda) * max sim(doc, selected_doc)

### 要求
实现 `mmr(query, docs, k, lambda_mult)`，返回被选文档下标列表。
""",
        "starter_code": "import torch\nimport torch.nn.functional as F\n\ndef mmr(query, docs, k, lambda_mult=0.5):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "q = torch.tensor([1.0, 0.0])\ndocs = torch.tensor([[1.0,0.0],[0.99,0.01],[0.0,1.0]])\nidx = mmr(q, docs, k=2, lambda_mult=0.5)", "validation": "assert idx[0] == 0\nassert len(idx) == 2\nassert len(set(idx)) == 2", "description": "MMR 选择唯一文档"},
        ],
    },
    {
        "id": "rag-003",
        "title": "实现 BM25 单查询打分",
        "category": "rag",
        "difficulty": "medium",
        "tags": ["rag", "bm25", "sparse-retrieval"],
        "description": """## 实现 BM25 单查询打分

BM25 是经典稀疏检索算法。

### 要求
实现 `bm25_score(query_terms, doc_terms, idf, avgdl, k1=1.5, b=0.75)`：
- query_terms/doc_terms 是词列表
- idf 是 dict: term -> idf
- 返回该 query 对单个 doc 的 BM25 分数
""",
        "starter_code": "from collections import Counter\n\ndef bm25_score(query_terms, doc_terms, idf, avgdl, k1=1.5, b=0.75):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "query = ['llm', 'rag']\ndoc = ['llm', 'llm', 'rag', 'agent']\nidf = {'llm': 2.0, 'rag': 3.0}\nscore = bm25_score(query, doc, idf, avgdl=4.0, k1=1.5, b=0.75)", "validation": "assert score > 0\nscore2 = bm25_score(['missing'], doc, idf, avgdl=4.0)\nassert score2 == 0", "description": "BM25 基本验证"},
        ],
    },
    {
        "id": "quant-001",
        "title": "实现 Per-Tensor Int8 量化和反量化",
        "category": "quantization",
        "difficulty": "medium",
        "tags": ["quantization", "int8", "inference"],
        "description": """## 实现对称 Int8 量化

推理部署常用 int8 量化减少显存和计算。

### 要求
实现：
- `quantize_int8(x)` 返回 `(q, scale)`
- scale = max(abs(x)) / 127
- q = round(x / scale).clamp(-127, 127).to(torch.int8)
- `dequantize_int8(q, scale)` 返回 float tensor
""",
        "starter_code": "import torch\n\ndef quantize_int8(x):\n    # 在此编写你的代码\n    pass\n\ndef dequantize_int8(q, scale):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "x = torch.tensor([-1.0, 0.0, 1.0])\nq, s = quantize_int8(x)\ny = dequantize_int8(q, s)", "validation": "assert q.dtype == torch.int8\nassert q.tolist() == [-127, 0, 127]\nassert torch.allclose(y, x, atol=1e-2)", "description": "对称量化验证"},
            {"input": "x = torch.randn(100)\nq, s = quantize_int8(x)\ny = dequantize_int8(q, s)", "validation": "assert y.shape == x.shape\nassert torch.mean(torch.abs(x-y)) < 0.02", "description": "随机张量误差验证"},
        ],
    },
    {
        "id": "quant-002",
        "title": "实现 Per-Channel Weight Quantization",
        "category": "quantization",
        "difficulty": "hard",
        "tags": ["quantization", "per-channel", "llm"],
        "description": """## 实现按输出通道的权重量化

LLM 权重量化常对每个输出通道单独计算 scale。

### 要求
实现 `quantize_weight_per_channel(W)`：
- W shape `(out_features, in_features)`
- 每一行独立 scale，shape `(out_features, 1)`
- 返回 `(q, scales)`
""",
        "starter_code": "import torch\n\ndef quantize_weight_per_channel(W):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "W = torch.tensor([[1.0, -1.0], [2.0, -4.0]])\nq, s = quantize_weight_per_channel(W)", "validation": "assert q.dtype == torch.int8\nassert s.shape == (2, 1)\nassert q[0].tolist() == [127, -127]\nassert q[1].tolist() == [64, -127]", "description": "按行 scale 验证"},
        ],
    },
]
