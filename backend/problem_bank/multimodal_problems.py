MULTIMODAL_PROBLEMS = [
    {
        "id": "mm-001",
        "title": "实现图像 Patchify",
        "category": "multimodal",
        "difficulty": "easy",
        "tags": ["vit", "patchify", "vision"],
        "description": """## 实现 ViT Patchify

ViT 会把图像切成固定大小 patch，再展平为序列。

### 要求
实现 `patchify(images, patch_size)`：
- images shape `(B, C, H, W)`
- H/W 能被 patch_size 整除
- 返回 `(B, num_patches, C * patch_size * patch_size)`
- patch 顺序按行优先
""",
        "starter_code": "import torch\n\ndef patchify(images, patch_size):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "img = torch.arange(1*1*4*4).reshape(1,1,4,4)\npatches = patchify(img, 2)", "validation": "expected = torch.tensor([[[0,1,4,5],[2,3,6,7],[8,9,12,13],[10,11,14,15]]])\nassert torch.equal(patches, expected)", "description": "2x2 patch 顺序验证"},
            {"input": "img = torch.randn(2, 3, 8, 8)\npatches = patchify(img, 4)", "validation": "assert patches.shape == (2, 4, 48)", "description": "多通道形状验证"},
        ],
    },
    {
        "id": "mm-002",
        "title": "实现 ViT Patch Embedding",
        "category": "multimodal",
        "difficulty": "medium",
        "tags": ["vit", "embedding", "vision"],
        "description": """## 实现 ViT Patch Embedding

把图像 patch 映射为 token embedding。

### 要求
实现 `PatchEmbedding`：
- 使用 `nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)`
- 输出 shape `(B, num_patches, embed_dim)`
""",
        "starter_code": "import torch\nimport torch.nn as nn\n\nclass PatchEmbedding(nn.Module):\n    def __init__(self, in_channels=3, embed_dim=768, patch_size=16):\n        super().__init__()\n        # 在此编写你的代码\n        pass\n\n    def forward(self, x):\n        pass\n",
        "test_cases": [
            {"input": "pe = PatchEmbedding(in_channels=3, embed_dim=64, patch_size=4)\nx = torch.randn(2, 3, 16, 16)\ny = pe(x)", "validation": "assert y.shape == (2, 16, 64)", "description": "patch embedding 形状"},
            {"input": "pe = PatchEmbedding(1, 8, 2)\nx = torch.randn(1,1,4,4, requires_grad=True)\ny = pe(x).sum()\ny.backward()", "validation": "assert x.grad is not None\nassert any(p.grad is not None for p in pe.parameters())", "description": "梯度验证"},
        ],
    },
    {
        "id": "mm-003",
        "title": "实现 CLIP 对比损失",
        "category": "multimodal",
        "difficulty": "hard",
        "tags": ["clip", "contrastive", "multimodal"],
        "description": """## 实现 CLIP Contrastive Loss

CLIP 用图文对比学习对齐视觉和文本表示。

### 要求
实现 `clip_loss(image_embeds, text_embeds, logit_scale)`：
- 先 L2 normalize
- logits = logit_scale * image_embeds @ text_embeds.T
- image->text 和 text->image 两个交叉熵取平均
- 正样本是 batch 中相同下标
""",
        "starter_code": "import torch\nimport torch.nn.functional as F\n\ndef clip_loss(image_embeds, text_embeds, logit_scale=1.0):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "torch.manual_seed(0)\nemb = torch.randn(4, 16)\nloss = clip_loss(emb, emb, logit_scale=10.0)", "validation": "assert loss.item() < 0.2, f'相同图文嵌入损失应较小, 得到{loss.item()}'", "description": "相同嵌入低损失"},
            {"input": "torch.manual_seed(1)\nimg = torch.randn(8, 32, requires_grad=True)\ntxt = torch.randn(8, 32, requires_grad=True)\nloss = clip_loss(img, txt, logit_scale=2.0)\nloss.backward()", "validation": "assert img.grad is not None and txt.grad is not None\nassert loss.item() > 0", "description": "梯度验证"},
        ],
    },
    {
        "id": "mm-004",
        "title": "实现 Cross Attention 融合层",
        "category": "multimodal",
        "difficulty": "hard",
        "tags": ["multimodal", "cross-attention", "fusion"],
        "description": """## 实现跨模态 Cross Attention

多模态模型常让文本 token 通过 cross-attention 读取图像 token。

### 要求
实现 `CrossAttention`：
- query 来自文本，key/value 来自视觉特征
- 支持多头注意力
- 输入 text `(B, T, D)`, vision `(B, S, D)`
- 输出 `(B, T, D)`
""",
        "starter_code": "import torch\nimport torch.nn as nn\nimport math\n\nclass CrossAttention(nn.Module):\n    def __init__(self, dim, num_heads):\n        super().__init__()\n        # 在此编写你的代码\n        pass\n\n    def forward(self, text, vision):\n        pass\n",
        "test_cases": [
            {"input": "attn = CrossAttention(dim=64, num_heads=8)\ntext = torch.randn(2, 5, 64)\nvision = torch.randn(2, 16, 64)\nout = attn(text, vision)", "validation": "assert out.shape == (2, 5, 64)", "description": "跨注意力形状"},
            {"input": "attn = CrossAttention(32, 4)\ntext = torch.randn(1, 3, 32, requires_grad=True)\nvision = torch.randn(1, 6, 32, requires_grad=True)\nout = attn(text, vision).sum()\nout.backward()", "validation": "assert text.grad is not None and vision.grad is not None", "description": "双模态梯度验证"},
        ],
    },
    {
        "id": "mm-005",
        "title": "实现图文检索 Recall@K",
        "category": "multimodal",
        "difficulty": "medium",
        "tags": ["multimodal", "retrieval", "metric"],
        "description": """## 实现图文检索 Recall@K

给定图像和文本嵌入，计算 image-to-text 检索的 Recall@K。

### 要求
实现 `recall_at_k(image_embeds, text_embeds, k)`：
- 正确文本为相同下标
- 用 cosine similarity 排序
- 返回命中比例
""",
        "starter_code": "import torch\nimport torch.nn.functional as F\n\ndef recall_at_k(image_embeds, text_embeds, k=1):\n    # 在此编写你的代码\n    pass\n",
        "test_cases": [
            {"input": "emb = torch.eye(5)\nr1 = recall_at_k(emb, emb, k=1)", "validation": "assert abs(r1 - 1.0) < 1e-6", "description": "完美检索"},
            {"input": "img = torch.eye(4)\ntxt = torch.roll(torch.eye(4), shifts=1, dims=0)\nr1 = recall_at_k(img, txt, k=1)\nr4 = recall_at_k(img, txt, k=4)", "validation": "assert r1 == 0.0\nassert r4 == 1.0", "description": "Recall@K 范围验证"},
        ],
    },
]
