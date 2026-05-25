NUMPY_PROBLEMS = [
    {
        "id": "numpy-001",
        "title": "实现矩阵乘法",
        "category": "numpy_basics",
        "difficulty": "easy",
        "tags": ["numpy", "linear-algebra"],
        "description": """## 实现矩阵乘法

请实现一个函数 `matrix_multiply(A, B)`，使用 NumPy 实现两个矩阵的乘法。

### 要求
- 输入：两个 NumPy 数组 A (m×n) 和 B (n×p)
- 输出：矩阵乘积 C (m×p)
- **不能直接使用** `np.matmul`、`np.dot` 或 `@` 运算符
- 可使用 `np.sum` 和广播机制

### 示例
```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
result = matrix_multiply(A, B)
# result = [[19, 22], [43, 50]]
```
""",
        "starter_code": "import numpy as np\\n\\ndef matrix_multiply(A, B):\\n    \\\"\\\"\\\"实现矩阵乘法 C = A @ B\\\"\\\"\\\"\\n    # 在此编写你的代码\\n    pass\\n",
        "test_cases": [
            {
                "input": "A = np.array([[1, 2], [3, 4]])\\nB = np.array([[5, 6], [7, 8]])\\nresult = matrix_multiply(A, B)",
                "validation": "expected = np.array([[19, 22], [43, 50]])\\nassert np.allclose(result, expected), f'期望 {expected}, 得到 {result}'",
                "description": "2x2 矩阵乘法",
            },
            {
                "input": "A = np.array([[1, 0, 2], [0, 3, 1]])\\nB = np.array([[1, 2], [0, 1], [4, 0]])\\nresult = matrix_multiply(A, B)",
                "validation": "expected = np.array([[9, 2], [4, 3]])\\nassert np.allclose(result, expected), f'期望 {expected}, 得到 {result}'",
                "description": "2x3 与 3x2 矩阵乘法",
            },
            {
                "input": "np.random.seed(0)\\nA = np.random.randn(5, 4)\\nB = np.random.randn(4, 3)\\nresult = matrix_multiply(A, B)",
                "validation": "expected = A @ B\\nassert np.allclose(result, expected, atol=1e-6), '随机矩阵乘法结果不正确'",
                "description": "随机矩阵验证",
            },
        ],
    },
    {
        "id": "numpy-002",
        "title": "实现 Softmax 函数",
        "category": "numpy_basics",
        "difficulty": "easy",
        "tags": ["numpy", "activation"],
        "description": """## 实现数值稳定的 Softmax 函数

### 定义
softmax(x_i) = exp(x_i) / sum(exp(x_j))

### 要求
- 1D 输入：对整个向量计算
- 2D 输入：沿 axis=1（每行）计算
- 必须数值稳定（减去最大值）

### 示例
```python
x = np.array([1.0, 2.0, 3.0])
result = softmax(x)  # ≈ [0.0900, 0.2447, 0.6652]
```
""",
        "starter_code": "import numpy as np\\n\\ndef softmax(x):\\n    \\\"\\\"\\\"计算数值稳定的 softmax\\\"\\\"\\\"\\n    # 在此编写你的代码\\n    pass\\n",
        "test_cases": [
            {
                "input": "x = np.array([1.0, 2.0, 3.0])\\nresult = softmax(x)",
                "validation": "expected = np.exp(x - np.max(x)) / np.sum(np.exp(x - np.max(x)))\\nassert np.allclose(result, expected, atol=1e-6)\\nassert np.allclose(np.sum(result), 1.0)",
                "description": "1D 向量 softmax",
            },
            {
                "input": "x = np.array([[1, 2, 3], [4, 5, 6]])\\nresult = softmax(x)",
                "validation": "row_sums = np.sum(result, axis=1)\\nassert np.allclose(row_sums, np.ones(2)), '每行之和应为1'\\nassert result.shape == (2, 3)",
                "description": "2D 矩阵按行 softmax",
            },
            {
                "input": "x = np.array([1000, 1001, 1002])\\nresult = softmax(x)",
                "validation": "assert not np.any(np.isnan(result)), '存在NaN,数值不稳定'\\nassert not np.any(np.isinf(result)), '存在Inf'\\nassert np.allclose(np.sum(result), 1.0)",
                "description": "大数值稳定性测试",
            },
        ],
    },
    {
        "id": "numpy-003",
        "title": "实现批量归一化 (Batch Normalization)",
        "category": "numpy_basics",
        "difficulty": "medium",
        "tags": ["numpy", "normalization"],
        "description": """## 实现批量归一化

### 定义
x_hat = (x - mean) / sqrt(var + eps)
y = gamma * x_hat + beta

### 要求
- 输入：x (N, D), gamma (D,), beta (D,), eps=1e-5
- 沿 batch 维度（axis=0）计算均值和方差

### 示例
```python
x = np.array([[1, 2], [3, 4], [5, 6]])
gamma = np.ones(2)
beta = np.zeros(2)
result = batch_norm(x, gamma, beta)
# 每列均值为0，标准差接近1
```
""",
        "starter_code": "import numpy as np\\n\\ndef batch_norm(x, gamma, beta, eps=1e-5):\\n    \\\"\\\"\\\"批量归一化前向传播\\\"\\\"\\\"\\n    # 在此编写你的代码\\n    pass\\n",
        "test_cases": [
            {
                "input": "x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])\\ngamma = np.ones(2)\\nbeta = np.zeros(2)\\nresult = batch_norm(x, gamma, beta)",
                "validation": "mean = np.mean(result, axis=0)\\nassert np.allclose(mean, 0, atol=1e-5), f'均值应接近0, 得到{mean}'",
                "description": "基本归一化验证",
            },
            {
                "input": "np.random.seed(0)\\nx = np.random.randn(100, 10) * 5 + 3\\ngamma = np.ones(10) * 2\\nbeta = np.ones(10) * 3\\nresult = batch_norm(x, gamma, beta)",
                "validation": "mu = x.mean(axis=0)\\nvar = x.var(axis=0)\\nx_hat = (x - mu) / np.sqrt(var + 1e-5)\\nexpected = gamma * x_hat + beta\\nassert np.allclose(result, expected, atol=1e-4)",
                "description": "带 gamma/beta 的归一化",
            },
        ],
    },
    {
        "id": "numpy-004",
        "title": "实现 K-Means 聚类",
        "category": "numpy_basics",
        "difficulty": "medium",
        "tags": ["numpy", "clustering", "unsupervised"],
        "description": """## 实现 K-Means 聚类

### 算法步骤
1. 随机选择 K 个初始聚类中心
2. 分配每个点到最近中心
3. 更新中心为簇内均值
4. 重复 2-3 直到收敛

### 要求
- 输入：X (N, D), K, max_iters
- 输出：(centers, labels)
- 使用欧氏距离

### 示例
```python
X = np.array([[1,1],[1,2],[2,1],[8,8],[8,9],[9,8]])
centers, labels = kmeans(X, K=2)
```
""",
        "starter_code": "import numpy as np\\n\\ndef kmeans(X, K, max_iters=100, seed=42):\\n    \\\"\\\"\\\"K-Means 聚类\\\"\\\"\\\"\\n    np.random.seed(seed)\\n    # 在此编写你的代码\\n    pass\\n",
        "test_cases": [
            {
                "input": "X = np.array([[1.0,1.0],[1.0,2.0],[2.0,1.0],[8.0,8.0],[8.0,9.0],[9.0,8.0]])\\ncenters, labels = kmeans(X, K=2)",
                "validation": "assert labels[0]==labels[1]==labels[2], '前3个点应同簇'\\nassert labels[3]==labels[4]==labels[5], '后3个点应同簇'\\nassert labels[0]!=labels[3], '两簇应不同'",
                "description": "简单两簇分类",
            },
            {
                "input": "np.random.seed(0)\\nc1=np.random.randn(50,2)\\nc2=np.random.randn(50,2)+[10,10]\\nX=np.vstack([c1,c2])\\ncenters,labels=kmeans(X,K=2)",
                "validation": "assert len(np.unique(labels))==2\\nassert centers.shape==(2,2)",
                "description": "两簇聚类验证",
            },
        ],
    },
    {
        "id": "numpy-005",
        "title": "实现 2D 卷积",
        "category": "numpy_basics",
        "difficulty": "hard",
        "tags": ["numpy", "convolution", "cnn"],
        "description": """## 从零实现 2D 卷积

### 定义
output[i,j] = sum(input[i+m, j+n] * kernel[m, n])

### 要求
- 输入：image (H, W), kernel (kH, kW), padding=0, stride=1
- 不使用现成卷积函数
- 支持 padding 和 stride

### 输出尺寸
H_out = (H + 2*padding - kH) // stride + 1

### 示例
```python
image = np.ones((5, 5))
kernel = np.ones((3, 3))
result = conv2d(image, kernel, padding=0, stride=1)
# result shape: (3, 3), all values = 9
```
""",
        "starter_code": "import numpy as np\\n\\ndef conv2d(image, kernel, padding=0, stride=1):\\n    \\\"\\\"\\\"2D 卷积运算\\\"\\\"\\\"\\n    # 在此编写你的代码\\n    pass\\n",
        "test_cases": [
            {
                "input": "image = np.ones((5, 5))\\nkernel = np.ones((3, 3))\\nresult = conv2d(image, kernel, padding=0, stride=1)",
                "validation": "assert result.shape == (3, 3), f'形状应为(3,3), 得到{result.shape}'\\nassert np.allclose(result, 9.0), '全1输入3x3核结果应全为9'",
                "description": "基本卷积验证",
            },
            {
                "input": "image = np.ones((5, 5))\\nkernel = np.ones((3, 3))\\nresult = conv2d(image, kernel, padding=1, stride=1)",
                "validation": "assert result.shape == (5, 5), f'带padding输出应为(5,5)'\\nassert result[2,2] == 9.0",
                "description": "带 padding 的卷积",
            },
            {
                "input": "image = np.arange(36).reshape(6,6).astype(float)\\nkernel = np.ones((3,3))\\nresult = conv2d(image, kernel, padding=0, stride=2)",
                "validation": "assert result.shape == (2, 2), f'stride=2时形状应为(2,2), 得到{result.shape}'",
                "description": "带 stride 的卷积",
            },
        ],
    },
]
