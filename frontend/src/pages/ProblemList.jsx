import { useState, useEffect } from 'react'
import { useNavigate } from 'react-router-dom'
import { fetchProblems, fetchCategories, fetchProgress } from '../api'

const CATEGORY_LABELS = {
  numpy_basics: 'NumPy 基础',
  pytorch_tensors: 'PyTorch 张量',
  neural_networks: '神经网络',
  attention: '注意力机制',
  loss_functions: '损失函数',
  transformer: 'Transformer',
  optimizers: '优化器',
  metrics: '评估指标',
  data_processing: '数据预处理',
  reinforcement_learning: '强化学习',
  nlp: 'NLP',
  cv: '计算机视觉',
  llm_architecture: 'LLM 架构',
  efficient_inference: '高效推理',
  moe: 'MoE',
  generation: '生成采样',
  alignment_training: '训练微调',
  multimodal: '多模态',
  llm_training: 'LLM 训练',
  rlhf_alignment: 'RLHF 对齐',
  rag: 'RAG 检索',
  quantization: '量化部署',
}

const DIFFICULTY_LABELS = {
  easy: '简单',
  medium: '中等',
  hard: '困难',
}

export default function ProblemList() {
  const [problems, setProblems] = useState([])
  const [categories, setCategories] = useState([])
  const [progress, setProgress] = useState({})
  const [selectedCategory, setSelectedCategory] = useState(null)
  const [selectedDifficulty, setSelectedDifficulty] = useState(null)
  const navigate = useNavigate()

  useEffect(() => {
    loadData()
  }, [selectedCategory, selectedDifficulty])

  async function loadData() {
    const [probs, cats, prog] = await Promise.all([
      fetchProblems(selectedCategory, selectedDifficulty),
      fetchCategories(),
      fetchProgress(),
    ])
    setProblems(probs)
    setCategories(cats)
    setProgress(prog.solved || {})
  }

  const solvedCount = Object.keys(progress).length
  const totalCount = problems.length
  const progressPercent = totalCount ? Math.min(100, Math.round((solvedCount / totalCount) * 100)) : 0

  return (
    <div className="problem-list-page">
      <div className="lc-topbar">
        <div className="lc-brand">
          <span className="lc-logo">L</span>
          <span>LeetLLM</span>
        </div>
        <div className="lc-nav">
          <span>AI 算法题库</span>
          <button className="ghost-btn">个人练习</button>
        </div>
      </div>

      <main className="list-shell">
        <section className="list-hero">
          <div className="hero-card">
            <div className="hero-eyebrow">大模型算法实现训练</div>
            <h1>像刷 LeetCode 一样练 AI Coding</h1>
            <p>
              题目覆盖 NumPy、PyTorch、Attention、Transformer、损失函数、优化器和数据处理。
              每道题都可以直接运行测试用例，并自动记录你的通过状态。
            </p>
          </div>

          <div className="stat-card">
            <div className="stat-number">{solvedCount}<span style={{ color: 'var(--text-tertiary)', fontSize: 18 }}> / {totalCount}</span></div>
            <div className="stat-label">当前筛选下已通过题目</div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${progressPercent}%` }} />
            </div>
          </div>
        </section>

        <section className="filters-card">
          <div className="filter-row">
            <div className="filter-label">分类</div>
            <div className="filters">
              <button
                className={`filter-btn ${!selectedCategory ? 'active' : ''}`}
                onClick={() => setSelectedCategory(null)}
              >
                全部
              </button>
              {categories.map(cat => (
                <button
                  key={cat}
                  className={`filter-btn ${selectedCategory === cat ? 'active' : ''}`}
                  onClick={() => setSelectedCategory(selectedCategory === cat ? null : cat)}
                >
                  {CATEGORY_LABELS[cat] || cat}
                </button>
              ))}
            </div>
          </div>

          <div className="filter-row">
            <div className="filter-label">难度</div>
            <div className="filters">
              <button
                className={`filter-btn ${!selectedDifficulty ? 'active' : ''}`}
                onClick={() => setSelectedDifficulty(null)}
              >
                全部
              </button>
              {['easy', 'medium', 'hard'].map(d => (
                <button
                  key={d}
                  className={`filter-btn ${selectedDifficulty === d ? 'active' : ''}`}
                  onClick={() => setSelectedDifficulty(selectedDifficulty === d ? null : d)}
                >
                  {DIFFICULTY_LABELS[d]}
                </button>
              ))}
            </div>
          </div>
        </section>

        <section className="table-card">
          <table className="problem-table">
            <thead>
              <tr>
                <th style={{ width: 64 }}>状态</th>
                <th>题目</th>
                <th style={{ width: 140 }}>分类</th>
                <th style={{ width: 92 }}>难度</th>
                <th>标签</th>
              </tr>
            </thead>
            <tbody>
              {problems.map((p, index) => (
                <tr key={p.id} onClick={() => navigate(`/problem/${p.id}`)}>
                  <td>
                    {progress[p.id] ? <span className="solved-icon">✓</span> : <span className="unsolved-dot" />}
                  </td>
                  <td className="title-cell">
                    <span className="problem-id">{String(index + 1).padStart(3, '0')}</span>
                    {p.title}
                  </td>
                  <td className="category-text">{CATEGORY_LABELS[p.category] || p.category}</td>
                  <td>
                    <span className={`difficulty-badge ${p.difficulty}`}>
                      {DIFFICULTY_LABELS[p.difficulty]}
                    </span>
                  </td>
                  <td>
                    {p.tags.slice(0, 4).map(tag => (
                      <span key={tag} className="tag">{tag}</span>
                    ))}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      </main>
    </div>
  )
}
