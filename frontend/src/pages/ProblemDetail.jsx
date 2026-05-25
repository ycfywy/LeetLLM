import { useState, useEffect } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import Editor from '@monaco-editor/react'
import ReactMarkdown from 'react-markdown'
import { fetchProblem, runCode, markSolved } from '../api'

const DIFFICULTY_LABELS = {
  easy: '简单',
  medium: '中等',
  hard: '困难',
}

export default function ProblemDetail() {
  const { id } = useParams()
  const navigate = useNavigate()
  const [problem, setProblem] = useState(null)
  const [code, setCode] = useState('')
  const [results, setResults] = useState(null)
  const [running, setRunning] = useState(false)
  const [allPassed, setAllPassed] = useState(false)

  useEffect(() => {
    loadProblem()
  }, [id])

  async function loadProblem() {
    const p = await fetchProblem(id)
    setProblem(p)
    const saved = localStorage.getItem(`code_${id}`)
    setCode(saved || p.starter_code.replace(/\\n/g, '\n'))
    setResults(null)
    setAllPassed(false)
  }

  async function handleRun() {
    setRunning(true)
    setResults(null)
    try {
      const res = await runCode(id, code)
      setResults(res.results)
      setAllPassed(res.all_passed)
      if (res.all_passed) {
        await markSolved(id)
      }
    } catch (e) {
      setResults([{ passed: false, error: '请求失败: ' + e.message, output: '' }])
    }
    setRunning(false)
  }

  function handleCodeChange(value) {
    setCode(value)
    localStorage.setItem(`code_${id}`, value)
  }

  if (!problem) {
    return <div style={{ padding: 40, textAlign: 'center', color: 'var(--text-secondary)' }}>加载中...</div>
  }

  return (
    <div className="problem-detail-page">
      <div className="lc-topbar">
        <div className="lc-nav">
          <button className="back-btn" onClick={() => navigate('/')}>返回</button>
          <button className="lc-icon-btn" onClick={() => navigate('/')}>题库</button>
          <button className="lc-icon-btn">上一题</button>
          <button className="lc-icon-btn">下一题</button>
        </div>

        <div className="lc-brand">
          <span className="lc-logo">L</span>
          <span>LeetLLM</span>
        </div>

        <div className="lc-nav">
          <button className="run-btn" onClick={handleRun} disabled={running}>
            {running ? '运行中' : '运行'}
          </button>
          <button className="submit-btn" onClick={handleRun} disabled={running}>
            提交
          </button>
        </div>
      </div>

      <div className="detail-workspace">
        <section className="lc-panel description-panel">
          <div className="panel-tabs">
            <span className="panel-tab active">题目描述</span>
            <span className="panel-tab">题解</span>
            <span className="panel-tab">提交记录</span>
          </div>

          <div className="problem-scroll">
            <div className="problem-title-row">
              <h1>{problem.title}</h1>
              <span className={`difficulty-badge ${problem.difficulty}`}>
                {DIFFICULTY_LABELS[problem.difficulty]}
              </span>
            </div>

            <div className="problem-tags">
              {problem.tags.map(tag => <span key={tag} className="tag">{tag}</span>)}
            </div>

            <div className="markdown-body">
              <ReactMarkdown>{problem.description}</ReactMarkdown>
            </div>

            {problem.test_cases && problem.test_cases.length > 0 && (
              <div className="testcase-preview">
                <h3>示例测试</h3>
                {problem.test_cases.map((tc, i) => (
                  <div key={i} className="case-chip">
                    用例 {i + 1}: {tc.description || '隐藏测试用例'}
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>

        <section className="editor-column">
          <div className="lc-panel editor-panel">
            <div className="editor-toolbar">
              <div className="editor-toolbar-left">
                <span className="editor-title">代码</span>
                <span className="language-pill">Python 3</span>
              </div>
              <div className="editor-toolbar-right">
                <button className="ghost-btn">智能模式</button>
                <button className="ghost-btn" onClick={() => setCode(problem.starter_code.replace(/\\n/g, '\n'))}>重置</button>
              </div>
            </div>

            <div className="editor-wrap">
              <Editor
                height="100%"
                language="python"
                theme="light"
                value={code}
                onChange={handleCodeChange}
                options={{
                  fontSize: 14,
                  fontFamily: "'JetBrains Mono', 'SFMono-Regular', Consolas, monospace",
                  minimap: { enabled: false },
                  scrollBeyondLastLine: false,
                  padding: { top: 14, bottom: 14 },
                  lineNumbers: 'on',
                  renderLineHighlight: 'line',
                  tabSize: 4,
                  insertSpaces: true,
                  overviewRulerBorder: false,
                  hideCursorInOverviewRuler: true,
                  scrollbar: { verticalScrollbarSize: 10, horizontalScrollbarSize: 10 },
                }}
              />
            </div>

            <div className="editor-footer">
              <span>已保存</span>
              <span>Python / NumPy / PyTorch</span>
            </div>
          </div>

          <div className="lc-panel results-panel">
            <div className="panel-tabs">
              <span className="panel-tab">测试用例</span>
              <span className="panel-tab active">测试结果</span>
            </div>

            <div className="results-body">
              {!results && <div className="empty-result">请先执行代码</div>}

              {results && allPassed && (
                <div className="all-passed">所有测试通过，已记录到个人进度</div>
              )}

              {results && results.map((r, i) => (
                <div key={i} className={`result-item ${r.passed ? 'passed' : 'failed'}`}>
                  <span className="result-icon">{r.passed ? '✓' : '×'}</span>
                  <div>
                    <div className="result-title">
                      用例 {i + 1}: {r.passed ? '通过' : '未通过'}
                    </div>
                    {(r.error || r.output) && (
                      <div className="result-message">{r.error || r.output}</div>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </section>
      </div>
    </div>
  )
}
