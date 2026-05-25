const API_BASE = '/api'

export async function fetchProblems(category = null, difficulty = null) {
  const params = new URLSearchParams()
  if (category) params.append('category', category)
  if (difficulty) params.append('difficulty', difficulty)
  const res = await fetch(`${API_BASE}/problems/?${params}`)
  return res.json()
}

export async function fetchProblem(id) {
  const res = await fetch(`${API_BASE}/problems/${id}`)
  return res.json()
}

export async function fetchCategories() {
  const res = await fetch(`${API_BASE}/problems/categories`)
  return res.json()
}

export async function runCode(problemId, code) {
  const res = await fetch(`${API_BASE}/run/`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ problem_id: problemId, code }),
  })
  return res.json()
}

export async function fetchProgress() {
  const res = await fetch(`${API_BASE}/progress/`)
  return res.json()
}

export async function markSolved(problemId) {
  const res = await fetch(`${API_BASE}/progress/solve`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ problem_id: problemId }),
  })
  return res.json()
}
