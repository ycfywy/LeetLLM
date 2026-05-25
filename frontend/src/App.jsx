import { Routes, Route } from 'react-router-dom'
import ProblemList from './pages/ProblemList'
import ProblemDetail from './pages/ProblemDetail'

function App() {
  return (
    <div className="app">
      <Routes>
        <Route path="/" element={<ProblemList />} />
        <Route path="/problem/:id" element={<ProblemDetail />} />
      </Routes>
    </div>
  )
}

export default App
