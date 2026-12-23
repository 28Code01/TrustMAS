import { useEffect, useReducer, useState } from 'react'
import { solve } from './api.js'
import example from './example.json'
import { applyEvent, explainEvidence, formatNumber, newRun, sameNumber } from './run.js'

const QUESTIONS = {
  Pens: 'A shop sells pens at 12 rupees each. Riya buys 7 pens and pays with a 100 rupee note. How much change does she get?',
  Stairs: 'John climbs up 9 flights of stairs. Each flight is 10 feet. If each step is 18 inches, how many steps does he climb up?',
  Savings: 'Aman saves 150 rupees a week. After 8 weeks he spends a quarter of his savings. How many rupees are left?',
}

// scripts/final_eval.py --n 300: correct answers out of 300 test questions
const SCORES = [
  ['Simple rule: trust code', 256],
  ['TrustMAS', 255],
  ['Majority vote', 250],
  ['qwen2.5:3b alone', 242],
  ['llama3.2:3b alone', 231],
  ['gemma2:2b alone', 193],
]

const savedRun = { ...applyEvent(newRun(example.question), example.result), saved: true }

function reducer(run, action) {
  return action.type === 'ask' ? newRun(action.question) : applyEvent(run, action)
}

function useElapsed(running) {
  const [seconds, setSeconds] = useState(0)
  useEffect(() => {
    if (!running) return
    setSeconds(0)
    const start = Date.now()
    const id = setInterval(() => setSeconds(Math.floor((Date.now() - start) / 1000)), 1000)
    return () => clearInterval(id)
  }, [running])
  return seconds
}

function Step({ title, state, value, failed }) {
  return (
    <div className={`step ${state}`}>
      <span>{title}</span>
      <strong>{state === 'done' ? (formatNumber(value) ?? failed) : state === 'working' ? <i>Working</i> : 'Waiting'}</strong>
    </div>
  )
}

function Lane({ name, lane = {}, working, winner }) {
  const active = working?.worker === name
  const stateOf = (step, done) => (done ? 'done' : active && working.step === step ? 'working' : 'idle')
  const agrees = sameNumber(lane.cot, lane.code)
  const wins = winner !== null && winner !== undefined && sameNumber(lane.cot, winner)
  return (
    <article className={`lane ${active ? 'active' : ''}`}>
      <h3>{name}</h3>
      <Step title="Works it out in words" state={stateOf('reasoning', lane.reasoned)} value={lane.cot} failed="No number" />
      <Step title="Writes a program" state={stateOf('code', lane.coded)} value={lane.code} failed="Failed" />
      <p className={`check ${lane.coded ? (agrees ? 'yes' : 'no') : ''}`}>
        {!lane.coded ? 'Not checked yet'
          : agrees ? (lane.again ? 'Both match, on the second try' : 'Both match')
            : wins ? 'No match, but its reasoning agrees with the final answer' : 'No match'}
      </p>
      {lane.reasoned && (
        <details><summary>Read its reasoning</summary><p className="text">{lane.text.replaceAll('**', '').trim()}</p></details>
      )}
      {lane.coded && (
        <details><summary>See its program</summary><pre><code>{lane.program || 'No program was written.'}</code></pre></details>
      )}
    </article>
  )
}

function Verdict({ result }) {
  const answer = formatNumber(result.answer)
  const top = Math.max(...result.ranking.map((r) => r.trust), 0.001)
  return (
    <section className="verdict">
      <div className="inner">
        <div>
          <h2>Final answer</h2>
          <p className="answer">{answer ?? 'None'}</p>
          <p className={`stamp ${result.verified ? '' : 'unsure'}`}>
            {answer === null ? 'No model gave a number'
              : result.verified ? 'Confirmed by code' : 'Not confirmed by code, so be careful'}
          </p>
        </div>
        {result.ranking.length > 0 && (
          <div>
            <h2>Why this answer won</h2>
            <ol>
              {result.ranking.map((r, i) => (
                <li key={i}>
                  <div className="row"><strong>{formatNumber(r.answer)}</strong><span>trust {r.trust.toFixed(1)}</span></div>
                  <div className="track"><div style={{ width: `${Math.max(0, (r.trust / top) * 100)}%` }} /></div>
                  {r.evidence.map((e) => <p key={e}>{explainEvidence(e)}</p>)}
                </li>
              ))}
            </ol>
            <p className="note">
              Percentages show how often that kind of evidence was right on 300 training questions. The
              trust score combines them, with extra weight when models agree.
            </p>
          </div>
        )}
      </div>
    </section>
  )
}

function Scores() {
  return (
    <section className="scores">
      <div className="inner">
        <div>
          <h2>Together, three small models get 85% right</h2>
          <p>Each method answered the same 300 test questions from GSM8K, a set of school maths word problems.</p>
          <p>
            The 1.7-point lead over majority vote is too small to rule out luck (p = 0.33). A simple rule that
            prefers answers confirmed by code does just as well, so the code check matters most.
          </p>
        </div>
        <ul>
          {SCORES.map(([name, correct]) => (
            <li key={name} className={name === 'TrustMAS' ? 'ours' : ''}>
              <span>{name}</span>
              <div className="track"><div style={{ width: `${correct / 3}%` }} /></div>
              <strong>{(correct / 3).toFixed(1)}%</strong>
            </li>
          ))}
        </ul>
      </div>
    </section>
  )
}

export default function App() {
  const [question, setQuestion] = useState('')
  const [run, dispatch] = useReducer(reducer, savedRun)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const seconds = useElapsed(busy)

  async function submit(e) {
    e.preventDefault()
    const asked = question.trim()
    if (busy || asked.length < 5) return
    setBusy(true)
    setError('')
    dispatch({ type: 'ask', question: asked })
    try {
      await solve(asked, dispatch)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const status = run.rechecking ? 'No program confirmed the answer, so the models are trying again'
    : run.working ? `${run.working.worker} is ${run.working.step === 'code' ? 'writing a program' : 'working it out'}`
      : 'Starting'

  return (
    <>
      <header>
        <div className="inner">
          <div>
            <h1>TrustMAS</h1>
            <p>Three small AI models solve the same maths problem. Each one checks itself with code, and the most trusted answer wins.</p>
          </div>
          <form onSubmit={submit}>
            <label htmlFor="question">Ask a maths word problem</label>
            <textarea
              id="question" rows="3" maxLength={2000} value={question} disabled={busy}
              placeholder="The answer should be a number"
              onChange={(e) => setQuestion(e.target.value)}
            />
            <div className="actions">
              <button className="primary" disabled={busy || question.trim().length < 5}>{busy ? 'Solving…' : 'Solve'}</button>
              {Object.entries(QUESTIONS).map(([name, text]) => (
                <button key={name} type="button" disabled={busy} onClick={() => setQuestion(text)}>{name}</button>
              ))}
            </div>
          </form>
        </div>
      </header>

      <main>
        {error && <p className="error" role="alert">{error}</p>}
        <div className="asked">
          <p className="tag" role="status">{busy ? status : run.saved ? 'Saved example from a real run' : 'Your question'}</p>
          {busy && <p className="timer">{seconds} s</p>}
          <h2>{run.question}</h2>
        </div>
        <div className="lanes">
          {run.workers.map((w) => (
            <Lane key={w} name={w} lane={run.lanes[w]} working={run.working} winner={run.result?.answer} />
          ))}
        </div>
      </main>
      {run.result && <Verdict result={run.result} />}
      <Scores />
    </>
  )
}
