// The state of one question, built up from the backend's events.
export const MODELS = ['qwen2.5:3b', 'llama3.2:3b', 'gemma2:2b']

export function newRun(question = '') {
  return { question, workers: MODELS, lanes: {}, working: null, rechecking: false, result: null }
}

export function applyEvent(run, e) {
  const patch = (worker, values) => ({ ...run.lanes, [worker]: { ...run.lanes[worker], ...values } })
  switch (e.type) {
    case 'start':
      return { ...run, workers: e.workers }
    case 'working':
      return { ...run, working: { worker: e.worker, step: e.step } }
    case 'reasoning':
      return { ...run, working: null, lanes: patch(e.worker, { reasoned: true, cot: e.cot, text: e.text }) }
    case 'code':
      return { ...run, working: null, lanes: patch(e.worker, { coded: true, code: e.code, program: e.program }) }
    case 'recheck':
      return { ...run, rechecking: true }
    case 'result': {
      const lanes = {}
      for (const w of Object.keys(e.workers)) {
        lanes[w] = {
          reasoned: true, coded: true, ...e.workers[w],
          text: e.reasoning[w], program: e.programs[w], again: e.reverified_workers.includes(w),
        }
      }
      return { ...run, lanes, working: null, rechecking: false, result: e }
    }
    default:
      return run
  }
}

export function formatNumber(x) {
  if (x === null || x === undefined || x === '') return null
  const n = Number(String(x).replaceAll(',', ''))
  return Number.isFinite(n) ? n.toLocaleString('en-IN', { maximumFractionDigits: 4 }) : String(x)
}

export function sameNumber(a, b) {
  const x = formatNumber(a)
  return x !== null && x === formatNumber(b)
}

// "qwen2.5:3b CoT +code (98%)" -> "qwen2.5:3b: reasoning confirmed by its code (98%)"
const EVIDENCE = {
  'CoT +code': 'reasoning confirmed by its code',
  CoT: 'reasoning only',
  code: 'code only',
}

export function explainEvidence(text) {
  return text.replace(/ (CoT \+code|CoT|code) \(/, (_, kind) => `: ${EVIDENCE[kind]} (`)
}
