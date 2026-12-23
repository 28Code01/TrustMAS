// Asks one question. onEvent is called for every step the backend reports.
export async function solve(question, onEvent) {
  let res
  try {
    res = await fetch('/api/solve/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    })
  } catch {
    throw new Error('The connection was lost. Check that the frontend server is still running.')
  }
  if (!res.ok) {
    const body = await res.json().catch(() => null)
    if (typeof body?.detail === 'string') throw new Error(body.detail)
    if (res.status === 422) throw new Error('The question must be between 5 and 2000 characters.')
    if (!body) throw new Error('The backend did not answer. Start it on port 8000, then try again.')
    throw new Error(`The backend returned an error (${res.status}).`)
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let finished = false
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop()
      for (const line of lines) {
        if (!line.trim()) continue
        const event = JSON.parse(line)
        if (event.type === 'error') throw new Error(event.detail)
        if (event.type === 'result') finished = true
        onEvent(event)
      }
    }
  } catch (err) {
    if (err instanceof TypeError) throw new Error('The backend stopped before it finished. Try again.')
    throw err
  }
  if (!finished) throw new Error('The backend stopped before it finished. Try again.')
}
