// The engine of `longroad serve`: native code on the same computer.

import type { Engine, OwnBot, Question, Request, Thinking } from './types'

export interface Hello {
  name: 'longroad'
  version: string
  /** The website, where others can see a game too. */
  site: string
  threads: number
  bots: OwnBot[]
}

/** Whether the page comes from `longroad serve`. */
export async function findServer(): Promise<Hello | null> {
  // Sites on the web have no engine behind them; asking would only be an error in the console.
  if (!['localhost', '127.0.0.1', '[::1]'].includes(location.hostname) && location.protocol === 'https:')
    return null
  try {
    const answer = await fetch('./api/hello')
    const hello = (await answer.json()) as Hello
    return hello.name === 'longroad' ? hello : null
  } catch {
    return null
  }
}

export class ServerEngine implements Engine {
  private url = `./api/session/${crypto.randomUUID()}`

  async ask<T>(request: Request): Promise<T> {
    let answer: Response
    try {
      answer = await fetch(this.url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      })
    } catch {
      throw new Error('longroad does not answer. Is it still running?')
    }
    if (!answer.ok) throw new Error(await answer.text())
    const { ok, error } = await answer.json()
    if (error !== undefined) throw new Error(error)
    return ok as T
  }

  async search(question: Question, seconds: number, see?: (t: Thinking) => void): Promise<Thinking> {
    let state = await this.ask<Thinking>({ do: 'search', ...question })
    const end = performance.now() + 1000 * seconds
    while (!state.done && performance.now() < end) {
      see?.(state)
      state = await this.ask<Thinking>({ do: 'step', seconds: 0.2 })
    }
    return state
  }

  close() {}
}
