// The engine in this browser: WebAssembly in web workers.

import engineUrl from '../../engine/engine.wasm?url'
import type { Engine, Question, Request, Thinking } from './types'
import type { Order, Reply } from './worker'

const netUrls = import.meta.glob<string>('../../engine/*.safetensors', {
  query: '?url',
  import: 'default',
  eager: true,
})

const netsFor = (players: number) => (players === 2 ? ['duel-', 'apex-two-'] : ['apex-four-'])

async function get(url: string): Promise<Response> {
  const answer = await fetch(url)
  if (!answer.ok) throw new Error(`Cannot load ${url}: ${answer.status} ${answer.statusText}`)
  return answer
}

let module: Promise<WebAssembly.Module> | undefined

function engineModule(): Promise<WebAssembly.Module> {
  module ??= get(engineUrl).then(async answer => WebAssembly.compile(await answer.arrayBuffer()))
  // Try again next time.
  module.catch(() => {
    module = undefined
  })
  return module
}

const nets = new Map<string, Promise<ArrayBuffer>>()

function net(url: string): Promise<ArrayBuffer> {
  let bytes = nets.get(url)
  if (!bytes) {
    bytes = get(url).then(answer => answer.arrayBuffer())
    nets.set(url, bytes)
    bytes.catch(() => nets.delete(url))
  }
  return bytes
}

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never

class EngineWorker {
  private worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
  private waiting = new Map<number, { resolve: (x: unknown) => void; reject: (e: Error) => void }>()
  private next = 1
  readonly ready: Promise<void>

  constructor(players: number) {
    this.worker.onmessage = (message: MessageEvent<Reply>) => {
      const { id, ok, error } = message.data
      const call = this.waiting.get(id)
      this.waiting.delete(id)
      if (error === undefined) call?.resolve(ok)
      else call?.reject(new Error(error))
    }
    this.worker.onerror = event => {
      for (const call of this.waiting.values()) call.reject(new Error(event.message || 'The engine stopped'))
      this.waiting.clear()
    }
    this.ready = this.load(players)
    // Whoever needs the worker sees the error; nobody has to.
    this.ready.catch(() => {})
  }

  private async load(players: number) {
    const urls = Object.entries(netUrls).filter(([path]) =>
      netsFor(players).some(start => path.includes(`/${start}`)),
    )
    await this.send({ module: await engineModule() })
    await Promise.all(
      urls.map(async ([path, url]) => {
        const name = path.slice(path.lastIndexOf('/') + 1).replace('.safetensors', '')
        await this.send({ net: name, bytes: await net(url) })
      }),
    )
  }

  private send(order: DistributiveOmit<Order, 'id'>): Promise<unknown> {
    const id = this.next++
    return new Promise((resolve, reject) => {
      this.waiting.set(id, { resolve, reject })
      this.worker.postMessage({ id, ...order })
    })
  }

  async ask<T>(request: Request): Promise<T> {
    await this.ready
    return (await this.send({ request })) as T
  }

  close() {
    this.worker.terminate()
    for (const call of this.waiting.values()) call.reject(new Error('closed'))
    this.waiting.clear()
  }
}

/** Workers that play parts of a search. All games on the page share them. */
let helpers: EngineWorker[] = []

function getHelpers(): EngineWorker[] {
  // One processor is left for the page, and one is the game's own worker.
  const wanted = Math.min(Math.max((navigator.hardwareConcurrency || 2) - 2, 0), 10)
  while (helpers.length < wanted) helpers.push(new EngineWorker(2))
  return helpers
}

export class WasmEngine implements Engine {
  private main: EngineWorker

  constructor(players: number) {
    this.main = new EngineWorker(players)
  }

  ask<T>(request: Request): Promise<T> {
    return this.main.ask<T>(request)
  }

  async search(question: Question, seconds: number, see?: (t: Thinking) => void): Promise<Thinking> {
    let state = await this.ask<Thinking>({ do: 'search', ...question })
    if (state.done) return state
    see?.(state)
    // The helpers begin the same search: it depends on nothing but the game. One that fails or
    // is slow to load does without.
    const { code } = await this.ask<{ code: string }>({ do: 'save' })
    const crew: (WasmEngine | EngineWorker)[] = [this]
    const start = async (helper: EngineWorker) => {
      await helper.ask({ do: 'open', game: code })
      await helper.ask({ do: 'search', ...question })
      crew.push(helper)
    }
    const starts = getHelpers().map(helper => start(helper).catch(() => {}))
    await Promise.race([Promise.all(starts), new Promise(resolve => setTimeout(resolve, 300))])
    const end = performance.now() + 1000 * seconds
    while (!state.done && performance.now() < end) {
      const jobs = await this.ask<[number, number][]>({ do: 'jobs' })
      const team = crew.slice(0, jobs.length)
      const share = (i: number) => Math.round((i * jobs.length) / team.length)
      const parts = await Promise.all(
        team.map((member, i) =>
          member.ask<number[]>({ do: 'run', jobs: jobs.slice(share(i), share(i + 1)) }),
        ),
      )
      state = await this.ask<Thinking>({ do: 'take', results: parts.flat() })
      see?.(state)
    }
    return state
  }

  close() {
    this.main.close()
  }
}

/** Frees the memory of the helpers, when no more searches are expected soon. */
export function restHelpers() {
  for (const helper of helpers) helper.close()
  helpers = []
}
