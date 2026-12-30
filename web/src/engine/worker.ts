// Runs one engine. Messages come from wasm.ts.

import type { Request } from './types'

interface Exports {
  memory: WebAssembly.Memory
  alloc(length: number): number
  add_net(name: number, nameLength: number, bytes: number, length: number): number
  answer(request: number, length: number): number
  answer_at(): number
}

export type Order = { id: number } & (
  | { module: WebAssembly.Module }
  | { net: string; bytes: ArrayBuffer }
  | { request: Request }
)
export type Reply = { id: number; ok?: unknown; error?: string }

let engine: Exports
let failure = ''

function text(at: number, length: number): string {
  return new TextDecoder().decode(new Uint8Array(engine.memory.buffer, at, length))
}

function put(bytes: Uint8Array): [number, number] {
  const at = engine.alloc(bytes.length)
  new Uint8Array(engine.memory.buffer, at, bytes.length).set(bytes)
  return [at, bytes.length]
}

async function carryOut(order: Order): Promise<unknown> {
  if ('module' in order) {
    const failed = (at: number, length: number) => {
      failure = text(at, length)
    }
    const instance = await WebAssembly.instantiate(order.module, { page: { failed } })
    engine = instance.exports as unknown as Exports
    return null
  }
  const encoder = new TextEncoder()
  if ('net' in order) {
    const length = engine.add_net(...put(encoder.encode(order.net)), ...put(new Uint8Array(order.bytes)))
    if (length > 0) throw new Error(text(engine.answer_at(), length))
    return null
  }
  const length = engine.answer(...put(encoder.encode(JSON.stringify(order.request))))
  const answer = JSON.parse(text(engine.answer_at(), length))
  if (answer.error !== undefined) throw new Error(answer.error)
  return answer.ok
}

// One after the other.
let last: Promise<unknown> = Promise.resolve()

self.onmessage = (message: MessageEvent<Order>) => {
  const order = message.data
  last = last.then(async () => {
    let reply: Reply
    try {
      reply = { id: order.id, ok: await carryOut(order) }
    } catch (e) {
      reply = { id: order.id, error: failure || (e instanceof Error ? e.message : String(e)) }
    }
    self.postMessage(reply)
  })
}
