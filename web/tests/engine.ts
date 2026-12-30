// The engine as the browser runs it, without the worker around it.

import { readdirSync, readFileSync } from 'node:fs'
import type { Request } from '../src/engine/types'

const folder = new URL('../engine/', import.meta.url)

export async function loadEngine(nets = true): Promise<<T>(request: Request) => T> {
  const decode = (at: number, length: number) =>
    new TextDecoder().decode(new Uint8Array(engine.memory.buffer, at, length))
  let failure = ''
  const failed = (at: number, length: number) => {
    failure = decode(at, length)
  }
  const { instance } = await WebAssembly.instantiate(readFileSync(new URL('engine.wasm', folder)), {
    page: { failed },
  })
  // biome-ignore lint/suspicious/noExplicitAny: the exports have no types
  const engine = instance.exports as any
  const put = (bytes: Uint8Array): [number, number] => {
    const at = engine.alloc(bytes.length)
    new Uint8Array(engine.memory.buffer, at, bytes.length).set(bytes)
    return [at, bytes.length]
  }
  const encode = (text: string) => put(new TextEncoder().encode(text))
  if (nets)
    for (const file of readdirSync(folder).filter(name => name.endsWith('.safetensors'))) {
      const length = engine.add_net(
        ...encode(file.replace('.safetensors', '')),
        ...put(readFileSync(new URL(file, folder))),
      )
      if (length > 0) throw new Error(decode(engine.answer_at(), length))
    }
  return request => {
    let length: number
    try {
      length = engine.answer(...encode(JSON.stringify(request)))
    } catch (e) {
      throw new Error(failure || String(e))
    }
    const answer = JSON.parse(decode(engine.answer_at(), length))
    if (answer.error !== undefined) throw new Error(answer.error)
    return answer.ok
  }
}
