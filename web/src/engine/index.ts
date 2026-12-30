import { findServer, type Hello, ServerEngine } from './server'
import type { Engine } from './types'
import { WasmEngine } from './wasm'

export * from './types'

/** The local program behind this page, or null: then the engine runs in the browser. */
export const server: Promise<Hello | null> = findServer()

/** A new engine for games of this many players. */
export async function newEngine(players: number): Promise<Engine> {
  return (await server) ? new ServerEngine() : new WasmEngine(players)
}
