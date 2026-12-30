// What this browser remembers. Nothing of it is sent anywhere.

import { useSyncExternalStore } from 'react'

export type Speed = 'slow' | 'normal' | 'fast'

export interface Settings {
  speed: Speed
  /** Show everybody's chance of winning during the game. */
  chances: boolean
  /** Show what the others hold as far as the public record tells. */
  count: boolean
  /** Seconds the strongest duel agent may think about a move. */
  seconds: number
}

export interface Result {
  when: string
  game: 'duel' | 'classic'
  /** An id from levels.ts, or the name of an own bot. */
  opponent: string
  won: boolean
  draw?: boolean
  /** The part of a win that was luck, from -1 to 1. */
  luck: number | null
  /** With hints or take-backs, a game says little about strength. */
  helped: boolean
  code: string
}

export interface Unfinished {
  code: string
  players: number
  seat: number
  opponent: string
  helped: boolean
}

class Stored<T> {
  private listeners = new Set<() => void>()
  private value: T
  constructor(
    private key: string,
    usual: T,
  ) {
    this.value = usual
    try {
      const text = localStorage.getItem(key)
      if (text) {
        const read = JSON.parse(text)
        const mix = usual && typeof usual === 'object' && !Array.isArray(usual)
        this.value = mix ? { ...usual, ...read } : read
      }
    } catch {
      // Storage may be off or hold something old: the usual value is fine.
    }
  }

  get = () => this.value

  set = (value: T) => {
    this.value = value
    try {
      localStorage.setItem(this.key, JSON.stringify(value))
    } catch {
      // Then it lasts until the page is closed.
    }
    for (const listener of this.listeners) listener()
  }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }
}

export const settings = new Stored<Settings>('longroad.settings', {
  speed: 'normal',
  chances: false,
  count: false,
  seconds: 3,
})
export const results = new Stored<Result[]>('longroad.results', [])
export const unfinished = new Stored<Unfinished | null>('longroad.unfinished', null)

export function useStored<T>(stored: Stored<T>): T {
  return useSyncExternalStore(stored.subscribe, stored.get)
}
