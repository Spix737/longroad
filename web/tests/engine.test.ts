import { readFileSync } from 'node:fs'
import { beforeAll, describe, expect, it } from 'vitest'
import type { Opened, Request, Table, Thinking } from '../src/engine/types'
import { DUEL } from '../src/game/levels'
import { loadEngine } from './engine'

const golden = readFileSync(new URL('../../crates/longroad-cli/tests/golden.jsonl', import.meta.url), 'utf8')
  .trim()
  .split('\n')
  .map(line => JSON.parse(line) as { play: string; code: string })

let ask: <T>(request: Request) => T
beforeAll(async () => {
  ask = await loadEngine()
})

describe('the engine in the browser', () => {
  // The same file is played by the native program on every kind of processor.
  it.each(golden)('plays "$play" like the native one', ({ code }) => {
    const { setup, seats, seed } = ask<Opened & { seed: number }>({ do: 'open', game: code })
    ask<Opened>({ do: 'new', setup, seed, seats })
    let table = ask<Table>({ do: 'view', seat: null })
    while (!table.position.over)
      table = ask<Table>({ do: 'play', move: ask<string>({ do: 'think' }), seat: null })
    expect(ask<{ code: string }>({ do: 'save' }).code).toBe(code)
  })

  it('shares a search among several workers', async () => {
    const other = await loadEngine()
    const game = golden.find(g => g.play.startsWith('policy policy'))?.code ?? ''
    const run = (team: (typeof ask)[]) => {
      let state: Thinking | undefined
      for (const member of team) {
        member({ do: 'open', game })
        state = member<Thinking>({ do: 'search', at: 41, options: 'worlds=4' })
      }
      while (state && !state.done) {
        const jobs = team[0]<[number, number][]>({ do: 'jobs' })
        const half = Math.ceil(jobs.length / team.length)
        const results = team.flatMap((member, i) =>
          member<number[]>({ do: 'run', jobs: jobs.slice(i * half, (i + 1) * half) }),
        )
        state = team[0]<Thinking>({ do: 'take', results })
      }
      return state
    }
    const alone = run([ask])
    expect(alone?.worlds).toBeGreaterThan(0)
    expect(run([ask, other])).toEqual(alone)
  })

  it('answers mistakes with a reason and goes on', () => {
    ask<Opened>({ do: 'new', setup: DUEL, seed: 1, seats: ['human', 'greedy'] })
    expect(() => ask({ do: 'play', move: 'roll', seat: 0 })).toThrow(/roll/)
    expect(() => ask({ do: 'play', move: 'fly 7', seat: 0 })).toThrow(/fly/)
    expect(() => ask({ do: 'open', game: 'not a game' })).toThrow()
    expect(ask<Table>({ do: 'view', seat: 0 }).position.over).toBe(false)
  })

  it('does not show what a player cannot know', () => {
    const game = golden.find(g => g.play.startsWith('policy policy'))?.code ?? ''
    ask<Opened>({ do: 'open', game })
    const { position } = ask<Table>({ do: 'view', seat: 0, at: 120 })
    expect(position.over).toBe(false)
    expect(position.players[0].hand).toBeTruthy()
    expect(position.players[1].hand).toBeFalsy()
    expect(position.players[1].development_hand).toBeFalsy()
  })

  it('has chances that add up, and none before a race of four has begun', () => {
    const four = golden.find(g => g.play.startsWith('apex apex apex apex'))?.code ?? ''
    ask<Opened>({ do: 'open', game: four })
    expect(ask({ do: 'chances', seat: null, at: 3 })).toBeNull()
    const chances = ask<number[]>({ do: 'chances', seat: null, at: 60 })
    expect(chances.reduce((a, b) => a + b, 0)).toBeCloseTo(1)
    const luck = ask<number[]>({ do: 'luck', at: 16 })
    expect(luck).toHaveLength(4)
  })
})
