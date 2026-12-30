// Looks at a finished game again: chances, luck and mistakes.

import type { Engine, Event, Move, Opinion, Table, Thinking } from '../engine'
import { sorted } from './table'

export interface Mistake {
  /** The number of the move. */
  at: number
  played: Move
  better: Move
  /** What it cost, in chances of winning. */
  loss: number
}

/** Everybody's chance before every move and at the end, handed over a few at a time. There are
 *  none in the setup of a game of four. */
export async function followChances(
  engine: Engine,
  moves: number,
  see: (chances: (number[] | null)[]) => void,
  alive: () => boolean,
) {
  const out: (number[] | null)[] = []
  for (let at = 0; at <= moves; at++) {
    if (!alive()) return
    out.push(await engine.ask<number[] | null>({ do: 'chances', seat: null, at }))
    if (at % 25 === 0 || at === moves) see([...out])
  }
}

/** The luck of every seat in the whole game. */
export async function sumLuck(
  engine: Engine,
  moves: number,
  seats: number,
  alive: () => boolean,
): Promise<number[]> {
  const sum = Array(seats).fill(0)
  for (let at = 0; at < moves && alive(); at++) {
    const part = await engine.ask<number[]>({ do: 'luck', at })
    part.forEach((x, seat) => {
      sum[seat] += x
    })
  }
  return sum
}

/** The decisions of a seat that cost it something. */
export async function findMistakes(
  engine: Engine,
  events: Event[],
  seat: number,
  duel: boolean,
  see: (mistakes: Mistake[], done: number, of: number) => void,
  alive: () => boolean,
) {
  const mine = events.flatMap((event, at) => (event.by === seat ? [at] : []))
  const found: Mistake[] = []
  for (const [i, at] of mine.entries()) {
    if (!alive()) return
    see([...found], i, mine.length)
    const played = events[at].move
    // Offers are not judged, and without a choice there is no mistake.
    if (played.startsWith('offer')) continue
    const { legal } = await engine.ask<Table>({ do: 'view', seat: null, at })
    if (legal.length < 2) continue
    const opinions = duel
      ? await searchOne(engine, at, played)
      : await engine.ask<Opinion[]>({ do: 'advise', at, also: played })
    const [best] = opinions
    const own = opinions.find(o => o.move === played)
    if (!best || !own || best.move === played) continue
    const loss = best.chance - own.chance
    // Less than that is within the error of the judgement.
    if (loss > Math.max(0.02, (best.error ?? 0) + (own.error ?? 0)))
      found.push({ at, played, better: best.move, loss })
  }
  see([...found], mine.length, mine.length)
}

async function searchOne(engine: Engine, at: number, played: Move): Promise<Opinion[]> {
  const first = await engine.ask<Thinking>({ do: 'search', at, also: played })
  const own = first.candidates.find(c => c.move === played)
  // The policy is as good as sure of it.
  if (own && own.probability > 0.9) return []
  return sorted(await engine.search({ at, also: played }, 0.8))
}
