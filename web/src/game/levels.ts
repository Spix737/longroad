// The opponents on offer.

import type { Setup } from '../engine'

export interface Level {
  id: string
  name: string
  about: string
  /** The agent, in the engine's text form. */
  agent: string
  /** Elo over the easiest one, measured with `longroad ladder` (docs/results.md). */
  elo: number
}

export const DUEL: Setup = {
  board: 'standard',
  players: 2,
  rules: {
    vp_to_win: 15,
    discard_limit: 9,
    friendly_vp: 2,
    balanced_dice: true,
    max_turns: 600,
    max_proposals: 0,
  },
}

export const CLASSIC: Setup = {
  board: 'standard',
  players: 4,
  rules: {
    vp_to_win: 10,
    discard_limit: 7,
    friendly_vp: 0,
    balanced_dice: false,
    max_turns: 600,
    max_proposals: 3,
  },
}

export type Game = 'duel' | 'classic'

export const SETUPS: Record<Game, Setup> = { duel: DUEL, classic: CLASSIC }

export const LEVELS: Record<Game, Level[]> = {
  duel: [
    {
      id: 'greedy',
      name: 'Easy',
      agent: 'greedy',
      elo: 0,
      about: 'Follows a few simple rules. Good for learning.',
    },
    {
      id: 'apex',
      name: 'Medium',
      agent: 'apex',
      elo: 310,
      about: 'Apex, the four-player agent, away from home.',
    },
    {
      id: 'policy',
      name: 'Hard',
      agent: 'policy',
      elo: 730,
      about: 'A graph net that plays its first thought.',
    },
    {
      id: 'search',
      name: 'Hardest',
      agent: 'search',
      elo: 860,
      about: 'The same net, and it plays its ideas out before it moves.',
    },
  ],
  classic: [
    {
      id: 'greedy',
      name: 'Easy',
      agent: 'greedy',
      elo: 0,
      about: 'Follow a few simple rules. Good for learning.',
    },
    {
      id: 'race',
      name: 'Medium',
      agent: 'race',
      elo: 320,
      about: 'Plan whole turns by how fast they can win.',
    },
    { id: 'apex', name: 'Hard', agent: 'apex', elo: 640, about: 'Apex: plans, trades and value nets.' },
  ],
}

export function levelName(game: Game, id: string): string {
  return LEVELS[game].find(level => level.id === id)?.name ?? id
}

export function gameOf(setup: Setup): Game {
  return setup.players === 2 ? 'duel' : 'classic'
}

/** Names for the seats: people do not want to play against "seat 3". */
export function seatNames(seats: string[], me: number | null): string[] {
  const kind = (agent: string) => {
    const name = agent.split(':')[0]
    return (
      { greedy: 'Greedy', race: 'Race', apex: 'Apex', policy: 'Policy', search: 'Search', random: 'Random' }[
        name
      ] ?? agent
    )
  }
  return seats.map((seat, i) => {
    if (i === me) return 'You'
    if (seat === 'human') return seats.filter(x => x === 'human').length > 1 ? `Player ${i + 1}` : 'Player'
    const name = kind(seat)
    const same = seats.filter((x, j) => j !== me && kind(x) === name).length
    if (same === 1) return name
    return `${name} ${seats.slice(0, i + 1).filter((x, j) => j !== me && kind(x) === name).length}`
  })
}
