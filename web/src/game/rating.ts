// How strong the player is, from finished games. The luck is taken out of every result, so a
// few games already say something. The method is that of `longroad match`.

import { type Game, LEVELS } from './levels'
import type { Result } from './store'

export interface Rating {
  games: number
  wins: number
  /** Null while there are too few games that count. */
  elo: { value: number; low: number; high: number } | null
}

function elo(share: number, players: number): number {
  const p = Math.min(Math.max(share, 0.01), 0.99)
  return 400 * Math.log10(((players - 1) * p) / (1 - p))
}

/** The rating on the scale of the levels, from the games of one kind. */
export function rate(all: Result[], game: Game): Rating {
  const players = game === 'duel' ? 2 : 4
  const mine = all.filter(r => r.game === game)
  const rating: Rating = { games: mine.length, wins: mine.filter(r => r.won).length, elo: null }
  // Each game gives an estimate against its own opponent. They are averaged by weight on the
  // Elo scale around that opponent.
  const groups = LEVELS[game].flatMap(level => {
    const games = mine.filter(r => r.opponent === level.id && !r.helped && r.luck !== null)
    if (games.length < 3) return []
    const shares = games.map(r => (r.won ? 1 : r.draw ? 1 / players : 0) - (r.luck ?? 0))
    const mean = shares.reduce((a, b) => a + b, 0) / shares.length
    // The spread of so few games is a poor guess: 0.4 is what long matches show.
    const error = 0.4 / Math.sqrt(shares.length)
    const [low, value, high] = [mean - error, mean, mean + error].map(x => level.elo + elo(x, players))
    return [{ value, error: Math.max((high - low) / 2, 1) }]
  })
  if (groups.length === 0) return rating
  const weight = groups.reduce((sum, g) => sum + 1 / g.error ** 2, 0)
  const value = groups.reduce((sum, g) => sum + g.value / g.error ** 2, 0) / weight
  const wide = 1.96 / Math.sqrt(weight)
  rating.elo = { value, low: value - wide, high: value + wide }
  return rating
}
