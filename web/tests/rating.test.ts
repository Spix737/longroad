import { expect, it } from 'vitest'
import { LEVELS, seatNames } from '../src/game/levels'
import { rate } from '../src/game/rating'
import type { Result } from '../src/game/store'

const result = (more: Partial<Result>): Result => ({
  when: '',
  game: 'duel',
  opponent: 'apex',
  won: false,
  luck: 0,
  helped: false,
  code: '',
  ...more,
})

it('rates even results at the strength of the opponent', () => {
  const games = Array.from({ length: 20 }, (_, i) => result({ won: i % 2 === 0 }))
  const { games: n, wins, elo } = rate(games, 'duel')
  expect([n, wins]).toEqual([20, 10])
  const apex = LEVELS.duel.find(level => level.id === 'apex')?.elo ?? 0
  expect(elo?.value).toBeCloseTo(apex)
  expect(elo?.low).toBeLessThan(apex)
  expect(elo?.high).toBeGreaterThan(apex)
})

it('takes luck out of the results', () => {
  const lucky = Array.from({ length: 10 }, () => result({ won: true, luck: 0.4 }))
  const even = Array.from({ length: 10 }, () => result({ won: true, luck: 0 }))
  expect(rate(lucky, 'duel').elo?.value ?? 0).toBeLessThan(rate(even, 'duel').elo?.value ?? 0)
})

it('needs a few games played without help', () => {
  expect(rate([result({}), result({})], 'duel').elo).toBeNull()
  expect(
    rate(
      Array.from({ length: 9 }, () => result({ helped: true })),
      'duel',
    ).elo,
  ).toBeNull()
})

it('tells the players apart', () => {
  expect(seatNames(['apex', 'human', 'race', 'apex'], 1)).toEqual(['Apex 1', 'You', 'Race', 'Apex 2'])
  expect(seatNames(['policy:net=x', 'human'], 1)).toEqual(['Policy', 'You'])
})
