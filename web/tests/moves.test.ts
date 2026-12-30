import { expect, describe as group, it } from 'vitest'
import type { Event } from '../src/engine/types'
import { describe, nameCards, nameMove, parse, placeOf, writeCards } from '../src/game/moves'

const names = ['You', 'Apex']
const event = (move: string, more: Partial<Event> = {}): Event => ({
  by: 0,
  move,
  cards: [null, null],
  ...more,
})

group('moves', () => {
  it('reads every kind', () => {
    expect(parse('settlement 12')).toEqual({ kind: 'settlement', at: 12 })
    expect(parse('robber 3 1')).toEqual({ kind: 'robber', at: 3, from: 1 })
    expect(parse('robber 3')).toEqual({ kind: 'robber', at: 3, from: undefined })
    expect(parse('plenty wood ore')).toEqual({ kind: 'plenty', take: ['wood', 'ore'] })
    expect(parse('plenty wood')).toEqual({ kind: 'plenty', take: ['wood'] })
    expect(parse('bank sheep brick')).toEqual({ kind: 'bank', give: 'sheep', get: 'brick' })
    expect(parse('offer 1wood+2brick for 1ore')).toEqual({
      kind: 'offer',
      give: [1, 2, 0, 0, 0],
      get: [0, 0, 0, 0, 1],
    })
    expect(parse('end')).toEqual({ kind: 'end' })
  })

  it('writes cards as the engine reads them', () => {
    expect(writeCards([1, 2, 0, 0, 1])).toBe('1wood+2brick+1ore')
    expect(nameCards([1, 2, 0, 0, 1])).toBe('1 wood, 2 brick and 1 ore')
    expect(nameCards([0, 0, 0, 0, 0])).toBe('nothing')
  })

  it('knows where a move is', () => {
    expect(placeOf('city 5')).toEqual({ on: 'vertex', at: 5 })
    expect(placeOf('road 70')).toEqual({ on: 'edge', at: 70 })
    expect(placeOf('robber 18 0')).toEqual({ on: 'hex', at: 18 })
    expect(placeOf('buy')).toBeNull()
  })

  it('names moves and tells what happened', () => {
    expect(nameMove('robber 3 1', names)).toBe('Robber, steal from Apex')
    expect(nameMove('bank sheep ore', names)).toBe('Trade sheep for ore with the bank')
    expect(describe(event('end'), names)).toBeNull()
    expect(
      describe(
        event('roll', {
          roll: 8,
          cards: [
            [1, 0, 0, 0, 0],
            [0, 0, 0, 2, 0],
          ],
        }),
        names,
      ),
    ).toBe('rolled 8: You +1 wood; Apex +2 wheat')
    expect(
      describe(
        event('robber 4 0', {
          by: 1,
          cards: [
            [0, 0, -1, 0, 0],
            [0, 0, 1, 0, 0],
          ],
        }),
        names,
      ),
    ).toBe('moved the robber and stole sheep from you')
  })
})
