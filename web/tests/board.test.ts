import { expect, it } from 'vitest'
import { COAST, EDGES, HEX_VERTICES, HEXES, VERTICES } from '../src/board/geometry'

const far = (a: readonly number[], b: readonly number[]) => Math.hypot(a[0] - b[0], a[1] - b[1])

it('draws the island the engine plays on', () => {
  expect([HEXES.length, VERTICES.length, EDGES.length]).toEqual([19, 54, 72])
  for (const [a, b] of EDGES) expect(far(VERTICES[a], VERTICES[b])).toBeCloseTo(100, 0)
  HEX_VERTICES.forEach((around, h) => {
    expect(new Set(around).size).toBe(6)
    for (const v of around) expect(far(HEXES[h], VERTICES[v])).toBeCloseTo(100, 0)
  })
})

it('has one coast of thirty corners', () => {
  expect(new Set(COAST.map(String)).size).toBe(30)
})
