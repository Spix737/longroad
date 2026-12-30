// Where everything is, in units of which a hex side has 100.

import data from '../../engine/geometry.json'

export type Point = readonly [number, number]

const scale = (points: number[][]): Point[] => points.map(([x, y]) => [100 * x, 100 * y] as const)

export const HEXES = scale(data.hexes)
export const VERTICES = scale(data.vertices)
export const EDGES = data.edges as [number, number][]
export const HEX_VERTICES = data.hex_vertices
const WATER = scale(data.harbours)

/** The corners of a hex around its centre. */
export const CORNERS: Point[] = [0, 1, 2, 3, 4, 5].map(k => {
  const angle = ((60 * k - 90) * Math.PI) / 180
  return [100 * Math.cos(angle), 100 * Math.sin(angle)] as const
})

export const path = (points: readonly Point[], close = true) =>
  `M${points.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join('L')}${close ? 'Z' : ''}`

export const middle = (a: Point, b: Point): Point => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]

export const edgeMiddle = (e: number): Point => middle(VERTICES[EDGES[e][0]], VERTICES[EDGES[e][1]])

/** Degrees of an edge against the horizontal. */
export function edgeAngle(e: number): number {
  const [a, b] = EDGES[e].map(v => VERTICES[v])
  return (Math.atan2(b[1] - a[1], b[0] - a[0]) * 180) / Math.PI
}

/** The coast, as one closed line around the island. */
export const COAST: Point[] = (() => {
  const count = new Map<string, [number, number]>()
  for (const around of HEX_VERTICES)
    around.forEach((a, i) => {
      const b = around[(i + 1) % 6]
      const key = a < b ? `${a}-${b}` : `${b}-${a}`
      if (count.has(key)) count.delete(key)
      else count.set(key, [a, b])
    })
  // Every hex is walked clockwise, so the sides that are left follow each other.
  const next = new Map([...count.values()])
  const start = next.keys().next().value as number
  const line = [start]
  for (let v = next.get(start); v !== undefined && v !== start; v = next.get(v)) line.push(v)
  return line.map(v => VERTICES[v])
})()

/** Where the ferry of each harbour lands, and where its label is. */
export const PIERS = WATER.map((centre, i) => ({ centre, i }))

export function pier(harbour: number, [a, b]: [number, number]): { from: [Point, Point]; label: Point } {
  const from: [Point, Point] = [VERTICES[a], VERTICES[b]]
  const coast = middle(...from)
  const far = WATER[harbour]
  return { from, label: [coast[0] + 0.66 * (far[0] - coast[0]), coast[1] + 0.66 * (far[1] - coast[1])] }
}

/** Random numbers that are the same every time. */
export function dice(seed: number): () => number {
  let x = (seed * 2654435761 + 1013904223) >>> 0
  return () => {
    x = (x + 0x6d2b79f5) >>> 0
    let t = x
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}
