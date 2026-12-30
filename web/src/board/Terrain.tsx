// Land, drawn the way maps draw it.

import { memo } from 'react'
import type { Resource } from '../engine'
import { CORNERS, dice, type Point, path } from './geometry'

/** Even places on a hex with a little disorder, except where the milestone stands. */
function places(random: () => number, step: number, free: number): Point[] {
  const out: Point[] = []
  for (let row = -5; row <= 5; row++)
    for (let col = -5; col <= 5; col++) {
      const x = (col + (row % 2 ? 0.5 : 0)) * step + (random() - 0.5) * step * 0.45
      const y = row * step * 0.8 + (random() - 0.5) * step * 0.35
      // Inside the hex, a little away from its sides.
      const inside = Math.abs(x) < 72 && Math.abs(x) * 0.5 + Math.abs(y) * 0.866 < 72
      if (inside && Math.hypot(x, y * 0.92) > free) out.push([x, y])
    }
  return out.sort((a, b) => a[1] - b[1])
}

function Forest({ random }: { random: () => number }) {
  return places(random, 25, 40).map(([x, y], i) => {
    const s = 0.85 + 0.4 * random()
    return (
      // biome-ignore lint/suspicious/noArrayIndexKey: the list never changes
      <g key={i} transform={`translate(${x.toFixed(1)},${y.toFixed(1)}) scale(${s.toFixed(2)})`}>
        <path className="tree" d="M0,-15L6,-5H3L8,4H1.4V8H-1.4V4H-8L-3,-5H-6Z" />
      </g>
    )
  })
}

function Pasture({ random }: { random: () => number }) {
  return places(random, 34, 38).map(([x, y], i) => (
    <path
      // biome-ignore lint/suspicious/noArrayIndexKey: the list never changes
      key={i}
      className="tuft"
      d={`M${(x - 7).toFixed(1)},${(y + 4).toFixed(1)}q-1,-6 -4,-9m8,9v-13m0,13q1,-6 4,-9`}
      transform={random() > 0.5 ? undefined : `matrix(-1,0,0,1,${(2 * x - 6).toFixed(1)},0)`}
    />
  ))
}

function Fields({ random }: { random: () => number }) {
  // Four fields, ploughed in different directions.
  const turn = 30 * Math.floor(random() * 6) + 10
  const cross: Point = [(random() - 0.5) * 50, (random() - 0.5) * 50]
  const fields = [
    { x: -130, y: -130, w: 130 + cross[0], h: 130 + cross[1], up: true },
    { x: cross[0], y: -130, w: 130 - cross[0], h: 130 + cross[1], up: false },
    { x: -130, y: cross[1], w: 130 + cross[0], h: 130 - cross[1], up: false },
    { x: cross[0], y: cross[1], w: 130 - cross[0], h: 130 - cross[1], up: true },
  ]
  return (
    <g transform={`rotate(${turn})`}>
      {fields.map(({ x, y, w, h, up }) => {
        const lines = []
        const wide = up ? w : h
        for (let at = 6; at < wide - 3; at += 11)
          lines.push(up ? `M${x + at},${y + 4}v${h - 8}` : `M${x + 4},${y + at}h${w - 8}`)
        return <path key={`${x} ${y}`} className="furrow" d={lines.join('')} />
      })}
      <path className="hedge" d={`M${cross[0]},-130V130M-130,${cross[1]}H130`} />
    </g>
  )
}

function Clay({ random }: { random: () => number }) {
  // Pits: a rim with ticks that point down into them.
  const start = random() * 360
  const pits = [0, 1, 2, 3].map(k => {
    const angle = ((start + 90 * k + 20 * random()) * Math.PI) / 180
    return { x: 57 * Math.cos(angle), y: 55 * Math.sin(angle), r: 13 + 7 * random(), turn: random() * 360 }
  })
  return pits.map(({ x, y, r, turn }) => {
    const at = (degrees: number, radius: number) => {
      const a = ((degrees + turn) * Math.PI) / 180
      return `${(radius * Math.cos(a)).toFixed(1)},${(radius * 0.85 * Math.sin(a)).toFixed(1)}`
    }
    const ticks = Array.from({ length: 12 }, (_, i) => `M${at(i * 25, r)}L${at(i * 25, r - 6)}`)
    return (
      <g key={`${x}`} transform={`translate(${x.toFixed(1)},${y.toFixed(1)})`}>
        <path
          className="rim"
          d={`M${at(0, r)}A${r},${(r * 0.85).toFixed(1)} ${turn} 1 1 ${at(275, r)}${ticks.join('')}`}
        />
      </g>
    )
  })
}

function Mountains({ random }: { random: () => number }) {
  // Contour lines around a top beside the middle.
  const [a, b, c] = [random() * 6.28, random() * 6.28, random() * 6.28]
  const side = random() > 0.5 ? 1 : -1
  const top: Point = [side * 34, -34 + 14 * random()]
  const line = (r: number) => {
    const points = Array.from({ length: 48 }, (_, i): Point => {
      const t = (i / 48) * 2 * Math.PI
      const shape = 1 + 0.16 * Math.sin(t + a) + 0.13 * Math.sin(2 * t + b) + 0.07 * Math.sin(3 * t + c)
      const pull = 1 - r / 190
      return [top[0] * pull + r * shape * Math.cos(t), top[1] * pull + r * 0.9 * shape * Math.sin(t)]
    })
    return path(points)
  }
  return (
    <>
      <path className="contour" d={[128, 112, 96, 80, 50, 35, 21].map(line).join('')} />
      <path className="contour thick" d={line(65)} />
      <path className="summit" d={`M${top[0]},${top[1] - 7}l6,10h-12Z`} />
    </>
  )
}

function Desert({ random }: { random: () => number }) {
  return places(random, 17, 0).map(([x, y]) => (
    <circle
      key={`${x},${y}`}
      className="sand"
      cx={x.toFixed(1)}
      cy={y.toFixed(1)}
      r={(1.2 + 1.3 * random()).toFixed(1)}
    />
  ))
}

const LAND = { wood: Forest, brick: Clay, sheep: Pasture, wheat: Fields, ore: Mountains, desert: Desert }

/** One hex of land around the origin. */
export const Terrain = memo(function Terrain({ kind, seed }: { kind: Resource | 'desert'; seed: number }) {
  const Drawing = LAND[kind]
  return (
    <g className={`land ${kind}`} clipPath="url(#hex)">
      <path className="ground" d={path(CORNERS)} />
      <Drawing random={dice(seed + 1)} />
    </g>
  )
})
