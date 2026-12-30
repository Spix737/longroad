// The chance of winning over the whole game.

import { useEffect, useRef, useState } from 'react'

const HEIGHT = 190
const LEFT = 40
const BOTTOM = 22
const TOP = 8

export function ChanceChart({
  chances,
  seats,
  names,
  at,
  turns,
  onPick,
}: {
  /** By move, then by seat. */
  chances: (number[] | null)[]
  /** The seats that get a line. */
  seats: number[]
  names: string[]
  at: number
  /** The number of the turn at every move. */
  turns: number[]
  onPick: (at: number) => void
}) {
  const svg = useRef<SVGSVGElement>(null)
  const [over, setOver] = useState<number | null>(null)
  // One unit of the drawing is one pixel, so that the text has the same size on every screen.
  const [width, setWidth] = useState(720)
  useEffect(() => {
    if (!svg.current) return
    const watch = new ResizeObserver(([entry]) => setWidth(Math.max(entry.contentRect.width, 200)))
    watch.observe(svg.current)
    return () => watch.disconnect()
  }, [])
  const last = Math.max(turns.length - 1, 1)
  const x = (i: number) => LEFT + (i / last) * (width - LEFT - 8)
  const y = (p: number) => TOP + (1 - p) * (HEIGHT - TOP - BOTTOM)
  const find = (event: React.PointerEvent) => {
    const box = svg.current?.getBoundingClientRect()
    if (!box) return 0
    const inside = ((event.clientX - box.left) / box.width) * width
    return Math.min(Math.max(Math.round(((inside - LEFT) / (width - LEFT - 8)) * last), 0), last)
  }
  const shown = over ?? at
  const values = chances[shown]
  // A tick for about every fifth of the turns, where the turn begins.
  const lastTurn = turns[turns.length - 1] ?? 0
  const step = Math.max(Math.round(lastTurn / (width / 140) / 5) * 5, 5)
  const ticks = Array.from({ length: Math.floor(lastTurn / step) }, (_, i) => (i + 1) * step)
  return (
    <figure className="chart">
      <figcaption>
        {seats.length > 1
          ? 'Chance of winning'
          : names[seats[0]] === 'You'
            ? 'Your chance of winning'
            : `Chance of winning for ${names[seats[0]]}`}
        <span>
          {values
            ? `Turn ${turns[shown] + 1}: ${seats.map(s => `${names[s]} ${Math.round(100 * values[s])}%`).join(', ')}`
            : values === null
              ? 'Not before the setup is over'
              : 'Working it out'}
        </span>
      </figcaption>
      <svg
        ref={svg}
        viewBox={`0 0 ${width} ${HEIGHT}`}
        aria-hidden="true"
        onPointerMove={e => setOver(find(e))}
        onPointerLeave={() => setOver(null)}
        onPointerDown={e => onPick(find(e))}
      >
        {[0, 0.5, 1].map(p => (
          <g key={p}>
            <path className="grid" d={`M${LEFT},${y(p)}H${width - 8}`} />
            <text x={LEFT - 7} y={y(p) + 4} textAnchor="end">
              {100 * p}%
            </text>
          </g>
        ))}
        {ticks.map(turn => (
          <text key={turn} x={x(turns.indexOf(turn))} y={HEIGHT - 6} textAnchor="middle">
            {turn === step ? `Turn ${turn}` : turn}
          </text>
        ))}
        {seats.map(seat => (
          <path
            key={seat}
            className={`series seat${seat}`}
            d={chances
              .map((c, i) =>
                c
                  ? `${i === 0 || !chances[i - 1] ? 'M' : 'L'}${x(i).toFixed(1)},${y(c[seat]).toFixed(1)}`
                  : '',
              )
              .join('')}
          />
        ))}
        <path className="cursor" d={`M${x(shown)},${TOP}V${HEIGHT - BOTTOM}`} />
        {values &&
          seats.map(seat => (
            <circle key={seat} className={`knob seat${seat}`} cx={x(shown)} cy={y(values[seat])} r="5" />
          ))}
      </svg>
      {seats.length > 1 && (
        <ul className="legend">
          {seats.map(seat => (
            <li key={seat}>
              <i className={`dot seat${seat}`} />
              {names[seat]}
            </li>
          ))}
        </ul>
      )}
    </figure>
  )
}
