// The island as a road map. Everything on it is SVG, and what can be chosen are buttons.

import { memo, useId } from 'react'
import type { BoardView, PositionView } from '../engine'
import { CITY, resourcePath, SETTLEMENT } from '../ui/icons'
import {
  COAST,
  CORNERS,
  EDGES,
  edgeAngle,
  edgeMiddle,
  HEXES,
  type Point,
  path,
  pier,
  VERTICES,
} from './geometry'
import { Terrain } from './Terrain'

export interface Mark {
  on: 'vertex' | 'edge' | 'hex'
  at: number
  /** Read out by screen readers, and shown when the pointer rests on it. */
  label: string
  /** The number in a list of hints, or how good a move was. */
  tag?: number | '✓' | '✕'
  /** Chosen, but not confirmed yet. */
  aimed?: boolean
  choose?: () => void
}

export interface BoardProps {
  board: BoardView
  position: PositionView | null
  marks?: Mark[]
  /** The mark under the pointer or with the focus. */
  onAim?: (mark: Mark | null) => void
  /** Pieces that have just been placed. */
  fresh?: { on: 'vertex' | 'edge'; at: number } | null
  /** Shows which hexes the last roll fell on. */
  rolled?: number | null
  title: string
}

const place = ([x, y]: Point) => `translate(${x.toFixed(1)},${y.toFixed(1)})`
const pips = (n: number) => 6 - Math.abs(7 - n)
const MILESTONE = 'M-21,27V-7A21,21 0 0 1 21,-7V27Z'

const Island = memo(function Island({ board }: { board: BoardView }) {
  const coast = path(COAST)
  return (
    <>
      <path className="shoal far" d={coast} />
      <path className="shoal near" d={coast} />
      <path className="shoal beach" d={coast} />
      {board.harbours.map(({ vertices, trades }, i) => {
        const { from, label } = pier(i, vertices)
        return (
          <g key={vertices.join()} className="harbour">
            <path className="ferry" d={`${path([from[0], label], false)}${path([from[1], label], false)}`} />
            <g transform={place(label)}>
              <rect className={`plate ${trades}`} x="-38" y="-20" width="76" height="40" rx="20" />
              {trades === 'any' ? (
                <text y="8">3:1</text>
              ) : (
                <>
                  <text x="-13" y="8">
                    2:1
                  </text>
                  <path
                    className="good"
                    transform="translate(5,-14.5) scale(1.15)"
                    d={resourcePath(trades)}
                  />
                </>
              )}
            </g>
          </g>
        )
      })}
      {HEXES.map((centre, h) => (
        <g key={centre.join()} transform={place(centre)}>
          <Terrain kind={board.resources[h]} seed={h} />
        </g>
      ))}
      <path
        className="footpath"
        d={EDGES.map(([a, b]) => path([VERTICES[a], VERTICES[b]], false)).join('')}
      />
      <path className="coast" d={coast} />
    </>
  )
})

function Milestone({ number, lit, closed }: { number: number; lit: boolean; closed: boolean }) {
  const dots = pips(number)
  const kind = `milestone${dots === 5 ? ' busy' : ''}${lit ? ' lit' : ''}${closed ? ' closed' : ''}`
  return (
    <g className={kind}>
      <path d={MILESTONE} />
      <text y="8">{number}</text>
      {Array.from({ length: dots }, (_, i) => (
        // biome-ignore lint/suspicious/noArrayIndexKey: dots in a row
        <circle key={i} cx={6.4 * (i - (dots - 1) / 2)} cy="18" r="2.3" />
      ))}
    </g>
  )
}

function Robber() {
  return (
    <g className="robber" transform="translate(37,-20)">
      <path className="post" d="M0,20V48" />
      <circle r="23" />
      <rect x="-14" y="-4.500" width="28" height="9" rx="1.500" />
    </g>
  )
}

export function Board({ board, position, marks = [], onAim, fresh, rolled, title }: BoardProps) {
  const id = useId()
  const players = position?.players ?? []
  const isFresh = (on: string, at: number) => fresh?.on === on && fresh.at === at
  return (
    // biome-ignore lint/a11y/useSemanticElements: a fieldset cannot hold a drawing
    <svg className="board" viewBox="-545 -492 1090 984" role="group" aria-labelledby={id}>
      <title id={id}>{title}</title>
      <defs>
        <clipPath id="hex">
          <path d={path(CORNERS)} />
        </clipPath>
        <pattern
          id="closed"
          width="14"
          height="14"
          patternUnits="userSpaceOnUse"
          patternTransform="rotate(45)"
        >
          <path d="M0,0V14" />
        </pattern>
      </defs>
      <Island board={board} />
      {HEXES.map((centre, h) => {
        const closed = position?.robber === h
        const number = board.numbers[h]
        return (
          <g key={centre.join()} transform={place(centre)}>
            {closed && <path className="closed" d={path(CORNERS)} />}
            {number > 0 && <Milestone number={number} lit={rolled === number && !closed} closed={closed} />}
          </g>
        )
      })}
      {/* All casings lie under all roads, so that roads join as they do on maps. */}
      {(['casing', 'edge', 'line'] as const).map(layer =>
        players.map((player, seat) => (
          <path
            // biome-ignore lint/suspicious/noArrayIndexKey: a seat is its number
            key={`${layer}${seat}`}
            className={`road ${layer} seat${seat}`}
            d={player.roads.map(e => path([VERTICES[EDGES[e][0]], VERTICES[EDGES[e][1]]], false)).join('')}
          />
        )),
      )}
      {fresh?.on === 'edge' && (
        <path
          key={`fresh${fresh.at}`}
          className="freshroad"
          d={path([VERTICES[EDGES[fresh.at][0]], VERTICES[EDGES[fresh.at][1]]], false)}
        />
      )}
      {players.flatMap((player, seat) =>
        [
          ...player.settlements.map(v => [v, SETTLEMENT] as const),
          ...player.cities.map(v => [v, CITY] as const),
        ].map(([v, shape]) => (
          <g key={`${v}${shape.length}`} transform={place(VERTICES[v])}>
            <path className={`house seat${seat}${isFresh('vertex', v) ? ' fresh' : ''}`} d={shape} />
          </g>
        )),
      )}
      {position && (
        <g transform={place(HEXES[position.robber])}>
          <Robber />
        </g>
      )}
      {marks.map(mark => (
        <MarkButton key={`${mark.on}${mark.at}`} mark={mark} onAim={onAim} />
      ))}
    </svg>
  )
}

function MarkButton({ mark, onAim }: { mark: Mark; onAim?: (mark: Mark | null) => void }) {
  const { on, at, label, tag, aimed, choose } = mark
  const centre = on === 'vertex' ? VERTICES[at] : on === 'edge' ? edgeMiddle(at) : HEXES[at]
  const press = (event: React.KeyboardEvent) => {
    if (event.key !== 'Enter' && event.key !== ' ') return
    event.preventDefault()
    choose?.()
  }
  const shape =
    on === 'edge' ? (
      <g transform={`rotate(${edgeAngle(at).toFixed(1)})`}>
        <rect className="reach" x="-46" y="-26" width="92" height="52" />
        <rect className="spot" x="-32" y="-9" width="64" height="18" rx="9" />
      </g>
    ) : (
      <>
        <circle className="reach" r={on === 'hex' ? 72 : 38} />
        <circle className="spot" r={on === 'hex' ? 46 : 14} />
      </>
    )
  const sign = tag !== undefined && (
    <g
      className={`tag${tag === '✕' ? ' bad' : ''}`}
      transform={on === 'hex' ? 'translate(0,-46)' : undefined}
    >
      <rect x="-15" y="-16" width="30" height="32" rx="6" />
      <text y="9">{tag}</text>
    </g>
  )
  if (!choose)
    return (
      <g className={`mark ${on} still`} transform={place(centre)}>
        <title>{label}</title>
        {shape}
        {sign}
      </g>
    )
  return (
    // biome-ignore lint/a11y/useSemanticElements: there is no button element in SVG
    <g
      className={`mark ${on}${aimed ? ' aimed' : ''}`}
      transform={place(centre)}
      role="button"
      tabIndex={0}
      aria-label={label}
      onClick={choose}
      onKeyDown={press}
      onPointerEnter={() => onAim?.(mark)}
      onPointerLeave={() => onAim?.(null)}
      onFocus={() => onAim?.(mark)}
      onBlur={() => onAim?.(null)}
    >
      {shape}
      {sign}
    </g>
  )
}
