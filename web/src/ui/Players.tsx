import { type PositionView, RESOURCES } from '../engine'
import { Piece, ResourceIcon } from './icons'

const plural = (n: number, what: string) => `${n} ${what}${n === 1 ? '' : 's'}`

export function Players({
  position,
  names,
  goal,
  thinking,
  count,
}: {
  position: PositionView
  names: string[]
  goal: number
  thinking?: number
  /** Show what the others hold as far as the public record tells. */
  count: boolean
}) {
  const n = position.players.length
  const first = position.me ?? 0
  const order = Array.from({ length: n }, (_, i) => (first + i) % n)
  return (
    <ul className="players">
      {order.map(seat => {
        const p = position.players[seat]
        const turn = !position.over && position.turn_player === seat
        return (
          <li
            key={seat}
            className={`player seat${seat}${turn ? ' turn' : ''}`}
            aria-current={turn || undefined}
          >
            <Piece kind="settlement" seat={seat} size={30} />
            <div className="who">
              <strong>{names[seat]}</strong>
              {thinking === seat && <span className="thinking">thinking</span>}
            </div>
            <div className="points">
              <strong>{p.points}</strong>
              <span>of {goal}</span>
            </div>
            <div className="facts">
              <span>{plural(p.cards, 'card')}</span>
              <span>{plural(p.development, 'dev card')}</span>
              <span className={position.largest_army === seat ? 'award' : ''}>
                {position.largest_army === seat
                  ? `Largest army, ${p.played[0]}`
                  : plural(p.played[0], 'knight')}
              </span>
              <span className={position.longest_road === seat ? 'award' : ''}>
                {position.longest_road === seat ? `Longest road, ${p.road_length}` : `road ${p.road_length}`}
              </span>
            </div>
            {count && p.hand === null && p.cards > 0 && (
              <div className="expected" title="What the public record says about this hand">
                {RESOURCES.map((name, r) =>
                  p.expected[r] < 0.05 ? null : (
                    <span key={name} className={name}>
                      <ResourceIcon kind={name} size={15} />
                      {Number.isInteger(p.expected[r]) ? p.expected[r] : p.expected[r].toFixed(1)}
                    </span>
                  ),
                )}
              </div>
            )}
            {position.me === null && p.hand && p.cards > 0 && (
              <div className="expected">
                {RESOURCES.map((name, r) =>
                  p.hand?.[r] ? (
                    <span key={name} className={name}>
                      <ResourceIcon kind={name} size={15} />
                      {p.hand[r]}
                    </span>
                  ) : null,
                )}
              </div>
            )}
          </li>
        )
      })}
    </ul>
  )
}

export function Chances({ chances, names }: { chances: number[]; names: string[] }) {
  const text = (x: number) => `${Math.round(100 * x)}%`
  return (
    <figure className="chances">
      <figcaption>Chance of winning</figcaption>
      <div className="bar" aria-hidden="true">
        {chances.map((x, seat) => (
          // biome-ignore lint/suspicious/noArrayIndexKey: a seat is its number
          <span key={seat} className={`seat${seat}`} style={{ flexGrow: Math.max(x, 0.004) }} />
        ))}
      </div>
      <ul>
        {chances.map((x, seat) => (
          // biome-ignore lint/suspicious/noArrayIndexKey: a seat is its number
          <li key={seat}>
            <i className={`dot seat${seat}`} />
            {names[seat]} <strong>{text(x)}</strong>
          </li>
        ))}
      </ul>
    </figure>
  )
}
