import { DEVELOPMENTS, type Development, type PlayerView, RESOURCES, type Resource } from '../engine'
import { DEVELOPMENT_NAMES } from '../game/moves'
import { DevelopmentIcon, ResourceIcon } from './icons'

/** Resource cards. With `onPick` they are buttons. */
export function ResourceCards({
  counts,
  picked,
  onPick,
  canPick,
  note,
  label,
}: {
  counts: readonly number[]
  picked?: readonly number[]
  onPick?: (r: Resource) => void
  canPick?: (r: Resource) => boolean
  note?: (r: Resource) => string
  label: string
}) {
  return (
    <ul className="cards" aria-label={label}>
      {RESOURCES.map((name, r) => {
        const inside = (
          <>
            <ResourceIcon kind={name} size={26} />
            <span className="count">{note ? note(name) : counts[r]}</span>
            <span className="name">{name}</span>
            {picked && picked[r] > 0 && <span className="picked">−{picked[r]}</span>}
          </>
        )
        const kind = `card ${name}${counts[r] === 0 ? ' none' : ''}`
        return (
          <li key={name}>
            {onPick ? (
              <button
                type="button"
                className={kind}
                disabled={canPick && !canPick(name)}
                onClick={() => onPick(name)}
              >
                {inside}
              </button>
            ) : (
              <div className={kind}>{inside}</div>
            )}
          </li>
        )
      })}
    </ul>
  )
}

const EFFECTS: Record<Development, string> = {
  knight: 'Move the robber and steal a card',
  'victory point': 'Counts as a point, hidden until you win',
  'road building': 'Place two roads for free',
  'year of plenty': 'Take any two cards from the bank',
  monopoly: 'Take all cards of one resource from everybody',
}

export function DevelopmentCards({
  player,
  mayPlay,
  onPlay,
}: {
  player: PlayerView
  mayPlay: (card: Development) => boolean
  onPlay: (card: Development) => void
}) {
  const hand = player.development_hand
  if (!hand || hand.every(n => n === 0)) return null
  return (
    <ul className="cards developments" aria-label="Your development cards">
      {DEVELOPMENTS.map((card, d) =>
        hand[d] === 0 ? null : (
          <li key={card}>
            <button
              type="button"
              className="card development"
              disabled={!mayPlay(card)}
              title={EFFECTS[card]}
              onClick={() => onPlay(card)}
            >
              <DevelopmentIcon kind={card} size={26} />
              {hand[d] > 1 && <span className="count">{hand[d]}</span>}
              <span className="name">{DEVELOPMENT_NAMES[card]}</span>
            </button>
          </li>
        ),
      )}
    </ul>
  )
}
