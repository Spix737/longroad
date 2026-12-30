import type { Event } from '../engine'
import { describe } from '../game/moves'

export function History({
  events,
  names,
  onPick,
}: {
  events: Event[]
  names: string[]
  onPick?: (i: number) => void
}) {
  return (
    // biome-ignore lint/a11y/noNoninteractiveTabindex: a region that scrolls must be reachable
    <section className="history" tabIndex={0} aria-label="What happened">
      <ol>
        {events.map((event, i) => {
          const text = describe(event, names)
          if (text === null) return null
          const line = (
            <>
              <i className={`dot seat${event.by}`} />
              <strong>{names[event.by]}</strong> {text}
            </>
          )
          return (
            // biome-ignore lint/suspicious/noArrayIndexKey: moves are only added at the end
            <li key={i}>
              {onPick ? (
                <button type="button" onClick={() => onPick(i)}>
                  {line}
                </button>
              ) : (
                line
              )}
            </li>
          )
        })}
      </ol>
    </section>
  )
}
