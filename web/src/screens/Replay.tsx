import { useCallback, useEffect, useRef, useState } from 'react'
import { Board, type Mark } from '../board/Board'
import { type Engine, type Event, newEngine, type Opened, type PositionView, type Table } from '../engine'
import { gameOf, seatNames } from '../game/levels'
import { describe, nameMove, parse, placeOf } from '../game/moves'
import { findMistakes, followChances, type Mistake, sumLuck } from '../game/review'
import { ChanceChart } from '../ui/Chart'
import { History } from '../ui/History'
import { Players } from '../ui/Players'
import { Sign } from '../ui/Sign'

interface Loaded {
  engine: Engine
  opened: Opened
  events: Event[]
}

export function Replay({ code, onHome }: { code: string; onHome: () => void }) {
  const [game, setGame] = useState<Loaded | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [at, setAt] = useState(0)
  const [position, setPosition] = useState<PositionView | null>(null)
  const [chances, setChances] = useState<(number[] | null)[]>([])
  const [luck, setLuck] = useState<number[] | null>(null)
  const [judged, setJudged] = useState(0)
  const [mistake, setMistake] = useState<Mistake | null>(null)

  useEffect(() => {
    let alive = true
    let engine: Engine | undefined
    const load = async () => {
      // The number of players is not known before the code is read, and any engine can read it.
      let players = 2
      for (;;) {
        engine = await newEngine(players)
        const opened = await engine.ask<Opened>({ do: 'open', game: code })
        if (gameOf(opened.setup) === (players === 2 ? 'duel' : 'classic')) {
          const events = await engine.ask<Event[]>({ do: 'events', seat: null, from: 0 })
          if (!alive) return
          const me = opened.seats.indexOf('human')
          setGame({ engine, opened, events })
          setJudged(Math.max(me, 0))
          setAt(events.length)
          await followChances(engine, events.length, setChances, () => alive)
          const sum = await sumLuck(engine, events.length, opened.setup.players, () => alive)
          if (alive) setLuck(sum)
          return
        }
        engine.close()
        players = opened.setup.players
      }
    }
    load().catch(e => alive && setError(e instanceof Error ? e.message : String(e)))
    return () => {
      alive = false
      engine?.close()
    }
  }, [code])

  useEffect(() => {
    let alive = true
    game?.engine.ask<Table>({ do: 'view', seat: null, at }).then(
      table => alive && setPosition(table.position),
      () => {},
    )
    return () => {
      alive = false
    }
  }, [game, at])

  const total = game?.events.length ?? 0
  const go = useCallback((to: number) => setAt(Math.min(Math.max(to, 0), total)), [total])
  useEffect(() => {
    const press = (event: KeyboardEvent) => {
      if ((event.target as HTMLElement).closest('input, select')) return
      const step = { ArrowLeft: -1, ArrowRight: 1, Home: -1e9, End: 1e9 }[event.key]
      if (step === undefined) return
      event.preventDefault()
      go(at + step)
    }
    addEventListener('keydown', press)
    return () => removeEventListener('keydown', press)
  }, [go, at])

  if (error)
    return (
      <main className="notice">
        <h1>This link has no game in it</h1>
        <p>{error}. Part of the link may be missing: copy all of it.</p>
        <Sign kind="main" onClick={onHome}>
          Start a new game
        </Sign>
      </main>
    )
  if (!game || !position)
    return (
      <main className="notice" aria-busy="true">
        <p>Loading the game</p>
      </main>
    )

  const { opened, events, engine } = game
  const me = opened.seats.indexOf('human')
  const names = seatNames(opened.seats, me >= 0 ? me : null)
  const duel = opened.setup.players === 2
  const event = events[at - 1]
  const move = event && parse(event.move)
  const spot = event && placeOf(event.move)
  const fresh = spot && spot.on !== 'hex' ? { on: spot.on, at: spot.at } : null
  const marks: Mark[] = []
  if (mistake?.at === at) {
    const [bad, good] = [placeOf(mistake.played), placeOf(mistake.better)]
    if (bad) marks.push({ ...bad, tag: '✕', label: 'What was played' })
    if (good && !(bad && bad.on === good.on && bad.at === good.at))
      marks.push({ ...good, tag: '✓', label: 'What was better' })
  }
  let turn = 0
  const turns = [0, ...events.map(e => (e.move === 'end' ? ++turn : turn))]
  const begin = events.findIndex(e => e.move === 'roll')
  const seats = duel ? [Math.max(me, 0)] : opened.seats.map((_, seat) => seat)
  return (
    <main className="play replay">
      <div className="map">
        <Board
          board={opened.board}
          position={position}
          marks={marks}
          fresh={fresh}
          rolled={move?.kind === 'roll' ? position.last_roll : null}
          title="The island at this point of the game"
        />
      </div>
      <section className="desk" aria-label="Steps">
        <div className="steps">
          <Sign small disabled={at === 0} onClick={() => go(0)}>
            Start
          </Sign>
          <Sign small disabled={at === 0} onClick={() => go(at - 1)}>
            Back
          </Sign>
          <input
            type="range"
            min={0}
            max={total}
            value={at}
            aria-label="Move"
            aria-valuetext={
              event ? `${names[event.by]} ${describe(event, names) ?? 'ended the turn'}` : 'Start'
            }
            onChange={e => go(Number(e.target.value))}
          />
          <Sign small disabled={at === total} onClick={() => go(at + 1)}>
            Next
          </Sign>
          <Sign small disabled={at === total} onClick={() => go(total)}>
            End
          </Sign>
        </div>
        <p className="now" aria-live="polite">
          {event ? (
            <>
              <i className={`dot seat${event.by}`} /> <strong>{names[event.by]}</strong>{' '}
              {describe(event, names) ?? (event.move === 'end' ? 'ended the turn' : 'declined')}
            </>
          ) : (
            'The empty island'
          )}
        </p>
      </section>
      <aside className="side" aria-label="Review">
        <Players position={position} names={names} goal={opened.setup.rules.vp_to_win} count={false} />
        <ChanceChart chances={chances} seats={seats} names={names} at={at} turns={turns} onPick={go} />
        <Luck luck={luck} names={names} />
        <Mistakes
          key={judged}
          engine={engine}
          events={events}
          seat={judged}
          names={names}
          duel={duel}
          when={i => (begin < 0 || i < begin ? 'Setup' : `Turn ${turns[i] + 1}`)}
          shown={mistake?.at === at ? at : null}
          onSeat={setJudged}
          onPick={m => {
            setMistake(m)
            go(m.at)
          }}
        />
        <h2>What happened</h2>
        <History events={events.slice(0, at)} names={names} onPick={i => go(i + 1)} />
        <div className="row">
          <Sign onClick={onHome}>New game</Sign>
        </div>
      </aside>
    </main>
  )
}

function Luck({ luck, names }: { luck: number[] | null; names: string[] }) {
  if (!luck) return null
  const most = Math.max(...luck.map(Math.abs), 0.2)
  return (
    <figure className="luck">
      <figcaption>
        Luck <span>How much of a win dice, stolen cards and development cards gave or took</span>
      </figcaption>
      <ul>
        {luck.map((x, seat) => (
          // biome-ignore lint/suspicious/noArrayIndexKey: a seat is its number
          <li key={seat}>
            <span className="label">
              <i className={`dot seat${seat}`} />
              {names[seat]}
            </span>
            <span className="track" aria-hidden="true">
              <span
                className={`seat${seat} ${x < 0 ? 'bad' : 'good'}`}
                style={{ width: `${(50 * Math.abs(x)) / most}%`, [x < 0 ? 'right' : 'left']: '50%' }}
              />
            </span>
            <strong>
              {x > 0 ? '+' : x < 0 ? '−' : ''}
              {Math.abs(Math.round(100 * x))}%
            </strong>
          </li>
        ))}
      </ul>
    </figure>
  )
}

function Mistakes({
  engine,
  events,
  seat,
  names,
  duel,
  when,
  shown,
  onSeat,
  onPick,
}: {
  engine: Engine
  events: Event[]
  seat: number
  names: string[]
  duel: boolean
  when: (at: number) => string
  /** The move that is on the map now. */
  shown: number | null
  onSeat: (seat: number) => void
  onPick: (mistake: Mistake) => void
}) {
  const [state, setState] = useState<{ found: Mistake[]; done: number; of: number } | null>(null)
  const alive = useRef(true)
  useEffect(() => {
    alive.current = true
    return () => {
      alive.current = false
    }
  }, [])
  const start = () => {
    setState({ found: [], done: 0, of: 1 })
    findMistakes(
      engine,
      events,
      seat,
      duel,
      (found, done, of) => alive.current && setState({ found, done, of }),
      () => alive.current,
    ).catch(() => {})
  }
  const running = state && state.done < state.of
  const list = [...(state?.found ?? [])].sort((a, b) => b.loss - a.loss)
  return (
    <section className="mistakes">
      <h2>Where the game was lost</h2>
      <div className="row">
        <label>
          Decisions of{' '}
          <select value={seat} onChange={e => onSeat(Number(e.target.value))}>
            {names.map((name, i) => (
              // biome-ignore lint/suspicious/noArrayIndexKey: a seat is its number
              <option key={i} value={i}>
                {name}
              </option>
            ))}
          </select>
        </label>
        {!state && (
          <Sign kind="main" onClick={start}>
            Find the mistakes
          </Sign>
        )}
        {running && <progress max={state.of} value={state.done} aria-label="Decisions checked" />}
      </div>
      {state && !running && list.length === 0 && <p>No decision cost more than 2%.</p>}
      {list.length > 0 && (
        <table>
          <thead>
            <tr>
              <th scope="col">When</th>
              <th scope="col">Cost</th>
              <th scope="col">Played</th>
              <th scope="col">Better</th>
            </tr>
          </thead>
          <tbody>
            {list.slice(0, 12).map(m => (
              <tr key={m.at} className={m.at === shown ? 'shown' : ''}>
                <td>
                  <button type="button" onClick={() => onPick(m)}>
                    {when(m.at)}
                  </button>
                </td>
                <td>{Math.round(100 * m.loss)}%</td>
                <td>
                  <i className="verdict bad">✕</i>
                  {nameMove(m.played, names)}
                </td>
                <td>
                  <i className="verdict">✓</i>
                  {nameMove(m.better, names)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  )
}
