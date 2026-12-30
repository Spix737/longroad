import { type ReactNode, useEffect, useState } from 'react'
import { Board, type Mark } from '../board/Board'
import { HEX_VERTICES } from '../board/geometry'
import { type BoardView, type Development, type Move, RESOURCES, type Resource, server } from '../engine'
import { seatNames } from '../game/levels'
import { nameCards, nameMove, parse, placeOf } from '../game/moves'
import { settings, useStored } from '../game/store'
import { type GameTable, useTable } from '../game/table'
import { DevelopmentCards, ResourceCards } from '../ui/Cards'
import { History } from '../ui/History'
import { Piece } from '../ui/icons'
import { Chances, Players } from '../ui/Players'
import { SettingsPanel } from '../ui/SettingsPanel'
import { Sign } from '../ui/Sign'
import { Trade } from '../ui/Trade'

type Mode = 'road' | 'settlement' | 'city' | 'trade' | 'plenty' | 'monopoly' | null

/** What a corner yields: `8 wheat, 5 ore`. */
function yields(board: BoardView, vertex: number): string {
  const hexes = HEX_VERTICES.flatMap((around, h) => (around.includes(vertex) ? [h] : []))
  const parts = hexes.filter(h => board.numbers[h] > 0).map(h => `${board.numbers[h]} ${board.resources[h]}`)
  const harbour = board.harbours.find(x => (x.vertices as number[]).includes(vertex))
  if (harbour) parts.push(harbour.trades === 'any' ? '3:1 harbour' : `2:1 ${harbour.trades} harbour`)
  return parts.join(', ')
}

const COSTS = {
  road: 'wood, brick',
  settlement: 'wood, brick, sheep, wheat',
  city: '2 wheat, 3 ore',
  buy: 'sheep, wheat, ore',
}

export function Play({
  game,
  onNew,
  onReview,
}: {
  game: GameTable
  onNew: () => void
  onReview: (code: string) => void
}) {
  const snapshot = useTable(game)
  const { opened, table, events, thinking, chances, hint, paused, error } = snapshot
  const { count } = useStored(settings)
  const [mode, setMode] = useState<Mode>(null)
  const [robbed, setRobbed] = useState<number | null>(null)
  const [discards, setDiscards] = useState([0, 0, 0, 0, 0])
  const [firstPick, setFirstPick] = useState<Resource | null>(null)
  const [asked, setAsked] = useState(false)
  /** The mark under the pointer, and on touch screens the one that waits for a second tap. */
  const [pointed, setPointed] = useState<Mark | null>(null)
  const [aimed, setAimed] = useState<string | null>(null)

  // biome-ignore lint/correctness/useExhaustiveDependencies: every move starts afresh
  useEffect(() => {
    setMode(null)
    setRobbed(null)
    setDiscards([0, 0, 0, 0, 0])
    setFirstPick(null)
    setPointed(null)
    setAimed(null)
  }, [table?.moves])

  if (error && !table) {
    return (
      <main className="notice">
        <h1>The game cannot start</h1>
        <p>{error}</p>
        <Sign onClick={() => location.reload()}>Load the page again</Sign>
      </main>
    )
  }
  if (!opened || !table) {
    return (
      <main className="notice" aria-busy="true">
        <p>Setting up the board</p>
      </main>
    )
  }

  const { position, legal } = table
  const { board, setup } = opened
  const me = game.me
  const names = seatNames(opened.seats, me)
  const mine = me !== null && position.to_move === me && !position.over
  const self = me === null ? null : position.players[me]
  // The table plays this move itself, see `run` in table.ts.
  const forced =
    mine && legal.length === 1 && position.phase !== 'before the roll' && position.phase !== 'main'
  const moves = legal.map(move => ({ move, ...parse(move) }))
  const has = (kind: string) => moves.some(m => m.kind === kind)
  const play = (...list: Move[]) => {
    setMode(null)
    game.play(...list)
  }

  // What can be clicked on the map.
  const placing =
    position.phase === 'setup settlement'
      ? 'settlement'
      : position.phase === 'setup road' || position.phase === 'road building'
        ? 'road'
        : mode
  const marks: Mark[] = []
  if (mine && !forced && (placing === 'settlement' || placing === 'city' || placing === 'road')) {
    for (const m of moves)
      if (m.kind === placing)
        marks.push({
          on: placing === 'road' ? 'edge' : 'vertex',
          at: m.at,
          label:
            placing === 'road'
              ? 'Road'
              : `${placing === 'city' ? 'City' : 'Settlement'}: ${yields(board, m.at)}`,
          choose: () => play(m.move),
        })
  }
  const robberMoves = moves.flatMap(m => (m.kind === 'robber' ? [m] : []))
  if (mine && position.phase === 'robber' && robbed === null) {
    for (const at of new Set(robberMoves.map(m => m.at))) {
      const here = robberMoves.filter(m => m.at === at)
      const land = board.resources[at]
      const victims = here.flatMap(m => (m.from === undefined ? [] : [names[m.from]]))
      marks.push({
        on: 'hex',
        at,
        label: `Robber to ${board.numbers[at] || ''} ${land}${victims.length ? `, steal from ${victims.join(' or ')}` : ''}`,
        choose: () => (here.length === 1 ? play(here[0].move) : setRobbed(at)),
      })
    }
  }
  hint?.moves.slice(0, 3).forEach(({ move }, i) => {
    const place = placeOf(move)
    if (!place) return
    const known = marks.find(mark => mark.on === place.on && mark.at === place.at)
    if (known) known.tag ??= i + 1
    else marks.push({ ...place, label: nameMove(move, names), tag: i + 1 })
  })

  // A finger is wider than a corner: there, the first tap only aims.
  const finger = matchMedia('(pointer: coarse)').matches
  if (finger)
    for (const mark of marks) {
      const key = `${mark.on}${mark.at}`
      const choose = mark.choose
      mark.aimed = key === aimed
      if (choose) mark.choose = () => (key === aimed ? choose() : setAimed(key))
    }
  const aim = marks.find(mark => mark.aimed)
  // Aiming must not move the map, so what it says has its place from the start.
  const aiming = marks.some(mark => mark.choose)

  const last = events[events.length - 1]
  const lastMove = last && parse(last.move)
  const fresh =
    lastMove?.kind === 'road'
      ? { on: 'edge' as const, at: lastMove.at }
      : lastMove?.kind === 'settlement' || lastMove?.kind === 'city'
        ? { on: 'vertex' as const, at: lastMove.at }
        : null

  // The question the player is asked, and the answers.
  let question = ''
  let answers: ReactNode = null
  let urgent = false
  if (position.over) {
    question = ''
  } else if (!mine) {
    const who = names[position.to_move]
    const doing: Partial<Record<typeof position.phase, string>> = {
      discard: `${who} must discard`,
      robber: `${who} moves the robber`,
      'trade answers': `${who} thinks about the offer`,
      'trade choice': `${who} chooses whom to trade with`,
    }
    question = paused ? 'Paused' : (doing[position.phase] ?? `${who}'s turn`)
  } else {
    switch (position.phase) {
      case 'setup settlement': {
        const second = (self?.settlements.length ?? 0) > 0
        question = second
          ? 'Place your second settlement. It yields your first cards.'
          : 'Place your first settlement'
        break
      }
      case 'setup road':
        question = 'Place a road beside it'
        break
      case 'road building':
        question = 'Place your free roads'
        break
      case 'before the roll':
        question = 'Your turn'
        answers = (
          <Sign kind="main" onClick={() => play('roll')}>
            Roll the dice
          </Sign>
        )
        break
      case 'discard': {
        const left = (self?.to_discard ?? 0) - discards.reduce((a, b) => a + b, 0)
        question =
          left > 0 ? `A seven: choose ${left} card${left > 1 ? 's' : ''} to discard` : 'Discard these cards?'
        urgent = true
        answers = (
          <>
            <Sign
              kind="main"
              disabled={left !== 0}
              onClick={() =>
                play(...RESOURCES.flatMap((name, r) => Array(discards[r]).fill(`discard ${name}`)))
              }
            >
              Discard
            </Sign>
            <Sign onClick={() => setDiscards([0, 0, 0, 0, 0])}>Choose again</Sign>
          </>
        )
        break
      }
      case 'robber':
        urgent = true
        question = robbed === null ? 'Move the robber' : 'Who do you steal from?'
        if (robbed !== null)
          answers = (
            <>
              {robberMoves
                .filter(m => m.at === robbed)
                .map(m => (
                  <Sign key={m.move} onClick={() => play(m.move)}>
                    {m.from !== undefined && <Piece kind="settlement" seat={m.from} size={22} />}
                    {names[m.from ?? 0]}, {position.players[m.from ?? 0].cards} cards
                  </Sign>
                ))}
              <Sign onClick={() => setRobbed(null)}>Another place</Sign>
            </>
          )
        break
      case 'trade answers': {
        const offer = position.offer
        urgent = true
        question = offer
          ? `${names[position.turn_player]} gives you ${nameCards(offer.give)} for ${nameCards(offer.get)}. Do you accept?`
          : ''
        if (offer && !has('accept'))
          question = `${names[position.turn_player]} wants ${nameCards(offer.get)}, which you do not have`
        else
          answers = (
            <>
              <Sign kind="main" onClick={() => play('accept')}>
                Accept
              </Sign>
              <Sign onClick={() => play('reject')}>Decline</Sign>
            </>
          )
        break
      }
      case 'trade choice':
        question = has('trade') ? 'Who do you trade with?' : 'Nobody wants this trade'
        urgent = !forced
        if (forced) break
        answers = moves.map(m => (
          <Sign key={m.move} kind={m.kind === 'trade' ? 'main' : 'local'} onClick={() => play(m.move)}>
            {m.kind === 'trade' ? names[m.with] : 'Withdraw the offer'}
          </Sign>
        ))
        break
      case 'main':
        question =
          mode === 'plenty'
            ? `Year of plenty: choose ${firstPick ? 'the second card' : 'two cards'}`
            : mode === 'monopoly'
              ? 'Monopoly: which resource do you take?'
              : mode === 'road' || mode === 'settlement' || mode === 'city'
                ? `Choose a place for the ${mode}`
                : 'Your turn: build, trade, or end it'
        break
    }
  }
  if (forced) urgent = false
  const picking = mine && (mode === 'plenty' || mode === 'monopoly')
  const pick = (r: Resource) => {
    if (mode === 'monopoly') return play(`monopoly ${r}`)
    if (!firstPick) return setFirstPick(r)
    const both = [firstPick, r].sort().join()
    const match = moves.find(m => m.kind === 'plenty' && [...m.take].sort().join() === both)
    if (match) play(match.move)
  }
  const canPick = (r: Resource) =>
    mode === 'monopoly' ||
    moves.some(
      m =>
        m.kind === 'plenty' &&
        (firstPick ? [...m.take].sort().join() === [firstPick, r].sort().join() : m.take.includes(r)),
    )

  const playable = (card: Development) => {
    if (!mine) return false
    return has(
      {
        knight: 'knight',
        'road building': 'roadbuilding',
        'year of plenty': 'plenty',
        monopoly: 'monopoly',
        'victory point': '',
      }[card],
    )
  }
  const playCard = (card: Development) => {
    if (card === 'knight') play('knight')
    else if (card === 'road building') play('roadbuilding')
    else setMode(card === 'monopoly' ? 'monopoly' : 'plenty')
  }

  const build = (kind: 'road' | 'settlement' | 'city', name: string, key: string) => (
    <button
      type="button"
      className={`build${mode === kind ? ' on' : ''}`}
      aria-pressed={mode === kind}
      disabled={!has(kind)}
      title={`${name}: ${COSTS[kind]} (${key})`}
      onClick={() => setMode(mode === kind ? null : kind)}
    >
      <Piece kind={kind} seat={me ?? 0} size={30} />
      <span>{name}</span>
    </button>
  )
  const roll = [...events].reverse().find(e => e.roll !== undefined)

  return (
    <main className="play">
      <div className="map">
        <Board
          board={board}
          position={position}
          marks={marks}
          onAim={setPointed}
          fresh={fresh}
          rolled={position.has_rolled ? position.last_roll : null}
          title="The island"
        />
        {roll && position.last_roll && (
          <p className="roll" key={events.lastIndexOf(roll)}>
            <strong>{position.last_roll}</strong>
            <span>{names[roll.by]} rolled</span>
          </p>
        )}
        {mode === 'trade' && mine && (
          <Trade
            position={position}
            legal={legal}
            mayOffer={table.may_offer}
            onPlay={play}
            onClose={() => setMode(null)}
          />
        )}
        {picking && (
          <section className="over" aria-label={mode === 'plenty' ? 'Year of plenty' : 'Monopoly'}>
            <ResourceCards
              label="Choose a resource"
              counts={position.bank}
              note={() => ''}
              canPick={canPick}
              onPick={pick}
            />
            <Sign small onClick={() => setMode(null)}>
              Keep the card
            </Sign>
          </section>
        )}
        {hint && mode !== 'trade' && !picking && (
          <section className="over hints" aria-label="Hint">
            {hint.moves.length === 0 ? (
              <p>Looking at your moves</p>
            ) : (
              <ol>
                {hint.moves.slice(0, 3).map(({ move, chance }) => (
                  <li key={move}>
                    {nameMove(move, names)} <strong>{(100 * chance).toFixed(1)}%</strong>
                  </li>
                ))}
              </ol>
            )}
            <p className="aside">
              Your chance of winning after each move{hint.done ? '' : ', still searching'}.{' '}
              <button type="button" className="link" onClick={() => game.closeHint()}>
                Hide
              </button>
            </p>
          </section>
        )}
      </div>

      <aside className="side">
        <Players
          position={position}
          names={names}
          goal={setup.rules.vp_to_win}
          thinking={thinking?.search ? thinking.seat : undefined}
          count={count}
        />
        {chances && !position.over && <Chances chances={chances} names={names} />}
        <p className="supply">
          Bank: {RESOURCES.map((name, r) => `${position.bank[r]} ${name}`).join(', ')}. {position.deck}{' '}
          development cards left.
        </p>
        <History events={events} names={names} />
        <details className="more">
          <summary>Settings</summary>
          <SettingsPanel onChange={() => game.look()} />
        </details>
      </aside>

      <section className="desk" aria-label="Your side of the table">
        {position.over ? (
          <Ending game={game} names={names} onNew={onNew} onReview={onReview} />
        ) : (
          <>
            <div className={`question${urgent ? ' urgent' : ''}`}>
              <div className="asked">
                <p aria-live="polite">{question}</p>
                {marks.length > 0 && !finger && <p className="pointed">{pointed?.label ?? '\u00a0'}</p>}
              </div>
              {answers}
              {aiming && finger && (
                <Sign kind="main" disabled={!aim} onClick={aim?.choose}>
                  {aim ? `${aim.label}: here` : 'Tap a place on the map'}
                </Sign>
              )}
              <div className="help">
                {asked ? (
                  <>
                    <strong>Leave this game?</strong>
                    <Sign small onClick={onNew}>
                      Leave
                    </Sign>
                    <Sign small onClick={() => setAsked(false)}>
                      Stay
                    </Sign>
                  </>
                ) : (
                  <>
                    {me === null ? (
                      <Sign small onClick={() => game.setPaused(!paused)}>
                        {paused ? 'Go on' : 'Pause'}
                      </Sign>
                    ) : (
                      <>
                        <Sign
                          small
                          disabled={!mine || hint !== null}
                          title="H"
                          onClick={() => game.askHint()}
                        >
                          Hint
                        </Sign>
                        <Sign small disabled={!game.canTakeBack} onClick={() => game.takeBack()}>
                          Take back
                        </Sign>
                      </>
                    )}
                    <Sign small onClick={() => (me === null ? onNew() : setAsked(true))}>
                      New game
                    </Sign>
                  </>
                )}
              </div>
            </div>
            {error && (
              <p className="error" role="alert">
                {error}
              </p>
            )}
            {self?.hand && (
              <div className="hand">
                <ResourceCards
                  label="Your cards"
                  counts={self.hand}
                  picked={discards}
                  onPick={
                    mine && position.phase === 'discard'
                      ? r => setDiscards(d => d.map((n, i) => (RESOURCES[i] === r ? n + 1 : n)))
                      : undefined
                  }
                  canPick={r => {
                    const i = RESOURCES.indexOf(r)
                    const chosen = discards.reduce((a, b) => a + b, 0)
                    return chosen < self.to_discard && discards[i] < (self.hand?.[i] ?? 0)
                  }}
                />
                <DevelopmentCards player={self} mayPlay={playable} onPlay={playCard} />
                <div className="actions">
                  {build('road', 'Road', 'R')}
                  {build('settlement', 'Settlement', 'S')}
                  {build('city', 'City', 'C')}
                  <button
                    type="button"
                    className="build"
                    disabled={!has('buy')}
                    title={`Development card: ${COSTS.buy} (D)`}
                    onClick={() => play('buy')}
                  >
                    <Piece kind="card" seat={me ?? 0} size={30} />
                    <span>Card</span>
                  </button>
                  <button
                    type="button"
                    className={`build${mode === 'trade' ? ' on' : ''}`}
                    aria-pressed={mode === 'trade'}
                    disabled={!(mine && position.phase === 'main' && (has('bank') || table.may_offer))}
                    title="Trade (T)"
                    onClick={() => setMode(mode === 'trade' ? null : 'trade')}
                  >
                    <Piece kind="trade" seat={me ?? 0} size={30} />
                    <span>Trade</span>
                  </button>
                  <Sign
                    kind="main"
                    className="endturn"
                    disabled={!has('end')}
                    title="End your turn (E)"
                    onClick={() => play('end')}
                  >
                    End turn
                  </Sign>
                </div>
              </div>
            )}
          </>
        )}
      </section>
      <Keys
        keys={{
          r: () => has('road') && position.phase === 'main' && setMode('road'),
          s: () => has('settlement') && position.phase === 'main' && setMode('settlement'),
          c: () => has('city') && setMode('city'),
          d: () => has('buy') && play('buy'),
          t: () => mine && position.phase === 'main' && setMode('trade'),
          e: () => has('end') && play('end'),
          ' ': () => has('roll') && play('roll'),
          h: () => mine && !hint && game.askHint(),
          Escape: () => {
            setMode(null)
            setRobbed(null)
          },
        }}
      />
    </main>
  )
}

/** Single keys, except while a control has the focus that needs them itself. */
function Keys({ keys }: { keys: Record<string, () => unknown> }) {
  useEffect(() => {
    const press = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement
      if (event.ctrlKey || event.metaKey || event.altKey || target.closest('input, select, textarea')) return
      if (event.key === ' ' && target.closest('button, [role=button], summary, a')) return
      const act = keys[event.key.length === 1 ? event.key.toLowerCase() : event.key]
      if (!act) return
      event.preventDefault()
      act()
    }
    addEventListener('keydown', press)
    return () => removeEventListener('keydown', press)
  })
  return null
}

function Ending({
  game,
  names,
  onNew,
  onReview,
}: {
  game: GameTable
  names: string[]
  onNew: () => void
  onReview: (code: string) => void
}) {
  const { table, luck } = useTable(game)
  const [copied, setCopied] = useState(false)
  const position = table?.position
  if (!position) return null
  const { winner, players } = position
  const me = game.me
  const title = winner === null ? 'A draw' : winner === me ? 'You win' : `${names[winner]} wins`
  const score = players.map((p, i) => `${names[i]} ${p.points}`).join(', ')
  const fate = luck && me !== null ? Math.round(100 * luck[me]) : null
  const copy = async () => {
    const site = (await server)?.site ?? location.href.split('#')[0]
    const link = `${site}#/replay/${await game.code()}`
    try {
      await navigator.clipboard.writeText(link)
      setCopied(true)
    } catch {
      // Browsers keep the clipboard from pages that did not come over https.
      prompt('Copy this link', link)
    }
  }
  return (
    <div className="ending" role="status">
      <h1>{title}</h1>
      <p>{score}.</p>
      {me !== null && (
        <p>
          {fate === null
            ? 'Adding up the luck…'
            : Math.abs(fate) < 3
              ? 'Luck was even. Play decided this game.'
              : `Dice and cards ${fate > 0 ? 'gave you' : 'cost you'} ${Math.abs(fate)}% of a win. The rest was play.`}
        </p>
      )}
      <div className="row">
        <Sign kind="main" onClick={async () => onReview(await game.code())}>
          Review the game
        </Sign>
        <Sign onClick={onNew}>New game</Sign>
        <Sign onClick={copy}>{copied ? 'Link copied' : 'Copy a link to it'}</Sign>
        {me !== null && (
          <Sign onClick={() => game.takeBack()} disabled={!game.canTakeBack}>
            Take back
          </Sign>
        )}
      </div>
    </div>
  )
}
