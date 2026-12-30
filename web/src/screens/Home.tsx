import { useEffect, useState } from 'react'
import { Board } from '../board/Board'
import { type OwnBot, server } from '../engine'
import { CLASSIC, type Game, LEVELS, SETUPS, seatNames } from '../game/levels'
import { rate } from '../game/rating'
import { results, settings, unfinished, useStored } from '../game/store'
import { GameTable, newSeed, type Start, useTable } from '../game/table'
import { Sign } from '../ui/Sign'

const REPO = 'https://github.com/Spix737/longroad'

type Seat = 'random' | 'first' | 'last'

export function Home({ onStart, onResume }: { onStart: (start: Start) => void; onResume: () => void }) {
  const [game, setGame] = useState<Game>('duel')
  const [level, setLevel] = useState<Record<Game, string>>({ duel: 'policy', classic: 'race' })
  const [seat, setSeat] = useState<Seat>('random')
  const [bots, setBots] = useState<OwnBot[]>([])
  const [local, setLocal] = useState(false)
  const left = useStored(unfinished)
  const setup = SETUPS[game]
  const own = bots.filter(bot => bot.players.includes(setup.players))
  const chosen = level[game]

  useEffect(() => {
    server.then(hello => {
      setLocal(hello !== null)
      setBots(hello?.bots ?? [])
    })
  }, [])

  const agent = () => {
    const known = LEVELS[game].find(l => l.id === chosen)
    if (!known) return chosen
    // The program on this computer searches by itself, with all processors.
    return known.agent
  }
  const start = (watch: boolean) => {
    const n = setup.players
    const me = watch ? null : { random: Math.floor(Math.random() * n), first: 0, last: n - 1 }[seat]
    const seats = Array.from({ length: n }, (_, i) => (i === me ? 'human' : agent()))
    onStart({ setup, seats, me, seed: newSeed(), opponent: chosen })
  }

  return (
    <>
      <main className="home">
        <section className="start">
          <h1>Longroad</h1>
          <p className="lead">
            Play strong open agents at the classic game of roads, settlements and trading. They run in your
            browser: no account, no ads, nothing to install.
          </p>
          <form
            onSubmit={event => {
              event.preventDefault()
              start(false)
            }}
          >
            <fieldset className="switch">
              <legend>Game</legend>
              {(['duel', 'classic'] as const).map(kind => (
                <label key={kind}>
                  <input type="radio" name="game" checked={game === kind} onChange={() => setGame(kind)} />
                  <span>{kind === 'duel' ? 'Two players' : 'Four players'}</span>
                </label>
              ))}
            </fieldset>
            <p className="aside">
              {game === 'duel'
                ? 'To 15 points, with even dice, as online tables play one on one.'
                : 'To 10 points, with trades between players, by the rules of the box.'}
            </p>
            <fieldset className="levels">
              <legend>{game === 'duel' ? 'Opponent' : 'Opponents'}</legend>
              {LEVELS[game].map(l => (
                <label key={l.id}>
                  <input
                    type="radio"
                    name="level"
                    checked={chosen === l.id}
                    onChange={() => setLevel({ ...level, [game]: l.id })}
                  />
                  <span>
                    <strong>{l.name}</strong> <span>{l.about}</span>
                  </span>
                </label>
              ))}
              {own.map(bot => (
                <label key={bot.name}>
                  <input
                    type="radio"
                    name="level"
                    checked={chosen === bot.name}
                    onChange={() => setLevel({ ...level, [game]: bot.name })}
                  />
                  <span>
                    <strong>{bot.name}</strong> <span>Your own bot.</span>
                  </span>
                </label>
              ))}
            </fieldset>
            <label className="seat">
              You sit{' '}
              <select value={seat} onChange={e => setSeat(e.target.value as Seat)}>
                <option value="random">anywhere</option>
                <option value="first">first</option>
                <option value="last">last</option>
              </select>
            </label>
            <div className="row">
              <Sign kind="main" type="submit">
                Start the game
              </Sign>
              {left && <Sign onClick={onResume}>Go on with your last game</Sign>}
              <Sign onClick={() => start(true)}>Watch the agents</Sign>
            </div>
          </form>
        </section>
        <Demo />
      </main>
      <div className="below">
        <YourGames game={game} />
        <section>
          <h2>Build a better one</h2>
          <p>
            Longroad is a simulator first. One processor core plays through 10,000 games of random moves a
            second, and a bot can be written in any language: it reads a position and writes a move. This one
            always takes the first legal move:
          </p>
          <pre>
            <code>{`import json, sys

for line in sys.stdin:
    question = json.loads(line)
    print(question["legal"][0], flush=True)`}</code>
          </pre>
          <p>
            Then ask how strong it is, or whether today's version beats yesterday's. Duplicate deals and
            luck-adjusted results answer with a fraction of the games:
          </p>
          <pre>
            <code>{`longroad match "bot:python my_bot.py" race
longroad test  "bot:python my_bot.py" "bot:python my_old_bot.py"`}</code>
          </pre>
          <p>
            The nets, the training code and what we learned on the way are all there. So is a list of ideas
            nobody has tried yet.
          </p>
          <nav className="row" aria-label="For developers">
            <a href={`${REPO}/blob/main/docs/bots.md`}>Write a bot</a>
            <a href={`${REPO}/blob/main/docs/ideas.md`}>Ideas to try</a>
            <a href={`${REPO}/blob/main/docs/results.md`}>Results so far</a>
            <a href={REPO}>All of the code</a>
          </nav>
        </section>
        {!local && (
          <section>
            <h2>Play on your own computer</h2>
            <p>
              One file for Windows, macOS or Linux has all of this in it. The hardest agent then uses every
              core at full speed, and your own bots can sit at the table.
            </p>
            <nav className="row" aria-label="Downloads">
              <a href={`${REPO}/releases/latest`}>Download</a>
              <a href={`${REPO}/blob/main/docs/play.md`}>How to run it</a>
            </nav>
          </section>
        )}
      </div>
    </>
  )
}

/** The four-player agent against itself, played while the page is open. */
function Demo() {
  const [game, setGame] = useState(() => new GameTable())
  const { opened, table, error } = useTable(game)
  const over = table?.position.over

  useEffect(() => {
    // Nothing moves by itself for those who do not want it.
    const still = matchMedia('(prefers-reduced-motion: reduce)').matches
    game.pace = 350
    game.start({ setup: CLASSIC, seats: Array(4).fill('apex'), me: null, seed: newSeed(), opponent: 'apex' })
    if (still) game.setPaused(true)
    const hide = () => game.setPaused(still || document.hidden)
    document.addEventListener('visibilitychange', hide)
    return () => {
      document.removeEventListener('visibilitychange', hide)
      game.close()
    }
  }, [game])

  useEffect(() => {
    if (!over) return
    const timer = setTimeout(() => setGame(new GameTable()), 8000)
    return () => clearTimeout(timer)
  }, [over])

  if (error) return <p className="demo error">{error}</p>
  if (!opened || !table) return <div className="demo" aria-busy="true" />
  const { position } = table
  const names = seatNames(opened.seats, null)
  const best = Math.max(...position.players.map(p => p.points))
  return (
    <figure className="demo">
      <Board
        board={opened.board}
        position={position}
        rolled={position.has_rolled ? position.last_roll : null}
        title="Four copies of an agent playing each other"
      />
      <figcaption>
        {position.over && position.winner !== null
          ? `${names[position.winner]} wins after ${position.turn} turns. The next game starts in a moment.`
          : `Four copies of Apex, playing in your browser now. Turn ${position.turn + 1}, the leader has ${best} of 10 points.`}
      </figcaption>
    </figure>
  )
}

function YourGames({ game }: { game: Game }) {
  const all = useStored(results)
  const speed = useStored(settings)
  const { games, wins, elo } = rate(all, game)
  if (games === 0) return null
  const last = all
    .filter(r => r.game === game)
    .slice(-5)
    .reverse()
  return (
    <section>
      <h2>Your games</h2>
      <p>
        You have won {wins} of {games} {game === 'duel' ? 'duels' : 'games with four players'}.{' '}
        {elo
          ? `With the luck taken out, you play at about ${Math.round(elo.value / 10) * 10} on the scale of the agents, where Easy is 0. It could be anything from ${Math.round(elo.low / 10) * 10} to ${Math.round(elo.high / 10) * 10}.`
          : 'After three games without hints against the same opponent, you will see here how strong you are.'}
      </p>
      <ul className="games">
        {last.map(r => (
          <li key={r.code}>
            <a href={`#/replay/${r.code}`}>
              {r.won ? 'Won' : r.draw ? 'Drew' : 'Lost'} against{' '}
              {LEVELS[r.game].find(l => l.id === r.opponent)?.name ?? r.opponent}
            </a>
            , {new Date(r.when).toLocaleDateString()}
            {r.luck !== null && Math.abs(r.luck) >= 0.03
              ? `, with ${Math.round(100 * Math.abs(r.luck))}% ${r.luck > 0 ? 'good' : 'bad'} luck`
              : ''}
          </li>
        ))}
      </ul>
      {speed.speed !== 'fast' && games > 5 && (
        <p className="aside">In a hurry? The settings beside the board make the bots faster.</p>
      )}
    </section>
  )
}
