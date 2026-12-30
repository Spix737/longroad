import { useEffect, useState, useSyncExternalStore } from 'react'
import { unfinished } from './game/store'
import { GameTable, type Start } from './game/table'
import { Home } from './screens/Home'
import { Play } from './screens/Play'
import { Replay } from './screens/Replay'

const subscribe = (listener: () => void) => {
  addEventListener('hashchange', listener)
  return () => removeEventListener('hashchange', listener)
}

const go = (to: string) => {
  location.hash = to
  scrollTo(0, 0)
}

/** The game on the table. It stays while other pages are open. */
let current: GameTable | null = null

function resume(): GameTable | null {
  const left = unfinished.get()
  if (!left) return null
  const table = new GameTable()
  table.resume(left.players, left.code, left.seat, left.opponent, left.helped)
  return table
}

export function App() {
  const hash = useSyncExternalStore(subscribe, () => location.hash)
  const [table, setTable] = useState(current)
  const [, page = '', rest = ''] = hash.split('/')

  const show = (next: GameTable | null) => {
    if (current !== next) current?.close()
    current = next
    setTable(next)
  }

  // biome-ignore lint/correctness/useExhaustiveDependencies: only when the page changes
  useEffect(() => {
    if (page !== 'play' || current) return
    const left = resume()
    if (left) show(left)
    else go('/')
  }, [page])

  const start = (options: Start) => {
    const next = new GameTable()
    next.start(options)
    show(next)
    go('/play')
  }
  const home = () => {
    show(null)
    go('/')
  }

  return (
    <>
      <header className="top">
        <a href="#/" className="brand" hidden={page !== 'play' && page !== 'replay'}>
          <svg viewBox="0 0 32 32" width="28" height="28" aria-hidden="true">
            <path className="hex" d="M16 1.500l12.600 7.250v14.500L16 30.500 3.400 23.250V8.750z" />
            <path className="way" d="M14.200 6h3.600l4 20H10.200z" />
            <path className="dash" d="M16 8v3m0 3.500v3.500m0 3.500v4" />
          </svg>
          Longroad
        </a>
        <nav>
          <a href="https://github.com/Spix737/longroad/blob/main/docs/rules.md">Rules</a>
          <a href="https://github.com/Spix737/longroad">GitHub</a>
        </nav>
      </header>
      {page === 'play' && table ? (
        <Play game={table} onNew={home} onReview={code => go(`/replay/${code}`)} />
      ) : page === 'replay' ? (
        <Replay key={rest} code={rest} onHome={home} />
      ) : (
        <Home
          onStart={start}
          onResume={() => {
            show(resume())
            go('/play')
          }}
        />
      )}
      {page !== 'play' && page !== 'replay' && (
        <footer>
          <p>
            Longroad is free and open: the code is under the MIT licence, the nets for two players under CC
            BY-NC 4.0. It is built on <a href="./third-party.txt">software and fonts by others</a>. Your games
            stay in this browser.
          </p>
          <p>
            CATAN is a trademark of CATAN GmbH. This is an independent project: CATAN GmbH and CATAN Studio
            have nothing to do with it.
          </p>
        </footer>
      )}
    </>
  )
}
