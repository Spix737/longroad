import { useState } from 'react'
import { type Move, type PositionView, RESOURCES, type Resource } from '../engine'
import { nameCards, parse, writeCards } from '../game/moves'
import { ResourceCards } from './Cards'
import { Sign } from './Sign'

const NOTHING = [0, 0, 0, 0, 0]

export function Trade({
  position,
  legal,
  mayOffer,
  onPlay,
  onClose,
}: {
  position: PositionView
  legal: Move[]
  mayOffer: boolean
  onPlay: (move: Move) => void
  onClose: () => void
}) {
  const me = position.players[position.me ?? 0]
  const swaps = legal.map(parse).filter(m => m.kind === 'bank')
  const [bankGive, setBankGive] = useState<Resource | null>(null)
  return (
    <section className="over trade" aria-label="Trade">
      <div className="with">
        <h2>With the bank</h2>
        {bankGive ? (
          <>
            <p>
              {me.rates[RESOURCES.indexOf(bankGive)]} {bankGive} for
            </p>
            <ResourceCards
              label="Take from the bank"
              counts={position.bank}
              note={() => '1'}
              canPick={r => swaps.some(s => s.give === bankGive && s.get === r)}
              onPick={r => onPlay(`bank ${bankGive} ${r}`)}
            />
            <Sign small onClick={() => setBankGive(null)}>
              Give something else
            </Sign>
          </>
        ) : (
          <>
            <p>What do you give?</p>
            <ResourceCards
              label="Give to the bank"
              counts={me.hand ?? NOTHING}
              note={r => String(me.rates[RESOURCES.indexOf(r)])}
              canPick={r => swaps.some(s => s.give === r)}
              onPick={setBankGive}
            />
          </>
        )}
      </div>
      {mayOffer && <Offer hand={me.hand ?? NOTHING} left={position.offers_left} onPlay={onPlay} />}
      <Sign small className="close" onClick={onClose}>
        Close
      </Sign>
    </section>
  )
}

/** Two rows of cards: every click adds one. */
function Offer({
  hand,
  left,
  onPlay,
}: {
  hand: readonly number[]
  left: number
  onPlay: (move: Move) => void
}) {
  const [give, setGive] = useState(NOTHING)
  const [get, setGet] = useState(NOTHING)
  const total = (cards: number[]) => cards.reduce((a, b) => a + b, 0)
  const add = (cards: number[], r: Resource) => cards.map((n, i) => (RESOURCES[i] === r ? n + 1 : n))
  const at = (r: Resource) => RESOURCES.indexOf(r)
  const ready = total(give) > 0 && total(get) > 0
  return (
    <div className="with">
      <h2>With the others</h2>
      <p>You give</p>
      <ResourceCards
        label="You give"
        counts={give}
        canPick={r => get[at(r)] === 0 && give[at(r)] < hand[at(r)]}
        onPick={r => setGive(add(give, r))}
      />
      <p>You get</p>
      <ResourceCards
        label="You get"
        counts={get}
        canPick={r => give[at(r)] === 0 && get[at(r)] < 9}
        onPick={r => setGet(add(get, r))}
      />
      <div className="row">
        <Sign
          kind="main"
          small
          disabled={!ready}
          onClick={() => onPlay(`offer ${writeCards(give)} for ${writeCards(get)}`)}
        >
          {ready ? `Offer ${nameCards(give)} for ${nameCards(get)}` : 'Make the offer'}
        </Sign>
        <Sign
          small
          disabled={total(give) + total(get) === 0}
          onClick={() => {
            setGive(NOTHING)
            setGet(NOTHING)
          }}
        >
          Clear
        </Sign>
        <span className="aside">
          {left === 1 ? 'Your last offer this turn' : `${left} offers left this turn`}
        </span>
      </div>
    </div>
  )
}
