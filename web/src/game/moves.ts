// Moves by their text form, and what to call them.

import {
  DEVELOPMENTS,
  type Development,
  type Event,
  type Move,
  type PositionView,
  RESOURCES,
  type Resource,
} from '../engine/types'

export type Parsed =
  | { kind: 'settlement' | 'city' | 'road'; at: number }
  | { kind: 'robber'; at: number; from?: number }
  | { kind: 'roll' | 'end' | 'buy' | 'knight' | 'roadbuilding' | 'accept' | 'reject' | 'cancel' }
  | { kind: 'plenty'; take: Resource[] }
  | { kind: 'monopoly' | 'discard'; resource: Resource }
  | { kind: 'bank'; give: Resource; get: Resource }
  | { kind: 'offer'; give: number[]; get: number[] }
  | { kind: 'trade'; with: number }

/** Where on the board a move is, if anywhere. */
export function placeOf(move: Move): { on: 'vertex' | 'edge' | 'hex'; at: number } | null {
  const m = parse(move)
  switch (m.kind) {
    case 'settlement':
    case 'city':
      return { on: 'vertex', at: m.at }
    case 'road':
      return { on: 'edge', at: m.at }
    case 'robber':
      return { on: 'hex', at: m.at }
    default:
      return null
  }
}

/** Cards by resource from `2wood+1ore`. */
function readCards(text: string): number[] {
  const cards = [0, 0, 0, 0, 0]
  for (const part of text.split('+')) {
    const [, count, name] = part.match(/^(\d+)([a-z]+)$/) ?? []
    const r = RESOURCES.indexOf(name as Resource)
    if (r >= 0) cards[r] += Number(count)
  }
  return cards
}

export function writeCards(cards: number[]): string {
  return cards.flatMap((n, r) => (n > 0 ? [`${n}${RESOURCES[r]}`] : [])).join('+')
}

export function parse(move: Move): Parsed {
  const [kind, a, b, c] = move.split(' ')
  switch (kind) {
    case 'settlement':
    case 'city':
    case 'road':
      return { kind, at: Number(a) }
    case 'robber':
      return { kind, at: Number(a), from: b === undefined ? undefined : Number(b) }
    case 'plenty':
      return { kind, take: [a, b].filter(x => x !== undefined) as Resource[] }
    case 'monopoly':
    case 'discard':
      return { kind, resource: a as Resource }
    case 'bank':
      return { kind, give: a as Resource, get: b as Resource }
    case 'offer':
      return { kind, give: readCards(a), get: readCards(c) }
    case 'trade':
      return { kind, with: Number(a) }
    default:
      return { kind } as Parsed
  }
}

/** `2 wood and 1 ore`. */
export function nameCards(cards: readonly number[]): string {
  const parts = cards.flatMap((n, r) => (n > 0 ? [`${n} ${RESOURCES[r]}`] : []))
  return parts.length > 1
    ? `${parts.slice(0, -1).join(', ')} and ${parts[parts.length - 1]}`
    : (parts[0] ?? 'nothing')
}

export const DEVELOPMENT_NAMES: Record<Development, string> = {
  knight: 'Knight',
  'victory point': 'Victory point',
  'road building': 'Road building',
  'year of plenty': 'Year of plenty',
  monopoly: 'Monopoly',
}

/** A move as something to do, for hints: `Build a city`. */
export function nameMove(move: Move, players: string[]): string {
  const m = parse(move)
  switch (m.kind) {
    case 'settlement':
      return 'Settlement'
    case 'city':
      return 'City'
    case 'road':
      return 'Road'
    case 'robber':
      return m.from === undefined ? 'Robber' : `Robber, steal from ${players[m.from]}`
    case 'roll':
      return 'Roll the dice'
    case 'end':
      return 'End the turn'
    case 'buy':
      return 'Buy a development card'
    case 'knight':
      return 'Play a knight'
    case 'roadbuilding':
      return 'Play road building'
    case 'plenty':
      return `Year of plenty: ${m.take.join(' and ')}`
    case 'monopoly':
      return `Monopoly on ${m.resource}`
    case 'discard':
      return `Discard ${m.resource}`
    case 'bank':
      return `Trade ${m.give} for ${m.get} with the bank`
    case 'offer':
      return `Offer ${nameCards(m.give)} for ${nameCards(m.get)}`
    case 'accept':
      return 'Accept the offer'
    case 'reject':
      return 'Decline the offer'
    case 'trade':
      return `Trade with ${players[m.with]}`
    case 'cancel':
      return 'Withdraw the offer'
  }
}

/** A player's name inside a sentence. */
const inside = (name: string) => (name === 'You' ? 'you' : name)

/** What happened, for the history. `null` for what is not worth a line. */
export function describe(event: Event, players: string[]): string | null {
  const m = parse(event.move)
  const mine = event.cards[event.by]
  switch (m.kind) {
    case 'roll': {
      const got = event.cards.flatMap((cards, seat) => {
        const gains = cards?.map(n => Math.max(n, 0)) ?? []
        return gains.some(n => n > 0) ? [`${players[seat]} +${nameCards(gains)}`] : []
      })
      return `rolled ${event.roll}${got.length ? `: ${got.join('; ')}` : ''}`
    }
    case 'end':
    case 'reject':
      return null
    case 'settlement':
      return 'built a settlement'
    case 'city':
      return 'built a city'
    case 'road':
      return 'built a road'
    case 'buy':
      return event.bought ? `bought a card: ${event.bought}` : 'bought a development card'
    case 'knight':
      return 'played a knight'
    case 'roadbuilding':
      return 'played road building'
    case 'plenty':
      return `played year of plenty: ${m.take.join(' and ')}`
    case 'monopoly':
      return `played monopoly on ${m.resource}: ${mine ? mine[RESOURCES.indexOf(m.resource)] : 0} cards`
    case 'robber': {
      const taken = mine?.findIndex(n => n > 0) ?? -1
      const what = taken >= 0 ? RESOURCES[taken] : 'a card'
      return m.from === undefined
        ? 'moved the robber'
        : `moved the robber and stole ${what} from ${inside(players[m.from])}`
    }
    case 'discard':
      return `discarded ${m.resource}`
    case 'bank':
      return `traded ${mine ? -mine[RESOURCES.indexOf(m.give)] : ''} ${m.give} for 1 ${m.get}`
    case 'offer':
      return `offered ${nameCards(m.give)} for ${nameCards(m.get)}`
    case 'accept':
      return 'would accept'
    case 'trade':
      return `traded with ${inside(players[m.with])}`
    case 'cancel':
      return 'withdrew the offer'
  }
}

/** Which development card a move plays. */
export function played(move: Move): Development | null {
  const kind = parse(move).kind
  const card = { knight: 0, roadbuilding: 2, plenty: 3, monopoly: 4 }[kind as string]
  return card === undefined ? null : DEVELOPMENTS[card]
}

/** Whether the seat that looks must do something. */
export function mustDecide(position: PositionView): boolean {
  return !position.over && position.me === position.to_move
}
