// What crosses the border to the engine. The other side is crates/longroad/src/protocol, and
// docs/protocol.md describes it.

export const RESOURCES = ['wood', 'brick', 'sheep', 'wheat', 'ore'] as const
export type Resource = (typeof RESOURCES)[number]

export const DEVELOPMENTS = [
  'knight',
  'victory point',
  'road building',
  'year of plenty',
  'monopoly',
] as const
export type Development = (typeof DEVELOPMENTS)[number]

export interface Rules {
  vp_to_win: number
  discard_limit: number
  friendly_vp: number
  balanced_dice: boolean
  max_turns: number
  max_proposals: number
}

export interface Setup {
  board: 'standard' | 'spiral' | 'balanced' | 'random' | 'mixed'
  players: number
  rules: Rules
}

export interface BoardView {
  resources: (Resource | 'desert')[]
  numbers: number[]
  harbours: { vertices: [number, number]; trades: Resource | 'any' }[]
}

export type Phase =
  | 'setup settlement'
  | 'setup road'
  | 'before the roll'
  | 'main'
  | 'discard'
  | 'robber'
  | 'road building'
  | 'trade answers'
  | 'trade choice'
  | 'over'

export interface PlayerView {
  points: number
  cards: number
  hand: number[] | null
  expected: number[]
  development: number
  development_hand: number[] | null
  bought: number[] | null
  playable: number[] | null
  played: number[]
  settlements: number[]
  cities: number[]
  roads: number[]
  road_length: number
  rates: number[]
  to_discard: number
}

export interface PositionView {
  me: number | null
  phase: Phase
  to_move: number
  turn_player: number
  turn: number
  winner: number | null
  over: boolean
  last_roll: number | null
  has_rolled: boolean
  card_played: boolean
  free_roads: number
  robber: number
  players: PlayerView[]
  longest_road: number | null
  largest_army: number | null
  bank: number[]
  deck: number
  unseen: number[]
  offer: { give: number[]; get: number[]; accepted: number[] } | null
  offers_left: number
  odds: number[]
  dice: { left: number[]; recent: number[]; sevens: number[]; run: number; run_seat: number | null } | null
}

/** A move in its text form, such as `road 12` or `offer 1wood for 1ore`. */
export type Move = string

export interface Event {
  by: number
  move: Move
  roll?: number
  cards: (number[] | null)[]
  bought?: Development
}

export interface Opened {
  setup: Setup
  seed: number
  seats: string[]
  board: BoardView
  moves: number
}

export interface Table {
  position: PositionView
  moves: number
  legal: Move[]
  may_offer: boolean
}

export interface Played extends Table {
  event: Event
}

export interface Opinion {
  move: Move
  chance: number
  error?: number
}

export interface Candidate extends Opinion {
  probability: number
  racing: boolean
}

export interface Thinking {
  done: boolean
  worlds: number
  of: number
  best: Move
  candidates: Candidate[]
}

export interface GameLog {
  setup: Setup
  seed: number
  seats: string[]
  moves: Move[]
}

export type Request =
  | { do: 'new'; setup: Setup; seed: number; seats: string[] }
  | { do: 'open'; game: string | GameLog; seats?: string[] }
  | { do: 'view'; seat: number | null; at?: number }
  | { do: 'play'; move: Move; seat: number | null }
  | { do: 'events'; seat: number | null; from: number }
  | { do: 'undo'; keep: number; seat: number | null }
  | { do: 'think' }
  | { do: 'chances'; seat: number | null; at?: number }
  | { do: 'advise'; at?: number; also?: Move; seconds?: number }
  | { do: 'luck'; at: number }
  | { do: 'save' }
  | { do: 'search'; options?: string; also?: Move; at?: number }
  | { do: 'step'; seconds: number }
  | { do: 'jobs' }
  | { do: 'run'; jobs: [number, number][] }
  | { do: 'take'; results: number[] }

/** A decision to search: the present one, or the one after `at` moves. */
export interface Question {
  options?: string
  also?: Move
  at?: number
}

/** A game with its agents, wherever it runs. */
export interface Engine {
  ask<T>(request: Request): Promise<T>
  /** Searches a duel decision, and tells how it goes. */
  search(question: Question, seconds: number, see?: (thinking: Thinking) => void): Promise<Thinking>
  close(): void
}

export interface OwnBot {
  name: string
  players: number[]
}
