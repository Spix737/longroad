// A game on the page: asks the bots for their moves, takes the player's, and keeps what the page
// shows. Components read it with `useTable`.

import { useSyncExternalStore } from 'react'
import {
  type Engine,
  type Event,
  type Move,
  newEngine,
  type Opened,
  type Opinion,
  type Played,
  type Setup,
  type Table,
  type Thinking,
} from '../engine'
import { gameOf } from './levels'
import { parse } from './moves'
import { results, type Speed, settings, unfinished } from './store'

export interface Snapshot {
  opened: Opened | null
  table: Table | null
  events: Event[]
  /** The bot that is choosing a move, with its search if it has one. */
  thinking: { seat: number; search: Thinking | null } | null
  /** Everybody's chance of winning by what the player knows. */
  chances: number[] | null
  hint: { moves: Opinion[]; done: boolean } | null
  /** The luck of every seat, when the game is over. */
  luck: number[] | null
  paused: boolean
  helped: boolean
  error: string | null
}

export interface Start {
  setup: Setup
  seats: string[]
  /** Where the person sits. `null`: nobody, the bots play each other. */
  me: number | null
  seed: number
  opponent: string
}

const PACE: Record<Speed, number> = { slow: 1200, normal: 600, fast: 120 }

const wait = (ms: number) => new Promise(resolve => setTimeout(resolve, ms))

/** A new seed. JavaScript numbers are exact below 2^53. */
export function newSeed(): number {
  const [a, b] = crypto.getRandomValues(new Uint32Array(2))
  return (a & 0x1fffff) * 2 ** 32 + b
}

export class GameTable {
  private engine: Engine | null = null
  private listeners = new Set<() => void>()
  /** Changes when what is under way no longer counts: after a take-back, or at the end. */
  private round = 0
  /** Numbers of the moves the player chose. */
  private chosen: number[] = []
  me: number | null = null
  opponent = ''
  /** Milliseconds between moves, if not what the settings say. */
  pace: number | null = null
  /** Whether results and the unfinished game are kept. */
  private keeps = true

  private snapshot: Snapshot = {
    opened: null,
    table: null,
    events: [],
    thinking: null,
    chances: null,
    hint: null,
    luck: null,
    paused: false,
    helped: false,
    error: null,
  }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  getSnapshot = () => this.snapshot

  private set(change: Partial<Snapshot>) {
    this.snapshot = { ...this.snapshot, ...change }
    for (const listener of this.listeners) listener()
  }

  private fail = (e: unknown) => {
    this.set({ error: e instanceof Error ? e.message : String(e), thinking: null })
  }

  /** Starts a new game. */
  start(options: Start) {
    this.me = options.me
    this.opponent = options.opponent
    this.keeps = options.me !== null
    const { setup, seats, seed } = options
    return this.open(setup.players, engine => engine.ask<Opened>({ do: 'new', setup, seed, seats }))
  }

  /** Goes on with a game that was left. */
  resume(players: number, code: string, me: number, opponent: string, helped: boolean) {
    this.me = me
    this.opponent = opponent
    this.set({ helped })
    return this.open(players, engine => engine.ask<Opened>({ do: 'open', game: code }))
  }

  private async open(players: number, ask: (engine: Engine) => Promise<Opened>) {
    const round = ++this.round
    try {
      const engine = await newEngine(players)
      if (round !== this.round) return engine.close()
      this.engine = engine
      const opened = await ask(engine)
      const table = await engine.ask<Table>({ do: 'view', seat: this.me })
      const events = await engine.ask<Event[]>({ do: 'events', seat: this.me, from: 0 })
      if (round !== this.round) return
      this.chosen = events.flatMap((e, i) => (e.by === this.me ? [i] : []))
      this.set({ opened, table, events })
      this.look()
      await this.run()
    } catch (e) {
      if (round === this.round) this.fail(e)
    }
  }

  close() {
    this.round++
    this.engine?.close()
    this.engine = null
  }

  private beat(): number {
    return this.pace ?? PACE[settings.get().speed]
  }

  /** Lets the bots move until the player has something to decide. */
  private async run() {
    const round = ++this.round
    try {
      while (round === this.round && this.engine) {
        const { table, paused } = this.snapshot
        if (!table || paused) return
        const { position, legal, may_offer } = table
        if (position.over) return await this.finish()
        if (position.to_move === this.me) {
          // Without a choice there is nothing to click, except for rolling and ending the turn.
          const free = position.phase === 'before the roll' || position.phase === 'main' || may_offer
          if (free || legal.length !== 1) return
          await wait(this.beat() / 2)
          if (round === this.round) await this.send(legal[0])
          continue
        }
        const seat = position.to_move
        this.set({ thinking: { seat, search: null } })
        const begun = performance.now()
        const move = await this.think(seat, round)
        if (round !== this.round) return
        const kind = parse(move).kind
        const quick = kind === 'end' || kind === 'reject' || kind === 'accept'
        const pace = this.beat() * (quick ? 0.35 : 1)
        await wait(pace - (performance.now() - begun))
        if (round !== this.round) return
        await this.send(move)
      }
    } catch (e) {
      if (round === this.round) this.fail(e)
    }
  }

  private async think(seat: number, round: number): Promise<Move> {
    const engine = this.engine
    const agent = this.snapshot.opened?.seats[seat] ?? ''
    if (!engine) throw new Error('closed')
    const [name, options = ''] = agent.split(/:(.*)/s)
    if (name !== 'search') return engine.ask<Move>({ do: 'think' })
    const see = (search: Thinking) => {
      if (round === this.round) this.set({ thinking: { seat, search } })
    }
    return (await engine.search({ options }, settings.get().seconds, see)).best
  }

  private async send(move: Move) {
    const engine = this.engine
    if (!engine) return
    const played = await engine.ask<Played>({ do: 'play', move, seat: this.me })
    if (engine !== this.engine) return
    const { event, ...table } = played
    this.set({ table, events: [...this.snapshot.events, event], thinking: null, hint: null })
    this.look()
    if (this.keeps) this.keep()
  }

  /** Plays the player's moves, several for a hand of discards. */
  async play(...moves: Move[]) {
    const round = ++this.round
    try {
      for (const move of moves) {
        this.chosen.push(this.snapshot.events.length)
        await this.send(move)
        if (round !== this.round) return
      }
      await this.run()
    } catch (e) {
      this.fail(e)
    }
  }

  get canTakeBack(): boolean {
    return this.chosen.length > 0
  }

  /** Goes back to the player's last choice. */
  async takeBack() {
    const keep = this.chosen.pop()
    if (keep === undefined || !this.engine) return
    this.round++
    try {
      const table = await this.engine.ask<Table>({ do: 'undo', keep, seat: this.me })
      this.set({
        table,
        events: this.snapshot.events.slice(0, keep),
        thinking: null,
        hint: null,
        luck: null,
        helped: true,
        error: null,
      })
      this.look()
      this.keep()
      await this.run()
    } catch (e) {
      this.fail(e)
    }
  }

  /** Asks the best agent what it would do. */
  async askHint() {
    const { engine, snapshot } = this
    const at = snapshot.table?.moves
    if (!engine || at === undefined || snapshot.hint) return
    this.set({ helped: true, hint: { moves: [], done: false } })
    const show = (moves: Opinion[], done: boolean) => {
      if (this.snapshot.table?.moves === at && this.snapshot.hint) this.set({ hint: { moves, done } })
    }
    try {
      if (snapshot.opened?.setup.players === 2) {
        const see = (t: Thinking) => show(sorted(t), t.done)
        const t = await engine.search({}, settings.get().seconds, see)
        show(sorted(t), true)
      } else {
        show(await engine.ask<Opinion[]>({ do: 'advise' }), true)
      }
    } catch (e) {
      // The player has moved on.
      if (this.snapshot.table?.moves === at) this.fail(e)
    }
  }

  closeHint() {
    this.set({ hint: null })
  }

  setPaused(paused: boolean) {
    this.set({ paused })
    if (!paused) this.run()
    else this.round++
  }

  /** Works out the chances, if they are wanted. */
  async look() {
    const { engine, snapshot } = this
    const at = snapshot.table?.moves
    if (!engine || at === undefined) return
    if (!settings.get().chances) {
      if (snapshot.chances) this.set({ chances: null })
      return
    }
    try {
      const chances = await engine.ask<number[] | null>({ do: 'chances', seat: this.me, at })
      if (this.snapshot.table?.moves === at) this.set({ chances })
    } catch {
      // Only the bar is missing.
    }
  }

  async code(): Promise<string> {
    if (!this.engine) throw new Error('closed')
    return (await this.engine.ask<{ code: string }>({ do: 'save' })).code
  }

  private async keep() {
    if (!this.keeps || this.me === null) return
    const over = this.snapshot.table?.position.over
    const { helped } = this.snapshot
    const code = await this.code().catch(() => null)
    const players = this.snapshot.opened?.setup.players
    if (code && !over && players)
      unfinished.set({ code, players, seat: this.me, opponent: this.opponent, helped })
  }

  private async finish() {
    const { engine, snapshot } = this
    const { table, opened, events, helped } = snapshot
    if (!engine || !table || !opened || snapshot.luck) return
    const luck = opened.seats.map(() => 0)
    for (let at = 0; at < events.length; at++) {
      const part = await engine.ask<number[]>({ do: 'luck', at })
      part.forEach((x, seat) => {
        luck[seat] += x
      })
    }
    this.set({ luck })
    if (!this.keeps || this.me === null) return
    unfinished.set(null)
    const { winner } = table.position
    const result = {
      when: new Date().toISOString(),
      game: gameOf(opened.setup),
      opponent: this.opponent,
      won: winner === this.me,
      draw: winner === null,
      luck: luck[this.me],
      helped,
      code: await this.code(),
    }
    // The same game can end twice, after a take-back.
    results.set([...results.get().filter(r => r.code !== result.code), result].slice(-500))
  }
}

export function sorted(thinking: Thinking): Opinion[] {
  const first = (o: Opinion) => (o.move === thinking.best ? 1 : 0)
  // Moves that left the race early have been tried less, and their chances are rough.
  return [...thinking.candidates].sort((a, b) => first(b) - first(a) || b.chance - a.chance)
}

export function useTable(game: GameTable): Snapshot {
  return useSyncExternalStore(game.subscribe, game.getSnapshot)
}
