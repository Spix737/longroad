// A small bot for Node: it builds what it can, on the best numbers, and trades for what it lacks.
//
//     longroad match "bot:node bot.mjs" random
//     longroad serve --bot mine="bot:node bot.mjs"
//
// For every decision the program gets one line of JSON and answers with one line, the move. What
// is in it is described in docs/protocol.md.

import { readFileSync } from 'node:fs'
import { createInterface } from 'node:readline'

const RESOURCES = ['wood', 'brick', 'sheep', 'wheat', 'ore']

// Where everything is, the same for every game: `longroad geometry` prints it.
const geometry = JSON.parse(readFileSync(new URL('../geometry.json', import.meta.url)))
const hexesAt = vertex => geometry.hex_vertices.flatMap((corners, h) => (corners.includes(vertex) ? [h] : []))

// How often a hex pays, in 36 rolls. The desert has no number.
const pips = (board, h) => (board.numbers[h] ? 6 - Math.abs(7 - board.numbers[h]) : 0)
const income = (board, vertex) => hexesAt(vertex).reduce((sum, h) => sum + pips(board, h), 0)

// What a move is worth. The highest number wins.
function value({ position, board }, move) {
  const [kind, ...rest] = move.split(' ')
  const mine = position.players[position.me]
  switch (kind) {
    case 'city':
      return 300 + income(board, +rest[0])
    case 'settlement':
      return 200 + income(board, +rest[0])
    case 'road':
      // Enough roads for the settlements to come, and no more.
      return position.phase !== 'main' || mine.roads.length < 3 * mine.settlements.length + 2
        ? 20 + Math.max(...geometry.edges[+rest[0]].map(v => income(board, v)))
        : -1
    case 'buy':
      return 50
    case 'knight':
      return 40
    case 'bank': {
      // From what is plentiful to what is missing.
      const [give, get] = rest.map(r => mine.hand[RESOURCES.indexOf(r)])
      return get === 0 && give > 4 ? 30 : -1
    }
    case 'robber': {
      const [h, seat] = rest.map(Number)
      const own = [...mine.settlements, ...mine.cities].some(v => hexesAt(v).includes(h))
      return own ? -1 : pips(board, h) + (seat >= 0 ? position.players[seat].points : 0)
    }
    case 'discard':
      return mine.hand[RESOURCES.indexOf(rest[0])]
    default:
      return 0
  }
}

for await (const line of createInterface({ input: process.stdin })) {
  const question = JSON.parse(line)
  const values = question.legal.map(move => value(question, move))
  console.log(question.legal[values.indexOf(Math.max(...values))])
}
