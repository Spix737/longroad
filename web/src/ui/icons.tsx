// Small pictures, drawn on a square of 24.

import type { Development, Resource } from '../engine'

const RESOURCE_PATHS: Record<Resource, string> = {
  wood: 'M12 2l5 7h-2.6l4.6 7h-6v6h-2v-6H5l4.6-7H7z',
  brick:
    'M3 5h8v4H3zM13 5h8v4h-8zM3 15h8v4H3zM13 15h8v4h-8zM3 10h3.5v4H3zM8.500 10h7v4h-7zM17.500 10H21v4h-3.500z',
  sheep:
    'M7.500 6.200a3 3 0 0 1 4.600-.9 3 3 0 0 1 4.900 1.100 3 3 0 0 1 2.200 4.600 3 3 0 0 1-2.700 4.400V20h-2v-3.700h-4V20h-2v-3.900a3 3 0 0 1-2.300-2.500 3.300 2.600 0 1 1-.6-4.900 3 3 0 0 1 1.900-2.500z',
  wheat:
    'M11 22V11.500C8.300 11.300 6.600 9.700 6.400 7c2.600.1 4.300 1.300 4.900 3.400C10.200 8 10.300 5 12 2c1.700 3 1.800 6 .7 8.400C13.300 8.300 15 7.100 17.600 7c-.2 2.700-1.900 4.300-4.600 4.500v2.900c.7-1.900 2.300-3 4.600-3.100-.2 2.700-1.900 4.300-4.600 4.500V22zM11 15.800c-2.700-.2-4.400-1.800-4.600-4.500 2.300.1 3.900 1.200 4.600 3.100z',
  ore: 'M3 20l5.500-11 3 4L15.500 4 21 20zm5.300-6.500L6 18h4z',
}

export function ResourceIcon({ kind, size = 24 }: { kind: Resource; size?: number }) {
  return (
    <svg className="icon" viewBox="0 0 24 24" width={size} height={size} aria-hidden="true">
      <path d={RESOURCE_PATHS[kind]} />
    </svg>
  )
}

export function resourcePath(kind: Resource): string {
  return RESOURCE_PATHS[kind]
}

const DEVELOPMENT_PATHS: Record<Development, string> = {
  knight: 'M12 2l8 3v6c0 5-3.300 9-8 11-4.700-2-8-6-8-11V5zm0 3.200L7 7v4c0 3.400 2 6.200 5 7.800z',
  'victory point':
    'M12 2l2.900 6.600 7.100.7-5.400 4.700 1.600 7L12 17.300 5.800 21l1.600-7L2 9.300l7.100-.7z',
  'road building': 'M9 2h6l5 20h-6.500l-.4-4h-2.200l-.4 4H4zm2.300 3l-.3 3h2l-.3-3zm-.6 6l-.4 4h3.400l-.4-4z',
  'year of plenty': 'M7 3h10v4h4v14H3V7h4zm2 4h6V5H9zm2 3v3H8v2h3v3h2v-3h3v-2h-3v-3z',
  monopoly:
    'M12 2a10 10 0 1 1 0 20 10 10 0 0 1 0-20zm0 4a6 6 0 1 0 0 12 6 6 0 0 0 0-12zm0 3a3 3 0 1 1 0 6 3 3 0 0 1 0-6z',
}

export function DevelopmentIcon({ kind, size = 24 }: { kind: Development; size?: number }) {
  return (
    <svg className="icon" viewBox="0 0 24 24" width={size} height={size} aria-hidden="true">
      <path fillRule="evenodd" d={DEVELOPMENT_PATHS[kind]} />
    </svg>
  )
}

/** What can be built or done, in the player's colour. */
export function Piece({
  kind,
  seat,
  size = 26,
}: {
  kind: 'road' | 'settlement' | 'city' | 'card' | 'trade'
  seat: number
  size?: number
}) {
  const drawing = {
    road: (
      <g transform="translate(0,-6) rotate(-35)">
        <path className="road casing" d="M-22,0H22" />
        <path className={`road line seat${seat}`} d="M-22,0H22" />
      </g>
    ),
    settlement: <path className={`house seat${seat}`} d={SETTLEMENT} />,
    city: <path className={`house seat${seat}`} d={CITY} />,
    card: <path className={`house seat${seat}`} d="M-14,-26H14V14H-14ZM-6,-12H6V0H-6Z" />,
    trade: (
      <path
        className={`house seat${seat}`}
        d="M-24,-23H6V-31L24,-17L6,-3V-11H-24ZM24,11H-6V19L-24,5L-6,-9V-1H24Z"
        transform="translate(0,0)"
      />
    ),
  }[kind]
  return (
    <svg className="piece" viewBox="-28 -34 56 56" width={size} height={size} aria-hidden="true">
      {drawing}
    </svg>
  )
}

export const SETTLEMENT = 'M-15,14V-5L0,-19L15,-5V14Z'
export const CITY = 'M-23,16V-12L-12,-28L-1,-12V-5H23V16Z'
