import type { ButtonHTMLAttributes } from 'react'

interface Props extends ButtonHTMLAttributes<HTMLButtonElement> {
  /** Like road signs: green leads on, white is local, yellow needs attention. */
  kind?: 'main' | 'local' | 'works'
  small?: boolean
}

export function Sign({ kind = 'local', small, className = '', ...rest }: Props) {
  return <button type="button" className={`sign ${kind} ${small ? 'small' : ''} ${className}`} {...rest} />
}
