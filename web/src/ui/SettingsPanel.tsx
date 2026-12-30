import { type Speed, settings, useStored } from '../game/store'

export function SettingsPanel({ onChange }: { onChange?: () => void }) {
  const value = useStored(settings)
  const change = (part: Partial<typeof value>) => {
    settings.set({ ...value, ...part })
    onChange?.()
  }
  return (
    <div className="settings">
      <label>
        <input
          type="checkbox"
          checked={value.chances}
          onChange={e => change({ chances: e.target.checked })}
        />
        Show everybody's chance of winning
      </label>
      <label>
        <input type="checkbox" checked={value.count} onChange={e => change({ count: e.target.checked })} />
        Count cards: show what the others must hold
      </label>
      <label>
        Speed of the bots
        <select value={value.speed} onChange={e => change({ speed: e.target.value as Speed })}>
          <option value="slow">Slow</option>
          <option value="normal">Normal</option>
          <option value="fast">Fast</option>
        </select>
      </label>
      <label>
        Time to think for the hardest duel bot
        <select value={value.seconds} onChange={e => change({ seconds: Number(e.target.value) })}>
          {[1, 3, 10, 30].map(s => (
            <option key={s} value={s}>
              up to {s} s
            </option>
          ))}
        </select>
      </label>
    </div>
  )
}
