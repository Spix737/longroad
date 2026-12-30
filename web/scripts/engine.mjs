// Builds the engine for the browser and puts it into web/engine, together with the nets and the
// geometry of the board. Needs Rust with the target wasm32-unknown-unknown.
import { execFileSync } from 'node:child_process'
import { copyFileSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const web = join(dirname(fileURLToPath(import.meta.url)), '..')
const root = join(web, '..')
const target = 'wasm32-unknown-unknown'

execFileSync('cargo', ['build', '--release', '-p', 'longroad-wasm', '--target', target], {
  cwd: root,
  stdio: 'inherit',
})
const out = join(web, 'engine')
mkdirSync(out, { recursive: true })
copyFileSync(join(root, 'target', target, 'release', 'longroad_wasm.wasm'), join(out, 'engine.wasm'))
for (const name of readdirSync(join(root, 'weights')).filter(name => name.endsWith('.safetensors')))
  copyFileSync(join(root, 'weights', name), join(out, name))

const { instance } = await WebAssembly.instantiate(readFileSync(join(out, 'engine.wasm')), {
  page: { failed: () => {} },
})
const engine = instance.exports
const request = new TextEncoder().encode('{"do":"geometry"}')
const at = engine.alloc(request.length)
new Uint8Array(engine.memory.buffer, at, request.length).set(request)
const length = engine.answer(at, request.length)
const answer = new TextDecoder().decode(new Uint8Array(engine.memory.buffer, engine.answer_at(), length))
writeFileSync(join(out, 'geometry.json'), `${JSON.stringify(JSON.parse(answer).ok)}\n`)
console.log(`The engine is in ${out}`)
