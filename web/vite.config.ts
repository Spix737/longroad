import { readFileSync } from 'node:fs'
import react from '@vitejs/plugin-react'
import type { Plugin } from 'vite'
import { defineConfig } from 'vitest/config'

/** Whose work is on the page. The site links to it. */
const thirdParty: Plugin = {
  name: 'third-party',
  apply: 'build',
  generateBundle() {
    const source = readFileSync(new URL('../THIRD_PARTY.txt', import.meta.url))
    this.emitFile({ type: 'asset', fileName: 'third-party.txt', source })
  },
}

export default defineConfig({
  // Relative, so that the site works in any folder: on GitHub Pages and from `longroad serve`.
  base: './',
  plugins: [react(), thirdParty],
  worker: { format: 'es' },
  build: { target: 'es2022', assetsInlineLimit: 0 },
  // `longroad serve --quiet` as the engine of the development site: LONGROAD=1 npm run dev
  server: process.env.LONGROAD ? { proxy: { '/api': 'http://127.0.0.1:4321' } } : {},
  test: { include: ['tests/**/*.test.ts'], testTimeout: 60_000 },
})
