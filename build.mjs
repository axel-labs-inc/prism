#!/usr/bin/env node
// Zero-dependency builder for Axel Prism.
// Compiles modular src/* into index.html (loads ./traces/*.json via server.mjs).
// Pass --offline to also emit a single-file dist/prism-offline.html with all traces embedded.

import fs from 'node:fs'
import { fileURLToPath } from 'node:url'
import { gzipSync } from 'node:zlib'
import { validateAtlas } from './src/schema.mjs'

process.chdir(fileURLToPath(new URL('.', import.meta.url)))
const offline = process.argv.includes('--offline')
const read = (f) => fs.readFileSync('src/' + f, 'utf8')

const css = ['base.css', 'study.css'].map(read).join('\n')
const code = [
  'three.js',
  'schema.mjs',
  'demo.js',
  'transport.js',
  'geometry.js',
  'stages.js',
  'camera.js',
  'input.js',
  'playback.js',
  'values.js',
  'scope.js',
  'insight.js',
  'hyper.js',
  'lessons.js',
  'embedding-rows.js',
  'lookup.js',
  'tour.js',
  'streams.js',
  'start.js',
]
  .map(read)
  .join('\n')

const files = {
  microscope: 'microscope',
  pelican: 'pelican',
  batch100: 'batch100',
  append511k: 'append511k',
  deepseek: 'deepseek_v41',
}
const present = Object.keys(files).filter((k) => fs.existsSync(`traces/${files[k]}.json`))
// Packaged installs fetch verified official traces on demand if ./traces/ is absent.
const traces = present.length ? present : Object.keys(files)
// DeepSeek-V4.1-Flash (4 Streams) pairs the DeepSeek microscope with a separate C=4 multi-stream recording.
const c4File = 'traces/deepseek_v41_c4_streams.json'
if (!present.length || fs.existsSync(c4File)) traces.push('deepseek4')

const fonts =
  '<link rel="preconnect" href="https://fonts.googleapis.com">' +
  '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>' +
  '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Instrument+Sans:wght@400;500;600&display=swap">'

const ui = read('ui.html')

const webHtml =
  '<!doctype html><html lang="en"><head><meta charset="utf-8">' +
  '<meta name="viewport" content="width=device-width,initial-scale=1">' +
  '<title>Axel Labs / Prism</title>' +
  fonts +
  '<style>' +
  css +
  '</style></head>\n' +
  ui +
  '\n<script type="module">\nconst bundled=null\nconst traceSlots=' +
  JSON.stringify(traces) +
  '\n' +
  code +
  '\n</script></body></html>\n'

fs.writeFileSync('index.html', webHtml)
console.log(`Built index.html (${(webHtml.length / 1024).toFixed(1)} KB)`)

if (offline) {
  const pack = {}
  if (traces.includes('deepseek4')) pack.deepseek_v41_c4_streams = gzipSync(fs.readFileSync(c4File)).toString('base64')
  for (const k of traces.filter((k) => files[k])) {
    const p = `traces/${files[k]}.json`
    const trace = fs.readFileSync(p)
    validateAtlas(JSON.parse(trace))
    pack[files[k]] = gzipSync(trace).toString('base64')
  }
  fs.mkdirSync('dist', { recursive: true })
  const offlineHtml =
    '<!doctype html><html lang="en"><head><meta charset="utf-8">' +
    '<meta name="viewport" content="width=device-width,initial-scale=1">' +
    '<title>Axel Labs / Prism</title><style>' +
    css +
    '</style></head>\n' +
    ui +
    '\n<script type="module">\nconst bundled=' +
    JSON.stringify(pack) +
    '\nconst traceSlots=' +
    JSON.stringify(traces) +
    '\n' +
    code +
    '\n</script></body></html>\n'
  fs.writeFileSync('dist/prism-offline.html', offlineHtml)
  console.log(
    `Built dist/prism-offline.html (${(offlineHtml.length / 1048576).toFixed(2)} MB, embedded: ${Object.keys(pack).join(', ')})`
  )
}
