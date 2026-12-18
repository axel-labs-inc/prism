#!/usr/bin/env node
// Zero-dependency local server for Axel Prism.
// Serves index.html + ./traces/* (with optional SHA-256-verified on-demand caching
// for packaged `npx axel-prism` installs) and optionally streams simulated live SSE/poll.
//
// Usage:
//   node server.mjs                          # Serve viewer + bundled RTX PRO 6000 traces on :8000
//   node server.mjs --open                   # Open Prism automatically in your default browser
//   node server.mjs --mock                   # Also expose simulated live stream at /v1/prism/stream
//   node server.mjs --mock --profile nvme-3tier --port 8000

import { createServer } from 'node:http'
import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { createHash, randomUUID } from 'node:crypto'
import { spawn } from 'node:child_process'
import { homedir } from 'node:os'
import { extname, join, relative, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import { simSource, simRoute, simState } from './protocol/simulator.mjs'

const ROOT = resolve(fileURLToPath(new URL('.', import.meta.url)))
const CACHE_DIR = resolve(process.env.AXEL_PRISM_CACHE || join(homedir(), '.cache', 'axel-prism', 'traces'))

// Exact SHA-256 checksums for official RTX PRO 6000 Blackwell traces.
// Used when running from a lightweight npm/PyPI install without local ./traces/.
const KNOWN_TRACES = {
  'microscope.json': 'a098bbea73aad25583074a6c443c66a0a95499958faacbb4fa1f3186dd8b7100',
  'deepseek_v41.json': '81e05ce885d8e33b3816b5af8c68f2dc0ffdd8312ce3a494b7ed5e15b036c0a1',
  'deepseek_v41_c4_streams.json': '5e664a999c9f19115d0790baf4c36027a3095a4adfbfbe5a4596f011a42ee9d9',
  'pelican.json': 'ad51e433ee052a7af924fb95c2142c611add63db2c9077430c536d39a69739c2',
  'batch100.json': '9ae0de4dd00ee4ac4ba068e6b173db94cff8bdbc884f494ee9fd4b5ee2730c5f',
  'append511k.json': '606f4f331700da2c3b0bbaa8cce608ce05180ce58c2cf49d38c9dda86b52b6b3',
}
const TRACE_MIRRORS = [
  'https://axel-labs.com/prism/traces',
  'https://raw.githubusercontent.com/axel-labs-inc/prism/main/traces',
]

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.jpg': 'image/jpeg',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.md': 'text/markdown; charset=utf-8',
}

const { values: v } = parseArgs({
  options: {
    port: { type: 'string', default: '8000' },
    host: { type: 'string', default: '127.0.0.1' },
    open: { type: 'boolean', default: false },
    model: { type: 'string', default: '' },
    mock: { type: 'boolean', default: false },
    profile: { type: 'string', default: 'qwen4' },
    'poll-only': { type: 'boolean', default: false },
    'no-download': { type: 'boolean', default: false },
    help: { type: 'boolean', default: false },
  },
})

if (v.help) {
  console.log(`Usage: node server.mjs [options]

Options:
  --port <port>               Port to bind (default: 8000)
  --host <host>               Host to bind (default: 127.0.0.1)
  --open                      Open Prism in the default browser
  --model <qwen|deepseek>     Open directly to a model (e.g. deepseek)
  --mock                      Enable simulated /v1/prism/{stream,poll} endpoints
  --profile <qwen4|nvme-3tier> Simulator profile when --mock is set (default: qwen4)
  --poll-only                 Return 204 on SSE to test HTTP poll fallback
  --no-download               Never fetch missing official traces from the network
  --help                      Show this help message`)
  process.exit(0)
}

if (!['qwen4', 'nvme-3tier'].includes(v.profile)) {
  console.error(`Unknown --profile "${v.profile}" (expected qwen4 or nvme-3tier)`)
  process.exit(1)
}
const portNum = Number(v.port)
if (!Number.isInteger(portNum) || portNum < 0 || portNum > 65535) {
  console.error(`Invalid --port "${v.port}" (expected integer 0..65535)`)
  process.exit(1)
}
const hostUrl = v.host.includes(':') && !v.host.startsWith('[') ? `[${v.host}]` : v.host

const source = { ...simSource(v.profile), boot_id: randomUUID() }
const interval = 50
const scale = v.profile === 'qwen4' ? 50000 : 100000
const rows = []
const events = []
const clients = new Set()
const inflight = new Map()
let seq = 0
let eventSeq = 0
let timer = null
let lease = 0
let last = 0
let bucket = -1
let states

function advance() {
  const r = simRoute(++seq, source.mode, 12, scale)
  rows.push(r)
  if (rows.length > 256) rows.shift()
  if (seq % 4 === 0) {
    events.push({
      seq: ++eventSeq,
      tUs: r.tUs,
      message:
        source.mode === 'qwen4'
          ? `Verify · ${r.stats.acceptedLen} AL · ${r.stats.roundMs} ms`
          : `NVMe · ${r.stats.promotions} promotions · ${r.stats.ramHits} RAM hits`,
    })
    if (events.length > 64) events.shift()
  }
  if (bucket !== seq >> 5) states = simState((bucket = seq >> 5))
}

function delta(c) {
  const reset = (c.boot && c.boot !== source.boot_id) || c.since > seq || c.ev > eventSeq
  const hash = (bucket + 1).toString(16)
  const outRoutes = rows
    .filter((r) => reset || r.seq > c.since)
    .map((r) => {
      if (!c.compact) return r
      const { routes, ...rest } = r
      return { ...rest, packed: Buffer.from(routes.flat()).toString('base64') }
    })
  const d = {
    ...source,
    stats: rows.at(-1).stats,
    route_seq: seq,
    event_seq: eventSeq,
    states_hash: hash,
    states: reset || c.hash !== hash ? states : undefined,
    routes: outRoutes,
    events: events.filter((e) => reset || e.seq > c.ev),
  }
  Object.assign(c, { boot: source.boot_id, hash, since: seq, ev: eventSeq })
  return JSON.stringify(d)
}

function push(c) {
  if (c.blocked) return
  if (!c.res.write(`data: ${delta(c)}\n\n`)) {
    c.blocked = true
    const deadline = setTimeout(() => c.res.destroy(), 5000).unref()
    c.res.once('drain', () => {
      clearTimeout(deadline)
      c.blocked = false
    })
  }
}

function wake() {
  if (timer) return
  if (!seq) for (let i = 0; i < 36; i++) advance()
  last = Date.now()
  timer = setInterval(() => {
    if (!clients.size && Date.now() > lease) {
      clearInterval(timer)
      timer = null
      return
    }
    if (Date.now() - last >= scale / 1000 - 2) {
      advance()
      last = Date.now()
    }
    for (const c of clients) push(c)
  }, interval)
}

function sha256(buf) {
  return createHash('sha256').update(buf).digest('hex')
}

async function fetchVerifiedTrace(name) {
  const expected = KNOWN_TRACES[name]
  if (!expected) return null
  const cached = join(CACHE_DIR, name)
  try {
    const buf = await readFile(cached)
    if (sha256(buf) === expected) return buf
  } catch {}
  if (v['no-download']) return null
  if (inflight.has(name)) return inflight.get(name)
  const job = (async () => {
    for (const mirror of TRACE_MIRRORS) {
      const url = `${mirror}/${name}`
      try {
        console.log(`Caching verified Blackwell trace ${name} from ${mirror}…`)
        const resp = await fetch(url, { signal: AbortSignal.timeout(45000) })
        if (!resp.ok) continue
        const buf = Buffer.from(await resp.arrayBuffer())
        const got = sha256(buf)
        if (got !== expected) {
          console.error(`SHA-256 mismatch for ${name} from ${url}: got ${got}, expected ${expected}`)
          continue
        }
        await mkdir(CACHE_DIR, { recursive: true })
        const tmp = join(CACHE_DIR, `.${name}.${process.pid}.${Date.now()}.tmp`)
        await writeFile(tmp, buf)
        try {
          await rename(tmp, cached)
          console.log(`Cached ${name} (${(buf.length / 1048576).toFixed(2)} MB, SHA-256 verified) -> ${cached}`)
        } catch {
          await rm(tmp, { force: true }).catch(() => {})
        }
        return buf
      } catch (err) {
        console.error(`Mirror failed (${url}): ${err.message}`)
      }
    }
    return null
  })().finally(() => inflight.delete(name))
  inflight.set(name, job)
  return job
}

function safeStaticPath(pathname) {
  // Strict allowlist: only index.html, /traces/<basename>.json, and /docs/* (never package.json, server.mjs, or dotfiles).
  if (pathname === '/' || pathname === '/index.html') return join(ROOT, 'index.html')
  if (/^\/traces\/[A-Za-z0-9._-]+\.json$/.test(pathname) && !pathname.includes('..')) {
    return join(ROOT, 'traces', pathname.slice('/traces/'.length))
  }
  if (pathname.startsWith('/docs/')) {
    const rel = pathname.slice(1)
    if (rel.split('/').some((seg) => !seg || seg.startsWith('.') || seg === '..')) return null
    const docsRoot = resolve(ROOT, 'docs')
    const full = resolve(ROOT, rel)
    const diff = relative(docsRoot, full)
    if (!diff || diff.startsWith('..') || diff.includes(`..${sep}`)) return null
    return full
  }
  return null
}

function openBrowser(url) {
  const cmd = process.platform === 'darwin' ? ['open', url] : process.platform === 'win32' ? ['cmd', '/c', 'start', '', url] : ['xdg-open', url]
  try {
    const child = spawn(cmd[0], cmd.slice(1), { detached: true, stdio: 'ignore' })
    child.unref()
  } catch {}
}

const app = createServer(async (req, res) => {
  let u
  try {
    u = new URL(req.url, `http://${hostUrl}`)
  } catch {
    res.writeHead(400).end('Bad request')
    return
  }
  const q = u.searchParams

  res.setHeader('Access-Control-Allow-Origin', '*')
  if (req.method === 'OPTIONS') {
    res.writeHead(204).end()
    return
  }
  if (req.method !== 'GET') {
    res.writeHead(405).end()
    return
  }

  const route = /^\/v1\/(?:prism|atlas)\/(stream|poll)$/.exec(u.pathname)
  if (route && v.mock) {
    res.setHeader('Cache-Control', 'no-cache, no-store, no-transform')
    const sse = route[1] === 'stream'
    if (sse && v['poll-only']) {
      res.writeHead(204).end()
      return
    }
    const c = {
      res,
      boot: q.get('boot_id'),
      hash: q.get('states_hash'),
      compact: q.get('compact') === '1',
      since: Number(q.get('since') || '0'),
      ev: Number(q.get('events_since') || '0'),
    }
    if (![c.since, c.ev].every((x) => Number.isSafeInteger(x) && x >= 0)) {
      res.writeHead(400).end()
      return
    }
    wake()
    if (!sse) {
      lease = Date.now() + 1200
      res.writeHead(200, { 'Content-Type': 'application/json' }).end(delta(c))
      return
    }
    res.writeHead(200, { 'Content-Type': 'text/event-stream', 'X-Accel-Buffering': 'no' })
    clients.add(c)
    res.on('close', () => clients.delete(c))
    push(c)
    return
  }

  let pathname
  try {
    pathname = decodeURIComponent(u.pathname)
  } catch {
    res.writeHead(400).end('Bad request')
    return
  }
  if (pathname.startsWith('/prism/traces/')) {
    pathname = pathname.slice('/prism'.length)
  }

  const filePath = safeStaticPath(pathname)
  if (filePath) {
    try {
      const body = await readFile(filePath)
      res.writeHead(200, {
        'Content-Type': MIME[extname(filePath)] || 'application/octet-stream',
        'Cache-Control': 'no-cache',
      })
      res.end(body)
      return
    } catch {}
  }

  const traceMatch = /^\/traces\/([a-z0-9_]+\.json)$/.exec(pathname)
  if (traceMatch && Object.hasOwn(KNOWN_TRACES, traceMatch[1])) {
    const body = await fetchVerifiedTrace(traceMatch[1])
    if (body) {
      res.writeHead(200, {
        'Content-Type': MIME['.json'],
        'Cache-Control': 'no-cache',
      })
      res.end(body)
      return
    }
  }

  res.writeHead(404).end('Not found')
})

app.listen(portNum, v.host, () => {
  const base = `http://${hostUrl}:${app.address().port}`
  const suffix = v.mock ? `/?live=${encodeURIComponent(base)}` : v.model ? `/?model=${encodeURIComponent(v.model)}` : ''
  const target = base + suffix
  console.log(`Axel Prism ready at ${target}`)
  if (v.mock) {
    console.log(`Simulated live stream (${v.profile}): ${target}`)
  }
  if (v.open) openBrowser(target)
})

for (const signal of ['SIGTERM', 'SIGINT']) {
  process.once(signal, () => {
    clearInterval(timer)
    app.close()
    app.closeAllConnections()
  })
}
