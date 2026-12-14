#!/usr/bin/env node
// Zero-dependency local server for Axel Prism.
// Serves index.html + ./traces/* and optionally streams a simulated live SSE/poll feed.
//
// Usage:
//   node server.mjs                          # Serve viewer + bundled RTX PRO 6000 traces on :8000
//   node server.mjs --mock                   # Also expose simulated live stream at /v1/prism/stream
//   node server.mjs --mock --profile nvme-3tier --port 8000

import { createServer } from 'node:http'
import { readFile } from 'node:fs/promises'
import { randomUUID } from 'node:crypto'
import { extname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import { simSource, simRoute, simState } from './protocol/simulator.mjs'

const ROOT = resolve(fileURLToPath(new URL('.', import.meta.url)))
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
    mock: { type: 'boolean', default: false },
    profile: { type: 'string', default: 'qwen4' },
    'poll-only': { type: 'boolean', default: false },
    help: { type: 'boolean', default: false },
  },
})

if (v.help) {
  console.log(`Usage: node server.mjs [options]

Options:
  --port <port>               Port to bind (default: 8000)
  --host <host>               Host to bind (default: 127.0.0.1)
  --mock                      Enable simulated /v1/prism/{stream,poll} endpoints
  --profile <qwen4|nvme-3tier> Simulator profile when --mock is set (default: qwen4)
  --poll-only                 Return 204 on SSE to test HTTP poll fallback
  --help                      Show this help message`)
  process.exit(0)
}

if (!['qwen4', 'nvme-3tier'].includes(v.profile)) {
  throw new TypeError(`Unknown profile "${v.profile}" (expected qwen4 or nvme-3tier)`)
}

const source = { ...simSource(v.profile), boot_id: randomUUID() }
const interval = 50
const scale = v.profile === 'qwen4' ? 50000 : 100000
const rows = []
const events = []
const clients = new Set()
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

function safeStaticPath(pathname) {
  const rel = pathname === '/' ? 'index.html' : pathname.replace(/^\/+/, '')
  const full = resolve(ROOT, rel)
  if (!full.startsWith(ROOT + '/') && full !== join(ROOT, 'index.html')) return null
  return full
}

const app = createServer(async (req, res) => {
  const u = new URL(req.url, `http://${v.host}`)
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

  const filePath = safeStaticPath(decodeURIComponent(u.pathname))
  if (!filePath) {
    res.writeHead(403).end('Forbidden')
    return
  }
  try {
    const body = await readFile(filePath)
    res.writeHead(200, {
      'Content-Type': MIME[extname(filePath)] || 'application/octet-stream',
      'Cache-Control': 'no-cache',
    })
    res.end(body)
  } catch {
    res.writeHead(404).end('Not found')
  }
})

app.listen(Number(v.port), v.host, () => {
  const base = `http://${v.host}:${app.address().port}`
  console.log(`Axel Prism ready at ${base}`)
  if (v.mock) {
    console.log(`Simulated live stream (${v.profile}): ${base}/?live=${base}`)
  }
})

for (const signal of ['SIGTERM', 'SIGINT']) {
  process.once(signal, () => {
    clearInterval(timer)
    app.close()
    app.closeAllConnections()
  })
}
