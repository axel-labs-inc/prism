#!/usr/bin/env node
// Zero-dependency OpenAI-compatible bridge for Axel Prism v1.
//
// Sits in front of any OpenAI-compatible inference server (vLLM, SGLang, llama.cpp,
// Ollama, MLX) and streams real committed tokens, live tok/s, round ms, and optional
// top-5 logprobs into Axel Prism while forwarding responses untouched.
//
// Because standard OpenAI SSE streams do not expose per-layer MoE expert routing,
// this bridge declares a single-unit topology (experts=1, topK=1) rather than
// fabricating router IDs. For full per-layer MoE expert routing, use
// examples/python_producer.py or emit /v1/prism/stream directly from your engine.
//
// Usage:
//   node examples/openai_proxy.mjs --upstream http://127.0.0.1:11434 --model qwen3 --port 8002
//   # Send chat requests to http://127.0.0.1:8002/v1/chat/completions (with stream: true)
//   # Connect Axel Prism to http://127.0.0.1:8002

import { createServer } from 'node:http'
import { randomUUID } from 'node:crypto'
import { parseArgs } from 'node:util'

const { values: v } = parseArgs({
  options: {
    upstream: { type: 'string', default: 'http://127.0.0.1:11434' },
    model: { type: 'string', default: 'OpenAI-compatible model' },
    hardware: { type: 'string', default: 'Local OpenAI-compatible server' },
    port: { type: 'string', default: '8002' },
    host: { type: 'string', default: '127.0.0.1' },
    help: { type: 'boolean', default: false },
  },
})

if (v.help) {
  console.log(`Usage: node examples/openai_proxy.mjs --upstream <url> [--model <name>] [--port 8002]

Proxies POST /v1/chat/completions and /v1/completions to --upstream while publishing
real token timing and logprobs on GET /v1/prism/{stream,poll}.`)
  process.exit(0)
}

const portNum = Number(v.port)
if (!Number.isInteger(portNum) || portNum < 0 || portNum > 65535) {
  console.error(`Invalid --port "${v.port}" (expected integer 0..65535)`)
  process.exit(1)
}
const hostUrl = v.host.includes(':') && !v.host.startsWith('[') ? `[${v.host}]` : v.host
const upstreamOrigin = new URL(v.upstream).origin
const identity = {
  boot_id: randomUUID(),
  truth: 'LIVE ENGINE',
  mode: 'openai-proxy',
  model: v.model,
  rev: 'openai-bridge-1',
  hardware: v.hardware,
  layers: ['Model'],
  experts: 1,
  topK: 1,
}

const rows = []
const events = []
const clients = new Set()
const t0 = process.hrtime.bigint()
let lastTUs = 0
let seq = 0
let eventSeq = 0
let tokenPos = 0
let lastStats = { tokS: 0, acceptedLen: 1, roundMs: 0, draftKV: 0 }

function nowUs() {
  const us = Number((process.hrtime.bigint() - t0) / 1000n)
  lastTUs = Math.max(lastTUs, us)
  return lastTUs
}

function recordToken(text, dtMs, topLogprobs) {
  seq += 1
  tokenPos += 1
  const roundMs = Math.max(0.01, +dtMs.toFixed(2))
  const tokS = +(1000 / roundMs).toFixed(2)
  lastStats = { tokS, acceptedLen: 1, roundMs, draftKV: 0 }
  const row = {
    seq,
    tUs: nowUs(),
    token: tokenPos,
    text,
    spec: 'target',
    routes: [[0]],
    weights: [[1]],
    stats: lastStats,
  }
  if (Array.isArray(topLogprobs) && topLogprobs.length) {
    const probs = topLogprobs
      .slice(0, 5)
      .filter((x) => typeof x?.token === 'string' && x.token.length > 0 && Number.isFinite(x.logprob))
      .map((x) => ({ text: x.token, p: Math.min(1, Math.max(0, +Math.exp(x.logprob).toFixed(5))) }))
    const sum = probs.reduce((a, b) => a + b.p, 0)
    if (probs.length && sum <= 1.000001) row.probs = probs
  }
  rows.push(row)
  if (rows.length > 512) rows.shift()
  broadcast()
}

function recordEvent(message) {
  events.push({ seq: ++eventSeq, tUs: nowUs(), message: message.slice(0, 1024) })
  if (events.length > 64) events.shift()
  broadcast()
}

function delta(c) {
  const reset = (c.boot && c.boot !== identity.boot_id) || c.since > seq || c.ev > eventSeq
  const outRoutes = rows.filter((r) => reset || r.seq > c.since)
  const outEvents = events.filter((e) => reset || e.seq > c.ev)
  const payload = {
    ...identity,
    stats: lastStats,
    route_seq: seq,
    event_seq: eventSeq,
    states_hash: '0',
    routes: outRoutes,
    events: outEvents,
  }
  Object.assign(c, { boot: identity.boot_id, since: seq, ev: eventSeq })
  return JSON.stringify(payload)
}

function broadcast() {
  for (const c of clients) {
    if (c.res.writableEnded || c.res.destroyed || c.blocked) continue
    try {
      if (!c.res.write(`data: ${delta(c)}\n\n`)) {
        c.blocked = true
        const deadline = setTimeout(() => { clients.delete(c); c.res.destroy() }, 5000).unref()
        c.res.once('drain', () => { clearTimeout(deadline); c.blocked = false })
      }
    } catch {
      clients.delete(c)
    }
  }
}

async function handleProxy(req, res, pathname) {
  const chunks = []
  for await (const ch of req) chunks.push(ch)
  const bodyBuf = Buffer.concat(chunks)

  const headers = {}
  for (const k of ['content-type', 'authorization']) {
    if (req.headers[k]) headers[k] = req.headers[k]
  }
  const upstreamRes = await fetch(upstreamOrigin + pathname, {
    method: req.method,
    headers,
    body: bodyBuf,
  })
  const ct = upstreamRes.headers.get('content-type') || 'application/json'
  res.writeHead(upstreamRes.status, {
    'Content-Type': ct,
    'Access-Control-Allow-Origin': '*',
    'Cache-Control': 'no-cache',
  })

  if (!upstreamRes.body || !ct.includes('text/event-stream')) {
    const buf = Buffer.from(await upstreamRes.arrayBuffer())
    res.end(buf)
    return
  }

  let buf = ''
  let lastTokenAt = performance.now()
  recordEvent(`Stream started · ${pathname}`)

  for await (const chunk of upstreamRes.body) {
    res.write(chunk)
    buf += Buffer.from(chunk).toString('utf8').replace(/\r\n/g, '\n')
    let sep
    while ((sep = buf.indexOf('\n\n')) !== -1) {
      const frame = buf.slice(0, sep)
      buf = buf.slice(sep + 2)
      const dataLine = frame
        .split('\n')
        .filter((l) => l.startsWith('data:'))
        .map((l) => l.slice(5).trim())
        .join('\n')
      if (!dataLine || dataLine === '[DONE]') continue
      try {
        const msg = JSON.parse(dataLine)
        const choice = msg.choices?.[0]
        const text = choice?.delta?.content ?? choice?.delta?.reasoning_content ?? choice?.text ?? ''
        const topLogprobs = choice?.logprobs?.content?.[0]?.top_logprobs
        if (text) {
          const now = performance.now()
          recordToken(text, now - lastTokenAt, topLogprobs)
          lastTokenAt = now
        }
      } catch {
        // Ignore non-JSON keepalive frames.
      }
    }
  }
  res.end()
  recordEvent(`Stream finished · ${lastStats.tokS} tok/s`)
}

const server = createServer(async (req, res) => {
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
    res.setHeader('Access-Control-Allow-Headers', 'content-type, authorization')
    res.writeHead(204).end()
    return
  }

  const prism = /^\/v1\/(?:prism|atlas)\/(stream|poll)$/.exec(u.pathname)
  if (req.method === 'GET' && prism) {
    res.setHeader('Cache-Control', 'no-cache, no-store, no-transform')
    const c = {
      res,
      boot: q.get('boot_id'),
      since: Number(q.get('since') || '0'),
      ev: Number(q.get('events_since') || '0'),
    }
    if (![c.since, c.ev].every((x) => Number.isSafeInteger(x) && x >= 0)) {
      res.writeHead(400).end()
      return
    }
    if (prism[1] === 'poll') {
      res.writeHead(200, { 'Content-Type': 'application/json' }).end(delta(c))
      return
    }
    res.writeHead(200, { 'Content-Type': 'text/event-stream', 'X-Accel-Buffering': 'no' })
    clients.add(c)
    res.on('close', () => clients.delete(c))
    res.write(`data: ${delta(c)}\n\n`)
    return
  }

  if (req.method === 'POST' && (u.pathname === '/v1/chat/completions' || u.pathname === '/v1/completions')) {
    try {
      await handleProxy(req, res, u.pathname)
    } catch (err) {
      if (!res.headersSent) res.writeHead(502, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ error: String(err.message || err) }))
    }
    return
  }

  res.writeHead(404).end('Not found')
})

const keepalive = setInterval(() => {
  broadcast()
}, 1000).unref()

server.listen(portNum, v.host, () => {
  const base = `http://${hostUrl}:${server.address().port}`
  console.log(`Axel Prism OpenAI bridge listening on ${base}`)
  console.log(`Upstream: ${upstreamOrigin}  ·  Model: ${v.model}`)
  console.log(`1) Point your OpenAI client at ${base}/v1/chat/completions (stream: true)`)
  console.log(`2) Connect Axel Prism to ${base}`)
})

for (const signal of ['SIGTERM', 'SIGINT']) {
  process.once(signal, () => {
    clearInterval(keepalive)
    server.close()
    server.closeAllConnections()
  })
}
