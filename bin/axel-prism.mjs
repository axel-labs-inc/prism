#!/usr/bin/env node
// Zero-dependency CLI entry point for `npx axel-prism`.
import { spawn } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, join } from 'node:path'

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)))
const pkg = JSON.parse(readFileSync(join(ROOT, 'package.json'), 'utf8'))
const args = process.argv.slice(2)
const cmd = args[0]

if (cmd === '-v' || cmd === '-V' || cmd === '--version') {
  console.log(`axel-prism ${pkg.version}`)
  process.exit(0)
}

if (cmd === '-h' || cmd === '--help' || cmd === 'help') {
  console.log(`axel-prism ${pkg.version} — Real-time 3D GPU tensor microscope for MoE LLMs

Usage:
  axel-prism [serve] [options]      Start local Prism explorer (default :8000)
  axel-prism proxy [options]        Start OpenAI-compatible SSE telemetry bridge

Serve options:
  --port <port>                     Port to bind (default: 8000)
  --host <host>                     Host to bind (default: 127.0.0.1)
  --open                            Open Prism in the default browser
  --model <qwen|deepseek>           Default model URL hint when opening
  --mock                            Enable simulated /v1/prism/{stream,poll}
  --profile <qwen4|nvme-3tier>      Simulator profile when --mock is set
  --no-download                     Disable on-demand SHA-256 trace caching

Proxy options:
  --upstream <url>                  Upstream OpenAI server (default http://127.0.0.1:11434)
  --model <name>                    Display model name
  --port <port>                     Proxy port (default: 8002)`)
  process.exit(0)
}

let script = join(ROOT, 'server.mjs')
let pass = args
if (cmd === 'serve') {
  pass = args.slice(1)
} else if (cmd === 'proxy') {
  script = join(ROOT, 'examples', 'openai_proxy.mjs')
  pass = args.slice(1)
} else if (cmd && !cmd.startsWith('-')) {
  console.error(`Unknown command "${cmd}". Run \`axel-prism --help\` for usage.`)
  process.exit(1)
}

const child = spawn(process.execPath, [script, ...pass], { stdio: 'inherit' })
for (const sig of ['SIGINT', 'SIGTERM']) {
  process.on(sig, () => child.kill(sig))
}
child.on('exit', (code, signal) => {
  if (signal) process.kill(process.pid, signal)
  process.exit(code ?? 0)
})
