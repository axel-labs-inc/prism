import test from 'node:test'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { presetTables, tableBindings } from '../src/embedding-rows.js'
import { validateAtlas, decodeEmbedding } from '../protocol/validator.mjs'

test('preset IDs and exact BF16 bytes stay tied to the source checkpoints', () => {
  const expected = {
    'Qwen4-35B-A3B-FP8': '4811dd9629a120662cc1dad4b73a5d2d7ea23304ae916feb3c8fd28ca84d5f1e',
    'DeepSeek-V4.1-Flash-1214': '445bf3292f5287e55d92fca44f270ad2310a5e8514d17caff12d13599a5c36e5'
  }
  for (const [name, table] of Object.entries(presetTables)) {
    const hash = createHash('sha256')
    for (const [id, row] of Object.entries(table.rows)) hash.update(id + ':').update(Buffer.from(row, 'base64'))
    assert.equal(hash.digest('hex'), expected[name])
  }
  for (const [key, binding] of Object.entries(tableBindings)) {
    const file = key === 'deepseek' ? 'deepseek_v41' : key
    const trace = JSON.parse(readFileSync(new URL('../traces/' + file + '.json', import.meta.url)))
    assert.deepEqual([trace.boot_id, trace.model, trace.rev], [binding.boot, binding.model, binding.rev])
    const embeddings = presetTables[trace.model]
    validateAtlas({ ...trace, embeddings, promptLastId: binding.promptLastId })
    for (const step of trace.steps) assert.ok(embeddings.rows[step.id])
    if (trace.promptTokens) {
      assert.equal(embeddings.revision, trace.rev)
      assert.ok(embeddings.rows[binding.promptLastId])
    }
    if (key === 'microscope') {
      const [a, b] = [16, 22].map(n => trace.steps[n - 1])
      assert.equal(trace.steps[14].id, 310)
      assert.equal(trace.steps[20].id, 310)
      assert.equal(a.routes[17].filter(id => b.routes[17].includes(id)).length, 4)
      assert.equal(decodeEmbedding(embeddings.rows[4016], 2048)[1812], 0.026611328125)
    }
  }
})

test('BF16 decoding preserves sign and rejects truncated or nonfinite rows', () => {
  const pack = (...bytes) => Buffer.from(bytes).toString('base64')
  assert.deepEqual(Array.from(decodeEmbedding(pack(0x80, 0x3f, 0, 0xbf), 2)), [1, -0.5])
  assert.throws(() => decodeEmbedding(pack(1), 1), /embedding/)
  assert.throws(() => decodeEmbedding(pack(0x80, 0x7f), 1), /non-finite/)
  assert.throws(() => decodeEmbedding(pack(0xc0, 0xff), 1), /non-finite/)
})
