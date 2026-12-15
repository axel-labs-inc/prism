
// Prism v1 + v1.1 + v1.2 · shared by browser modules and Node 22. Units are part of the keys.
// v1.2 adds DeepSeek-V4.1-Flash topology metadata, Hyper-Connection weights and Engram lookups. Every addition is optional.
export function validateAtlas(d){
  const bad=s=>{throw new TypeError('Prism v1 · '+s)}
  const has=(s,a)=>a.includes(s)
  const word=s=>typeof s==='string'&&s.trim().length>0
  const num=x=>Number.isFinite(x)&&x>=0
  const int=x=>Number.isSafeInteger(x)&&x>=0
  const arr=x=>Array.isArray(x)&&x.length>0
  const ids=(x,n)=>arr(x)&&x.every(i=>int(i)&&i<n)&&new Set(x).size===x.length
  const tier=x=>has(x,['gpu','ram','nvme'])
  const kind=d?.kind
  if(d?.version!==1||!has(kind,['model','memory','streams','kernel']))bad('unknown version or kind')
  if(!has(d.truth,['RECORDED TRACE','MEASURED RECEIPT','SCHEMATIC'])||!word(d.source)||!word(d.scope))bad('truth, source and scope required')
  if(d.truth!=='SCHEMATIC'&&(!word(d.hardware)||!word(d.rev)))bad('hardware and revision required')
  if(!arr(d.steps))bad('steps required')
  if(kind==='model'&&(!arr(d.layers)||!d.layers.every(word)||!int(d.experts)||!int(d.topK)||d.topK<1||d.topK>d.experts))bad('invalid model topology')
  if(kind==='model'&&d.format==='tokens-v1')return validateRecording(d)
  let time=-1
  for(const [i,e] of d.steps.entries()){
    const fail=s=>bad('step '+i+' · '+s)
    if(!e||typeof e!=='object'||Array.isArray(e))fail('expected object')
    if(e.tUs!==undefined){if(!num(e.tUs)||e.tUs<time)fail('non-monotonic tUs');time=e.tUs}
    if(kind==='model'){
      if(!int(e.token)||!int(e.layer)||e.layer>=d.layers.length||!ids(e.route,d.experts)||e.route.length!==d.topK)fail('token, layer or expert route')
      if(e.vector!==undefined&&(!arr(e.vector)||!e.vector.every(Number.isFinite)))fail('invalid vector')
      if(e.probs!==undefined&&(!arr(e.probs)||!e.probs.every(p=>word(p?.text)&&num(p.p)&&p.p<=1)||e.probs.reduce((s,p)=>s+p.p,0)>1.000001))fail('invalid probabilities')
      if(e.parents!==undefined&&(!arr(e.parents)||e.parents[0]!==-1||!e.parents.every((p,k)=>k===0||(int(p)&&p<k))))fail('invalid tree')
    }else if(kind==='memory'){
      if(!tier(e.from)||!tier(e.to)||e.from===e.to||!int(e.bytes)||!word(e.op))fail('invalid transfer')
      if(e.activeFraction!==undefined&&(!num(e.activeFraction)||e.activeFraction>1))fail('invalid fraction')
    }else if(kind==='streams'){
      if(e.mode==='burst'){
        if(!int(e.concurrency)||!e.concurrency||!int(e.committed)||!num(e.wallS)||!e.wallS||!num(e.aggregateTokS))fail('invalid burst')
        continue
      }
      if(!word(e.stream)||!word(e.turn)||!word(e.mode)||!int(e.cached)||!int(e.prefilled))fail('invalid turn')
      if(e.ttftMs!==undefined&&!num(e.ttftMs))fail('invalid TTFT')
      if(e.refilledPages!==undefined&&!int(e.refilledPages))fail('invalid page count')
    }else if(!word(e.device)||!word(e.kernel)||!int(e.bytes)||!num(e.us)||!e.us||(e.flops!==undefined&&!num(e.flops)))fail('invalid kernel sample')
  }
  return d
}

// research/routing_v0_1/trace.py emits one manifest then ordered selections.
// Pick one request. Preserve gate invocation identity, especially in verification.
export function fromRoutingV2(jsonl,{request,layers,hardware,source,scope}){
  const [m,...events]=jsonl.trim().split(/\r?\n/).map(row=>JSON.parse(row))
  if(m?.type!=='manifest'||m.schema!=='rse-routing-v2'||m.contains_prompt_text!==false||
     typeof m.model!=='string'||!m.model||typeof m.provenance!=='string'||!m.provenance||
     typeof request!=='string'||!request||typeof scope!=='string'||!scope.trim())
    throw TypeError('Expected a text-free rse-routing-v2 manifest, scope and one request')
  const steps=[]
  for(const e of events){
    if(e?.type!=='selection'||!e.request)throw TypeError('Expected selection')
    if(e.request!==request)continue
    if(!['prefill','verification','decode'].includes(e.phase)||!e.call_id||
       ![e.chunk_id,e.gate_call_id].every(x=>Number.isSafeInteger(x)&&x>=0)||
       !Array.isArray(e.weights)||e.weights.length!==m.topk||!e.weights.every(x=>Number.isFinite(x)&&x>=0))
      throw TypeError('Missing gate identity or invalid weights')
    steps.push({token:e.position,layer:e.layer,route:e.ids,weights:e.weights,phase:e.phase,
      call:e.call_id,chunk:e.chunk_id,gate:e.gate_call_id})
  }
  return validateAtlas({version:1,kind:'model',truth:'RECORDED TRACE',layers,hardware,source,
    scope:scope+' · '+m.provenance,model:m.model.replace(/^Qwen\//,''),rev:m.revision,
    experts:m.experts,topK:m.topk,steps})
}

// Preserve the reported rate because the wall-time field may be rounded.
// Omit prompt samples, request identifiers and unverified acceptance counters.
export function fromConcurrencySweep(bench,{hardware,source,scope,rev}){
  if(!Array.isArray(bench?.concurrency_sweep))throw TypeError('Expected concurrency_sweep')
  return validateAtlas({version:1,kind:'streams',truth:'MEASURED RECEIPT',hardware,source,scope,rev,
    steps:bench.concurrency_sweep.map(r=>({mode:'burst',concurrency:r.concurrency,
      committed:r.total_completion_tokens,wallS:r.wall_s,aggregateTokS:r.aggregate_tok_s}))})
}

// Prism v1.1 · any tensor array may be a compact Q8Blob {q8: base64 signed int8, scale > 0, bias?}.
// Decode exactly: v[i] = (bias ?? 0) + int8[i] * scale. Plain number[] stays valid everywhere.
const B64=/^[A-Za-z0-9+/]*={0,2}$/
export function isQ8(x){
  return !!x&&typeof x==='object'&&!Array.isArray(x)&&typeof x.q8==='string'&&Number.isFinite(x.scale)&&x.scale>0&&
    (x.bias===undefined||Number.isFinite(x.bias))&&Number.isFinite((x.bias??0)+127*x.scale)&&Number.isFinite((x.bias??0)-127*x.scale)
}
export function q8Size(x){
  const s=x.q8
  return s.length%4||!B64.test(s)?-1:s.length/4*3-(s.endsWith('==')?2:s.endsWith('=')?1:0)
}
export function decodeQ8(x){
  if(!isQ8(x))return x
  const raw=atob(x.q8),n=raw.length,v=new Float32Array(n),bias=x.bias??0,scale=x.scale
  for(let i=0;i<n;i++){const u=raw.charCodeAt(i);v[i]=bias+(u>127?u-256:u)*scale}
  return v
}

// Ordered token frames are shared by the SSE, poll and Atlas v1 replay paths.
const natural = n => Number.isSafeInteger(n) && n >= 0
const finite = n => Number.isFinite(n) && n >= 0
const str = s => typeof s==='string' && s.length>0 && s.length<=1024
const list = (a,n,test) => Array.isArray(a) && a.length===n && a.every(test)
// A tensor is number[] or Q8Blob. Non-negative tensors tolerate half a quantization step below zero.
const tensor = (a,n,test) => Array.isArray(a)?list(a,n,test):isQ8(a)&&q8Size(a)===n&&(test!==finite||decodeQ8(a).every(v=>v>=-a.scale/2))
const word = s => typeof s==='string' && s.length<=1024
const ranked = (a,max) => Array.isArray(a) && a.length<=max && a.every(p=>word(p?.text)&&finite(p.p)&&p.p<=1) && a.reduce((s,p)=>s+p.p,0)<=1.000001
const requireThat = (ok,s) => { if(!ok) throw new TypeError('Prism · '+s) }
const hashOK = h => typeof h==='string' && /^[0-9a-f]{1,64}$/i.test(h)
export const atlasLayers = Array.from({length:40},(_,i)=>i%4===3?'QSA':'GDN')
export const qwenShape = {model:'Qwen4-35B-A3B-FP8',layers:atlasLayers,experts:256,topK:8}
export function isQwen(d){
  return d.model===qwenShape.model && d.experts===256 && d.topK===8 && list(d.layers,40,(k,i)=>k===atlasLayers[i])
}
// Prism v1.2 · DeepSeek-V4.1-Flash: 40 layers of SWA, KV-source, indexer and Engram kinds, 384 experts, top 6.
export const deepseekKinds = ['SWA','ENG','KVS','KVS+ENG','IDX']
export const deepseekShape = {model:'DeepSeek-V4.1-Flash-1214',experts:384,topK:6,hiddenSize:5120,moeIntermediate:2304,hcMult:4,
  kvSources:[2,8,14,20],indexLayers:[2,8,14,20,24,28,32,36],engramLayers:[1,14],compressBoundary:20,dsparkLayers:[37,38,39]}
export const deepseekLayers = Array.from({length:40},(_,i)=>i===1?'ENG':i===14?'KVS+ENG':[2,8,20].includes(i)?'KVS':[24,28,32,36].includes(i)?'IDX':'SWA')
export function isDeepSeek(d){
  return /^DeepSeek-V4\.1-Flash/.test(d?.model??'') && d.experts===384 && d.topK===6 && list(d.layers,40,k=>deepseekKinds.includes(k))
}
export const isRich3D = d => isQwen(d) || isDeepSeek(d)
// Sparse lookup rows are little-endian BF16, one entry per vocabulary ID.
// A sign extension or numeric cast here would destroy the stored bit pattern.
export function decodeEmbedding(encoded,width){
  requireThat(natural(width)&&width>0&&width<=32768&&typeof encoded==='string'&&
    encoded.length===4*Math.ceil(width*2/3)&&B64.test(encoded),'embedding size')
  const s=atob(encoded)
  requireThat(s.length===width*2,'embedding width')
  const bits=new Uint32Array(width)
  for(let i=0;i<width;i++){
    const u=s.charCodeAt(2*i)|(s.charCodeAt(2*i+1)<<8)
    requireThat((u&0x7f80)!==0x7f80,'non-finite embedding')
    bits[i]=u<<16
  }
  return new Float32Array(bits.buffer)
}
function embeddingOK(d){
  const t=d.embeddings
  if(d.promptLastId!==undefined)requireThat(d.promptTokens?.length&&natural(d.promptLastId)&&(!t||d.promptLastId<t.rowCount),'last prompt ID')
  if(t===undefined)return
  requireThat(t?.encoding==='bf16le'&&str(t.checkpoint)&&str(t.revision)&&str(t.tensor)&&natural(t.rowCount)&&t.rowCount>0&&
    t.rows&&typeof t.rows==='object'&&!Array.isArray(t.rows),'embedding table')
  const keys=Object.keys(t.rows),width=d.hiddenSize??(isDeepSeek(d)?5120:2048)
  requireThat(keys.length<=4096&&keys.length*width<=16777216,'embedding capacity')
  for(const k of keys){
    requireThat(natural(+k)&&String(+k)===k&&+k<t.rowCount,'embedding ID')
    decodeEmbedding(t.rows[k],width)
  }
}
function topology(d){
  requireThat(str(d.model)&&Array.isArray(d.layers)&&d.layers.length>0&&d.layers.length<=256&&d.layers.every(str)
    &&natural(d.experts)&&d.experts<=65536&&natural(d.topK)&&d.topK>0&&d.topK<=Math.min(64,d.experts),'topology')
  for(const k of ['hiddenSize','moeIntermediate'])if(d[k]!==undefined)requireThat(natural(d[k])&&d[k]>=64&&d[k]<=32768,k)
  if(d.hcMult!==undefined)requireThat(natural(d.hcMult)&&d.hcMult>=1&&d.hcMult<=16,'hcMult')
  const layerIndex=l=>natural(l)&&l<d.layers.length
  for(const k of ['kvSources','indexLayers','engramLayers','dsparkLayers'])
    if(d[k]!==undefined)requireThat(Array.isArray(d[k])&&d[k].length<=d.layers.length&&d[k].every(layerIndex)&&new Set(d[k]).size===d[k].length,k)
  if(d.compressBoundary!==undefined)requireThat(layerIndex(d.compressBoundary),'compressBoundary')
}
// Matrix shapes follow the model: [rows, cols] for W_gate, W_up, W_down, W_router and the router input.
export const dimsOf = d => {const H=d.hiddenSize??2048,M=d.moeIntermediate??512;return {gate:[M,H],up:[M,H],down:[H,M],router:[d.experts,H],input:[1,H]}}
function engramOK(e){
  requireThat(e&&typeof e==='object'&&!Array.isArray(e)&&finite(e.gate)&&e.gate<=1&&finite(e.norm)&&list(e.heads,8,finite)
    &&Array.isArray(e.ngrams)&&e.ngrams.length<=12&&e.ngrams.every(g=>[2,3,4].includes(g?.n)&&typeof g.text==='string'&&g.text.length>0&&g.text.length<=256
      &&(g.hash===undefined||natural(g.hash))&&(g.norm===undefined||finite(g.norm))),'Engram lookup')
}
function statsOK(s){
  requireThat(s && typeof s==='object'&&!Array.isArray(s),'stats')
  for(const k of ['tokS','acceptedLen','roundMs']) if(s[k]!==undefined) requireThat(finite(s[k]),k)
  for(const k of ['gpuHits','ramHits','promotions','swapBytes','draftKV']) if(s[k]!==undefined) requireThat(natural(s[k]),k)
}
function statesOK(s,d){
  requireThat(typeof s?.tiers==='string'&&s.tiers.length===d.layers.length*d.experts&&/^[GRN?]+$/.test(s.tiers),'residency matrix')
}
function ordered(a,max){
  let seq=0,time=0
  requireThat(Array.isArray(a)&&a.length<=8192&&natural(max),'sequence')
  for(const r of a){
    requireThat(natural(r?.seq)&&r.seq>seq&&r.seq<=max&&natural(r.tUs)&&r.tUs>=time,'sequence or time')
    seq=r.seq; time=r.tUs
  }
  requireThat(!a.length||seq===max,'incomplete delta')
}
function eventsOK(events,max){
  ordered(events,max)
  for(const e of events) requireThat(str(e.message),'event text')
}
function checkedRow(row,d){
  return list(row,d.topK,i=>natural(i)&&i<d.experts)&&new Set(row).size===d.topK
}
function telemetry(r,d){
  requireThat(natural(r.token)&&natural(r.tUs)&&natural(r.seq),'token identity')
  requireThat(list(r.routes,d.layers.length,a=>a===null||checkedRow(a,d))&&r.routes.some(Boolean),'expert routes')
  if(r.weights!==undefined)requireThat(list(r.weights,d.layers.length,(w,i)=>w===null||r.routes[i]&&list(w,d.topK,finite)),'weights')
  if(r.text!==undefined)requireThat(typeof r.text==='string'&&r.text.length<=2048,'token text')
  if(r.id!==undefined)requireThat(natural(r.id),'vocabulary ID')
  if(r.spec!==undefined)requireThat(['accepted','target','unknown'].includes(r.spec),'spec status')
  if(r.vector!==undefined)requireThat(list(r.vector,64,Number.isFinite),'64 residual samples')
  if(r.probs!==undefined)requireThat(Array.isArray(r.probs)&&r.probs.length<=5&&r.probs.every(p=>str(p?.text)&&finite(p.p)&&p.p<=1)
    &&r.probs.reduce((s,p)=>s+p.p,0)<=1.000001,'top probabilities')
  if(r.logitLens!==undefined)requireThat(list(r.logitLens,d.layers.length,x=>x===null||ranked(x,5)),'logit lens')
  if(r.layerNorms!==undefined)requireThat(list(r.layerNorms,d.layers.length,finite),'residual norms')
  if(r.parents!==undefined||r.nodeText!==undefined||r.verdicts!==undefined){
    const p=r.parents
    requireThat(Array.isArray(p)&&p.length>0&&p.length<=16&&p[0]===-1&&p.every((x,i)=>!i||natural(x)&&x<i),'tree parents')
    if(r.nodeText!==undefined)requireThat(list(r.nodeText,p.length,str),'tree labels')
    if(r.verdicts!==undefined){
      requireThat(list(r.verdicts,p.length,(v,i)=>i===0?v==='root':['accepted','pruned','unknown'].includes(v)),'tree status')
      const used=new Set()
      for(let i=1;i<p.length;i++)if(r.verdicts[i]==='accepted'){
        requireThat(['accepted','root'].includes(r.verdicts[p[i]])&&!used.has(p[i]),'invalid accepted path')
        used.add(p[i])
      }
    }
  }
  if(r.stats!==undefined)statsOK(r.stats)
  if(r.stateHash!==undefined)requireThat(hashOK(r.stateHash),'token state hash')
  if(r.slices!==undefined){
    requireThat(r.slices&&typeof r.slices==='object'&&!Array.isArray(r.slices),'layer samples')
    for(const [i,s] of Object.entries(r.slices)){
      requireThat(natural(+i)&&+i<d.layers.length&&s&&typeof s==='object','layer sample')
      for(const key of ['alpha','beta','sharedGate'])if(s[key]!==undefined)requireThat(Number.isFinite(s[key])&&s[key]>=0&&s[key]<=1,key)
      if(s.head!==undefined)requireThat(natural(s.head)&&s.head<32,'value head')
      if(s.logits!==undefined)requireThat(tensor(s.logits,d.experts,Number.isFinite),'router logits')
      if(s.channels!==undefined){
        requireThat(s.channels&&typeof s.channels==='object'&&!Array.isArray(s.channels),'expert channels')
        for(const [id,x] of Object.entries(s.channels))requireThat((id==='shared'||natural(+id)&&+id<d.experts)&&tensor(x,d.moeIntermediate??512,Number.isFinite),'SwiGLU channels')
      }
      if(s.inputVec!==undefined)requireThat(tensor(s.inputVec,d.hiddenSize??2048,Number.isFinite),'MoE input vector')
      for(const key of ['hcPre','hcPost'])if(s[key]!==undefined)requireThat(tensor(s[key],d.hcMult??4,Number.isFinite),key)
      if(s.engram!==undefined)engramOK(s.engram)
      if(s.attn!==undefined)requireThat(Array.isArray(s.attn)&&s.attn.length<=32&&s.attn.every((a,k)=>natural(a?.pos)&&finite(a.w)&&a.w<=1&&(!k||a.w<=s.attn[k-1].w))
        &&s.attn.reduce((t,a)=>t+a.w,0)<=1.000001,'attention weights')
      if(s.tiles!==undefined){
        requireThat(Array.isArray(s.tiles)&&s.tiles.length<=16,'weight tiles')
        for(const t of s.tiles){
          const dims=t?.matrix==='input'?undefined:dimsOf(d)[t?.matrix]
          requireThat(Array.isArray(dims)&&[t.row0,t.col0,t.rows,t.cols].every(natural)&&t.rows>=1&&t.cols>=1&&t.rows*t.cols<=4096&&
            t.row0+t.rows<=dims[0]&&t.col0+t.cols<=dims[1]&&tensor(t.data,t.rows*t.cols,Number.isFinite),'tile bounds')
          requireThat(t.matrix==='router'?t.expert===undefined:t.expert==='shared'||natural(t.expert)&&t.expert<d.experts,'tile owner')
        }
      }
      if(s.taps!==undefined){
        requireThat(Array.isArray(s.taps)&&s.taps.length<=4096,'tensor samples')
        const seen=new Set()
        for(const tap of s.taps){
          const dims=dimsOf(d)[tap?.matrix]
          requireThat(Array.isArray(dims)&&natural(tap.row)&&natural(tap.col)&&tap.row<dims[0]&&tap.col<dims[1]&&Number.isFinite(tap.value),'tensor coordinate')
          const ffn=['gate','up','down'].includes(tap.matrix)
          requireThat(ffn?tap.expert==='shared'||natural(tap.expert)&&tap.expert<d.experts:tap.expert===undefined,'matrix owner')
          const address=[tap.matrix,tap.expert,tap.row,tap.col].join('/')
          requireThat(!seen.has(address),'duplicate coordinate')
          seen.add(address)
        }
      }
      if(s.mixer!==undefined)requireThat(tensor(s.mixer,(d.hcMult??4)**2,Number.isFinite),'mixer')
      if(s.surface!==undefined)requireThat(tensor(s.surface,128*128,Number.isFinite),'GDN plane')
      if(s.surface32!==undefined)requireThat(tensor(s.surface32,32*32,Number.isFinite),'GDN block plane')
      if(s.pages!==undefined)requireThat(tensor(s.pages,512,finite),'page groups')
    }
  }
}
export function validateDelta(d){
  requireThat(d&&[d.boot_id,d.mode,d.model,d.rev,d.hardware].every(str)&&['LIVE ENGINE','SIMULATED LIVE'].includes(d.truth),'source identity')
  const shape={...qwenShape,...d}
  topology(shape)
  embeddingOK(shape)
  requireThat(isQwen(shape)||d.layers&&d.experts&&d.topK,'declare model topology')
  statsOK(d.stats)
  if(d.promptTokens!==undefined)requireThat(Array.isArray(d.promptTokens)&&d.promptTokens.length<=4096&&d.promptTokens.every(word),'prompt tokens')
  requireThat(hashOK(d.states_hash),'states_hash')
  if(d.states!==undefined)statesOK(d.states,shape)
  ordered(d.routes,d.route_seq); eventsOK(d.events,d.event_seq)
  const routes=d.routes.map(row=>{
    if(row.packed!==undefined){
      const size=shape.experts>256?2:1,len=shape.layers.length*shape.topK*size
      requireThat(row.routes===undefined&&typeof row.packed==='string'&&row.packed.length===4*Math.ceil(len/3),'packed size')
      const raw=atob(row.packed)
      requireThat(raw.length===len,'route length')
      let i=0
      const routes=shape.layers.map(()=>Array.from({length:shape.topK},()=>raw.charCodeAt(i++)+(size===2?256*raw.charCodeAt(i++):0)))
      const {packed,...rest}=row
      row={...rest,routes}
    }
    telemetry(row,shape)
    return row
  })
  return {...shape,routes}
}
function validateRecording(d){
  topology(d)
  embeddingOK(d)
  requireThat(d.truth==='RECORDED TRACE'&&['SIMULATED LIVE','LIVE ENGINE'].includes(d.originTruth)&&str(d.boot_id)&&str(d.mode),'recording origin')
  requireThat(d.steps.length<=2048,'recording capacity')
  ordered(d.steps,d.steps.at(-1).seq)
  if(d.cursor!==undefined){
    const c=d.cursor
    requireThat(natural(c?.step)&&c.step<d.steps.length&&natural(c.layer)&&c.layer<d.layers.length&&
      (c.expert===-1||natural(c.expert)&&c.expert<d.experts),'recording selection')
  }
  eventsOK(d.events??[],d.events?.at(-1)?.seq??0)
  for(const [h,s] of Object.entries(d.states??{})){requireThat(hashOK(h),'state index');statesOK(s,d)}
  const P=d.promptTokens?.length??0
  if(d.promptTokens!==undefined)requireThat(Array.isArray(d.promptTokens)&&P<=4096&&d.promptTokens.every(word),'prompt tokens')
  if(d.spotlightSteps!==undefined)requireThat(Array.isArray(d.spotlightSteps)&&d.spotlightSteps.every(i=>natural(i)&&i<d.steps.length)&&new Set(d.spotlightSteps).size===d.spotlightSteps.length,'spotlight steps')
  for(const [k,step] of d.steps.entries()){
    telemetry(step,d)
    if(step.stateHash)requireThat(Object.hasOwn(d.states??{},step.stateHash),'missing snapshot')
    // Attention is causal: step k sits at position P + k and reads only positions up to itself.
    for(const s of Object.values(step.slices??{}))if(s.attn)requireThat(s.attn.every(a=>a.pos<=P+k),'attention position')
  }
  return d
}

