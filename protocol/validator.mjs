// Axel Prism v1 · shared schema validator for browser and Node 22+.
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

// Optional helper for text-free rse-routing-v2 JSONL logs.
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

// Ordered token frames are shared by the SSE, poll and Atlas v1 replay paths.
const natural = n => Number.isSafeInteger(n) && n >= 0
const finite = n => Number.isFinite(n) && n >= 0
const str = s => typeof s==='string' && s.length>0 && s.length<=1024
const list = (a,n,test) => Array.isArray(a) && a.length===n && a.every(test)
const requireThat = (ok,s) => { if(!ok) throw new TypeError('Prism · '+s) }
const hashOK = h => typeof h==='string' && /^[0-9a-f]{1,64}$/i.test(h)
export const atlasLayers = Array.from({length:40},(_,i)=>i%4===3?'QSA':'GDN')
export const qwenShape = {model:'Qwen4-35B-A3B-FP8',layers:atlasLayers,experts:256,topK:8}
export function isQwen(d){
  return d.model===qwenShape.model && d.experts===256 && d.topK===8 && list(d.layers,40,(k,i)=>k===atlasLayers[i])
}
function topology(d){
  requireThat(str(d.model)&&Array.isArray(d.layers)&&d.layers.length>0&&d.layers.length<=256&&d.layers.every(str)
    &&natural(d.experts)&&d.experts<=65536&&natural(d.topK)&&d.topK>0&&d.topK<=Math.min(64,d.experts),'topology')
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
      if(s.logits!==undefined)requireThat(list(s.logits,d.experts,Number.isFinite),'router logits')
      if(s.channels!==undefined){
        requireThat(s.channels&&typeof s.channels==='object'&&!Array.isArray(s.channels),'expert channels')
        for(const [id,x] of Object.entries(s.channels))requireThat((id==='shared'||natural(+id)&&+id<d.experts)&&list(x,512,Number.isFinite),'SwiGLU channels')
      }
      if(s.mixer!==undefined)requireThat(list(s.mixer,16,Number.isFinite),'mixer')
      if(s.surface!==undefined)requireThat(list(s.surface,128*128,Number.isFinite),'GDN plane')
      if(s.pages!==undefined)requireThat(list(s.pages,512,finite),'page groups')
    }
  }
}
export function validateDelta(d){
  requireThat(d&&[d.boot_id,d.mode,d.model,d.rev,d.hardware].every(str)&&['LIVE ENGINE','SIMULATED LIVE'].includes(d.truth),'source identity')
  const shape={...qwenShape,...d}
  topology(shape)
  requireThat(isQwen(shape)||d.layers&&d.experts&&d.topK,'declare model topology')
  statsOK(d.stats)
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
  for(const step of d.steps){
    telemetry(step,d)
    if(step.stateHash)requireThat(Object.hasOwn(d.states??{},step.stateHash),'missing snapshot')
  }
  return d
}
