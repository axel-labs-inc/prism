// Controls and transport. A paused selection stays pinned while the live window advances.
const $=q=>document.querySelector(q), all=q=>[...document.querySelectorAll(q)]
const html=(q,s)=>{$(q).innerHTML=s}, txt=(q,s)=>{$(q).textContent=s}
const esc=s=>String(s).replace(/[&<>"']/g,x=>'&#'+x.charCodeAt(0)+';')
const cap=(x,a=0,b=1)=>Math.max(a,Math.min(b,x)),pad=(i,n=2)=>String(i).padStart(n,'0')
const fmt=(n,d=2)=>Number.isFinite(n)?n.toFixed(d):'—', clockTime=r=>r.tUs===undefined?'#'+r.seq:(r.tUs/1e6).toFixed(2)+'s'
const showText=s=>s===undefined?'—':s.replaceAll('\n','↵').replaceAll('\t','⇥').replace(/^ /,'·')
// Bespoke 16-grid icons in axel-labs.com's drawn-arrow language: 1.5 strokes, round joins, pixel-square dots.
const FILL='fill="currentColor" stroke="none"'
const icons={
  source:'<path d="M1.75 8.25h2.5l1.75-4.5 2.5 8.5 2.25-6.25 1.25 2.25h2.25"/>',
  receipts:'<path d="M4 2.25h8v11.5l-1.33-.85-1.34.85L8 12.9l-1.33.85-1.34-.85L4 13.75z"/><path d="M6.25 6h3.5M6.25 8.75h3.5"/>',
  panelToggle:'<rect x="1.75" y="2.5" width="12.5" height="11" rx="2"/><path d="M10.25 3v10"/><path class="foldArrow" d="m5 6 2 2-2 2"/>',
  cinema:'<path d="M2.75 6V3.75a1 1 0 0 1 1-1H6M10 2.75h2.25a1 1 0 0 1 1 1V6M13.25 10v2.25a1 1 0 0 1-1 1H10M6 13.25H3.75a1 1 0 0 1-1-1V10"/>',
  reset:'<path d="M2.9 6.4A5.25 5.25 0 1 1 3 10"/><path d="M2.75 3.25v3.4h3.4"/>',
  help:'<circle cx="8" cy="8" r="6"/><path d="M6.3 6.4a1.75 1.75 0 0 1 3.4.55c0 1.15-1.7 1.35-1.7 2.5"/><rect x="7.4" y="11.05" width="1.2" height="1.2" rx=".2" '+FILL+'/>',
  toggle:'<path d="M2.5 5.25h5.25M11.75 5.25h1.75M2.5 10.75h1.75M7.75 10.75h5.75"/><circle cx="9.75" cy="5.25" r="1.6"/><circle cx="6" cy="10.75" r="1.6"/>',
  play:'<path d="M5.25 3.4v9.2a.75.75 0 0 0 1.14.64l7.1-4.6a.75.75 0 0 0 0-1.27l-7.1-4.6a.75.75 0 0 0-1.14.63z" '+FILL+'/>',
  pause:'<rect x="4" y="3" width="2.75" height="10" rx=".9" '+FILL+'/><rect x="9.25" y="3" width="2.75" height="10" rx=".9" '+FILL+'/>',
  prev:'<path d="M3.5 3.75v8.5"/><path d="M12.25 4.1v7.8a.6.6 0 0 1-.94.5L6.1 8.5a.6.6 0 0 1 0-1l5.21-3.9a.6.6 0 0 1 .94.5z" '+FILL+'/>',
  next:'<path d="M12.5 3.75v8.5"/><path d="M3.75 4.1v7.8a.6.6 0 0 0 .94.5L9.9 8.5a.6.6 0 0 0 0-1L4.69 3.6a.6.6 0 0 0-.94.5z" '+FILL+'/>',
  export:'<path d="M8 2.25v7.5M5 6.75l3 3 3-3"/><path d="M2.75 10.25v1.5a1.5 1.5 0 0 0 1.5 1.5h7.5a1.5 1.5 0 0 0 1.5-1.5v-1.5"/>',
  import:'<path d="M8 9.75v-7.5M5 5.25l3-3 3 3"/><path d="M2.75 10.25v1.5a1.5 1.5 0 0 0 1.5 1.5h7.5a1.5 1.5 0 0 0 1.5-1.5v-1.5"/>',
  guide:'<path d="M3.25 12.75c2.5 0 2.25-4.5 4.75-4.5s2.25-4.5 4.75-4.5"/><rect x="2" y="11.5" width="2.5" height="2.5" rx=".5" '+FILL+'/><rect x="6.75" y="7" width="2.5" height="2.5" rx=".5" '+FILL+'/><rect x="11.5" y="2.5" width="2.5" height="2.5" rx=".5" '+FILL+'/>',
  compare:'<path d="M2.25 4.25c4.5 0 7 7.5 11.5 7.5"/><path d="M2.25 11.75c4.5 0 7-7.5 11.5-7.5"/>'
}
const glyphs={...icons,
  uncinema:'<path d="M6 2.75V5a1 1 0 0 1-1 1H2.75M13.25 6H11a1 1 0 0 1-1-1V2.75M10 13.25V11a1 1 0 0 1 1-1h2.25M2.75 10H5a1 1 0 0 1 1 1v2.25"/>',
  close:'<path d="M4.25 4.25l7.5 7.5M11.75 4.25l-7.5 7.5"/>',
  arrow:'<path d="M2.5 8h10.5M9 3.5 13.5 8 9 12.5"/>',
  out:'<path d="M4 12 12 4M5.5 4H12v6.5"/>',
  left:'<path d="M9.75 3.75 5.5 8l4.25 4.25"/>',
  right:'<path d="M6.25 3.75 10.5 8l-4.25 4.25"/>',
  ret:'<path d="M12.5 3.25v4a1.5 1.5 0 0 1-1.5 1.5H3.75M6.5 5.75l-3 3 3 3"/>',
  tab:'<path d="M2.5 8h9M8.5 5l3 3-3 3M13.5 4v8"/>'
}
const svg=(k,cls)=>'<svg aria-hidden="true"'+(cls?' class="'+cls+'"':'')+' viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="'+(k==='arrow'||k==='out'?1.7:1.5)+'" stroke-linecap="round" stroke-linejoin="round">'+glyphs[k]+'</svg>'
const icon=k=>svg(k),glyph=k=>svg(k,'g g-'+k)
for(const id of Object.keys(icons))if($('#'+id)){
  const el=$('#'+id);el.setAttribute('aria-label',el.title);el.insertAdjacentHTML('afterbegin',icon(id))
}
for(const el of all('.close')){el.setAttribute('aria-label','Close');el.innerHTML=icon('close')}
// Typed arrows and control characters become drawn glyphs; slashes between facts become one quiet rule.
const rich=s=>esc(s).replaceAll('→',glyph('arrow')).replaceAll('↵',glyph('ret')).replaceAll('⇥',glyph('tab'))
const ruled=s=>rich(s).replace(/\s+\/\s+/g,'<i class="sep"><span class="sr"> / </span></i>')
$('#filmMeta img').src=$('header img').src
const query=new URLSearchParams((()=>{try{return window.top.location.search||location.search}catch{return location.search}})()),capture=query.get('capture')==='1',orbitCap=capture&&/^deepseek-?4$/i.test(query.get('trace')||''),film=capture&&!orbitCap,reduced=matchMedia('(prefers-reduced-motion:reduce)').matches
document.body.classList.toggle('film',film);document.body.classList.toggle('orbitcap',orbitCap)
let view=0,layer=17,hoverLayer=-1,hoverExpert=-1,chosen=-1,pose=0,tiers=false,nodes=8,trail=5
const switches={fibers:true,tree:true,labels:true}
let source=simSource(),rows=[],events=[],states=new Map(),at=0,playing=!reduced,speed='step8',sourceKind='demo',transport='',fileData=null,stepAcc=0,activePreset='',presetLabel=''
let inspectPress=null,pointerOnTape=false,changed=true,redraw=true,topologyKey='',lastTick=0,runClock=0,toastTimer,connection=null
const selected=()=>flight?.r??rows[at],indexLayer=()=>flight||view===1||hoverLayer<0||scopeState?layer:hoverLayer,focusId=()=>hoverExpert>=0?hoverExpert:chosen
const qwen=()=>isQwen(source),rich3d=()=>isRich3D(source),ds=()=>isDeepSeek(source),timeOrigin=()=>selected()?.tUs??0
// One architecture profile per loaded model. The scene, lenses and copy read shapes from here, never from literals.
let archSource=null,archMemo=null
function arch(){
  if(archSource===source&&archMemo)return archMemo
  const d=source,deep=isDeepSeek(d),D=deepseekShape,E=d.experts,K=d.topK,H=d.hiddenSize??(deep?D.hiddenSize:2048),M=d.moeIntermediate??(deep?D.moeIntermediate:512)
  const cols=deep?24:Math.ceil(Math.sqrt(Math.min(1024,E))),gridRows=Math.ceil(Math.min(1024,E)/cols)
  const attn=new Set(deep?d.indexLayers??D.indexLayers:d.layers.flatMap((k,i)=>k==='QSA'?[i]:[]))
  const n=x=>x.toLocaleString('en-US')
  archSource=d
  return archMemo={deep,E,K,H,M,cols,rows:gridRows,attn,indexLayers:[...attn].sort((a,b)=>a-b),En:n(E),Hn:n(H),Mn:n(M),
    kv:deep?d.kvSources??D.kvSources:[],engram:deep?d.engramLayers??D.engramLayers:[],boundary:deep?d.compressBoundary??D.compressBoundary:-1,
    dspark:deep?d.dsparkLayers??D.dsparkLayers:[],short:deep?'DeepSeek':'Qwen4',routed:deep?'MXFP4':'FP8',scoring:deep?'sqrtsoftplus':'Softmax'}
}
const attnLayer=l=>arch().attn.has(l)
const route=()=>selected()?.routes[indexLayer()]||[]
const stateOf=r=>flight?.r===r&&r?flight.snapshot:states.get(r?.stateHash)
const simulation=()=>source.truth==='SIMULATED LIVE'||source.originTruth==='SIMULATED LIVE'
const activeTree=()=>sourceKind==='demo'?simTree(selected().seq,nodes):selected()
function toast(s){
  if(film||orbitCap)return
  const n=$('#notice')
  txt('#notice',s);n.classList.remove('leaving');n.hidden=false;clearTimeout(toastTimer)
  toastTimer=setTimeout(()=>{n.classList.add('leaving');toastTimer=setTimeout(()=>{n.hidden=true;n.classList.remove('leaving')},reduced?0:270)},3600)
}
function dirty(){changed=true;redraw=true}
function pause(on=true){
  if(inRun()){lastMs=0;redraw=true}
  if(!on||sourceKind==='file')bioPlay=null
  const wasPlaying=playing
  playing=!on
  if(playing!==wasPlaying&&(tour||scopeState))dirty()
  syncPlayback()
}
function syncPlayback(){
  lastTick=0
  bufferLabel()
  html('#play',icon(playing?'pause':'play'))
  $('#play').setAttribute('aria-pressed',playing)
  $('#play').setAttribute('aria-label',playing?'Pause':'Play')
}
// Selecting a recorded step moves the playhead without changing play/pause.
function seek(i,stop=sourceKind==='net'){
  leaveFlight();stepAcc=0
  if(stop)pause()
  at=cap(i,0,rows.length-1)
  runClock=timeOrigin()
  dirty()
}
function resetInsights(){if(tour)closeTourCard();if($('#finder').open)$('#finder').close();compare=null;bioCache=null;bioPlay=null;beamKey='';syncCompare?.()}
function fillDemo(){
  leaveFlight();resetLog();resetInsights()
  leaveStreams();sourceKind='demo';source=simSource();transport='';fileData=null;stepAcc=0;document.body.classList.remove('observed')
  rows=many(320,i=>({...simRoute(i+1),stateHash:((i>>5)+1).toString(16)}))
  states=new Map(many(10,i=>[(i+1).toString(16),simState(i)]));events=[]
  speed=$('#speed').value='1'
  at=115;runClock=timeOrigin()
  pause(film||reduced);dirty()
}
function history(){
  if(flight||!trail||selected().tUs===undefined)return [selected()]
  const out=[],floor=timeOrigin()-trail*1e6
  for(let i=at;i>=0&&rows[i].tUs>=floor;i--)out.push(rows[i])
  return out
}
function recording(){
  if(flight&&rows[at]!==flight.r)throw Error('Pinned token expired from the export window')
  if(sourceKind==='file')return validateAtlas(fileData.format==='tokens-v1'?{...fileData,cursor:{step:at,layer,expert:chosen,...(compare?{compare:rows.indexOf(compare.b)}:{})}}:fileData)
  const {model,layers,experts,topK,truth,hardware,rev,mode,boot_id,promptTokens,hiddenSize,moeIntermediate,hcMult,kvSources,indexLayers,engramLayers,compressBoundary,dsparkLayers}=source
  const steps=sourceKind==='demo'?rows.slice(0,at+1).map(r=>({...r,...simTree(r.seq,nodes)})):rows.slice()
  const v12={...(hiddenSize!==undefined?{hiddenSize}:{}),...(moeIntermediate!==undefined?{moeIntermediate}:{}),...(hcMult!==undefined?{hcMult}:{}),...(kvSources?{kvSources}:{}),...(indexLayers?{indexLayers}:{}),...(engramLayers?{engramLayers}:{}),...(compressBoundary!==undefined?{compressBoundary}:{}),...(dsparkLayers?{dsparkLayers}:{})}
  const data={version:1,kind:'model',format:'tokens-v1',truth:'RECORDED TRACE',originTruth:truth,hardware,rev,mode,boot_id,model,layers,experts,topK,...v12,
    source:sourceKind==='demo'?'Prism deterministic simulator':'Prism '+mode+' telemetry',scope:'One boot. Token-local routes, optional reported samples and snapshots. '+truth,
    ...(source.embeddings?{embeddings:source.embeddings}:{}),...(source.promptLastId!=null?{promptLastId:source.promptLastId}:{}),
    cursor:{step:at,layer,expert:chosen},...(promptTokens?{promptTokens}:{}),steps,events:events.filter(e=>e.tUs>=steps[0].tUs&&e.tUs<=steps.at(-1).tUs),states:{}}
  for(const r of steps)if(r.stateHash)data.states[r.stateHash]=stateOf(r)
  return validateAtlas(data)
}
function download(){
  try{
    const data=inRun()?C4.raw:recording(),a=document.createElement('a')
    a.href=URL.createObjectURL(new Blob([inRun()?C4.file:JSON.stringify(data)],{type:'application/json'}))
    a.download='prism-'+(data.originTruth==='SIMULATED LIVE'?'simulated-':'')+Date.now()+'.json'
    a.click();setTimeout(()=>URL.revokeObjectURL(a.href),15000)
    toast(inRun()?'Exported '+data.total_verify_rounds+' verification rounds':'Validated '+data.steps.length+' steps · '+(data.originTruth??data.truth))
  }catch(e){toast(e.message)}
}
function loadTrace(data,custom=false){
  validateAtlas(data)
  requireThat(data.kind==='model'&&data.truth==='RECORDED TRACE','choose a recorded model trace')
  leaveStreams()
  topology(data)
  let next=data.steps,first=Math.min(17,data.layers.length-1),cursor=0,probe=-1
  if(data.format==='tokens-v1'&&data.cursor){cursor=data.cursor.step;first=data.cursor.layer;probe=data.cursor.expert}
  if(data.format!=='tokens-v1'){
    requireThat(isQwen(data),'legacy files require Qwen4 routes')
    first=next[0].layer
    next=next.map((s,i)=>({token:s.token,layer:s.layer,tUs:s.tUs,probs:s.probs,parents:s.parents,seq:i+1,routes:data.layers.map((_,l)=>s.layer===l?s.route:null),
      weights:data.layers.map((_,l)=>s.layer===l?s.weights??null:null),vector:s.vector?.length===64?s.vector:undefined}))
  }
  if(custom){window.cancelPreset?.();activePreset='';presetLabel='';window.syncPresets?.()}
  disconnect();leaveFlight();resetLog();resetInsights()
  sourceKind='file';source=fileData=data;transport='';rows=next;states=new Map(Object.entries(data.format==='tokens-v1'?data.states??{}:{}));events=data.format==='tokens-v1'?data.events??[]:[]
  layer=first;chosen=probe;stepAcc=0
  document.body.classList.toggle('observed',!rows.some(r=>r.probs))
  const startStep=typeof loadTrace._start==='number'?cap(loadTrace._start,0,rows.length-1):cursor
  const startView=typeof loadTrace._view==='number'?loadTrace._view:(!rich3d()||data.mode==='nvme-3tier'?3:0)
  const quiet=!!loadTrace._quiet
  loadTrace._start=loadTrace._view=loadTrace._quiet=undefined
  paceHz=8;speed=$('#speed').value='step8'
  seek(startStep,false);tiers=!rich3d()||data.mode==='nvme-3tier';changeView(startView);syncPlayback()
  if(!quiet)toast((presetLabel||'Recorded trace')+' · '+rows.length+' steps')
}
async function loadFile(f){
  try{if(!f)return;requireThat(f.size<=256*1024*1024,'file too large');const data=JSON.parse(await f.text())
    if(data.kind==='multi_stream_dspark'){
      const c4=adaptStreams(data)
      c4.file=f;c4.imported=true
      window.cancelPreset?.();mountRun(c4);return
    }
    loadTrace(data,true)
    if(data.cursor){
      pause()
      const ref=data.cursor.compare
      if(Number.isInteger(ref)&&rows[ref]&&rich3d())compareWith(rows[ref])
    }
  }
  catch(e){toast('Trace rejected · '+(e instanceof SyntaxError?'Invalid JSON':e.message))}
}
function disconnect(){
  if(!connection)return
  connection.abort();connection=null
}
function ingest(raw,c,via){
  if(connection!==c)return
  const d=validateDelta(raw),fresh=c.boot!==d.boot_id
  if(!fresh){
    requireThat(c.key===JSON.stringify([d.model,d.rev,d.hardware,d.mode,d.truth,d.layers,d.experts,d.topK]),'source changed during boot')
    requireThat(d.route_seq>=c.since&&d.event_seq>=c.ev,'stale cursor')
  }
  const add=d.routes.filter(r=>fresh||r.seq>c.since)
  if(fresh&&!add.length){
    if(c.boot&&sourceKind==='net'){transport='Offline';dirty()}
    txt('#sourceText','Awaiting tokens');return
  }
  if(!fresh&&add.length)requireThat(add[0].tUs>=rows.at(-1).tUs,'clock regressed')
  if(!fresh&&d.events.length&&events.length)requireThat(d.events[0].tUs>=events.at(-1).tUs,'event clock regressed')
  if(!fresh)requireThat(d.route_seq===c.since||add.length,'missing rows')
  const snapshot=d.states??(!fresh&&states.get(d.states_hash))
  if(!fresh&&d.states&&states.has(d.states_hash))requireThat(states.get(d.states_hash).tiers===d.states.tiers,'hash collision')
  // Validate before mutating the current boot. A row is immutable for a checkpoint.
  const table=!fresh?source.embeddings:null,incoming=d.embeddings
  if(!fresh){
    if(table||incoming||d.promptLastId!=null||source.promptLastId!=null){
      const width=d.hiddenSize??(isDeepSeek(d)?5120:2048)
      requireThat(width===arch().H&&d.promptLastId===source.promptLastId,'input shape changed')
    }
    if(incoming&&table){
      requireThat(['checkpoint','revision','tensor','rowCount'].every(k=>table[k]===incoming[k]),'checkpoint changed')
      for(const [id,row] of Object.entries(incoming.rows))
        requireThat(!Object.hasOwn(table.rows,id)||table.rows[id]===row,'embedding changed')
    }
  }
  const jump=fresh||!inspectPress&&!flight&&playing&&speed==='live'
  if(fresh){
    leaveFlight();resetLog();resetInsights();document.body.classList.toggle('observed',!add.some(x=>x.probs));if(c.boot)toast('Server restarted · new buffer')
    sourceKind='net';fileData=null;topologyKey=''
    const {routes,events:_,states:ss,...meta}=d
    source=meta;states=new Map();rows=[];events=[];at=0
    c.boot=d.boot_id;c.key=JSON.stringify([d.model,d.rev,d.hardware,d.mode,d.truth,d.layers,d.experts,d.topK])
    speed=$('#speed').value='live';pause(false)
    layer=Math.min(17,d.layers.length-1);chosen=-1
    tiers=d.mode==='nvme-3tier'||!rich3d()
  }
  if(!fresh&&incoming){
    if(table)Object.assign(table.rows,incoming.rows)
    else source.embeddings=incoming
    if(scopeState?.type==='lookup'&&Object.keys(incoming.rows).length)dirty()
  }
  if(snapshot){
    if(!add.length&&c.hash!==d.states_hash&&!rows.some(r=>r.stateHash===c.hash))states.delete(c.hash)
    states.set(d.states_hash,snapshot)
  }
  for(const r of add){
    if(!r.stats&&r.seq===d.route_seq)r.stats=d.stats
    if(r.stateHash&&!states.has(r.stateHash))delete r.stateHash
    else if(!r.stateHash&&snapshot&&r.seq===d.route_seq)r.stateHash=d.states_hash
    rows.push(r)
  }
  events.push(...d.events.filter(e=>fresh||e.seq>c.ev))
  if(events.length>2048)events.splice(0,events.length-2048)
  if(rows.length>2048){
    const count=rows.length-2048
    if(!jump&&!flight&&at<count)toast('Oldest token expired · moved to first retained token')
    rows.splice(0,count);at=Math.max(0,at-count)
    const retained=new Set(rows.map(r=>r.stateHash))
    for(const k of states.keys())if(k!==d.states_hash&&!retained.has(k))states.delete(k)
  }
  if(source.embeddings&&(incoming||rows.length===2048&&add.length)){
    const keep=new Set(rows.map(r=>r.id))
    if(rows[0]?.seq===1)keep.add(source.promptLastId)
    if(flight)keep.add(flight.inputId)
    for(const id in source.embeddings.rows)if(!keep.has(+id))delete source.embeddings.rows[id]
  }
  Object.assign(c,{since:d.route_seq,ev:d.event_seq,hash:snapshot?d.states_hash:''})
  if(transport!==via)dirty()
  transport=via
  if(jump)at=rows.length-1
  if(fresh){runClock=timeOrigin();changeView(tiers?3:0)}
  if(fresh||jump&&(add.length||d.events.length)||!jump&&at===0||add.length&&scopeState?.type==='bio')dirty()
  else if(!flight&&add.length){
    $('#scrub').max=rows.length-1;$('#scrub').value=at;bufferLabel()
    $('#scrub').style.setProperty('--pos',at/Math.max(1,rows.length-1)*100+'%')
  }
  txt('#sourceText',via+' · '+(d.mode==='nvme-3tier'?'NVMe':'Stream'))
}
function connect(base){
  leaveStreams()
  const u=new URL(base)
  window.cancelPreset?.();activePreset='';presetLabel='';window.syncPresets?.()
  requireThat(['http:','https:'].includes(u.protocol)&&!u.username&&!u.password,'enter an HTTP server origin')
  disconnect()
  if(sourceKind==='net'){transport='Offline';dirty()}
  const c=connection=Object.assign(new AbortController(),{since:0,ev:0,hash:'',boot:''})
  let ns='prism'
  const url=path=>u.origin+'/v1/'+ns+'/'+path+'?'+new URLSearchParams({since:c.since,events_since:c.ev,compact:1,states_hash:c.hash,boot_id:c.boot})
  txt('#sourceText','Connecting…');$('#address').value=u.origin
  let timer,feed=null,retries=0
  c.signal.onabort=()=>{clearTimeout(timer);feed?.close()}
  const later=(fn,t)=>{clearTimeout(timer);if(!c.signal.aborted)timer=setTimeout(fn,t)}
  async function poll(){
    if(c.signal.aborted)return
    feed?.close();feed=null
    try{
      const res=await fetch(url('poll'),{signal:AbortSignal.any([c.signal,AbortSignal.timeout(4000)]),cache:'no-store',credentials:'omit'})
      if(res.status===404&&ns==='prism'){ns='atlas';stream();later(poll,2700);return}
      if(!res.ok)throw Error('HTTP '+res.status)
      ingest(await res.json(),c,'Poll');retries=0;later(poll,75)
    }catch(e){
      if(c.signal.aborted)return
      txt('#sourceText','Retrying…')
      if(!retries++)toast('Waiting for Prism · '+e.message)
      if(sourceKind==='net'){transport='Offline';dirty()}
      later(poll,Math.min(5000,retries*600))
    }
  }
  function stream(){
    feed=new EventSource(url('stream'))
    feed.onerror=()=>{if(feed)poll()}
    feed.onmessage=e=>{
      if(!feed)return
      try{ingest(JSON.parse(e.data),c,'SSE');later(poll,3200)}
      catch(err){toast(err.message);poll()}
    }
  }
  stream()
  later(poll,2700)
}
const STEP_RATES={step4:4,step8:8}
function tick(ms){
  // An expert replay drives the same playhead, leaving the recording's
  // play/pause intent intact for Stop, Back and other view changes.
  if(inspectPress||bioPlay){lastTick=ms;return}
  if(flight){routeTime(lastTick?cap((ms-lastTick)/1000,0,.25):0);lastTick=ms;return}
  if(lastTick&&playing&&speed!=='live'){
    const dt=Math.max(0,ms-lastTick)
    const current=at
    if(STEP_RATES[speed]||speed==='paced'){
      stepAcc+=dt*(STEP_RATES[speed]||paceHz)/1000
      if(stepAcc>=1){
        const adv=Math.floor(stepAcc);stepAcc-=adv
        at=sourceKind==='net'?Math.min(rows.length-1,at+adv):(at+adv)%rows.length
        runClock=timeOrigin()
      }
    }else{
      runClock+=dt*1000*Number(speed)
      if(selected().tUs===undefined){
        if(runClock>=400000){at=Math.min(rows.length-1,at+1);runClock=0}
      }else while(at<rows.length-1&&rows[at+1].tUs<=runClock)at++
    }
    if(current!==at)dirty()
    if(current===at&&at===rows.length-1&&speed==='1'){
      if(sourceKind==='demo')seek(32,false)
      else if(sourceKind==='file'){seek(0,false);stepAcc=0}
    }
  }
  lastTick=ms
}
function updateTape(){
  travelHUD();if(flight){drawBeams();return}
  const tape=$('.tape')
  if(pointerOnTape)return
  // The strip doubles as the stage for attention beams (prompt + history) and lights the tokens an expert handled.
  const {l,list}=tapeItems(),bio=scopeState?.type==='bio'?biography(scopeState.meta.l,scopeState.meta.e):null,fired=bio&&new Set(bio.hits.map(h=>h.r))
  tape.classList.toggle('beam',l>=0)
  tape.innerHTML=list.map(({r,i,p,text})=>r?'<button aria-current="'+(i===at)+'" data-seq="'+r.seq+'"'+(p!==undefined?' data-pos="'+p+'"':'')+' class="'+(compare?.b===r?'twin':'')+(fired?.has(r)?' fired':'')+'" style="--status:'+colorStatus(r.spec)+'" title="'+esc((r.spec||'unreported')+' · '+r.token)+'">'+rich(showText(r.text??'#'+r.token))+'</button>':
    '<button class="prompt" data-pos="'+p+'" tabindex="-1" title="'+esc('Prompt token '+p)+'">'+rich(showText(text))+'</button>').join('')
  const b=tape.querySelector('[aria-current=true]')
  tape.scrollLeft=b.offsetLeft-tape.offsetLeft-(tape.clientWidth-b.offsetWidth)*(l>=0?.84:.5)
  const scrub=$('#scrub')
  scrub.max=rows.length-1;scrub.value=at;scrub.style.setProperty('--pos',at/Math.max(1,rows.length-1)*100+'%')
  txt('#position','#'+pad(selected().token,4));bufferLabel()
  drawBeams()
}
function bufferLabel(){
  txt('#traceState',!flight&&sourceKind==='net'?(playing&&speed==='live'?'Following':(rows.length-at-1)+' behind'):'')
}
function colorStatus(s){return s==='accepted'?'#9fd27a':s==='target'?'#f2a6c8':'#e4e0d8'}
function bar(p,label){return '<div class="bar"><i style="width:'+cap(p)*100+'%"></i></div><output>'+ (label??percent(p))+'</output>'}
function layoutInspector(){
  const key=JSON.stringify([source.layers,source.experts,source.model])
  if(topologyKey===key)return
  topologyKey=key
  const {cols,rows:gridRows,deep}=arch()
  $('#cells').style.gridTemplateColumns='repeat('+cols+',1fr)'
  $('#cells').style.aspectRatio=deep?cols+' / '+gridRows:''
  html('#cells',many(Math.min(1024,source.experts),i=>'<button data-id="'+i+'" aria-label="Expert '+i+'"></button>').join(''))
  $('#layers').style.gridTemplateColumns='repeat('+source.layers.length+',1fr)'
  html('#layers',source.layers.map((k,l)=>'<button style="color:'+(attnLayer(l)?'#f2a6c8':'#e4e0d8')+'" data-layer="'+l+'" title="L'+pad(l+1)+' · '+esc(k)+'"><i></i></button>').join(''))
  txt('#lastLayer',source.layers.length);txt('#types',qwen()?'30 GDN  ·  10 QSA':ds()?arch().kv.length+' KV  ·  '+arch().indexLayers.length+' IDX  ·  '+arch().engram.length+' ENG':source.layers.length+' layers')
}
function highlight(){
  const l=indexLayer(),e=hoverExpert>=0?hoverExpert:scopeState?.type==='match'?scopeState.id??-1:scopeState?.type==='bio'?scopeState.meta.e:focusId()
  all('#layers button').forEach((b,i)=>b.setAttribute('aria-current',i===l))
  html('#dive',esc('L'+pad(l+1)+' · '+source.layers[l])+(rich3d()?glyph('out'):''))
  const tier=stateOf(selected())?.tiers[l*source.experts+e]
  const location=({G:'GPU',R:'RAM',N:'NVMe'})[tier]
  txt('#expert',e<0?route().length+' / '+source.experts:'E'+pad(e,3)+(route().includes(e)?' · active':route().length?' · inactive':' · unknown')+(location?' · '+location:''))
  all('#bank .focus').forEach(b=>b.classList.remove('focus'))
  if(e>=0)all('#bank [data-id="'+e+'"]').forEach(b=>b.classList.add('focus'))
}
function inspector(){
  const r=selected(),s=r.stats??{},l=indexLayer(),ids=route(),w=r.weights?.[l],t=activeTree()
  const live=sourceKind==='net',sim=source.truth==='SIMULATED LIVE'
  if(!connection)txt('#sourceText',presetLabel||(sourceKind==='demo'?'Simulator':'Trace file'))
  txt('#truth',live&&transport==='Offline'?'OFFLINE · '+source.truth:source.truth+(source.originTruth==='SIMULATED LIVE'?' · SIMULATED':''))
  $('#truth').className='badge '+(live&&!sim&&transport!=='Offline'?'live':sim?'':'file')
  // A full-microscope capture's speed is the instrumented tensor-dump rate, never the engine's decode speed: say so.
  const inst=activePreset==='microscope'||activePreset==='deepseek'||activePreset==='deepseek4'||/microscope/i.test(source.scope||''),rl=$('#rateLabel')
  $('.tele').classList.toggle('greedy',!film&&!fourUp&&inst&&!t.parents&&s.acceptedLen===1&&s.draftKV===0)
  if(rl){rl.textContent=inst?'Capture tok/s':'Tok/s';rl.title=inst?ds()?'Instrumented full-tensor dump rate across all 40 layers, not DeepSeek-V4.1-Flash decode speed':'Instrumented 40-layer tensor dump rate (uninstrumented engine runs 182.6 tok/s K=1, 308 tok/s M-007, 6,465 tok/s Batch 100)':'Committed decode tokens per second'}
  txt('#rate',fmt(s.tokS,1));txt('#al',fmt(s.acceptedLen));txt('#round',fmt(s.roundMs,1))
  txt('#kv',s.draftKV===undefined?'—':s.draftKV+' B')
  const sample=(flight&&rows[at]!==r?[r]:rows.slice(Math.max(0,at-31),at+1)).map(x=>x.stats?.tokS),valid=sample.filter(finite)
  const lo=Math.min(...valid),hi=Math.max(...valid)
  $('#spark').setAttribute('d',sample.map((y,i)=>finite(y)?((i&&finite(sample[i-1])?'L':'M')+i*2.1+' '+(19-(y-lo)/Math.max(.01,hi-lo)*16)):'').join(' '))
  // Two recordings, two labels: the microscope is 1× PRO 6000; the 4-stream stage's pill reads the C=4 run on 4× PRO 6000.
  if(activePreset==='deepseek')txt('#truth','Recorded trace · 1× PRO 6000')
  if(fourUp){txt('#truth','Recorded trace · 1× PRO 6000');if(c4PillOn())c4Pill(stageClock);else microPill()}
  if(film)return
  layoutInspector()
  html('#token',rich(showText(r.text??'#'+r.token)));$('#token').title=JSON.stringify(r.text??r.token)
  txt('#vocab','ID '+(r.id??'—'));txt('#spec',({accepted:'Draft accepted',target:'Target verified'})[r.spec]||'Unreported')
  $('#spec').style.color=colorStatus(r.spec)
  txt('#resid',activePreset&&sourceKind==='file'?'L40 residual':'Residual activation')
  txt('#samples',r.vector?'64 bins':'Unavailable')
  const peak=r.vector?Math.max(.001,...r.vector.map(Math.abs)):1
  // A bin and a rank keep their DOM identity as the values underneath them change.
  const wave=$('.wave'),bins=r.vector?.length??0
  if(!bins){if(wave.textContent!=='—')wave.textContent='—'}
  else{
    if(wave.childElementCount!==bins)wave.innerHTML=many(bins,i=>'<button type="button" data-bin="'+i+'"></button>').join('')
    r.vector.forEach((x,i)=>{
      const b=wave.children[i]
      b.title='Bin '+i+' · '+x
      b.style.setProperty('--amplitude',cap(Math.abs(x)*100/peak,6,100)+'%')
      b.style.color=x<-.62?'#f2a6c8':x>.55?'#9fd27a':'#e4dfd6'
    })
  }
  html('#predHead',writes()&&r.probs?'After '+rich(showText(readText(r)??'')):'Next token')
  html('#predictions',r.probs?.slice(0,5).map(p=>'<div class="prob"><span>'+rich(showText(p.text))+'</span>'+bar(p.p)+'</div>').join('')||'<small>Unavailable</small>')
  const occ=stateOf(r)?.tiers
  all('#cells button').forEach((b,i)=>{
    const k=occ?.[l*source.experts+i]
    b.style.setProperty('--cell',({G:'#495643',R:'#593d4c',N:'#373430'})[k]??'#45433f')
    b.classList.toggle('hot',ids.includes(i))
  })
  const weights=$('#weights')
  if(!ids.length){if(!weights.querySelector('small'))weights.innerHTML='<small>Route unavailable</small>'}
  else{
    if(weights.childElementCount!==ids.length||!weights.firstElementChild.matches('button'))weights.innerHTML=many(ids.length,()=>'<button class="weight"><span></span><div class="bar"><i></i></div><output></output></button>').join('')
    ids.forEach((id,j)=>{
      const b=weights.children[j]
      b.dataset.id=id
      b.firstElementChild.textContent='E'+pad(id,3)
      b.children[1].firstElementChild.style.width=cap(w?.[j]??0)*100+'%'
      b.lastElementChild.textContent=weightLabel(w?.[j])
      if(b.matches(':hover'))hoverExpert=id
    })
  }
  highlight()
  const accepted=t.verdicts?.filter(x=>x==='accepted').length,pruned=t.verdicts?.filter(x=>x==='pruned').length
  html('#treeStats',accepted===undefined?'Unavailable':'<span class="green">'+accepted+' accepted</span> · <span class="rose">'+pruned+' pruned</span>')
  // A trace without speculative trees gives the row to the logit lens instead of showing an empty section.
  $('#summary').parentElement.hidden=accepted===undefined&&!!r.logitLens
  lensInspector(r,l)
  syncCompare()
  observations()
  updateTape()
}
