// Stream time and the explanatory pass through a single row are independent.
// Keep the pinned record (and its residency snapshot) even after live ring eviction.
let flight=null, layerHz=2, paceHz=8, logKey='',logFrozen=false,spineDrag=null
function leaveFlight(){
  if(!flight)return
  const resume=flight.wasPlaying
  flight=null;document.body.classList.remove('travel');$('#flight').hidden=true
  stepAcc=0;runClock=rows[at]?.tUs??0;pause(!resume);dirty()
}
function traceToken(){
  if(inRun())return inspectLayers(traceToken)
  clearTip()
  if(flight){leaveFlight();return}
  const r=selected()
  bioPlay=null
  flight={r,inputId:lookupToken(r).id,read:readText(r),snapshot:stateOf(r),progress:view===0?0:layer,wasPlaying:playing}
  if(view>1&&rich3d())changeView(0)
  document.body.classList.add('travel')
  $('#flight').hidden=false
  html('#pinToken',rich(stepPair(r)))
  $('#pinToken').title=(writes()?'Read → wrote · ':'')+stepPair(r)+' · Exit trace'
  html('#tracks',source.layers.map((k,i)=>'<button data-track="'+i+'" aria-label="Layer '+(i+1)+'" title="'+esc(layerName(i,true))+'" style="--hue:'+(r.routes[i]?attnLayer(i)?'var(--pink)':'var(--green)':'#544f49')+'"></button>').join(''))
  markLayer(Math.floor(flight.progress))
  pause(reduced&&!flight.wasPlaying);dirty()
}
function markLayer(l){
  layer=cap(l,0,source.layers.length-1)
  if(flight)flight.progress=layer
  head=slice().head??0;chosen=-1
  if(view===1)drillChoices()
  if(scopeState)alignScope()
  dirty()
}
function routeTime(dt){
  if(!playing)return
  const p=Math.min(source.layers.length,flight.progress+dt*layerHz)
  if(p>=source.layers.length){pause();if(layer!==source.layers.length-1)markLayer(source.layers.length-1)}
  else if(Math.floor(p)!==layer){clearTip();markLayer(Math.floor(p))}
  flight.progress=p
  $('#scrub').value=p
  $('#scrub').style.setProperty('--pos',100*p/source.layers.length+'%')
  $('#tracks').style.setProperty('--progress',100*p/source.layers.length+'%')
}
function travelHUD(){
  const n=source.layers.length,slider=$('#scrub')
  $('#follow').hidden=!rich3d()
  txt('#follow',flight?'Exit trace':'Trace token')
  $('#follow').setAttribute('aria-pressed',!!flight)
  txt('#tokenMode',writes()?(flight?'Tracing output':'Output token'):(flight?'Tracing token':'Selected token'))
  txt('#pace',paceLabel())
  slider.step=flight?.001:1
  slider.setAttribute('aria-label',flight?'Layer position':'Token position')
  if(!flight)return
  slider.max=n;slider.value=flight.progress
  slider.style.setProperty('--pos',100*flight.progress/n+'%')
  $('#tracks').style.setProperty('--progress',100*flight.progress/n+'%')
  all('[data-track]').forEach((b,i)=>b.setAttribute('aria-current',i===layer))
  txt('#checkpoint','L'+pad(layer+1)+' / '+n+' · '+source.layers[layer])
  txt('#position','#'+pad(selected().token,4))
  txt('#traceState','')
}
function moveBy(i){
  if(inRun())return seekRound(currentTick()+i)
  if(flight)setLayer(layer+i)
  else seek(at+i)
}
function paceLabel(){
  if(inRun())return runPace()
  if(flight)return +layerHz.toFixed(2)+' L/s'
  if(speed==='live')return 'Live'
  if(speed==='1')return 'Real time'
  return +paceHz.toFixed(2)+' tok/s'
}
function paceSet(v){
  if(inRun())return setRunRate(v),updatePace()
  if(flight)layerHz=v
  else {
    if(typeof v==='number'){speed='paced';paceHz=v}
    else speed=v
    if(speed==='live')seek(rows.length-1,false)
    stepAcc=0;lastTick=0;runClock=timeOrigin()
  }
  updatePace()
  dirty()
}
function updatePace(){
  if(inRun())return runRateMenu()
  txt('#pace',paceLabel());txt('#rateNow',paceLabel())
  txt('#rateTitle',flight?'Layer speed':'Token speed')
  const rail=$('#velocity'),max=flight?16:128,hz=flight?layerHz:paceHz
  rail.value=!flight&&['1','live'].includes(speed)?100:100*Math.log2(hz*4)/Math.log2(max*4)
  rail.setAttribute('aria-valuetext',paceLabel())
  const items=flight?[[.5,'½'],[1,'1'],[2,'2'],[4,'4'],[16,'16']]:[[1,'1'],[8,'8'],[30,'30'],['1','Real time'],...(sourceKind==='net'?[['live','Live']]:[])]
  html('#rateset',items.map(([v,k])=>'<button data-rate="'+(typeof v==='number'?'n'+v:v)+'" aria-pressed="'+(typeof v==='number'?hz===v&&(!!flight||!['live','1'].includes(speed)):v===speed)+'">'+k+'</button>').join(''))
  txt('#rateNote',flight?'The trace records expert choices at each layer. Travel time is illustrative.':speed==='live'?'Follow the newest token in each update.':speed==='1'?'Uses trace timestamps. A frame may cover several tokens.':'Evenly spaced token steps. Real time uses the recorded clock.')
}
function studyControls(){
  $('#follow').onclick=traceToken
  $('#pinToken').onclick=traceToken
  $('#pace').onclick=()=>{
    updatePace()
    const rect=$('#pace').getBoundingClientRect()
    Object.assign($('#rates').style,{left:cap(rect.left-108,10,innerWidth-306)+'px',bottom:Math.max(12,innerHeight-rect.top+8)+'px'})
  }
  $('#velocity').oninput=e=>{
    if(inRun())return paceSet(+(10**(+e.target.value/50-2)).toFixed(3))
    const v=.25*Math.pow(flight?64:512,+e.target.value/100)
    paceSet(v<1?Math.round(v*20)/20:v<8?Math.round(v*10)/10:Math.round(v))
  }
  $('#rateset').onclick=e=>{
    const v=e.target.dataset.rate
    if(v){paceSet(v.startsWith('n')?+v.slice(1):v);if(v==='live')pause(false)}
  }
  const layers=$('#layers')
  let residual=0,last=0
  layers.addEventListener('wheel',e=>{
    e.preventDefault()
    const d=Math.abs(e.deltaX)>Math.abs(e.deltaY)?e.deltaX:e.deltaY
    if(e.timeStamp-last>180||d*residual<0)residual=0
    last=e.timeStamp
    residual+=cap(d*(e.deltaMode?24:1),-56,56)
    if(Math.abs(residual)>=38){setLayer(layer+Math.sign(residual));residual%=38}
  },{passive:false})
  function sweep(e){
    if(spineDrag!==e.pointerId)return
    const b=layers.getBoundingClientRect(),i=cap(Math.floor((e.clientX-b.left)/b.width*source.layers.length),0,source.layers.length-1)
    if(layer!==i)setLayer(i)
  }
  layers.onpointerdown=e=>{
    if(e.button!==0)return
    spineDrag=e.pointerId;layers.setPointerCapture(e.pointerId);clearTip()
    sweep(e)
  }
  layers.onpointermove=sweep
  layers.onlostpointercapture=()=>{spineDrag=null;clearTip()}
  layers.onkeydown=e=>{
    if(!['ArrowLeft','ArrowRight','Home','End','Enter'].includes(e.key))return
    e.stopPropagation();e.preventDefault()
    if(e.key==='Enter')setLayer(layer,true)
    else setLayer(e.key==='Home'?0:e.key==='End'?source.layers.length-1:layer+(e.key==='ArrowLeft'?-1:1))
    layers.children[layer].focus({preventScroll:true})
  }
  const log=$('#log')
  log.onscroll=()=>{
    if(log.scrollTop>2&&!logFrozen){logFrozen=true;txt('#clock','Latest ↑')}
    if(log.scrollTop<1&&logFrozen)resetLog()
  }
  $('#clock').onclick=resetLog
  $('#log').onclick=e=>{
    const b=e.target.closest('[data-log]')
    if(b){
      const i=rows.findIndex(r=>r.seq===+b.dataset.log)
      if(i<0)toast('Token has left the live buffer')
      else {seek(i);resetLog()}
    }
  }
  $('.wave').onclick=e=>{
    const b=e.target.closest('[data-bin]')
    if(b)inspectPoint('residual',+b.dataset.bin)
  }
  scopeControls()
}
function resetLog(){
  logKey='';logFrozen=false;$('#log').scrollTop=0;txt('#clock','Run time');dirty()
}
function observations(){
  const r=selected()
  if(logFrozen||logKey===r)return
  logKey=r
  const entries=rows.slice(Math.max(0,at-127),at+1).filter(x=>x.seq<=r.seq).reverse().map(x=>({r:x,t:x.tUs,s:showText(x.text??'#'+x.token)+' · '+fmt(x.stats?.acceptedLen)+' AL · '+fmt(x.stats?.roundMs,1)+' ms'}))
  const eventRows=events.filter(e=>e.tUs<=r.tUs).slice(-40).reverse().map(e=>({t:e.tUs,s:e.message}))
  const s=r.stats
  if(s?.gpuHits!==undefined)eventRows.unshift({t:r.tUs,s:s.gpuHits.toLocaleString('en-US')+' GPU · '+(s.ramHits?.toLocaleString('en-US')??'—')+' RAM hits'})
  html('#log',eventRows.concat(entries).sort((a,b)=>b.t-a.t).map(e=>{
    const tag=e.r?'button':'div'
    return '<'+tag+(e.r?' data-log="'+e.r.seq+'"':'')+' title="'+esc(e.s)+'"><time>'+clockTime(e.r??{tUs:e.t})+'</time>'+rich(e.s)+'</'+tag+'>'
  }).join(''))
}
