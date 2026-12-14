function rebuild(){
  if(scopeState){inspector();drawScope();changed=false;return}
  fieldPoints=[]
  for(const b of [bodyGlass,trim,etch,glass,lines,dots])b.reset()
  if(micro==='expert'&&view===1)chosen=route()[rank]??-1
  labels=[];picks=[];streams=[]
  spread=pose===2?1.86:0
  floorGrid();[machine,machine,()=>branchTree(false),memory][view]()
  for(const b of [bodyGlass,trim,etch,glass,lines,dots])b.commit()
  if(hoverHit?.point){
    const pt=fieldPoints.find(p=>p.kind===hoverHit.point&&p.i===hoverHit.i)
    if(pt){const coords=project(pt.p);hoverHit=nearestPoint(...coords)??null}
    else clearTip()
  }else if(hoverHit){
    const match=picks.find(m=>hoverHit.node!==undefined?m.userData.node===hoverHit.node:m.userData.rank!==undefined?m.userData.rank===hoverHit.rank:m.userData.title===hoverHit.title)
    if(match){hoverHit={...match.userData,p:hoverHit.p};if(hoverHit.rank!==undefined)hoverExpert=hoverHit.id??-1}
  }
  heading();inspector();const se=$('#specEmpty');if(se){const show=view===2&&!activeTree().parents&&!scopeState&&!film;se.hidden=!show;if(show)se.style.left=Math.round((stageSize.w-inset.r)/2)+'px'};changed=false;redraw=true
}
function paint(t){
  if(changed)rebuild()
  if(scopeState){redraw=false;return}
  camera()
  if(redraw||film)drawText()
  uniforms.phase.value=t*.42%1
  animatePulses(t);renderer.render(scene,cam);redraw=false
}
function frame(ms){
  const dt=cap((ms-rawTime)/1000,0,.1);rawTime=ms
  tick(ms);bioTick(ms)
  if(transition){
    const {from,to,start,duration}=transition,u=cap((ms-start)/duration)
    depth=mix(from,to,easing(u))
    if(u===1){depth=to;transition=null;if(to<2){micro=null;options();aim()}}
    dirty()
  }
  if(playing&&!reduced)frameT+=dt
  const delta=Math.abs(panX-toX)+Math.abs(panY-toY)+Math.abs(yaw-destYaw)+Math.abs(tilt-destTilt)+Math.abs(zoom-destZoom)
  if(delta>1e-5){
    const ease=reduced?1:1-Math.exp(-dt*(drag?35:9))
    panX=mix(panX,toX,ease);panY=mix(panY,toY,ease)
    yaw=mix(yaw,destYaw,ease);tilt=mix(tilt,destTilt,ease);zoom=mix(zoom,destZoom,ease);redraw=true
  }
  if(Math.abs(inset.r-insetTo.r)+Math.abs(inset.b-insetTo.b)+Math.abs(inset.t-insetTo.t)>.05){
    const ease=reduced?1:1-Math.exp(-dt*8.5)
    for(const k in inset)inset[k]=mix(inset[k],insetTo[k],ease)
    redraw=true
  }else Object.assign(inset,insetTo)
  if(changed||redraw||playing&&!reduced)paint(frameT)
  requestAnimationFrame(frame)
}

function grow(target){
  clearTip()
  transition={start:performance.now(),from:depth,to:target,duration:reduced?0:620*Math.max(.52,Math.abs(target-depth)**.56)}
  if(depth===target||reduced){depth=target;transition=null;if(target<2)micro=null}
  aim();options();dirty()
}
function changeView(i){
  if(!qwen()&&i<2)return
  dismissScope();const old=view
  view=i;pose=0;if(i!==1||micro)chosen=-1
  if(i>=2||old>=2){micro=null;depth=i===1?1:0}
  if(depth<=1)micro=null
  grow(i===1?1:0)
}
function setLayer(l,open=false){
  clearTip();if(flight)pause()
  markLayer(l)
  if(open)changeView(1)
}
function dive(kind,i=0){
  if(!qwen())return
  dismissScope();clearTip();view=1;micro=kind;rank=i
  if(kind==='expert')chosen=route()[i]??-1
  else chosen=-1
  grow(2)
}
function back(){if(tour){endTour();return}if(scopeState){scopeBack();return}if(compare){endCompare();return}if(view===1&&micro)changeView(1);else if(view!==0)changeView(0);else reset()}
function enter(h){
  if(h&&h.l===undefined&&(!h.kind||micro)){
    if(h.node!==undefined&&view===0){changeView(2);return}
    openHit(h);return
  }
  if(view===0){setLayer(h?.l??indexLayer(),true);return}
  if(view===1&&!micro){
    if(h?.l!==undefined){setLayer(h.l,true);return}
    dive(h?.kind||'router',h?.rank??0);return
  }
  if(h?.id!==undefined){chosen=h.id;dirty()}
}
// Every hover teaches: a title, one plain sentence, the value for this token, then a quiet cue for what a click opens.
function cueFor(h){
  const t=h.title??''
  if(h.point)return 'Click to lock this coordinate'
  if(h.l!==undefined)return view===0?'Click to open Layer X-Ray':'Click to open this layer'
  if(h.node!==undefined)return view===0?'Click to open the spec tree':'Click to inspect this branch'
  if(view===1&&!micro){
    if(h.kind==='expert')return 'Click to inspect 512 SwiGLU neurons'
    if(h.kind==='router')return 'Click to see all 256 router scores'
    if(h.kind==='state')return isSparse()?'Click to open sparse attention':'Click to open the recurrent state'
  }
  if(micro&&h.id!==undefined)return 'Click to inspect E'+pad(h.id,3)
  if(micro==='expert'&&/Gate|Up|Down/.test(t)&&/projection/.test(t)){const m=t.split(' ')[0].toLowerCase(),o=rank===8?'shared':route()[rank];return tileFor(m,o)?'Click to open the real FP8 weight tile':'Click to open the weight matrix'}
  if(t==='Input vector')return 'Click to read the 2,048 inputs'
  if(t==='SiLU(gate) ⊙ up')return 'Click to read 512 channels'
  if(t==='Stream mixer')return 'Click to read the mixer'
  if(/Cert-LM|Output token/.test(t))return 'Click to read the residual'
  if(/Recurrent state|Decay|Write gate|Readout/.test(t))return 'Click to open the state microscope'
  if(/Indexer|Selected KV|Context groups/.test(t))return 'Click to read the selected groups'
  if(/Router/.test(t))return 'Click to read the router'
  return view===3?'Click to inspect':'Click to read its shape'
}
function tipContent(h){
  html('#tip','<strong>'+rich(h.title)+(h.kind&&!micro?glyph('out'):'')+'</strong>'+(h.dims?'<small>'+rich(h.dims)+'</small>':'')+'<p>'+rich(h.desc)+'</p>'+(h.metric?'<output>'+rich(h.metric)+'</output>':'')+'<em class="cue">'+esc(cueFor(h))+'</em>')
}


function rayHit(e){
  if(transition)return
  const b=gl.getBoundingClientRect()
  ray.setFromCamera({x:(e.clientX-b.left)/b.width*2-1,y:1-(e.clientY-b.top)/b.height*2},cam)
  const pt=nearestPoint(e.clientX-b.left,e.clientY-b.top)
  if(pt)return pt
  const hits=ray.intersectObjects(picks,false)
  const dist=hit=>Math.abs(project(hit.object.position.toArray())[0]-e.clientX+b.left)
  const gateHits=micro==='router'?hits.filter(hit=>hit.object.userData.kind==='router'&&hit.object.userData.id!==undefined):[]
  const h=gateHits.length?gateHits.sort((a,b)=>dist(a)-dist(b))[0]:view===0&&pose!==1?hits.sort((a,b)=>dist(a)-dist(b))[0]:hits[0]
  if(!h)return
  return {...h.object.userData,p:h.point.toArray()}
}
function play(){
  if(playing)return pause()
  if(flight){if(flight.progress>=source.layers.length)markLayer(0);pause(false);return}
  if(speed==='live')seek(rows.length-1,false)
  else if(at===rows.length-1)seek(0,false)
  runClock=timeOrigin();pause(false)
}
function reset(){dismissScope();drag=null;clearTip();chosen=-1;pose=0;aim();options();dirty()}
let panX=0,panY=0,toX=0,toY=0
function magnifyAround(factor,x,y){
  clearTip()
  const b=gl.getBoundingClientRect(),cx=(stageSize.w-inset.r)/2,cy=inset.t+(stageSize.h-inset.t-inset.b)*.55
  const scale=cap(destZoom*factor,.72,10)
  toX=scale<=1?0:cap(toX+(x-b.left-cx-toX)*(1-scale/destZoom),-cx*scale,cx*scale)
  toY=scale<=1?0:cap(toY+(y-b.top-cy-toY)*(1-scale/destZoom),-cy*scale,cy*scale)
  destZoom=scale
}
function inputs(){
  studyControls()
  $('#resetZoom').onclick=()=>{toX=toY=0;destZoom=1;clearTip()}
  $('.tape').onpointerdown=()=>{pointerOnTape=true}
  const releaseTape=()=>{if(pointerOnTape){pointerOnTape=false;dirty()}}
  window.addEventListener('pointerup',releaseTape)
  window.addEventListener('pointercancel',releaseTape)
  const pointers=new Map()
  let distance=0
  gl.onpointerdown=e=>{
    clearTip();gl.setPointerCapture(e.pointerId);pointers.set(e.pointerId,e)
    drag={x:e.clientX,y:e.clientY,dy:destYaw,dt:destTilt,moved:false,pan:e.shiftKey||destZoom>1.3&&e.pointerType==='touch',px:toX,py:toY}
  }
  gl.onpointermove=e=>{
    if(drag){
      pointers.set(e.pointerId,e)
      if(pointers.size===2){
        const [a,b]=pointers.values(),d=Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY)
        if(distance)magnifyAround(d/distance,(a.clientX+b.clientX)/2,(a.clientY+b.clientY)/2)
        distance=d;drag.moved=true;return
      }
      const dx=e.clientX-drag.x,dy=e.clientY-drag.y
      if(Math.hypot(dx,dy)>4)drag.moved=true
      if(drag.moved&&drag.pan){toX=drag.px+dx;toY=drag.py+dy}
      else if(drag.moved){destYaw=drag.dy+dx*.006;destTilt=cap(drag.dt+dy*.005,-1.38,1.38)}
      return
    }
    if(e.pointerType==='touch')return
    const h=rayHit(e)
    if(!h){if(hoverHit)clearTip();return}
    const id=h.id??-1,l=h.l??-1
    if(id!==hoverExpert||l!==hoverLayer){hoverExpert=id;hoverLayer=l;dirty()}
    hoverHit=h;redraw=true
    gl.toggleAttribute('data-hot',true)
    tipContent(h)
  }
  gl.onpointercancel=gl.onpointerup=e=>{
    pointers.delete(e.pointerId);distance=0
    if(drag&&!drag.moved&&e.type==='pointerup'){
      const h=rayHit(e)
      if(h)enter(h)
    }
    drag=null;pointers.clear()
  }
  gl.onpointerleave=clearTip
  let wheel=0,lastWheel=0,lockUntil=0
  gl.addEventListener('wheel',e=>{
    e.preventDefault()
    const now=performance.now(),dt=now-lastWheel;lastWheel=now
    if(now<lockUntil||transition){wheel=0;return}
    const dy=e.deltaY*(e.deltaMode?22:1)
    if(!dy)return
    if(e.ctrlKey){wheel=0;magnifyAround(Math.exp(-dy*.009),e.clientX,e.clientY);return}
    const h=rayHit(e)
    const canEnter=dy<0&&h&&(view===0||view===1)
    const canExit=dy>0&&view===1
    // Always zoom closer/farther physically first before crossing a granularity boundary.
    if(canEnter&&destZoom>=1.58){
      magnifyAround(Math.exp(-dy*.0012),e.clientX,e.clientY)
      wheel=dt>180||wheel>0?dy:wheel+dy
      if(-wheel>=48){enter(h);lockUntil=now+720;wheel=0}
    }else if(canExit&&destZoom<=.82){
      magnifyAround(Math.exp(-dy*.001),e.clientX,e.clientY)
      wheel=dt>180||wheel<0?dy:wheel+dy
      if(wheel>=48){back();lockUntil=now+720;wheel=0}
    }else{
      wheel=0
      magnifyAround(Math.exp(-dy*.0024),e.clientX,e.clientY)
    }
  },{passive:false})
  $('#layers').onpointerover=e=>{const b=e.target.closest('[data-layer]');if(b&&spineDrag===null){hoverLayer=+b.dataset.layer;dirty()}}
  $('#layers').onpointerleave=clearTip
  $('#layers').ondblclick=e=>{const b=e.target.closest('[data-layer]');if(b)setLayer(+b.dataset.layer,true)}
  $('#bank').onpointerover=e=>{const b=e.target.closest('[data-id]');if(b){hoverExpert=+b.dataset.id;dirty()}}
  $('#bank').onpointerleave=clearTip
  const click=(id,fn)=>$('#'+id).onclick=fn
  document.addEventListener('click',e=>{
    const b=e.target.closest('button')
    if(!b)return
    const d=b.dataset
    if(b.classList.contains('close'))b.closest('dialog').close()
    if(d.micro)dive(d.micro)
    if(d.only){only=!only;clearTip();aim();options();dirty()}
    if(d.matrix!==undefined){matrix=!!+d.matrix;clearTip();options();dirty()}
    if(d.view!==undefined)changeView(+d.view)
    if(d.layer!==undefined)setLayer(+d.layer)
    if(d.track!==undefined)setLayer(+d.track)
    if(d.seq!==undefined){
      const i=rows.findIndex(r=>r.seq===+d.seq)
      if(i>=0){if(e.shiftKey&&qwen())compareWith(rows[i]);else{seek(i);if(compare&&scopeState?.type==='compare')renderSample()}}
    }
    if(d.id!==undefined){
      const j=route().indexOf(+d.id);chosen=+d.id;dirty()
      if(qwen()&&b.classList.contains('weight')&&j>=0)dive('expert',j)
      else inspectPoint('routes',+d.id)
    }
    if(d.pose!==undefined){clearTip();pose=+d.pose;aim();options();dirty()}
    if(d.tier!==undefined){dismissScope();clearTip();tiers=!!+d.tier;options();dirty()}
    if(d.filter){switches[d.filter]=!switches[d.filter];clearTip();options();dirty()}
    if(d.jump)setLayer(layer+Number(d.jump))
  })
  $('#choices').onchange=e=>{if(e.target.id==='rank')dive('expert',+e.target.value)
    if(e.target.id==='head'){head=+e.target.value;clearTip();dirty()}
    if(e.target.id==='count'){nodes=+e.target.value;options();dirty()}}
  click('play',play);click('prev',()=>moveBy(-1));click('next',()=>moveBy(1))
  click('summary',()=>changeView(2));click('dive',()=>changeView(1))
  click('compare',toggleCompare);click('guide',()=>tour?endTour():startTour())
  click('lensOpen',()=>inspectPoint('lens',indexLayer()))
  click('bioOpen',()=>{const e=focusId();openBio(indexLayer(),e>=0?e:route()[0])})
  beamControls();tourControls()
  all('[data-spec-preset]').forEach(b=>b.onclick=async()=>{await window.__loadPreset(b.dataset.specPreset,true);changeView(2)})
  click('cinema',()=>{const on=document.body.classList.toggle('cinema');$('#cinema').setAttribute('aria-pressed',on);html('#cinema',icon(on?'uncinema':'cinema'));clearTip();frameTargets(false)});click('reset',reset)
  click('toggle',()=>all('.metric').forEach(el=>el.hidden=!el.hidden))
  click('source',()=>{txt('#origin',source.model+' · '+(transport||source.truth));$('#connection').showModal();$('#connection').focus()})
  click('receipts',()=>{txt('#provenance',[source.model,source.rev,source.hardware,source.scope].filter(Boolean).join(' · '));$('#ledger').showModal();$('#ledger').focus()})
  click('help',()=>{$('#keys').showModal();$('#keys').focus()})
  $('#connection').onclose=()=>$('#source').focus()
  $('#connect').onsubmit=e=>{e.preventDefault();$('#connection').close();try{connect($('#address').value)}catch{toast('Enter an HTTP server origin')}}
  const PRESETS={
    // The real Blackwell capture opens on step 20, “ color”: a spotlight step, so every tensor down to the FP8 tiles is real.
    microscope:{url:'./traces/microscope.json',label:'Full Microscope · Qwen4 FP8',start:19,view:0},
    batch100:{url:'./traces/batch100.json',label:'Batch 100 · 6,465 tok/s',start:50,view:0},
    pelican:{url:'./traces/pelican.json',label:'Pelican SVG · 308 tok/s',start:12,view:0},
    append511k:{url:'./traces/append511k.json',label:'511K Warm Append · 284 ms',start:10,view:0},
    nvme:{sim:true,label:'3-Tier NVMe · Simulated',view:3,tiers:true}
  }
  const traceCache=new Map()
  let loadGen=0
  window.cancelPreset=()=>{loadGen++}
  window.syncPresets=function syncPresets(){
    for(const b of all('#presets .preset'))b.setAttribute('aria-current',b.dataset.preset===activePreset?'true':'false')
  }
  async function loadPreset(key,quiet=false){
    if(!Object.hasOwn(PRESETS,key)||!PRESETS[key].sim&&!traceSlots.includes(key))key='pelican'
    const p=PRESETS[key]
    const gen=++loadGen
    if(p.sim){
      disconnect();activePreset=key;presetLabel=p.label;syncPresets()
      fillDemo();tiers=!!p.tiers;changeView(p.view);pause(reduced)
      if(!quiet)toast(p.label)
      return
    }
    try{
      if(!quiet)txt('#sourceText','Loading…')
      let data=traceCache.get(p.url)
      if(!data){
        if(bundled===null){
          const response=await fetch(p.url)
          if(!response.ok)throw Error('HTTP '+response.status)
          data=await response.json()
        }else{
        const b64=bundled[p.url.split('/').pop().split('.')[0]],zipped=Uint8Array.fromBase64?Uint8Array.fromBase64(b64):Uint8Array.from(atob(b64),c=>c.charCodeAt(0))
        data=await new Response(new Blob([zipped]).stream().pipeThrough(new DecompressionStream('gzip'))).json()
        }
        validateAtlas(data)
        traceCache.set(p.url,data)
      }
      if(gen!==loadGen)return
      activePreset=key;presetLabel=p.label+(data.originTruth==='SIMULATED LIVE'&&!/Simulated/.test(p.label)?' · Simulated':'');syncPresets()
      loadTrace._start=p.start;loadTrace._view=p.view;loadTrace._quiet=quiet
      loadTrace(data)
    }catch(e){
      if(gen!==loadGen)return
      activePreset='';presetLabel='';syncPresets()
      toast('Could not load trace · '+e.message)
      if(key!=='pelican'&&quiet&&!rows.length)return loadPreset('pelican',true)
    }
  }
  for(const b of all('#presets .preset'))b.hidden=!PRESETS[b.dataset.preset]?.sim&&!traceSlots.includes(b.dataset.preset)
  window.__loadPreset=loadPreset
  for(const b of all('#presets .preset'))b.onclick=()=>{$('#connection').close();loadPreset(b.dataset.preset)}
  $('#scrub').oninput=e=>{
    const v=+e.target.value
    if(flight){setLayer(Math.floor(v));flight.progress=v}else seek(v)
  }
  $('#trail').onchange=e=>{trail=Number(e.target.value);dirty()}
  $('#speed').onchange=e=>{
    speed=e.target.value
    if(speed==='live'&&sourceKind!=='net'){speed=e.target.value=sourceKind==='file'?'step8':'1';if(sourceKind==='file')toast('Live requires a connected server')}
    if(speed==='live')seek(rows.length-1,false)
    stepAcc=0;runClock=timeOrigin();pause(false)
  }
  click('export',download);click('import',()=>$('#file').click())
  click('load',()=>{$('#connection').close();$('#file').click()})
  $('#file').onchange=e=>{loadFile(e.target.files[0]);e.target.value=''}
  window.ondragover=e=>e.preventDefault()
  window.ondrop=e=>{e.preventDefault();loadFile(e.dataTransfer.files[0])}
  window.onkeydown=e=>{
    if($('#rates').matches(':popover-open'))return
    if(scopeState&&document.activeElement===gl&&e.key==='Enter')return
    if(e.target.dataset.bin!==undefined&&e.key==='Enter'){e.target.click();return}
    if(e.target.matches('input[type=range]')&&e.key.startsWith('Arrow'))return
    if(e.ctrlKey||e.metaKey||e.altKey||$('dialog[open]')||e.target.matches('input[type=url],input[type=number]')&&e.key!=='Escape'||e.target.matches('select')&&e.key!=='Escape')return
    const k=e.key.toLowerCase()
    if('1234'.includes(k)&&k.length===1)changeView(+k-1)
    else if(k==='t'&&qwen())traceToken()
    else if(k==='c'&&qwen()&&!film)toggleCompare()
    else if(k==='g'&&!film)tour?endTour():startTour()
    else if(k==='l'&&qwen()&&selected()?.logitLens)scopeState?.type==='lens'?dismissScope():inspectPoint('lens',indexLayer())
    else if(k===' ')play()
    else if(k==='arrowleft'||k==='arrowright'){if(tour&&!scopeState){k==='arrowright'?$('#tourNext').click():tour.i>0&&goStop(tour.i-1)}else moveBy(k==='arrowleft'?-1:1)}
    else if(k==='r')reset()
    else if(k==='enter'&&view<2&&(!e.target.matches('button')||e.target.hasAttribute('data-layer')))enter(hoverHit)
    else if(k==='i')$('#cinema').click()
    else if(k==='?')$('#help').click()
    else if(k==='escape'){back()}
    else return
    e.preventDefault()
  }
}

