function rebuild(){
  if(hcFocus&&(layer!==hcFocus.layer||source!==hcFocus.source||view!==1||micro||scopeState))hcFocus=null
  if(tour)placeTour()
  if(tour&&(tour.row!==selected()||tour.layer!==layer||tour.head!==head||tour.other!==compare?.b||tour.playing!==playing))renderTourCard()
  if(scopeState){returnMarks=null;heading();inspector();drawScope();specEmpty();changed=false;return}
  fieldPoints=[]
  for(const b of [bodyGlass,trim,etch,glass,lines,dots])b.reset()
  if(micro==='expert'&&view===1)chosen=route()[rank]??-1
  labels=[];picks=[];streams=[]
  spread=filmSpread??(pose>=2?1.86:0)
  floorGrid();ghost=stageGhost();(inRun()?runStack:[machine,machine,()=>branchTree(false),memory][view])();ghost=1
  for(const b of [bodyGlass,trim,etch,glass,lines,dots])b.commit()
  if(hoverHit?.point){
    const pt=fieldPoints.find(p=>p.kind===hoverHit.point&&p.i===hoverHit.i)
    if(pt){const coords=project(pt.p);hoverHit=nearestPoint(...coords)??null}
    else clearTip()
  }else if(hoverHit){
    const match=picks.find(({userData:d})=>{
      if(hoverHit.node!==undefined)return d.node===hoverHit.node
      if(hoverHit.rank!==undefined)return d.rank===hoverHit.rank
      return d.title===hoverHit.title&&d.slot===hoverHit.slot&&d.id===hoverHit.id
    })
    if(match){hoverHit={...match.userData,p:hoverHit.p};if(hoverHit.rank!==undefined)hoverExpert=hoverHit.id??-1}
    else clearTip()
  }
  if(inRun())runHeading();else{heading();inspector();specEmpty()}
  // The frame insets depend on view, microscope and model; reframe only when one of them changes, never on hover.
  const fk=view+'|'+!!micro+'|'+ds()
  if(fk!==frameKey){frameKey=fk;frameTargets()}
  changed=false;redraw=true
}
function paint(t){
  if(changed)rebuild()
  if(scopeState){redraw=false;return}
  camera()
  if(redraw||film||orbitCap)drawText()
  uniforms.phase.value=t*.42%1
  animatePulses(t);stageFrame();renderer.render(scene,cam);redraw=false
  if(returnMarks){unfoldHC(returnMarks,true);returnMarks=null}
}
function frame(ms){
  requestAnimationFrame(frame)
  const dt=cap((ms-rawTime)/1000,0,.1);rawTime=ms
  if(!$('#traceLoad').hidden)return
  if(!inRun()){tick(ms);bioTick(ms)}
  if(fourUp&&view===0&&depth<.02&&!reduced)redraw=true
  if(transition){
    const {from,to,start,duration}=transition,u=cap((ms-start)/duration)
    depth=mix(from,to,easing(u))
    if(u===1){depth=to;transition=null;if(to<2){micro=null;options();aim()}}
    dirty()
  }
  if(playing&&!reduced)frameT+=dt
  if(Math.abs(inset.r-insetTo.r)+Math.abs(inset.b-insetTo.b)+Math.abs(inset.t-insetTo.t)>.05){
    const ease=reduced?1:1-Math.exp(-dt*8.5)
    for(const k in inset)inset[k]=mix(inset[k],insetTo[k],ease)
    redraw=true
  }else Object.assign(inset,insetTo)
  // Fit the run using this frame's angles, including when reduced motion snaps
  // directly to Verify. A stale fit moves the first point the user zooms into.
  const ease=reduced?1:1-Math.exp(-dt*(drag?35:9))
  if(yaw!==destYaw||tilt!==destTilt){
    const t=Math.abs(yaw-destYaw)+Math.abs(tilt-destTilt)<1e-5?1:ease
    yaw=mix(yaw,destYaw,t);tilt=mix(tilt,destTilt,t);redraw=true
  }
  streamsTick(ms)
  if(panX!==toX||panY!==toY||zoom!==destZoom){
    const t=Math.abs(panX-toX)+Math.abs(panY-toY)+Math.abs(zoom-destZoom)<1e-5?1:ease
    panX=mix(panX,toX,t);panY=mix(panY,toY,t);zoom=mix(zoom,destZoom,t);redraw=true
  }
  if(changed||redraw||playing&&!reduced)paint(frameT)
  // A stationary wheel pointer gets no pointermove at the close-up stop.
  if(zoomPointer&&zoom>=MAX_ZOOM-.1){
    const e=zoomPointer;zoomPointer=null
    if(!scopeState&&!drag&&!transition&&document.elementFromPoint(e.clientX,e.clientY)===gl)hoverAt(e)
  }
}

function grow(target){
  clearTip()
  transition={start:performance.now(),from:depth,to:target,duration:reduced?0:620*Math.max(.52,Math.abs(target-depth)**.56)}
  if(depth===target||reduced){depth=target;transition=null;if(target<2)micro=null}
  aim();options();dirty()
}
function changeView(i){
  if(inRun())return i===0?reset():inspectLayers(()=>changeView(i))
  if(!rich3d()&&i<2)return
  dismissScope();const old=view
  view=i;pose=0;if(i!==1||micro)chosen=-1
  if(i>=2||old>=2){micro=null;depth=i===1?1:0}
  if(depth<=1)micro=null
  grow(i===1?1:0)
}
function setLayer(l,open=false){
  clearTip()
  markLayer(l)
  if(open)changeView(1)
}
function dive(kind,i=0){
  if(!rich3d())return
  dismissScope();clearTip();view=1;micro=kind;rank=i
  if(kind==='expert')chosen=route()[i]??-1
  else chosen=-1
  grow(2)
}
function back(){
  if(tour&&scopeStack.length&&scopeState)return scopeBack()
  if(tour)return endTour()
  if(verifyOpen)return toggleVerify(false)
  if(scopeState)return scopeBack()
  if(compare)return endCompare()
  if(view===1&&micro)return changeView(1)
  if(view===1&&returnRun?.directLayer)return resumeStreams()
  if(view!==0)return changeView(0)
  reset()
}
function enter(h){
  if(h?.verify){toggleVerify();return}
  if(inRun()){
    if(h?.lane!=null)return chooseLane(h.lane,true)
    if(h?.l!==undefined)return inspectLayers(()=>{returnRun.directLayer=true;setLayer(h.l,true)})
    if(h)return inspectLayers(()=>openHit({...h,fromRun:true}))
    return
  }
  if(h&&h.l===undefined&&(!h.kind||micro||h.id!==undefined&&h.kind==='router')){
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
  if(h.verify)return verifyOpen?'Click to fold':'Click to expand'
  if(h.stage)return h.lane!=null?'Inspect this stream':''
  if(inRun())return 'Inspect in the separate 1 GPU recording'
  if(t==='LM head'||t==='Cert-LM')return selected()?.logitLens?'Open the final logit lens':'Inspect the output head'
  if(t==='Output token')return 'Inspect this prediction'
  if(h.kind==='router'&&h.id!==undefined)return 'Inspect E'+pad(h.id,3)
  if(h.pooled)return 'Click to inspect all 16 cells'
  if(h.point)return 'Click to lock this coordinate'
  if(h.l!==undefined&&view===0&&zoom>=MAX_ZOOM-.1)return 'Scroll or click to open L'+(h.l+1)
  if(h.l!==undefined)return view===0?'Click to open Layer X-Ray':'Click to open this layer'
  if(h.node!==undefined)return view===0?'Click to open the spec tree':'Click to inspect this branch'
  if(view===1&&!micro){
    if(h.kind==='expert')return 'Click to inspect '+arch().Mn+' SwiGLU neurons'
    if(h.kind==='router')return 'Click to see all '+arch().En+' router scores'
    if(h.kind==='state')return ds()?isSparse()?'Click to open the sparse indexer':'Click to open the sliding window':isSparse()?'Click to open sparse attention':'Click to open the recurrent state'
  }
  if(t.startsWith('Engram gate'))return 'Follow the update to S'+(h.slot+1)
  if(h.engram!==undefined||t==='Engram lookup')return 'Click to open the Engram microscope'
  if(micro&&h.id!==undefined)return 'Click to inspect E'+pad(h.id,3)
  if(micro==='expert'&&/Gate|Up|Down/.test(t)&&/projection/.test(t)){const m=t.split(' ')[0].toLowerCase(),o=rank===SH()?'shared':route()[rank];return tileFor(m,o)?'Click to open the real '+(rank===SH()&&ds()?'':arch().routed+' ')+'weight tile':'See how this projection works'}
  if(t==='Input token'||t?.startsWith('Embedding'))return 'Inspect the embedding lookup'
  if(t==='Input vector')return !slice().inputVec?'Follow the input vector':'Click to read the '+arch().Hn+' inputs'
  if(t==='SiLU(gate) ⊙ up')return 'Click to read '+arch().Mn+' channels'
  if(/^Gated stream/.test(t))return 'Inspect the gated mean from S'+(h.slot+1)
  if(t==='Stream mixer')return ds()&&hcTap()?'Inspect this feed-forward mix':'Inspect this mixer cell'
  if(t==='HC write')return 'Inspect the write to S'+(h.slot+1)
  if(/^HC stream/.test(t))return 'Inspect the read from S'+(h.slot+1)
  if(t==='Recurrent state')return 'Inspect the state matrix'
  if(t==='Selected KV groups')return 'Inspect the selected slots'
  if(t==='Attention read'&&slice().attn?.length)return 'Inspect attention by position'
  if(/Decay|Write gate/.test(t))return 'Inspect this gate'
  if(t==='Router'||t==='Router share')return 'Inspect selection scores'
  if(view===3&&ds()&&h.tier!==undefined)return ['Open the Engram lookup','Inspect the expert router','Inspect the KV source scores'][h.tier]
  if(view===3&&tiers&&h.tier!==undefined)return 'Inspect '+h.title+' residency'
  if(view===3&&!tiers&&!ds()&&h.tier!==undefined)return ['Inspect cold prefill','Inspect retained memory','Inspect warm append'][h.tier]
  return 'See how it works'
}
function tipContent(h){
  html('#tip','<strong>'+rich(h.title)+(h.kind&&!micro?glyph('out'):'')+'</strong>'+(h.dims?'<small>'+rich(h.dims)+'</small>':'')+'<p>'+rich(h.desc)+'</p>'+(h.metric?'<output>'+rich(h.metric)+'</output>':'')+(cueFor(h)?'<em class="cue">'+esc(cueFor(h))+'</em>':''))
}


const labelParts={output:'Output token',input:'Input token',lm:'LM head',embedding:'Embedding',verify:'Verify · DSpark'}
function hoverAt(e){
  const h=rayHit(e)
  if(!h){if(hoverHit)clearTip();return}
  // In the schematic, hovering must not move the layer away from the pointer.
  const id=h.id??-1,l=inRun()?-1:h.l??-1
  if(id!==hoverExpert||l!==hoverLayer){hoverExpert=id;hoverLayer=l;dirty()}
  hoverHit=h;redraw=true
  gl.toggleAttribute('data-hot',true)
  tipContent(h)
}
function rayHit(e){
  if(transition)return
  // Floating labels are redrawn on every token. Resolve them from the stable stage.
  if(view===0&&switches.labels){
    for(const el of all('.tag.input,.tag.lm,.tag.embedding,.tag.verify,.tag.output')){
      const box=el.getBoundingClientRect()
      if(!box.width||e.clientX<box.left||e.clientX>box.right||e.clientY<box.top||e.clientY>box.bottom+(el.classList.contains('input')?16:0))continue
      const key=el.classList[1],name=!ds()&&key==='lm'?'Cert-LM':!ds()&&key==='embedding'?'Embedding & PLE':labelParts[key]
      const part=picks.find(m=>m.userData.title===name)
      if(part)return {...part.userData,p:part.position.toArray()}
    }
  }
  const b=gl.getBoundingClientRect()
  ray.setFromCamera({x:(e.clientX-b.left)/b.width*2-1,y:1-(e.clientY-b.top)/b.height*2},cam)
  const pt=nearestPoint(e.clientX-b.left,e.clientY-b.top)
  if(pt)return pt
  const hits=ray.intersectObjects(picks,false)
  const dist=hit=>Math.abs(project(hit.object.position.toArray())[0]-e.clientX+b.left)
  const gateHits=micro==='router'?hits.filter(hit=>hit.object.userData.kind==='router'&&hit.object.userData.id!==undefined):[]
  // The group envelope sits over 16 separately inspectable heads.
  const heads=hits.filter(hit=>hit.object.userData.title?.startsWith('Query head '))
  const mixes=hits.filter(hit=>hit.object.userData.title==='Stream mixer')
  if(mixes.length){
    const gap=hit=>{const [x,y]=project(hit.object.position.toArray());return Math.hypot(x-e.clientX+b.left,y-e.clientY+b.top)}
    const h=mixes.sort((a,b)=>gap(a)-gap(b))[0]
    return {...h.object.userData,p:h.point.toArray()}
  }
  if(heads.length){
    const y=e.clientY-b.top
    const gap=hit=>Math.abs(project(hit.object.position.toArray())[1]-y)
    const h=heads.sort((a,b)=>gap(a)-gap(b))[0]
    return {...h.object.userData,p:h.point.toArray()}
  }
  const h=gateHits.length?gateHits.sort((a,b)=>dist(a)-dist(b))[0]:view===0&&pose!==1?hits.sort((a,b)=>dist(a)-dist(b))[0]:hits[0]
  if(!h)return
  return {...h.object.userData,p:h.point.toArray()}
}
function play(){
  if(playing)return pause()
  if(inRun()){if(stageClock>=C4.end)seekRound(0);pause(false);return}
  if(flight){if(flight.progress>=source.layers.length)markLayer(0);pause(false);return}
  if(speed==='live')seek(rows.length-1,false)
  else if(at===rows.length-1)seek(0,false)
  runClock=timeOrigin();pause(false)
}
function reset(){dismissScope();drag=null;clearTip();chosen=-1;if(inRun())toggleVerify(false);pose=inRun()?3:0;aim();options();dirty()}
let panX=0,panY=0,toX=0,toY=0,overview=false,zoomPointer=null
const MIN_ZOOM=.72,MAX_ZOOM=10
function resetMagnification(){overview=false;toX=toY=0;destZoom=1}
function magnifyAround(factor,x,y){
  clearTip()
  const floor=stageCam?.minZoom??MIN_ZOOM,scale=cap(destZoom*factor,floor,MAX_ZOOM)
  // Pull past the wide stop to frame the entire run, even after a free pan.
  if(inRun()&&!verifyOpen&&destZoom*factor<floor){overview=true;return}
  if(scale===destZoom)return
  overview=false
  // Use the projection the pointer actually sees. Pan and scale ease together,
  // so the entire ray through this pixel stays fixed, including mid-gesture.
  const b=gl.getBoundingClientRect(),k=1-scale/zoom
  toX=panX+(x-b.left-stageSize.cx)*k
  toY=panY+(y-b.top-stageSize.cy)*k
  destZoom=scale
}
// Keep the visitor's desktop preference when the Guide needs its column
// or a narrow viewport stacks the inspector below the transport.
let panelFolded=false
function syncPanel(){
  const panel=$('#panelToggle'),folded=panelFolded&&!tour&&innerWidth>940
  document.body.classList.toggle('folded',folded)
  $('#inspector').inert=folded||document.body.classList.contains('cinema')
  panel.setAttribute('aria-expanded',!folded)
  panel.title=folded?'Expand inspector':'Collapse inspector'
  panel.setAttribute('aria-label',panel.title)
  clearTip();frameTargets(false);dirty()
}
function inputs(){
  studyControls()
  $('#resetZoom').onclick=()=>{resetMagnification();clearTip()}
  $('.tape').onpointerdown=()=>{pointerOnTape=true}
  const releaseTape=()=>{if(pointerOnTape){pointerOnTape=false;dirty()}}
  window.addEventListener('pointerup',releaseTape)
  window.addEventListener('pointercancel',releaseTape)
  // Resolve a press against the displayed step, even across a slow click. Ingestion stays open.
  document.addEventListener('pointerdown',e=>{
    if(e.button===0&&e.isPrimary&&(e.target.closest('#weights button,#further button,#log [data-log],#scrub')||flight&&e.target.closest('#layers')))inspectPress={pointer:e.pointerId}
  },true)
  const releaseInspect=e=>{
    if(!inspectPress||e.type!=='blur'&&e.pointerId!==inspectPress.pointer)return
    inspectPress=null;lastTick=0;if(inRun())lastMs=0
    if(sourceKind==='net'&&playing&&speed==='live'&&!flight)requestAnimationFrame(()=>{
      if(sourceKind==='net'&&playing&&speed==='live'&&!flight&&!inspectPress){at=rows.length-1;dirty()}
    })
  }
  for(const event of ['pointerup','pointercancel','blur'])window.addEventListener(event,releaseInspect)
  const pointers=new Map()
  let distance=0
  gl.onpointerdown=e=>{
    if(hcFocus){hcFocus=null;dirty()}
    clearTip();gl.setPointerCapture(e.pointerId);pointers.set(e.pointerId,e)
    drag={x:e.clientX,y:e.clientY,moved:false,touchPan:destZoom>1.3&&e.pointerType==='touch'}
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
      if(!drag.moved&&Math.hypot(dx,dy)<=4)return
      drag.moved=true;drag.x=e.clientX;drag.y=e.clientY
      if(e.shiftKey||drag.touchPan){overview=false;toX+=dx;toY+=dy}
      else{
        destYaw+=dx*.006;destTilt=cap(destTilt+dy*.005,-1.38,1.38)
        // Keep the text on the front face of the panes within view.
        if(inRun())destYaw=cap(destYaw,-QS.turn-1.45,-QS.turn+1.45)
      }
      return
    }
    if(e.pointerType==='touch')return
    zoomPointer=null;hoverAt(e)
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
  let wheel=0,lastWheel=-Infinity,lockUntil=0,threshold=48
  gl.addEventListener('wheel',e=>{
    e.preventDefault()
    const now=performance.now(),dt=now-lastWheel;lastWheel=now
    if(dt>200)lockUntil=0
    if(now<lockUntil||transition){wheel=0;return}
    const dy=e.deltaY*(e.deltaMode?22:1)
    if(!dy)return
    // Pinch stays pure continuous magnification.
    if(e.ctrlKey){wheel=0;magnifyAround(Math.exp(-dy*.009),e.clientX,e.clientY);return}
    // The wheel event that reaches 10× only magnifies. Once the close-up is
    // visible, accept a fresh notch or sustained travel past the stop.
    if(dt>200||wheel*dy<0)wheel=0
    const opening=dy<0&&destZoom===MAX_ZOOM&&zoom>=MAX_ZOOM-.1&&!inRun()&&view<2
    const closing=dy>0&&(view===1||verifyOpen)&&destZoom<=MIN_ZOOM
    if(opening||closing){
      if(!wheel)threshold=opening&&dt<=200?120:48
      wheel+=dy
      if(Math.abs(wheel)<threshold)return
      wheel=0
      if(opening){
        const h=rayHit(e)
        if(!h)return
        enter(h)
        if(scopeState)$('#map').lock=now+400
      }else back()
      lockUntil=now+720
      return
    }
    wheel=0
    magnifyAround(Math.exp(-dy*.0024),e.clientX,e.clientY)
    if(destZoom===MAX_ZOOM&&!inRun()&&view<2)zoomPointer={clientX:e.clientX,clientY:e.clientY}
  },{passive:false})
  $('#layers').onpointerover=e=>{const b=e.target.closest('[data-layer]');if(b&&spineDrag===null){hoverLayer=+b.dataset.layer;dirty()}}
  $('#layers').onpointerleave=clearTip
  $('#layers').ondblclick=e=>{const b=e.target.closest('[data-layer]');if(b)setLayer(+b.dataset.layer,true)}
  $('#bank').onpointerover=e=>{const b=e.target.closest('[data-id]');if(b&&hoverExpert!==+b.dataset.id){hoverExpert=+b.dataset.id;dirty()}}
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
      if(i>=0){if(e.shiftKey&&rich3d())compareWith(rows[i]);else{bioPlay=null;seek(i)}}
    }
    if(d.id!==undefined){
      const j=route().indexOf(+d.id);chosen=+d.id;dirty()
      if(rich3d()&&b.classList.contains('weight')&&j>=0)dive('expert',j)
      else inspectPoint('routes',+d.id)
    }
    if(d.verify!==undefined)return toggleVerify()
    if(d.lane!==undefined)return chooseLane(+d.lane)
    if(d.layers!==undefined)return inspectLayers(()=>changeView(1))
    if(d.pose==='3'&&returnRun)return resumeStreams()
    if(d.pose==='3'&&inRun())return reset()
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
  click('compare',()=>inRun()?inspectLayers(toggleCompare):toggleCompare())
  click('returnRun',resumeStreams)
  click('guide',()=>inRun()?inspectLayers(startTour):tour?endTour():startTour())
  click('seeVerify',async()=>{
    if(returnRun)resumeStreams()
    else if(!await window.__loadPreset('deepseek4',true))return
    toggleVerify(true)
  })
  click('lensOpen',()=>inspectPoint('lens',indexLayer()))
  click('bioOpen',()=>{const e=focusId();openBio(indexLayer(),e>=0?e:route()[0])})
  beamControls();tourControls();finderControls()
  // One click from the empty Spec Tree into a recording with real trees, staying on Spec Tree so the tree blooms at once.
  all('[data-spec-preset]').forEach(b=>b.onclick=async()=>{await window.__loadPreset(b.dataset.specPreset,true);changeView(2)})
  matchMedia('(min-width:941px)').addEventListener('change',syncPanel)
  click('panelToggle',()=>{panelFolded=!panelFolded;syncPanel()})
  click('cinema',()=>{const on=document.body.classList.toggle('cinema');$('#cinema').setAttribute('aria-pressed',on);html('#cinema',icon(on?'uncinema':'cinema'));syncPanel()});click('reset',reset)
  click('toggle',()=>all('.metric').forEach(el=>el.hidden=!el.hidden))
  click('source',()=>{txt('#origin',source.model+' · '+(transport||source.truth));window.syncModels?.();$('#connection').showModal();$('#connection').focus()})
  click('receipts',()=>{
    txt('#provenance',[source.model,source.rev,source.hardware,source.scope].filter(Boolean).join(' · '))
    // The DeepSeek capture's receipt leads whenever DeepSeek is loaded; it is never filed under the Qwen4 engine.
    const dr=$('#dsReceipt'),first=$('#ledger section:not(#c4Receipt)');if(ds()&&dr&&first!==dr)first.before(dr);else if(!ds()&&dr&&first===dr)dr.nextElementSibling.after(dr)
    const cr=$('#c4Receipt');c4Receipt()
    if(cr&&!cr.hidden)$('#provenance').before(cr)
    $('#ledger').scrollTop=0
    $('#ledger').showModal();$('#ledger').focus()
  })
  click('help',()=>{$('#keys').showModal();$('#keys').focus()})
  $('#connection').onclose=()=>$('#source').focus()
  $('#connect').onsubmit=e=>{e.preventDefault();$('#connection').close();try{connect($('#address').value)}catch{toast('Enter an HTTP server origin')}}
  const PRESETS={
    // The real Blackwell capture opens on step 20, “ color”: a spotlight step, so every tensor down to the FP8 tiles is real.
    microscope:{url:'./traces/microscope.json',label:'Full Microscope · Qwen4 FP8',start:19,view:0},
    batch100:{url:'./traces/batch100.json',label:'Batch 100 · 6,465 tok/s',start:50,view:0},
    pelican:{url:'./traces/pelican.json',label:'Pelican SVG · 308 tok/s',start:12,view:0},
    append511k:{url:'./traces/append511k.json',label:'511K Warm Append · 284 ms',start:10,view:0},
    nvme:{sim:true,label:'3-Tier NVMe · Simulated',view:3,tiers:true},
    // Model #2 · DeepSeek-V4.1-Flash-1214 (Prism v1.2). It opens on a spotlight step so tiles and every channel are present.
    deepseek:{url:'./traces/deepseek_v41.json',label:'DeepSeek-V4.1-Flash · 1214',view:0,spot:true},
    // The same microscope beside a separate C=4 recording on 4× PRO 6000: four DSpark verify rails and four chat panes.
    deepseek4:{url:'./traces/deepseek_v41.json',streams:'./traces/deepseek_v41_c4_streams.json',label:'DeepSeek-V4.1-Flash (4 Streams)',view:0,spot:true}
  }
  const traceCache=new Map()
  let loadGen=0
  function showLoad(on){
    $('#traceLoad').hidden=!on
    for(const el of [$('header'),$('#workspace')])el.inert=on
    document.body.classList.toggle('loading',on)
    lastMs=lastTick=0
  }
  window.cancelPreset=()=>{loadGen++;showLoad(false)}
  async function fetchLayers(p,key){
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
      attachTable(p.streams?'deepseek':key,data)
      validateAtlas(data)
      traceCache.set(p.url,data)
    }
    return data
  }
  window.syncPresets=function syncPresets(){
    for(const b of all('#presets .preset'))b.setAttribute('aria-current',b.dataset.preset===activePreset?'true':'false')
  }
  async function loadPreset(key,quiet=false,retry){
    const gen=++loadGen,p=Object.hasOwn(PRESETS,key)?PRESETS[key]:null
    if(p?.sim){
      showLoad(false);disconnect();activePreset=key;presetLabel=p.label;syncPresets()
      fillDemo();tiers=!!p.tiers;changeView(p.view);pause(reduced)
      if(!quiet)toast(p.label)
      return true
    }
    showLoad(true)
    txt('#loadName',p?.label??'Requested trace')
    txt('#loadStatus','Loading recording…')
    $('#loadActions').hidden=true
    try{
      requireThat(p&&traceSlots.includes(key),'Recording unavailable')
      const c4=p.streams?traceCache.get(p.streams)??await loadStreams(p.streams):null
      if(gen!==loadGen)return false
      if(c4){
        traceCache.set(p.streams,c4)
        if(!capture){mountRun(c4);showLoad(false);return true}
      }
      const data=await fetchLayers(p,key)
      if(gen!==loadGen)return false
      activePreset=key;presetLabel=p.label+(data.originTruth==='SIMULATED LIVE'&&!/Simulated/.test(p.label)?' · Simulated':'');syncPresets()
      loadTrace._start=p.spot?data.spotlightSteps?.find(k=>Object.values(data.steps[k]?.slices??{}).some(s=>s.tiles))??data.spotlightSteps?.[0]??0:p.start;loadTrace._view=p.view;loadTrace._quiet=quiet
      loadTrace(data)
      if(c4)useStreams(c4)
      showLoad(false)
      return true
    }catch(e){
      if(gen!==loadGen)return false
      txt('#loadStatus','Could not load this recording. '+e.message)
      $('#loadActions').hidden=false
      $('#goBack').hidden=!activePreset&&sourceKind==='demo'
      $('#goBack').onclick=()=>showLoad(false)
      $('#retry').onclick=retry??(()=>loadPreset(key,quiet))
      $('#useDemo').onclick=()=>loadPreset('nvme')
      $('#retry').focus()
      return false
    }
  }
  for(const b of all('#presets .preset'))b.hidden=!PRESETS[b.dataset.preset]?.sim&&!traceSlots.includes(b.dataset.preset)
  // Model switch: one click from the source pill loads that model's full microscope; the list below shows that model's recordings.
  $('#models').hidden=!traceSlots.includes('deepseek')
  $('#dsReceipt').hidden=!traceSlots.includes('deepseek')
  window.syncModels=()=>{
    const deep=ds()&&traceSlots.includes('deepseek')
    all('#models .model').forEach(b=>b.setAttribute('aria-pressed',(b.dataset.model==='deepseek')===deep))
    for(const g of all('#presets [data-group]'))g.hidden=(g.dataset.group==='deepseek')!==deep
  }
  window.syncModels()
  $('#models').onclick=e=>{
    const b=e.target.closest('[data-model]');if(!b)return
    $('#connection').close()
    const want=b.dataset.model==='deepseek'
    if(want!==ds())loadPreset(want?'deepseek':traceSlots.includes('microscope')?'microscope':'pelican')
  }
  window.__loadPreset=loadPreset
  for(const b of all('#presets .preset'))b.onclick=()=>{$('#connection').close();loadPreset(b.dataset.preset)}
  $('#scrub').oninput=e=>{
    const v=+e.target.value
    if(inRun())seekRound(v)
    else if(flight){setLayer(Math.floor(v));flight.progress=v}else seek(v)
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
    if(!$('#traceLoad').hidden||$('#rates').matches(':popover-open'))return
    if(scopeState&&document.activeElement===gl&&e.key==='Enter')return
    if(e.target.matches('button[data-bin],button[data-turn],#panelToggle')&&['Enter',' '].includes(e.key))return
    if(e.target.matches('input[type=range]')&&e.key.startsWith('Arrow'))return
    if(e.ctrlKey||e.metaKey||e.altKey||$('dialog[open]')||e.target.matches('input[type=url],input[type=number]')&&e.key!=='Escape'||e.target.matches('select')&&e.key!=='Escape')return
    const k=e.key.toLowerCase()
    if(inRun()&&(k==='home'||k==='end'))seekRound(k==='home'?0:C4.ticks.length-1)
    else if(inRun()&&['/','t','c','g','l'].includes(k)){
      const keys={'/':()=>$('#find').click(),t:traceToken,c:toggleCompare,g:startTour,l:()=>$('#lensOpen').click()}
      inspectLayers(keys[k])
    }
    else if(k==='/'&&!film)$('#find').click()
    else if('1234'.includes(k)&&k.length===1)changeView(+k-1)
    else if(k==='t'&&rich3d())traceToken()
    else if(k==='c'&&rich3d()&&!film)toggleCompare()
    else if(k==='g'&&!film)tour?endTour():startTour()
    else if(k==='l'&&rich3d()&&selected()?.logitLens)scopeState?.type==='lens'?dismissScope():inspectPoint('lens',indexLayer())
    else if(k===' ')play()
    else if(k==='arrowleft'||k==='arrowright'){if(tour&&(!scopeState||e.target.closest('#tour'))){k==='arrowright'?$('#tourNext').click():tour.i>0&&goStop(tour.i-1)}else moveBy(k==='arrowleft'?-1:1)}
    else if(k==='r')reset()
    else if(k==='enter'&&view<2&&(!e.target.matches('button')||e.target.hasAttribute('data-layer')))enter(hoverHit)
    else if(k==='i')$('#cinema').click()
    else if(k==='?')$('#help').click()
    else if(k==='escape'){back()}
    else return
    e.preventDefault()
  }
}


// Spec Tree with no reported tree (greedy K=1, or a model whose drafter exported none): say so plainly and offer the
// recordings that carry real trees, instead of an empty stage.
var specCopy='',frameKey=''
function specEmpty(){
  const se=$('#specEmpty');if(!se)return
  const show=view===2&&!activeTree().parents&&!scopeState&&!film
  se.hidden=!show;if(!show)return
  se.style.left=Math.round((stageSize.w-inset.r)/2)+'px'
  const deep=ds(),key=deep+'|'+traceSlots.join()
  if(key===specCopy)return
  specCopy=key
  txt('#specKicker',deep?'No draft tree in this recording':'No draft model in this run')
  txt('#specTitle',deep?'One token per round':'This capture ran greedy (K=1)')
  txt('#specBody',deep?'This single-GPU recording contains no draft tree. Open Verify to explore accepted and rejected drafts in the separate four-stream recording.':'Full Microscope records one token per round without a speculative drafter. Switch to a real M-007 Blackwell run to inspect live 12-node speculative trees with 0 B draft KV.')
  $('#seeVerify').hidden=!deep||!traceSlots.includes('deepseek4')
  let any=!$('#seeVerify').hidden
  for(const b of all('#specEmpty [data-spec-preset]')){b.hidden=!traceSlots.includes(b.dataset.specPreset);any||=!b.hidden}
  se.querySelector('.spec-acts').hidden=!any
}

// Freeze the search results, not the inference stream. Always resolve the original
// record again at click time: a rolling buffer can reuse an index for another token.
function finderControls(){
  const panel=$('#finder'),input=$('#findText'),list=$('#findResults'),full=$('#findFull')
  const prev=$('#findPrev'),next=$('#findNext'),page=7
  let pool=[],matches=[],cursor=0,anchor,spot,layerAtOpen,byRead=false
  const inputAt=i=>pool[i-1]?.seq===pool[i].seq-1?pool[i-1].text:pool[i].seq===1?source.promptTokens.at(-1):undefined
  prev.innerHTML=icon('left');next.innerHTML=icon('right')
  function render(){
    const start=Math.floor(cursor/page)*page,end=Math.min(start+page,matches.length)
    prev.disabled=start===0;next.disabled=end>=matches.length
    const expert=/^e\d+$/i.test(input.value.trim())
    txt('#findCount',matches.length+' '+(matches.length===1?'step':'steps')+(expert?' at L'+pad(layerAtOpen+1):''))
    txt('#findInfo',matches.length?(start+1)+'–'+end+' of '+matches.length:'No matching steps')
    list.innerHTML=matches.slice(start,end).map((i,j)=>{
      const r=pool[i],k=j+start,tag=spot.has(i),active=anchor===r
      const read=writes()?inputAt(i):null
      const id=byRead?(pool[i-1]?.seq===r.seq-1?pool[i-1].id:null):r.id
      const pair=writes()?'<span>'+rich(showText(read))+'</span>'+glyph('arrow'):''
      const pin=rich3d()&&!active?'<button class="pinB" data-pin="'+k+'" title="Compare with step '+anchor.seq+'" aria-label="Compare step '+r.seq+' with step '+anchor.seq+'">'+glyph('compare')+'</button>':rich3d()?'<span class="anchorA" title="Compare with this step">A</span>':''
      return '<div class="findRow" data-on="'+(cursor===k)+'"><button data-found="'+k+'" aria-current="'+active+'"><small>#'+pad(r.seq,2)+'</small><span class="findPair">'+pair+'<b>'+rich(tokenLabel(r))+'</b></span><small>'+(tag?'SPOT':id!=null?'ID '+id:'')+'</small></button>'+pin+'</div>'
    }).join('')||'<p>Try part of a word, a step like #20, or an expert like E114.</p>'
    list.scrollTop=0
    list.querySelector('[data-on=true]')?.scrollIntoView({block:'nearest'})
  }
  function filter(initial=false){
    const s=input.value.toLowerCase().trim(),step=s.match(/^#(\d+)$/),id=s.match(/^id:\s*(\d+)$/),expert=s.match(/^e(\d+)$/)
    matches=[]
    for(const [i,r] of pool.entries()){
      if(full.getAttribute('aria-pressed')==='true'&&!spot.has(i))continue
      const text=byRead?showText(inputAt(i)):tokenLabel(r),vocab=byRead?(pool[i-1]?.seq===r.seq-1?pool[i-1].id:null):r.id
      if(step?r.seq===+step[1]:id?vocab===+id[1]:expert?r.routes[layerAtOpen]?.includes(+expert[1]):!s||text.toLowerCase().includes(s))matches.push(i)
    }
    cursor=initial?Math.max(0,matches.indexOf(pool.indexOf(anchor))):0
    render()
  }
  function pick(k,pin){
    const r=pool[matches[k]]
    if(!r)return
    const pos=rows.indexOf(r),a=rows.indexOf(anchor)
    if(pos<0||pin&&a<0){txt('#findInfo','Step expired. Reopen search.');return}
    panel.close()
    bioPlay=null
    if(pin&&r!==anchor&&rich3d()){seek(a);compareWith(r)}
    else seek(pos)
  }
  $('#find').onclick=()=>{
    if(!rows.length)return
    if(tour)endTour()
    pool=rows.slice();anchor=selected();layerAtOpen=layer
    $('#findSide').hidden=!writes();setSide(false)
    spot=new Set(sourceKind==='file'?source.spotlightSteps:[])
    full.hidden=!spot.size;full.setAttribute('aria-pressed','false')
    input.value='';panel.showModal();filter(true);input.focus()
  }
  panel.onclose=()=>{pool=[];matches=[];anchor=null;list.replaceChildren();input.value=''}
  function setSide(read){
    byRead=read
    panel.classList.toggle('byRead',read)
    $('#findIn').setAttribute('aria-pressed',read);$('#findOut').setAttribute('aria-pressed',!read)
  }
  $('#findIn').onclick=()=>{setSide(true);filter();input.focus()}
  $('#findOut').onclick=()=>{setSide(false);filter();input.focus()}
  input.oninput=()=>filter()
  full.onclick=()=>{full.setAttribute('aria-pressed',full.getAttribute('aria-pressed')!=='true');filter();input.focus()}
  prev.onclick=()=>{cursor=Math.max(0,cursor-page);render()}
  next.onclick=()=>{cursor=Math.min(matches.length-1,cursor+page);render()}
  list.onclick=e=>{
    const b=e.target.closest('button')
    if(b)pick(Number(b.dataset.found??b.dataset.pin),b.dataset.pin!=null||e.shiftKey)
  }
  input.onkeydown=e=>{
    if(e.isComposing||!matches.length)return
    if(e.key==='Enter'){e.preventDefault();pick(cursor,e.shiftKey);return}
    const d={ArrowDown:1,ArrowUp:-1,PageUp:-page,PageDown:page}[e.key]
    if(d){e.preventDefault();cursor=cap(cursor+d,0,matches.length-1);render()}
  }
}
