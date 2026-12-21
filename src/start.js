function seekFilm(t){
  t=cap(Number.isFinite(t)?t:0,0,14.5)
  const oldDepth=depth
  const layerOpen=easing((t-1.65)/1.08),expertOpen=easing((t-4.19)/.97)-easing((t-6.7)/.68),stateOpen=easing((t-7.61)/.82)
  const i=t<2.17?0:t<9.89?1:t<12.12?2:3
  depth=i<2?layerOpen+expertOpen+stateOpen:0
  const next=i!==1?null:t>=7.52?'state':t>4.19&&t<7.41?'expert':null
  const cue=i===0?0:i===1?t<4.66?1:t<7.43?2:3:i+2
  if(chapter!==cue||view!==i||at!==115||oldDepth!==depth||next!==micro)dirty()
  chapter=cue
  view=i;micro=next;at=115;nodes=8;layer=17;tiers=false;rank=0;chosen=-1;hoverLayer=hoverExpert=-1;head=0
  aim()
  const a=cap(depth),b=cap(depth-1)
  const f=easing((t-[0,2.17,9.89,12.12][i])/[2.17,7.72,2.23,2.38][i])
  yaw=i>=2?destYaw+(f-.5)*.135:.61-.15*a+.09*b-.24*stateOpen+.046*sin(.89*t)
  tilt=i>=2?destTilt+(f-.5)*.043:.347-.113*a+.047*b+.203*stateOpen+.028*sin(.97*t)
  zoom=.99+.021*f
  paint(t)
}
window.__PRISM_READY=window.__ATLAS_READY=(async()=>{
  await Promise.all([document.fonts.ready,...all('img').map(im=>im.decode())])
  size();fillDemo()
  if(film){window.__PRISM_SEEK=window.__ATLAS_SEEK=seekFilm;seekFilm(0);return}
  // ?capture=1&trace=deepseek4 · the 4-stream film: the explorer's own chrome, every frame a function of t alone.
  if(orbitCap){
    options();inputs()
    await window.__loadPreset('deepseek4',true)
    requireThat(fourUp&&C4,'4-stream trace unavailable')
    // Each seek first rebuilds the compositor's layers (one hidden frame), so no frame depends on the seeks before it.
    const freshLayers=()=>new Promise(done=>{document.body.style.display='none';requestAnimationFrame(()=>requestAnimationFrame(()=>{document.body.style.display='';done()}))})
    window.__PRISM_SEEK=window.__ATLAS_SEEK=async t=>{await freshLayers();return seekOrbit(t)};window.__PRISM_DURATION=ORBIT.T
    seekOrbit(0);return
  }
  options();inputs();aim();yaw=destYaw;tilt=destTilt
  // A dock width change only changes the available frame, never the WebGL buffer.
  const ro=new ResizeObserver(entries=>{
    if(entries.some(e=>e.target===stage))size()
    else{frameTargets(false);dirty()}
  })
  for(const el of [stage,$('aside'),$('footer')])ro.observe(el)
  requestAnimationFrame(frame)
  if(query.has('live')){try{connect(query.get('live'))}catch{toast('Invalid live source')}}
  else{
    // ?trace=<preset> picks a recording; ?model=deepseek|qwen picks that model's full microscope.
    const model=(query.get('model')||'').toLowerCase()
    const req=(query.get('trace')||(model.startsWith('deepseek')?'deepseek':'microscope')).toLowerCase()
    if(!await window.__loadPreset(req,true))return
    if(inRun()){
      if(+query.get('view')||['layer','micro','map','compare','expert','lens','engram','channel','lookup','tour','hc'].some(k=>query.has(k))){
        await inspectLayers()
        if(inRun())return
      }else{
        if(/^\d+$/.test(query.get('step'))){pause();seekRound(+query.get('step')-1)}
        if(query.get('verify')==='1')toggleVerify(true)
        return
      }
    }
    const reqView=query.get('view')
    if(reqView!==null&&'0123'.includes(reqView)&&reqView.length===1)changeView(+reqView)
    const layerNo=Number(query.get('layer')),which=query.get('micro')
    if(Number.isInteger(layerNo)&&layerNo>=1&&layerNo<=source.layers.length)setLayer(layerNo-1)
    if(query.has('step')&&/^\d+$/.test(query.get('step')))seek(+query.get('step')-1,true)
    const slot=Number(query.get('slot'))
    if(['router','state','expert'].includes(which))dive(which,which==='expert'&&Number.isInteger(slot)&&slot>0&&slot<=route().length?slot-1:0)
    // Resolve a lesson link against the objects in this layer, just like a click.
    const part=query.get('part')
    if(part&&view===1&&rich3d()){
      transition=null;depth=micro?2:1
      rebuild()
      const target=picks.find(({userData:h})=>h.title===part&&!h.kind&&h.l===undefined)
      if(target)enter(target.userData)
    }
    const hc=query.get('hc')?.match(/^(read|write|mix)([1-4])(?:,([1-4]))?$/)
    if(ds()&&hc&&(hc[1]==='mix')===!!hc[3]){
      pause();changeView(1)
      const i=+hc[2]-1
      inspectPoint({read:'hcPre',mix:'mixer',write:'hcPost'}[hc[1]],hc[3]?i*4+(+hc[3]-1):i)
    }
    const tile=query.get('tile')
    if(which==='expert'&&['gate','up','down'].includes(tile)){pause();inspectPoint(tile,-1)}
    if(query.get('map')==='1')inspectPoint('journey',layer)
    // v5 deep links: compare=<step>, expert=<id> (biography at the current layer), lens=1, tour=1.
    const cmp=query.get('compare'),ex=query.get('expert')
    if(rich3d()&&cmp&&/^\d+$/.test(cmp)&&rows[+cmp-1])compareWith(rows[+cmp-1])
    if(compare&&query.get('match')==='1')openMatch()
    if(rich3d()&&ex&&/^\d+$/.test(ex)&&+ex<source.experts)openBio(layer,+ex)
    if(rich3d()&&query.get('lens')==='1'&&selected()?.logitLens)inspectPoint('lens',layer)
    if(ds()&&query.get('engram')&&/^\d+$/.test(query.get('engram')))openEngram(+query.get('engram')-1)
    // The URL names native source coordinates. Do not invent missing taps.
    const cell=query.get('cell')?.match(/^(\d+),(\d+)$/),channel=query.get('channel')
    if(cell&&qwen()&&!isSparse()&&slice().surface&&+cell[1]<128&&+cell[2]<128){
      dive('state');inspectPoint('surface',+cell[1]*128 + +cell[2])
    }else if(channel&&/^\d+$/.test(channel)&&rich3d()&&+channel<arch().M&&slice().channels?.[route()[0]]){
      dive('expert',0);inspectPoint('channels',+channel)
    }
    if(query.get('history')==='1'&&['surface','channels'].includes(scopeState?.type)){
      drawScope()
      if(field.measured)openSeries()
    }
    const lookup=['token','row','streams','compare'].indexOf(query.get('lookup'))
    const reuse=['cold','state','warm'].indexOf(query.get('reuse'))
    if(lookup>=0&&rich3d()){
      const ref=compare?.b
      if(compare)endCompare()
      changeView(0);inspectPoint('lookup',lookup)
      if(ref)scopeState.ref=ref
      if(query.has('coord')&&/^\d+$/.test(query.get('coord')))scopeState.coord=cap(+query.get('coord'),0,arch().H-1)
    }
    else if(reuse>=0&&qwen()){tiers=false;changeView(3);inspectPoint('receipt',reuse)}
    if(query.get('tour')==='1')startTour()
  }
})()


