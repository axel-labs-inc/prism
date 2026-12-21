// Prism · guided discovery over the live scene. Camera glides come from the scene's own easing.
// Every figure on a card is read from the loaded trace; a stop without the tensor says so instead of inventing one.
let tour=null,tourTimer
const tourHas=()=>rows.some(r=>r.logitLens||Object.values(r.slices??{}).some(s=>s.attn||s.logits))
function tourStep(){
  // A spotlight step carries full surfaces, every channel and real FP8 tiles.
  const spots=(source.spotlightSteps??[]).filter(k=>rows[k])
  return spots.find(k=>Object.values(rows[k].slices??{}).some(s=>s.tiles))??spots[0]??at
}
function tourTile(){
  const r=rows[at],order=[17,19,15,23,11,27,7,31,3,35,0,39]
  for(const l of [...order,...many(source.layers.length,i=>i)]){const s=r?.slices?.[l];if(s?.tiles?.some(t=>t.matrix==='gate'&&t.expert===r.routes[l]?.[0]))return l}
  return -1
}
// Keep explanations readable as tokens change. Only these two measurements and the token update.
function overviewFacts(){
  const r=selected()
  return ['Step','#'+r.seq,'Layers routed',r.routes.filter(Boolean).length+' / '+source.layers.length]
}
function routerFacts(){
  const c=cutoff(),n=source.topK
  if(!c)return ['First route',route()[0]==null?'—':'E'+pad(route()[0],3),'Score gap','Unreported']
  const e=c.order[0],out=c.order[n]
  return ['Top score','E'+pad(e,3)+'   '+fmt(c.v[e]),'Gap to #'+(n+1),'E'+pad(out,3)+'   '+(c.tied?'Q8 tie':fmt(c.gap,3))]
}
function stateFacts(){
  if(!statePlane().measured)return ['State','Example','Head',pad(head+1)]
  return ['Decay α',fmt(gate('alpha'),4),'Write β',fmt(gate('beta'),4)]
}
function attentionFacts(){
  const t=beamTargets(layer),a=t?.attn?.find(x=>x.w===t.max)
  if(!a)return ['Attention','Unreported','Weight','—']
  return ['Strongest read',showText(t.label(a.pos)),'Weight',fmt(100*a.w,1)+'%']
}
function weightFacts(){
  const held=scopeState?.type==='gate'&&matrixSample('gate',selected())
  if(held&&held!==selected())return ['Held step',String(held.seq),'Expert','E'+pad(held.routes[layer][rank],3)]
  const e=route()[0],t=tileFor('gate',e)
  const name=e==null?'—':'E'+pad(e,3)
  // A tile exists only on spotlight steps. Keep a continuous channel readout during playback.
  if(playing||!t){
    const v=slice().channels?.[e]
    if(!v)return ['Expert',name,'Peak channel','Unreported']
    let peak=0
    for(let j=1;j<v.length;j++)if(Math.abs(v[j])>Math.abs(v[peak]))peak=j
    return ['Expert',name,'Peak channel','#'+peak+'  '+fmt(v[peak],4)]
  }
  const f=tileField('gate',t),i=scopeState?.type==='gate'&&scopeState.tileKey===t?scopeState.i:best(f)
  return [name+' · weight',f.coord(i),'Input × weight',fmt(f.term(i),5)]
}
function compareFacts(){
  if(!compare)return ['Compare','Press C','Shared','—']
  const s=sharpest(divergence(selected(),compare.b))
  return ['Pinned token',tokenLabel(compare.b),s?'Least overlap':'Overlap',s?'L'+pad(s.l+1)+'   '+s.shared.length+' / '+source.topK:'—']
}
function engramFacts(){
  const e=slice().engram
  if(!e)return ['Lookup','Unreported','Gate','—']
  const g=e.ngrams.slice().sort((a,b)=>(b.norm??0)-(a.norm??0))[0]
  return ['Top lookup',showText(g?.text),'Gate',fmt(e.gate*100,1)+'%']
}

const tourStops=[
  {title:'Qwen4 in 40 layers',go(){setLayer(17);changeView(0);destYaw+=.1;destTilt+=.03},
    body:'Thirty layers update a fixed memory. The ten pink layers look back at earlier tokens. Green paths show the experts used.',facts:overviewFacts},
  {title:'256 experts, 8 chosen',go(){setLayer(17);dive('router')},
    body:'The router scores every expert. The gap between eighth and ninth shows how close the last slot was.',facts:routerFacts},
  {title:'Recurrent memory',go(){setLayer(17);dive('state');destYaw-=.06},
    body:'Each head updates a 128 × 128 memory. Decay keeps part of the previous state. The write gate scales the correction.',facts:stateFacts},
  {title:'Looking back',go(){
      const l=source.layers.findIndex((k,i)=>k==='QSA'&&i>=19&&selected().slices?.[i]?.attn)
      setLayer(l<0?19:l);dive('state');destYaw+=.08
    },
    body:'The pink arcs start at the token being read. The widest arc shows the strongest visible attention weight.',facts:attentionFacts},
  {title:'Inside an FP8 expert',go(){
      let l=tourTile()
      if(l<0){const k=tourStep();if(k!==at)seek(k,false);l=tourTile()}
      if(l<0){dive('expert',0);return}
      setLayer(l);dive('expert',0)
      clearTimeout(tourTimer)
      if(!playing)tourTimer=setTimeout(()=>{
        if(!tour||stops()[tour.i]!==tourStops[4]&&stops()[tour.i]!==deepTourStops[4]||playing)return
        const t=tileFor('gate',route()[0])
        if(!t)return
        const f=tileField('gate',t),k=best(f)
        inspectPoint('gate',(t.row0+Math.floor(k/t.cols))*2048+t.col0+k%t.cols)
        renderTourCard()
      },reduced?0:900)
    },
    body:'Each of the 512 gates takes a weighted sum of inputs. Its output controls how much of one channel passes through.',facts:weightFacts},
  {title:'Compare two tokens',go(){
      dismissScope();changeView(0)
      // Pick the partner whose route differs most from this token's, among nearby tokens.
      let b=null,low=2
      for(let i=Math.max(0,at-12);i<Math.min(rows.length,at+13);i++){
        if(i===at)continue
        const d=divergence(selected(),rows[i]).filter(Boolean),m=d.reduce((s,x)=>s+x.jaccard,0)/Math.max(1,d.length)
        if(m<low){low=m;b=rows[i]}
      }
      compareWith(b??rows[at>0?at-1:at+1]);dismissScope();destYaw-=.05
    },
    body:'Green and pink show the two routes. Ivory marks shared experts. Shift-click a token to change the comparison.',facts:compareFacts}
]
// The lesson and the chart read a single selection. The initial crossing is
// a worked route through real data. A visitor's explicit choice takes priority.
const hcSteps=['hcPre','mixer','hcPost'].map((type,k)=>({
  type,title:['Read four streams','Follow a crossing','Write the update'][k],
  go(){
    pause()
    const t=tour.hc
    if(t.at!==at)seek(t.at,false)
    if(view!==1||micro||layer!==t.layer)setLayer(t.layer,true)
    const {read,from,to}=t
    inspectPoint(type,[read,from*4+to,to][k],k===0?{}:{from,to})
  },
  facts(){
    const {read,from,to}=tour.hc,s=slice(),i=k===0?read:to
    const r='S'+(from+1),c='S'+(to+1),other=i===2?0:2
    if(type==='mixer'){
      const band=scopeState?.meta.band
      if(band){
        txt('#tourBody',band==='row'?'Pick a destination in the highlighted row. Each cell scales one source for a different destination.':'Pick a source in the highlighted column. Each cell scales one input for this destination.')
        return [band==='row'?'Source':'Destination',band==='row'?r:c,'Next','Pick a cell']
      }
      const j=from===to?(to+1)%4:to
      txt('#tourBody','The mixer sends part of '+r+' into '+c+'. Read down column '+(to+1)+' to see all four inputs to '+c+'.')
      return [r+' into '+c,coefficient(s.mixer?.[from*4+to]),'S'+(j+1)+' into '+c,coefficient(s.mixer?.[j*4+to])]
    }
    txt('#tourBody',k===0?'After attention, four streams form one input to the feed-forward network. A thicker line means a larger read weight.':
      'Add the scaled feed-forward update to the mixed residual in column '+(to+1)+'. A scale above one amplifies the update.')
    const label=n=>'S'+(n+1)+(k===0?' weight':' scale')
    return [label(i),coefficient(s[type]?.[i]),label(other),coefficient(s[type]?.[other])]
  }
}))
function syncHCTour(ss){
  if(!tour||!hcSteps.includes(stops()[tour.i]))return
  const t=tour.hc,[a,b]=hcAxes(ss),target=hcSteps.findIndex(s=>s.type===ss.type)+1
  if(!target)return
  if(target===1){
    t.from=ss.i
    t.read=ss.i
  }else{
    if(a!=null)t.from=a
    if(b!=null)t.to=b
  }
  t.at=at;t.layer=layer
  const moved=target!==tour.i
  tour.i=target
  renderTourCard(moved)
}
const deepTourStops=[
  {title:'DeepSeek-V4.1-Flash',go(){setLayer(14);changeView(0);destYaw+=.1;destTilt+=.03},
    body:'Each token crosses 40 layers in four residual streams. Pink layers use a sparse index. Green paths show the experts each layer chose.',facts:overviewFacts},
  {title:'Engram memory',go(){
      // Land on the spotlight step and bank where the Engram gate opens widest, so the rest of the guide keeps full tensors.
      let top=null
      const spots=(source.spotlightSteps??[]).filter(k=>rows[k]),pool=spots.length?spots:rows.map((_,k)=>k)
      for(const k of pool)for(const l of arch().engram){const g=rows[k].slices?.[l]?.engram?.gate;if(finite(g)&&(!top||g>top.g))top={k,l,g}}
      if(top&&top.k!==at)seek(top.k,false)
      const banks=arch().engram,r=selected(),l=top?top.l:banks.slice().sort((a,b)=>(r.slices?.[b]?.engram?.gate??0)-(r.slices?.[a]?.engram?.gate??0))[0]
      setLayer(l,true);openEngram(l)
    },
    body:'Short token sequences select rows in host RAM. The gate controls how much of that memory enters the next layer.',facts:engramFacts},
  {title:'Shared KV cache',go(){
      dismissScope()
      const l=arch().indexLayers.filter(i=>!source.layers[i].startsWith('KVS')).find(i=>selected().slices?.[i]?.attn)??arch().indexLayers.find(i=>selected().slices?.[i]?.attn)??24
      setLayer(l);dive('state');destYaw+=.08
    },
    body:'Four layers write keys and values. The indexer picks up to 512 groups to read. Pink beams show the attention weights.',facts:attentionFacts},
  {title:'384 experts, 6 chosen',go(){setLayer(14);dive('router')},
    body:'A bias helps pick six experts. Their output weights use the unbiased scores. A shared expert runs every time.',facts:routerFacts},
  {title:'Inside an MXFP4 expert',go(){
      let l=tourTile()
      if(l<0){const k=tourStep();if(k!==at)seek(k,false);l=tourTile()}
      if(l<0){dive('expert',0);return}
      setLayer(l);dive('expert',0)
      clearTimeout(tourTimer)
      if(!playing)tourTimer=setTimeout(()=>{
        if(!tour||stops()[tour.i]!==tourStops[4]&&stops()[tour.i]!==deepTourStops[4]||playing)return
        const t=tileFor('gate',route()[0])
        if(!t)return
        const f=tileField('gate',t),k=best(f)
        inspectPoint('gate',(t.row0+Math.floor(k/t.cols))*arch().H+t.col0+k%t.cols)
        renderTourCard()
      },reduced?0:900)
    },
    body:'Each of 2,304 gates takes a weighted sum of inputs. Groups of 32 four-bit weights share a scale.',facts:weightFacts},
  tourStops[5]
]
const fullDeepTour=[deepTourStops[0],...hcSteps,...deepTourStops.slice(1)]
const stops=()=>!ds()?tourStops:hcTap()?fullDeepTour:deepTourStops
async function startTour(){
  if(tour||!rich3d()&&!traceSlots.includes('microscope'))return
  const origin={at,view,layer,micro,rank,scope:scopeState,stack:scopeStack,yaw,tilt,panX,panY,zoom,head,pose}
  if(scopeState)dismissScope()
  if(flight)leaveFlight()
  if(!tourHas()&&traceSlots.includes('microscope')&&activePreset!=='microscope')await window.__loadPreset('microscope',true)
  if(!rich3d())return
  const wasPlaying=playing
  // The three HC stops can follow the visitor's token. Wait until the Engram
  // stop to move to a spotlight sample with the additional tensors.
  if(ds()&&hcTap())pause()
  else{
    const k=tourStep()
    if(k!==at)seek(k,false)
  }
  tour={i:-1,wasPlaying,origin,hc:{at,layer:9,read:1,from:1,to:2}}
  document.body.classList.add('touring')
  const card=$('#tour')
  card.hidden=false
  html('#tourDots',stops().map((s,i)=>'<button data-i="'+i+'" aria-label="'+esc(s.title)+'"></button>').join(''))
  goStop(0)
}
function goStop(i){
  if(!tour)return
  clearTimeout(tourTimer)
  if(compare)endCompare()
  tour.i=i
  stops()[i].go()
  frameTargets(false)
  renderTourCard(true)
  $('#tourNext').focus({preventScroll:true})
}
function renderTourCard(fresh=false){
  if(!tour)return
  const i=tour.i,steps=stops(),s=steps[i],card=$('#tour')
  if(fresh){
    txt('#tourStep','Guide · '+(i+1)+' / '+steps.length)
    txt('#tourTitle',s.title)
    if(s.body)txt('#tourBody',s.body)
    $('#tourBack').hidden=i===0
    txt('#tourNext',i===steps.length-1?'Done':'Next')
    all('#tourDots button').forEach((d,k)=>d.setAttribute('aria-current',k===i))
    card.dataset.stop=i
    if(!reduced){card.classList.remove('swap');void card.offsetWidth;card.classList.add('swap')}
  }
  $('#tourNext').disabled=s.type==='mixer'&&!!scopeState?.meta.band
  const values=s.facts()
  all('#tourFacts > *').forEach((el,k)=>{
    const text=String(values[k])
    if(el.textContent!==text){el.textContent=text;el.title=text}
  })
  const token=$('#tourToken')
  token.textContent='L'+pad(layer+1)+'  '+tokenLabel(selected())
  token.title=token.textContent
  tour.row=selected();tour.layer=layer;tour.head=head;tour.other=compare?.b;tour.playing=playing
}

// In a narrow inspector the lesson belongs between the diagram and its full readout.
// Use one card and one set of controls, even when a delayed weight tile opens.
function placeTour(){
  const card=$('#tour'),inline=tour&&scopeState&&innerWidth<=940
  const parent=inline?$('#field'):document.body
  if(card.parentNode===parent)return
  const focused=card.contains(document.activeElement)?document.activeElement:null
  parent.insertBefore(card,inline?$('#readout'):null)
  focused?.focus({preventScroll:true})
}
function closeTourCard(){
  clearTimeout(tourTimer)
  tour=null
  document.body.classList.remove('touring')
  $('#tour').hidden=true
  placeTour()
}
function endTour(){
  if(!tour)return
  const {origin:o,wasPlaying}=tour
  closeTourCard()
  dismissScope();endCompare();seek(o.at,false);setLayer(o.layer)
  if(o.micro)dive(o.micro,o.rank)
  else changeView(o.view)
  destYaw=o.yaw;destTilt=o.tilt;toX=o.panX;toY=o.panY;destZoom=o.zoom;head=o.head;pose=o.pose
  if(o.scope){scopeState=o.scope;scopeStack=o.stack;$('#scope').hidden=false;gl.inert=true;stage.classList.add('studying')}
  frameTargets(false);dirty()
  pause(!wasPlaying)
}
function tourControls(){
  $('#tourNext').onclick=()=>{if(!tour)return;tour.i<stops().length-1?goStop(tour.i+1):endTour()}
  $('#tourBack').onclick=()=>{if(tour&&tour.i>0)goStop(tour.i-1)}
  $('#tourSkip').onclick=()=>{closeTourCard();dirty();(scopeState?$('#map'):gl).focus({preventScroll:true})}
  $('#tourDots').onclick=e=>{const d=e.target.closest('[data-i]');if(d&&tour)goStop(+d.dataset.i)}
}
