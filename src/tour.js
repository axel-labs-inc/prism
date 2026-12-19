// Prism v5 · six-stop guided discovery over the live scene. Camera glides come from the scene's own easing.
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
      setLayer(l<0?19:l);changeView(1);destYaw+=.08
    },
    body:'The pink beams connect this token to earlier ones. The strongest beam shows where attention put the most weight.',facts:attentionFacts},
  {title:'Inside an FP8 expert',go(){
      let l=tourTile()
      if(l<0){const k=tourStep();if(k!==at)seek(k,false);l=tourTile()}
      if(l<0){dive('expert',0);return}
      setLayer(l);dive('expert',0)
      clearTimeout(tourTimer)
      if(!playing)tourTimer=setTimeout(()=>{
        if(tour?.i!==4||playing)return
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
// DeepSeek-V4.1-Flash · six stops: backbone, Engram, shared KV + indexer, 384/6 router, MXFP4 tile, compare.
const deepTourStops=[
  {title:'DeepSeek-V4.1-Flash',go(){setLayer(14);changeView(0);destYaw+=.1;destTilt+=.03},
    body:'Four streams cross 40 layers. Pink layers use a sparse index. Green paths show the six experts each layer chose.',facts:overviewFacts},
  {title:'Engram memory',go(){
      // Land on the spotlight step and bank where the Engram gate opens widest, so the rest of the guide keeps full tensors.
      let top=null
      const spots=(source.spotlightSteps??[]).filter(k=>rows[k]),pool=spots.length?spots:rows.map((_,k)=>k)
      for(const k of pool)for(const l of arch().engram){const g=rows[k].slices?.[l]?.engram?.gate;if(finite(g)&&(!top||g>top.g))top={k,l,g}}
      if(top&&top.k!==at)seek(top.k,false)
      const banks=arch().engram,r=selected(),l=top?top.l:banks.slice().sort((a,b)=>(r.slices?.[b]?.engram?.gate??0)-(r.slices?.[a]?.engram?.gate??0))[0]
      setLayer(l);changeView(1);openEngram(l)
    },
    body:'Short token sequences select rows in host RAM. The gate controls how much of that memory enters the next layer.',facts:engramFacts},
  {title:'Shared KV cache',go(){
      dismissScope()
      const l=arch().indexLayers.filter(i=>!source.layers[i].startsWith('KVS')).find(i=>selected().slices?.[i]?.attn)??arch().indexLayers.find(i=>selected().slices?.[i]?.attn)??24
      setLayer(l);changeView(1);destYaw+=.08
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
        if(tour?.i!==4||playing)return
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
const stops=()=>ds()?deepTourStops:tourStops
async function startTour(){
  if(tour||!rich3d()&&!traceSlots.includes('microscope'))return
  if(scopeState)dismissScope()
  if(flight)leaveFlight()
  if(!tourHas()&&traceSlots.includes('microscope')&&activePreset!=='microscope')await window.__loadPreset('microscope',true)
  if(!rich3d())return
  const wasPlaying=playing
  const k=tourStep()
  if(k!==at)seek(k,false)
  tour={i:-1,wasPlaying}
  document.body.classList.add('touring')
  const card=$('#tour')
  card.hidden=false
  html('#tourDots',stops().map((_,i)=>'<i data-i="'+i+'"></i>').join(''))
  goStop(0)
  $('#tourNext').focus({preventScroll:true})
}
function goStop(i){
  if(!tour)return
  tour.i=i
  stops()[i].go()
  frameTargets(false)
  renderTourCard(true)
}
function renderTourCard(fresh=false){
  if(!tour)return
  const i=tour.i,steps=stops(),s=steps[i],card=$('#tour')
  if(fresh){
    txt('#tourStep','Guide · '+(i+1)+' / '+steps.length)
    txt('#tourTitle',s.title)
    txt('#tourBody',s.body)
    txt('#tourNext',i===steps.length-1?'Done':'Next')
    all('#tourDots i').forEach((d,k)=>d.setAttribute('aria-current',k===i))
    card.dataset.stop=i
    if(!reduced){card.classList.remove('swap');void card.offsetWidth;card.classList.add('swap')}
  }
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

function closeTourCard(){
  clearTimeout(tourTimer)
  tour=null
  document.body.classList.remove('touring')
  $('#tour').hidden=true
}
function endTour(){
  if(!tour)return
  closeTourCard()
  dismissScope();endCompare();changeView(0);aim()
  frameTargets(false)
}
function tourControls(){
  $('#tourNext').onclick=()=>{if(!tour)return;tour.i<stops().length-1?goStop(tour.i+1):endTour()}
  $('#tourSkip').onclick=endTour
  $('#tourDots').onclick=e=>{const d=e.target.closest('[data-i]');if(d&&tour)goStop(+d.dataset.i)}
}
