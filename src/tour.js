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
const quote=s=>'“'+showText(s??'').trim()+'”'
const tourStops=[
  {title:'The 40-layer hybrid machine',go(){setLayer(17);changeView(0);destYaw+=.1;destTilt+=.03},
    body(){const r=selected();return 'Every token flows left to right through 40 layers. Thirty Gated DeltaNet layers keep a fixed-size recurrent memory, and ten sparse-attention layers, drawn in pink, look back at exact earlier tokens. The green fibers are the eight experts '+(writes()?'each layer really used to write '+quote(r.text):quote(r.text)+' really used at each layer')+'.'}},
  {title:'256 experts, 8 chosen',go(){setLayer(17);dive('router')},
    body(){
      const s=slice(),v=s.logits
      if(!v)return 'At every layer a router scores all 256 experts and only the top 8 open. This trace records the eight winning shares, so the excluded scores are drawn as a schematic profile.'
      const c=cutoff(),o=c.order
      return 'At L18'+(writes()?', while writing '+quote(selected().text)+', the router scored all 256 experts.':' the router scored all 256 experts for '+quote(selected().text)+'.')+' Only the top 8 open. The winner, E'+pad(o[0],3)+', scored '+v[o[0]].toFixed(2)+'. The runner-up at #9, E'+pad(o[8],3)+(c.tied?', tied #8 at Q8 resolution; the engine’s FP32 logits left it out.':', missed the cutoff by '+c.gap.toFixed(3)+'.')
    }},
  {title:'Inside recurrent memory',go(){setLayer(17);dive('state');destYaw-=.06},
    body(){
      const a=statePlane(),al=gate('alpha'),be=gate('beta')
      return (a.measured?'This surface is one head’s '+(a.block?'state, averaged into 32 × 32 blocks,':'full 128 × 128 state')+' after reading '+quote(readText()??selected().text)+'.':'Without a recorded state this surface is a labelled worked example.')+
        (finite(al)?' Decay α = '+al.toFixed(2)+' keeps most of the past; write β = '+fmt(be)+' scales the new key–value correction.':' Decay keeps most of the past; the write gate scales each correction.')+' The memory never grows, whatever the context length.'
    }},
  {title:'Global attention looking back',go(){
      const l=source.layers.findIndex((k,i)=>k==='QSA'&&i>=19&&selected().slices?.[i]?.attn)
      setLayer(l<0?19:l);changeView(1);destYaw+=.08
    },
    body(){
      const t=beamTargets(layer)
      if(!t)return 'Every fourth layer attends exactly to earlier tokens. This trace has no recorded attention, so no beams are drawn.'
      const a=t.attn[0]
      return 'Every fourth layer reads exact earlier tokens instead of a summary. The pink beams over the token strip are this token’s real attention at L'+pad(layer+1)+': '+(a.w*100).toFixed(1)+'% goes to '+quote(t.label(a.pos))+'. Hover any beam for its weight.'
    }},
  {title:'Single neuron to FP8 weight',go(){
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
    body(){
      let t=tileFor('gate',route()[0]),iv=slice().inputVec
      if(!t){
        const r0=rows[tourStep()],s0=r0&&dense(r0.slices?.[layer])
        t=s0?.tiles?.find(x=>x.matrix==='gate'&&x.expert===r0.routes[layer]?.[0])
        iv=s0?.inputVec
      }
      if(!t)return 'An expert turns 2,048 inputs into 512 SwiGLU channels. Each gate channel is a dot product of the input with one weight row. This trace carries no weight tile, so the matrix view stays a labelled example.'
      const f=tileField('gate',t),k=scopeState?.type==='gate'&&scopeState.tileKey?scopeState.i:best(f),R=t.row0+Math.floor(k/t.cols),C=t.col0+k%t.cols,x=iv?.[C]
      return 'E'+pad(t.expert,3)+' turns 2,048 inputs into 512 SwiGLU channels. Gate channel '+R+' is a dot product of the input with one FP8 weight row. One real term: x['+C+'] '+fmt(x,4)+' × W['+R+', '+C+'] '+f.get(k).toFixed(4)+' = '+(f.term(k)??0).toFixed(5)+'. Click W_gate to inspect every cell.'
    }},
  {title:'Compare tokens, follow experts',go(){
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
    body(){
      if(!compare)return 'Press C to compare two tokens, or follow any expert to read every token it handled.'
      const d=divergence(selected(),compare.b),s=sharpest(d)
      return 'Green is '+quote(selected().text)+', pink is '+quote(compare.b.text)+' and ivory marks the experts both used. '+(s?'Their routes split hardest at L'+pad(s.l+1)+'. ':'')+'Press C to compare any two tokens, Shift-click the strip to pick one, or Follow an expert to read every token it handled.'
    }}
]
// DeepSeek-V4.1-Flash · six stops: backbone, Engram, shared KV + indexer, 384/6 router, MXFP4 tile, compare.
const deepTourStops=[
  {title:'DeepSeek-V4.1-Flash, end to end',go(){setLayer(14);changeView(0);destYaw+=.1;destTilt+=.03},
    body(){const r=selected(),{kv,engram}=arch();return 'Every token flows through 40 layers while four Hyper-Connection streams run underneath, blended at each layer by a Sinkhorn mixer. Only four layers write keys and values, the pink plates at '+kv.map(l=>'L'+pad(l+1)).join(', ')+'. Every other layer reads that shared cache through a 128-token window or the sparse indexer rings. Two Engram banks wait in host RAM below '+engram.map(l=>'L'+pad(l+1)).join(' and ')+'. The green fibers are the six experts each layer '+(writes()?'used to write '+quote(r.text)+'.':'chose for '+quote(r.text)+'.')}},
  {title:'Engram: knowledge in host RAM',go(){
      // Land on the spotlight step and bank where the Engram gate opens widest, so the rest of the guide keeps full tensors.
      let top=null
      const spots=(source.spotlightSteps??[]).filter(k=>rows[k]),pool=spots.length?spots:rows.map((_,k)=>k)
      for(const k of pool)for(const l of arch().engram){const g=rows[k].slices?.[l]?.engram?.gate;if(finite(g)&&(!top||g>top.g))top={k,l,g}}
      if(top&&top.k!==at)seek(top.k,false)
      const banks=arch().engram,r=selected(),l=top?top.l:banks.slice().sort((a,b)=>(r.slices?.[b]?.engram?.gate??0)-(r.slices?.[a]?.engram?.gate??0))[0]
      setLayer(l);changeView(1);openEngram(l)
    },
    body(){
      const e=slice().engram
      if(!e)return 'Engram hashes the latest 2-, 3- and 4-grams into a 384M-row table in host RAM. This step recorded no lookup.'
      const g=e.ngrams.slice().sort((a,b)=>(b.norm??0)-(a.norm??0))[0]
      // Compare with the fully recorded step where this bank's gate is narrowest, typically a punctuation boundary.
      let lo=null
      for(const k of source.spotlightSteps??[]){const v=rows[k]?.slices?.[layer]?.engram?.gate;if(finite(v)&&(!lo||v<lo.g))lo={k,g:v}}
      const bi=lo&&rows[lo.k].slices[layer].engram.ngrams?.find(n=>n.n===2)?.text
      const spike=lo&&bi&&lo.k!==at&&lo.g>0&&e.gate/lo.g>=2?' That is '+(e.gate/lo.g).toFixed(1)+'× its gate on the 2-gram '+quote(bi)+' at step '+(lo.k+1)+'.':''
      return 'At L'+pad(layer+1)+' the tokens before '+quote(selected().text)+' hash into '+e.ngrams.length+' n-grams. '+(g?quote(g.text)+' lands on row '+(Number.isSafeInteger(g.hash)?g.hash.toLocaleString('en-US'):'—')+' of 384M. ':'')+'Eight heads read the fetched rows and the gate lets '+(e.gate*100).toFixed(1)+'% join the residual.'+spike+' '+ENGRAM_LINE
    }},
  {title:'Four KV sources, sparse reads',go(){
      dismissScope()
      const l=arch().indexLayers.filter(i=>!source.layers[i].startsWith('KVS')).find(i=>selected().slices?.[i]?.attn)??arch().indexLayers.find(i=>selected().slices?.[i]?.attn)??24
      setLayer(l);changeView(1);destYaw+=.08
    },
    body(){
      const t=beamTargets(layer),src=arch().kv.filter(x=>x<=layer).at(-1)
      if(!t)return 'Only four layers write keys and values; the rest read that shared cache. This trace has no recorded attention here, so no beams are drawn.'
      const a=t.attn[0]
      return 'Only four layers write keys and values. L'+pad(layer+1)+' reads the cache written at L'+pad((src??layer)+1)+' through its sparse indexer, which keeps the best 512 groups out of up to a million tokens. The pink beams over the token strip are this token’s real reads: '+(a.w*100).toFixed(1)+'% goes to '+quote(t.label(a.pos))+'. Hover any beam for its weight.'
    }},
  {title:'384 experts, 6 chosen',go(){setLayer(14);dive('router')},
    body(){
      const s=slice(),v=s.logits
      if(!v)return 'At every layer a router scores all 384 experts and only the top 6 open. This step records only the winning shares, so the excluded scores are drawn as a schematic profile.'
      const c=cutoff(),o=c.order
      return 'At L'+pad(layer+1)+' the router scored all 384 experts for '+quote(selected().text)+' with sqrtsoftplus plus a noaux_tc bias, opening only the top 6; recorded shares renormalize the unbiased affinities × 1.5 beside an always-on shared expert. The winner, E'+pad(o[0],3)+', scored '+v[o[0]].toFixed(2)+'. The runner-up at #7, E'+pad(o[6],3)+(c.tied?', tied #6 at Q8 resolution.':', missed by '+c.gap.toFixed(3)+'.')
    }},
  {title:'One channel to an MXFP4 weight',go(){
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
    body(){
      let t=tileFor('gate',route()[0]),iv=slice().inputVec
      if(!t){
        const r0=rows[tourStep()],s0=r0&&dense(r0.slices?.[layer])
        t=s0?.tiles?.find(x=>x.matrix==='gate'&&x.expert===r0.routes[layer]?.[0])
        iv=s0?.inputVec
      }
      if(!t)return 'An expert turns 5,120 inputs into 2,304 SwiGLU channels. Each gate channel is a dot product of the input with one MXFP4 weight row. This step carries no weight tile, so the matrix view stays a labelled example.'
      const f=tileField('gate',t),k=scopeState?.type==='gate'&&scopeState.tileKey?scopeState.i:best(f),R=t.row0+Math.floor(k/t.cols),C=t.col0+k%t.cols,x=iv?.[C]
      return 'E'+pad(t.expert,3)+' turns 5,120 inputs into 2,304 SwiGLU channels. Gate channel '+R+' is a dot product of the input with one MXFP4 weight row, four bits per weight with a shared scale per 32. One real term: x['+C+'] '+fmt(x,4)+' × W['+R+', '+C+'] '+f.get(k).toFixed(4)+' = '+(f.term(k)??0).toFixed(5)+'. Click W_gate to inspect every cell.'
    }},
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
function renderTourCard(fresh){
  if(!tour)return
  const i=tour.i,all_=stops(),s=all_[i],card=$('#tour')
  txt('#tourStep','Guide · '+(i+1)+' / '+all_.length)
  txt('#tourTitle',s.title)
  // Bodies read live state, so they are evaluated after the stop has moved the scene.
  html('#tourBody',rich(s.body()))
  txt('#tourNext',i===all_.length-1?'Done':'Next')
  all('#tourDots i').forEach((d,k)=>d.setAttribute('aria-current',k===i))
  card.dataset.stop=i
  if(fresh&&!reduced){card.classList.remove('swap');void card.offsetWidth;card.classList.add('swap')}
}
function endTour(){
  if(!tour)return
  clearTimeout(tourTimer)
  tour=null
  document.body.classList.remove('touring')
  $('#tour').hidden=true
  dismissScope();endCompare();changeView(0);aim()
  frameTargets(false)
}
function tourControls(){
  $('#tourNext').onclick=()=>{if(!tour)return;tour.i<stops().length-1?goStop(tour.i+1):endTour()}
  $('#tourSkip').onclick=endTour
  $('#tourDots').onclick=e=>{const d=e.target.closest('[data-i]');if(d&&tour)goStop(+d.dataset.i)}
}
