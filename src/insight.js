// Prism v5 · insight lenses: provenance, token compare, expert biography, QSA attention beams, logit lens,
// all-E router logits and real FP8/MXFP4 weight tiles. v1.2 adds DeepSeek's Engram microscope and the Sinkhorn mixer.
// Every number is read from the trace; absent tensors stay absent.
let compare=null,promptOn=true,bioCache=null,bioPlay=null,beamKey='',ribbonGlide=null
const INK='#0a0a0a',IVORY='#f3f0ea',BODY='#e4e0d8',SOFT='#d6d1c7',GREEN='#9fd27a',PINK='#f2a6c8'

// Provenance. A recording only earns REAL GPU when its origin was a live engine; fixtures and simulators say so.
const realGPU=()=>!simulation()&&(source.originTruth==='LIVE ENGINE'||source.truth==='LIVE ENGINE')
function provenance(present,noun='tensor'){return !present?'Worked example':simulation()?'Simulated '+noun:realGPU()?'Real GPU '+noun:'Recorded '+noun}
const provKind=s=>/^Real/.test(s)?'real':/^(Worked|Schematic|Shape|Budget|Architecture|Unreported|No )/.test(s)?'example':'recorded'
const provBadge=s=>'<span class="prov" data-kind="'+provKind(s)+'">'+esc(s)+'</span>'
const promptLen=()=>source.promptTokens?.length??0
// v1.1 traces follow the engine: a step reads the previous token (the last prompt token for step 1) and writes its own.
// Routes, state and attention belong to that read; probs and the logit lens are the odds it wrote this token from.
function writes(){return !!source?.promptTokens}
function readText(r=selected()){
  if(!writes())return r?.text
  const i=rows.indexOf(r),prev=i>0?rows[i-1]:rows.find(x=>x.seq===r?.seq-1)
  return prev?prev.text:r?.seq===1||i===0?source.promptTokens.at(-1):undefined
}
const posOf=(r,i)=>promptLen()+(sourceKind==='file'?i:r.seq-1)
const tokenLabel=r=>showText(r?.text??'#'+r?.token)
function tileFor(type,owner,s=slice()){return s.tiles?.find(t=>t.matrix===type&&(type==='router'||t.expert===owner))}

// ---------- Router cutoff, honest at Q8 resolution ----------
// Logits travel as Q8, so #8 and #9 can decode to one value even though the engine's FP32 logits ranked them.
// The recorded route breaks such ties, and a gap smaller than one quantum is reported as a tie, never as 0.000.
function cutoff(r=selected(),l=layer){
  const v=dense(r?.slices?.[l]).logits;if(!v)return null
  const raw=r.slices[l].logits,step=isQ8(raw)?Math.abs(raw.scale):0,inR=new Set(r.routes?.[l]??[])
  const order=many(v.length,i=>i).sort((a,b)=>v[b]-v[a]||(inR.has(b)-inR.has(a))||a-b)
  const K=source.topK,hasNext=K<v.length,gap=hasNext?v[order[K-1]]-v[order[K]]:0
  return {v,order,gap,step,tied:hasNext&&step>0&&gap<step/2}
}
const gapText=c=>c.tied?'tie at Q8 (step '+c.step.toFixed(3)+')':c.gap.toFixed(3)

// ---------- Token compare · A is the selection, B stays pinned ----------
function divergence(a,b){
  return source.layers.map((_,l)=>{
    const ra=a.routes[l],rb=b.routes[l]
    if(!ra||!rb)return null
    const shared=ra.filter(e=>rb.includes(e)),union=[...new Set([...ra,...rb])]
    const wa=a.weights?.[l],wb=b.weights?.[l]
    let delta
    if(wa&&wb){
      const sa=wa.reduce((s,x)=>s+x,0)||1,sb=wb.reduce((s,x)=>s+x,0)||1
      delta=union.reduce((s,e)=>s+Math.abs((wa[ra.indexOf(e)]??0)/sa-(wb[rb.indexOf(e)]??0)/sb),0)/2
    }
    return {l,shared,jaccard:shared.length/union.length,delta}
  })
}
function sharpest(d){
  let best=null
  for(const x of d)if(x&&(!best||x.jaccard<best.jaccard-1e-9||Math.abs(x.jaccard-best.jaccard)<1e-9&&(x.delta??0)>(best.delta??0)+1e-9))best=x
  return best
}
function compareWith(row){
  if(!row||!rich3d()||!rows.length)return
  if(flight)leaveFlight()
  if(row===selected()){const i=rows.indexOf(row);row=rows[i>0?i-1:i+1];if(!row)return}
  compare={b:row}
  syncCompare()
  inspectPoint('compare',layer)
  dirty()
}
function toggleCompare(){
  if(compare){endCompare();return}
  compareWith(rows[at>0?at-1:at+1])
}
function endCompare(){
  if(!compare)return
  compare=null
  if(scopeState?.type==='compare')dismissScope()
  syncCompare();dirty()
}
function syncCompare(){
  const b=$('#compare')
  if(b){b.setAttribute('aria-pressed',!!compare);b.hidden=!rich3d()}
}

// ---------- Expert biography · every token one expert handled ----------
function biography(l,e){
  const key=[rows.length,rows[0]?.seq,l,e].join('/')
  if(bioCache?.key===key)return bioCache
  const hits=[],partners=new Map()
  let n=0
  rows.forEach((r,i)=>{
    const ids=r.routes[l]
    if(!ids)return
    n++
    const j=ids.indexOf(e)
    if(j<0)return
    hits.push({r,i,j,w:r.weights?.[l]?.[j]})
    for(const x of ids)if(x!==e)partners.set(x,(partners.get(x)??0)+1)
  })
  hits.sort((a,b)=>(b.w??0)-(a.w??0)||a.i-b.i)
  const ws=hits.map(h=>h.w).filter(finite)
  return bioCache={key,l,e,n,hits,mean:ws.length?ws.reduce((a,b)=>a+b)/ws.length:undefined,
    partners:[...partners].sort((a,b)=>b[1]-a[1]||a[0]-b[0]).slice(0,6)}
}
function openBio(l,e,nested=!!scopeState){
  if(!(e>=0))return
  if(l!==layer)markLayer(l)
  bioPlay=null
  inspectPoint('bio',0,{l,e},nested)
}
function bioTick(ms){
  if(!bioPlay)return
  if(scopeState?.type!=='bio'){bioPlay=null;return}
  if(ms-bioPlay.t>(reduced?1400:720)){bioPlay.t=ms;bioStep()}
}
function bioStep(){
  // Paced replay through every activation, in time order.
  if(!bioPlay||scopeState?.type!=='bio')return bioPlay=null
  const b=biography(scopeState.meta.l,scopeState.meta.e),order=b.hits.map((h,k)=>[h.i,k]).sort((x,y)=>x[0]-y[0])
  if(!order.length)return bioPlay=null
  const next=order.find(([i])=>i>at)??order[0]
  scopeState.i=next[1];seek(next[0])
}

// ---------- QSA attention beams over the token tape ----------
function beamLayer(){
  if(flight||view>1||scopeState||!rows.length||film)return -1
  // Beams follow the selected layer only: a hover sweep across the stack never pops the beam bar or moves the tape.
  const l=layer
  return attnLayer(l)&&selected()?.slices?.[l]?.attn?.length?l:-1
}
function tapeItems(){
  const l=beamLayer()
  if(l<0){
    const start=cap(at-17,0,Math.max(0,rows.length-36))
    return {l,list:rows.slice(start,start+36).map((r,k)=>({r,i:start+k}))}
  }
  const P=promptLen(),list=[]
  if(promptOn)for(let p=0;p<P;p++)list.push({p,text:source.promptTokens[p]})
  for(let i=Math.max(0,at-40);i<Math.min(rows.length,at+4);i++)list.push({r:rows[i],i,p:posOf(rows[i],i)})
  return {l,list}
}
function beamTargets(l=beamLayer()){
  const r=selected(),attn=r?.slices?.[l]?.attn
  if(!attn)return null
  const P=promptLen(),max=Math.max(1e-9,...attn.map(a=>a.w))
  const cur=posOf(r,at)
  return {l,attn,max,cur,read:writes()?cur-1:cur,label:p=>p<P?source.promptTokens[p]:tokenLabel(sourceKind==='file'?rows[p-P]:rows.find(x=>x.seq-1===p-P)),where:p=>p<P?'prompt '+p:'step '+(p-P+1)}
}
const beamWeight=(t,p)=>t?.attn.find(a=>a.pos===p)?.w
function drawBeams(){
  const svg=$('#beams'),bar=$('#beamBar'),t=beamTargets()
  if(document.body.classList.contains('beaming')!==!!t){document.body.classList.toggle('beaming',!!t);frameTargets()}
  // Clear unconditionally: a tape scroll can wipe beamKey just before the layer leaves QSA/IDX, which used to orphan the arches.
  if(!t){if(svg.innerHTML)svg.innerHTML='';beamKey='';bar.hidden=true;hideBeamTip();return}
  const tape=$('.tape'),foot=$('footer').getBoundingClientRect(),tb=tape.getBoundingClientRect(),narrow=innerWidth<941
  const H=narrow?66:96,base=tb.top-foot.top+2
  svg.style.top=(base-H)+'px';svg.style.height=H+'px';bar.style.top=(base-H-26)+'px'
  document.documentElement.style.setProperty('--beamH',(H+34)+'px')
  const cur=tape.querySelector('[aria-current=true]')
  if(!cur){svg.innerHTML='';return}
  const cr=cur.getBoundingClientRect(),cx=cr.left+cr.width/2-foot.left
  let off=0,offN=0,out=''
  const paths=[]
  t.attn.forEach((a,k)=>{
    const el=tape.querySelector('[data-pos="'+a.pos+'"]'),r=el?.getBoundingClientRect()
    const u=Math.sqrt(a.w/t.max),visible=r&&r.right>tb.left+10&&r.left<tb.right-10
    if(!visible){off+=a.w;offN++;return}
    const tx=r.left+r.width/2-foot.left
    let d
    if(a.pos===t.cur)d='M'+(cx-7)+' '+H+' C'+(cx-13)+' '+(H-34)+' '+(cx+13)+' '+(H-34)+' '+(cx+7)+' '+H
    else{const h=Math.min(H-12,14+.3*Math.abs(cx-tx));d='M'+cx+' '+H+' C'+cx+' '+(H-h*1.33)+' '+tx+' '+(H-h*1.33)+' '+tx+' '+H}
    paths.push([u,'<path class="halo" d="'+d+'" stroke-width="'+(3+8*u).toFixed(2)+'" opacity="'+(.05+.16*u).toFixed(3)+'"/><path class="core" d="'+d+'" stroke-width="'+(.7+2.6*u).toFixed(2)+'" opacity="'+(.32+.68*u).toFixed(3)+'"/><circle cx="'+tx+'" cy="'+(H-1)+'" r="'+(1.2+1.8*u).toFixed(2)+'" opacity="'+(.4+.6*u).toFixed(3)+'"/><path class="hit" data-k="'+k+'" d="'+d+'"/>'])
  })
  // Draw faint beams first so the strongest read on top.
  out=paths.sort((a,b)=>a[0]-b[0]).map(p=>p[1]).join('')
  if(offN){
    const lx=tb.left-foot.left+16,h=Math.min(H-12,14+.3*Math.abs(cx-lx))
    out='<path class="core off" d="M'+cx+' '+H+' C'+cx+' '+(H-h*1.33)+' '+lx+' '+(H-h*1.2)+' '+lx+' '+(H-h*.75)+'" stroke-width="1" opacity=".42"/>'+out
  }
  out+='<circle class="origin" cx="'+cx+'" cy="'+(H-1)+'" r="3.2"/>'
  const key=out+offN
  if(key!==beamKey){svg.innerHTML=out;beamKey=key}
  bar.hidden=false
  // Plain words first: what the pink arches are, then the layer kind that draws them.
  const kind=ds()?source.layers[t.l].startsWith('KVS')?'KVS':'IDX':'QSA'
  html('#beamLabel','L'+pad(t.l+1)+' · <span class="long">Attention </span>lookback ('+kind+')')
  // Name the strongest reads so a prompt word far off the tape (often the biggest one) is never just a dashed line.
  const top=t.attn.slice().sort((a,b)=>b.w-a.w).slice(0,3).map(a=>'<b>'+rich(showText(t.label(a.pos)??'#'+a.pos))+'</b> '+(a.w*100).toFixed(1)+'%')
  // Phones keep the strongest target and the count; the runners-up and off-tape share join on wider screens.
  const dot=' &nbsp;·&nbsp; '
  html('#beamNote',top.map((s,i)=>i?'<span class="more">'+dot+s+'</span>':s).join('')+dot+t.attn.length+' targets'+(offN?'<span class="more"> · '+(off*100).toFixed(1)+'% off tape</span>':''))
  $('#promptToggle').hidden=!promptLen()
  $('#promptToggle').setAttribute('aria-pressed',promptOn)
}
function beamTip(k,anchor){
  const t=beamTargets(),a=t?.attn[k]
  if(!a)return hideBeamTip()
  const tip=$('#beamTip'),foot=$('footer').getBoundingClientRect(),r=anchor.getBoundingClientRect()
  tip.innerHTML=('<strong>'+(a.w*100).toFixed(1)+'% attention '+glyph('arrow')+' '+rich(showText(t.label(a.pos)??'#'+a.pos))+'</strong><small>'+esc('L'+pad(t.l+1)+' · '+t.where(a.pos)+(a.pos===t.read?(writes()?' · the token it read':' · itself'):''))+'</small>'+
    '<p>'+(ds()?'The sparse indexer picked this earlier token out of the shared KV cache. Sliding-window layers see only the last 128 tokens, so these beams are how the model reaches far context.':'Sparse attention reads this exact earlier token. Gated DeltaNet layers keep only a compressed running memory, so these beams are how the model recalls something precisely.')+'</p>')
  tip.hidden=false
  // Float above the beam label so the tip never hides the arcs it explains or the Prompt toggle.
  const bar=$('#beamBar').getBoundingClientRect(),x=cap(r.left+r.width/2-foot.left,140,foot.width-140),y=Math.min(r.top,bar.top)-foot.top
  tip.style.left=x+'px';tip.style.top=y+'px';redraw=true
}
function hideBeamTip(){const t=$('#beamTip');if(t&&!t.hidden){t.hidden=true;redraw=true}}
function beamControls(){
  const svg=$('#beams'),tape=$('.tape')
  svg.addEventListener('pointerover',e=>{const p=e.target.closest('.hit');if(p)beamTip(+p.dataset.k,p)})
  svg.addEventListener('pointerout',e=>{if(e.target.closest('.hit'))hideBeamTip()})
  tape.addEventListener('pointerover',e=>{
    const b=e.target.closest('[data-pos]'),t=b&&beamTargets()
    if(!t)return
    const k=t.attn.findIndex(a=>a.pos===+b.dataset.pos)
    if(k>=0)beamTip(k,b)
  })
  tape.addEventListener('pointerleave',hideBeamTip)
  tape.addEventListener('scroll',()=>{beamKey='';drawBeams()},{passive:true})
  $('#promptToggle').onclick=()=>{promptOn=!promptOn;beamKey='';dirty()}
  addEventListener('resize',()=>{beamKey='';drawBeams()})
}

// ---------- Logit lens in the inspector ----------
function lensInspector(r,l){
  const L=r.logitLens,sec=$('#lensSec')
  sec.hidden=!L
  if(!L)return
  const row=L[l],final=r.probs?.[0]?.text??L.at(-1)?.[0]?.text,norms=r.layerNorms
  txt('#lensLayer','L'+pad(l+1)+(norms?' · norm '+fmt(norms[l],1):''))
  html('#lensRows',row?.length?row.slice(0,3).map(p=>'<div class="prob'+(p.text===final?' final':'')+'"><span>'+rich(showText(p.text))+'</span>'+bar(p.p)+'</div>').join(''):'<small>Unreported at this layer</small>')
  const spark=$('#normSpark')
  if(norms){
    const lo=Math.min(...norms),hi=Math.max(...norms),X=i=>1+i*(70/Math.max(1,norms.length-1)),Y=v=>16-(v-lo)/Math.max(1e-9,hi-lo)*14
    $('#normPath').setAttribute('d',norms.map((v,i)=>(i?'L':'M')+X(i).toFixed(1)+' '+Y(v).toFixed(1)).join(' '))
    $('#normDot').setAttribute('cx',X(l));$('#normDot').setAttribute('cy',Y(norms[l]))
  }
  spark.style.visibility=norms?'visible':'hidden'
}

// ---------- Canvas helpers for the custom microscope views ----------
const RET=new Path2D('M12.5 3.25v4a1.5 1.5 0 0 1-1.5 1.5H3.75M6.5 5.75l-3 3 3 3')
function ink(g,s,x,y,o={}){
  g.font=(o.weight??400)+' '+(o.size??11.5)+'px "IBM Plex Mono",ui-monospace,Menlo,monospace'
  g.fillStyle=o.color??IVORY;g.textAlign=o.align??'left';g.textBaseline=o.base??'alphabetic';g.globalAlpha=o.alpha??1
  fitText(g,s,x,y,o.max);g.globalAlpha=1
}
// Fit text by easing its size (never under 9px), then by trimming with an ellipsis. Glyphs are never squeezed.
function fitText(g,s,x,y,max){
  s=String(s)
  if(!(max>0)||g.measureText(s).width<=max){g.fillText(s,x,y);return}
  const font=g.font,size=+(font.match(/([\d.]+)px/)?.[1]??12),fit=Math.max(9,size*max/g.measureText(s).width)
  g.font=font.replace(/[\d.]+px/,fit.toFixed(2)+'px')
  if(g.measureText(s).width>max){while(s.length>1&&g.measureText(s+'…').width>max)s=s.slice(0,-1);s+='…'}
  if(g.measureText(s).width<=max+.5)g.fillText(s,x,y)
  g.font=font
}
// Token text with drawn return glyphs instead of typed arrows.
function tokenInk(g,s,x,y,o={}){
  const size=o.size??12,parts=showText(s??'').split(/(↵|⇥)/)
  g.font=(o.weight??400)+' '+size+'px "IBM Plex Mono",ui-monospace,Menlo,monospace'
  let w=0
  for(const p of parts)w+=p==='↵'||p==='⇥'?size*.95:g.measureText(p).width
  let cx=o.align==='right'?x-w:o.align==='center'?x-w/2:x
  const limit=o.max?x+o.max:Infinity
  for(const p of parts){
    if(cx>limit)break
    if(p==='↵'||p==='⇥'){
      g.save();g.translate(cx,y-size*.78);g.scale(size/16*.9,size/16*.9);g.strokeStyle=o.color??IVORY;g.globalAlpha=o.alpha??1;g.lineWidth=1.6;g.lineCap=g.lineJoin='round';g.stroke(RET);g.restore()
      cx+=size*.95
    }else{ink(g,p,cx,y,{...o,size,align:'left',max:o.max?Math.max(4,limit-cx):undefined});cx+=g.measureText(p).width}
  }
  return w
}
function roundRect(g,x,y,w,h,r){g.beginPath();g.roundRect(x,y,w,h,r);g.fill()}
const hitAt=(hits,x,y)=>hits?.find(h=>x>=h[0]&&x<=h[2]&&y>=h[1]&&y<=h[3])?.[4]

// ---------- Custom fields (scope protocol: draw, hits, profile, activate) ----------
function compareField(){
  const a=selected(),b=compare?.b??a,d=divergence(a,b),sharp=sharpest(d)
  return {custom:true,name:'Twin-stream divergence',desc:'Each column is a layer. Green is token A’s '+numWord(source.topK)+' experts, pink is token B’s, ivory is an expert both used. The band narrows where the routes split.',
    width:source.layers.length,height:1,count:source.layers.length,labels:['Layer'],origin:provenance(true,'routes'),current:'',a,b,d,sharp,
    get:i=>d[i]?.jaccard,draw:drawRibbon,profile:(p,w,h)=>bars(p,w,h,d.map(x=>x?.jaccard),scopeState.i,IVORY),activate:i=>{if(i!==layer)setLayer(i)}}
}
function drawRibbon(g,w,h,f){
  const {a,b,d,sharp}=f,n=d.length,x0=30,x1=w-6,cw=(x1-x0)/n
  const K=source.topK,top=58,ch=Math.max(6,Math.min(17*8/K,(h-200)/(2*K+2.5))),gap=Math.max(26,ch*2.4)
  const yA=top,yMid=top+K*ch+gap/2,yB=top+K*ch+gap,yEnd=yB+K*ch
  const hits=f.hits=[]
  tokenInk(g,'A  '+tokenLabel(a),0,16,{color:GREEN,size:13,weight:500})
  const wa=g.measureText('A  '+tokenLabel(a)).width
  ink(g,'vs',wa+16,16,{color:SOFT,size:11})
  tokenInk(g,'B  '+tokenLabel(b),wa+42,16,{color:PINK,size:13,weight:500})
  const wb=g.measureText('B  '+tokenLabel(b)).width
  if(wa+42+wb+190<w)ink(g,n+' layers  ·  '+K+' + '+K+' experts',w,16,{align:'right',color:SOFT,size:11})
  const wmax=Math.max(1e-9,...[a,b].flatMap(r=>(r.weights??[]).flat().filter(finite)))
  for(let l=0;l<n;l++){
    const x=x0+l*cw,row=d[l]
    for(const [r,y0,c] of [[a,yA,GREEN],[b,yB,PINK]]){
      const ids=r.routes[l],other=(r===a?b:a).routes[l]
      for(let j=0;j<K;j++){
        const e=ids?.[j],w2=r.weights?.[l]?.[j],sh=e!==undefined&&other?.includes(e)
        g.fillStyle=e===undefined?IVORY:sh?IVORY:c
        g.globalAlpha=e===undefined?.05:sh?.94:.16+.74*Math.sqrt((w2??.5*wmax)/wmax)
        roundRect(g,x+1,y0+j*ch+1,cw-2,ch-2,Math.min(3,cw/5))
      }
    }
    g.globalAlpha=1
    hits.push([x,top-6,x+cw,yEnd+18,l])
  }
  // The shared band: thickness follows the Jaccard overlap, layer by layer.
  g.beginPath()
  const half=l=>Math.max(.6,(d[l]?.jaccard??0)*gap*.42)
  for(let l=0;l<n;l++){const x=x0+(l+.5)*cw;l?g.lineTo(x,yMid-half(l)):g.moveTo(x,yMid-half(l))}
  for(let l=n-1;l>=0;l--)g.lineTo(x0+(l+.5)*cw,yMid+half(l))
  g.closePath();g.fillStyle=IVORY;g.globalAlpha=.78;g.fill();g.globalAlpha=1
  ink(g,'A',x0-10,yA+K/2*ch+4,{color:GREEN,align:'right',weight:500});ink(g,'B',x0-10,yB+K/2*ch+4,{color:PINK,align:'right',weight:500})
  ink(g,'BOTH',x0-8,yMid+3.5,{color:IVORY,align:'right',size:8.5})
  // Routing weight delta under the streams.
  const yD=yEnd+30,hD=Math.max(24,Math.min(46,h-yD-40))
  g.strokeStyle='rgba(243,240,234,.14)';g.beginPath();g.moveTo(x0,yD+hD+.5);g.lineTo(x1,yD+hD+.5);g.stroke()
  g.beginPath();let started=false
  for(let l=0;l<n;l++){const v=d[l]?.delta;if(!finite(v)){started=false;continue}const x=x0+(l+.5)*cw,y=yD+hD-v*hD;started?g.lineTo(x,y):g.moveTo(x,y);started=true}
  g.strokeStyle=BODY;g.lineWidth=1.4;g.stroke();g.lineWidth=1
  ink(g,'WEIGHT DELTA',x0,yD-6,{color:SOFT,size:10})
  for(let l=0;l<n;l+=4){
    const ti=Math.min(n-1,l+3),x=x0+(ti+.5)*cw
    ink(g,'L'+pad(ti+1),x,yD+hD+18,{align:'center',size:10,color:attnLayer(ti)?PINK:SOFT})
  }
  if(sharp){
    const x=x0+(sharp.l+.5)*cw
    g.fillStyle=IVORY;g.beginPath();g.moveTo(x-4.5,top-12);g.lineTo(x+4.5,top-12);g.lineTo(x,top-6.5);g.closePath();g.fill()
    ink(g,'SHARPEST DIVERGENCE · L'+pad(sharp.l+1),cap(x,x0+70,w-70),top-17,{align:'center',size:9.5,color:IVORY})
  }
  // Selected column glides when it jumps.
  let sx=x0+scopeState.i*cw
  if(ribbonGlide){
    const u=cap((performance.now()-ribbonGlide.t)/460),k=1-Math.pow(1-u,3)
    sx=x0+mix(ribbonGlide.from,scopeState.i,k)*cw
    if(u<1)requestAnimationFrame(()=>scopeState?.type==='compare'&&renderGrid());else ribbonGlide=null
  }
  g.strokeStyle=IVORY;g.lineWidth=1.5;g.strokeRect(sx+.5,top-3,cw-1,yEnd-top+6);g.lineWidth=1
}
function bioField(){
  const {l,e}=scopeState.meta,b=biography(l,e)
  return {custom:true,name:'Expert biography',desc:(writes()?'Every step that routed through this expert, by the token it wrote, ranked by routing share. Recurring tokens hint at its speciality.':'Every token that routed through this expert, ranked by routing share. Recurring tokens hint at what it specialises in.')+' Expert IDs are local to each layer.',
    width:1,height:Math.max(1,b.hits.length),count:Math.max(1,b.hits.length),labels:['Rank'],origin:provenance(true,'routes'),current:'L'+pad(l+1)+' · '+source.layers[l],b,
    get:k=>b.hits[k]?.w,draw:drawBio,profile:null,activate:k=>{const hit=b.hits[k];if(hit&&hit.i!==at){bioPlay=null;seek(hit.i)}}}
}
function drawBio(g,w,h,f){
  const {b}=f,n=rows.length,hits=f.hits=[],peak=Math.max(1e-9,...b.hits.map(x=>x.w??0))
  ink(g,'L'+pad(b.l+1)+' · E'+pad(b.e,3),0,16,{size:13,weight:500})
  ink(g,b.hits.length+' of '+b.n+' tokens',w,16,{align:'right',color:SOFT,size:11})
  // Barcode: every retained token, lit where this expert fired.
  const bx=0,bw=w,by=46,bh=60,step=bw/Math.max(1,n),fired=new Map(b.hits.map((x,k)=>[x.i,[x,k]]))
  for(let i=0;i<n;i++){
    const x=bx+(i+.5)*step,hit=fired.get(i)
    if(hit){const v=(hit[0].w??peak*.5)/peak;g.fillStyle=hit[1]===scopeState.i?IVORY:GREEN;g.globalAlpha=.35+.65*v;g.fillRect(x-Math.max(.6,step*.32),by+bh*(1-v),Math.max(1.2,step*.64),bh*v)}
    else{g.fillStyle=IVORY;g.globalAlpha=.16;g.fillRect(x-.5,by+bh-1,1,1)}
  }
  g.globalAlpha=1
  const cx=bx+(at+.5)*step
  g.strokeStyle='rgba(243,240,234,.55)';g.setLineDash([2,3]);g.beginPath();g.moveTo(cx,by-6);g.lineTo(cx,by+bh+4);g.stroke();g.setLineDash([])
  ink(g,'RUN',0,by+bh+16,{color:SOFT,size:10});ink(g,'SELECTED TOKEN',cap(cx,50,w-50),by-10,{color:SOFT,size:9.5,align:'center'})
  for(const [i,[x,k]] of fired)hits.push([bx+i*step-2,by-4,bx+(i+1)*step+2,by+bh+4,k])
  // Ranked activations.
  const ly=by+bh+34,partnerH=b.partners.length?58:0,avail=h-ly-partnerH-8,rh=cap(avail/Math.max(1,Math.min(b.hits.length,16)),18,28)
  const vis=Math.max(1,Math.floor(avail/rh)),first=cap(scopeState.i-Math.floor(vis/2),0,Math.max(0,b.hits.length-vis))
  if(!b.hits.length)ink(g,'This expert did not fire at this layer in the retained run.',0,ly+16,{color:SOFT,size:12})
  for(let k=first;k<Math.min(b.hits.length,first+vis);k++){
    const x=b.hits[k],y=ly+(k-first)*rh,sel=k===scopeState.i,cur=x.i===at
    if(sel){g.fillStyle='rgba(238,235,229,.08)';roundRect(g,-6,y-2,w+12,rh-2,8)}
    ink(g,'#'+pad(k+1),0,y+rh*.62,{color:SOFT,size:10.5})
    tokenInk(g,x.r.text??'#'+x.r.token,40,y+rh*.64,{size:12.5,color:cur?GREEN:IVORY,max:w*.34})
    g.font='400 11.5px "IBM Plex Mono",monospace'
    const bx0=w*.46,bw0=Math.min(w*.28,w*.86-g.measureText('00.00%').width-10-bx0),v=(x.w??0)/peak
    g.fillStyle='rgba(238,235,229,.09)';roundRect(g,bx0,y+rh*.42,bw0,3,1.5)
    g.fillStyle=GREEN;roundRect(g,bx0,y+rh*.42,Math.max(2,bw0*v),3,1.5)
    ink(g,percent(x.w),w*.86,y+rh*.64,{align:'right',size:11.5})
    ink(g,'#'+pad(x.r.token,4),w,y+rh*.64,{align:'right',size:10.5,color:SOFT})
    hits.push([-6,y-2,w+6,y+rh-2,k])
  }
  if(b.partners.length){
    const py=h-partnerH+18
    ink(g,'FIRES WITH',0,py,{color:SOFT,size:10})
    let x=0
    const most=b.partners[0][1]
    for(const [id,c] of b.partners){
      const s='E'+pad(id,3)+' '+c+'×'
      g.font='400 11.5px "IBM Plex Mono",monospace'
      const tw=g.measureText(s).width
      if(x+tw>w)break
      ink(g,s,x,py+22,{size:11.5,color:BODY})
      g.fillStyle=GREEN;g.globalAlpha=.75;roundRect(g,x,py+28,Math.max(3,tw*c/most),2,1);g.globalAlpha=1
      x+=tw+22
    }
  }
}
function lensField(){
  const r=selected(),L=r.logitLens
  return {custom:true,name:'Logit lens',desc:'Each row decodes the residual stream after that layer with the final norm and LM head. Early layers guess common tokens. Watch the answer appear, climb and lock in.',
    width:1,height:source.layers.length,count:source.layers.length,labels:['Layer'],origin:provenance(!!L,'logits'),current:'',L,r,
    final:r.probs?.[0]?.text??L?.at(-1)?.[0]?.text,get:l=>L?.[l]?.[0]?.p,draw:drawLens,
    profile:(p,w,h)=>bars(p,w,h,r.layerNorms??[],scopeState.i,BODY),activate:l=>{if(l!==layer)setLayer(l)}}
}
function crystal(L,final){
  // The first layer from which the final answer stays the top prediction.
  if(!L)return -1
  let k=-1
  for(let l=L.length-1;l>=0;l--){if(L[l]?.[0]?.text===final)k=l;else break}
  return k
}
function drawLens(g,w,h,f){
  const {L,r,final}=f,n=source.layers.length,hits=f.hits=[],norms=r.layerNorms,k=crystal(L,final)
  ink(g,'Prediction after each layer',0,14,{size:13,weight:500})
  const fw=tokenInk(g,final??'—',w,14,{align:'right',color:GREEN,size:12.5})
  ink(g,'FINAL',w-fw-10,14,{align:'right',color:SOFT,size:10})
  // On a phone the winning token gets a real column and the probability bar gives up the width.
  const narrow=w<440,top=48,rh=(h-top-6)/n,c1=40,c2=w*(narrow?.37:.25),cb=narrow?c2+46:w*.38,c3=w*.69,c4=w*.85,bw=narrow?c3-cb-14:w*.26
  ink(g,'TOP',c1,top-10,{size:9.5,color:SOFT});ink(g,'P',cb-12,top-10,{size:9.5,color:SOFT,align:'right'});ink(g,'#2',c3,top-10,{size:9.5,color:SOFT});ink(g,'#3',c4,top-10,{size:9.5,color:SOFT})
  for(let l=0;l<n;l++){
    const y=top+l*rh,yb=y+rh*.72,row=L?.[l],sel=l===scopeState.i,size=Math.min(12,rh*.8)
    if(sel){g.fillStyle='rgba(238,235,229,.09)';roundRect(g,-6,y,w+12,rh,6)}
    ink(g,'L'+pad(l+1),0,yb,{size:Math.min(10.5,size),color:attnLayer(l)?PINK:SOFT})
    if(row?.length){
      const [a,b2,c]=row
      tokenInk(g,a.text,c1,yb,{size,color:a.text===final?GREEN:IVORY,max:c2-c1-10,alpha:.55+.45*Math.min(1,a.p*2.5)})
      g.fillStyle='rgba(238,235,229,.08)';g.fillRect(cb,y+rh*.45,bw,2)
      g.fillStyle=a.text===final?GREEN:BODY;g.fillRect(cb,y+rh*.45,Math.max(1,bw*a.p),2)
      ink(g,(a.p*100).toFixed(1)+'%',cb-12,yb,{size:Math.min(10.5,size),color:BODY,align:'right'})
      if(b2)tokenInk(g,b2.text,c3,yb,{size:size*.92,color:b2.text===final?GREEN:SOFT,max:c4-c3-8,alpha:.8})
      if(c)tokenInk(g,c.text,c4,yb,{size:size*.92,color:c.text===final?GREEN:SOFT,max:w-c4,alpha:.6})
    }else ink(g,'—',c1,yb,{size,color:SOFT})
    if(l===k){g.strokeStyle=GREEN;g.globalAlpha=.7;g.setLineDash([3,3]);g.beginPath();g.moveTo(c1,y+.5);g.lineTo(w,y+.5);g.stroke();g.setLineDash([]);g.globalAlpha=1}
    hits.push([-6,y,w+6,y+rh,l])
  }
}
// Relative router belief per expert, peak 1: softmax on Qwen4; on DeepSeek slices[L].logits already holds
// post-sqrtsoftplus + noaux_tc selection scores, so normalize directly without double-applying sqrtsoftplus.
function relBelief(v){
  if(ds()){const a=Array.from(v,x=>Math.max(0,x)),m=Math.max(1e-12,...a);return a.map(x=>x/m)}
  const m=Math.max(...v);return Array.from(v,x=>Math.exp(x-m))
}
function logitField(){
  const s=slice(),c=cutoff(),v=c.v,ids=route(),order=c.order,rankOf=new Map(order.map((e,k)=>[e,k])),{E,K,cols,rows:gr,deep,En}=arch()
  const b=relBelief(v),z=b.reduce((t,x)=>t+x,0)||1
  // The profile is the cumulative belief by rank: how much of the router's belief the top K actually hold.
  let run=0;const mass=order.map(e=>run+=b[e]/z)
  return {custom:true,name:deep?'Router scores':'Router logits',mass,cut:c,desc:deep?'The router scores all '+En+' experts with sqrtsoftplus plus a noaux_tc load-balancing bias. Only the '+numWord(K)+' highest open a switch; recorded shares renormalize the unbiased sqrtsoftplus affinities × 1.5.':'The router scores all '+En+' experts for this token. Only the '+numWord(K)+' highest scores open a switch, so the gap between #'+K+' and #'+(K+1)+' decides who joins.',
    width:cols,height:gr,count:E,labels:['Expert'],origin:provenance(true,'logits'),v,order,rankOf,ids,soft:e=>b[e]/z,
    aff:e=>v[e],topSum:order.slice(0,K).reduce((t,e)=>t+v[e],0),
    get:e=>v[e],draw:drawLogits,profile:(p,w,h)=>{bars(p,w,h,mass,rankOf.get(scopeState.i),SOFT,K);ink(p,deep?'CUMULATIVE SCORE BY RANK':'CUMULATIVE SOFTMAX BY RANK',K*w/Math.max(1,E)+8,9,{size:9,color:SOFT})},activate:e=>{hoverExpert=e;highlight()}}
}
function drawLogits(g,w,h,f){
  const {v,order,rankOf,ids}=f,hits=f.hits=[],lo=v[order.at(-1)],hi=v[order[0]],norm=x=>(x-lo)/Math.max(1e-9,hi-lo)
  const {E,K,cols,rows:gr,En,deep}=arch(),R=Math.min(E,2*K),hasNext=K<E
  ink(g,'L'+pad(layer+1)+' · '+En+' router '+(deep?'scores':'logits'),0,16,{size:13,weight:500})
  ink(g,'Top '+K+' open',w,16,{align:'right',color:GREEN,size:11})
  // The grid keeps the 3D switchboard's shape: 16 × 16 on Qwen4, 16 rows × 24 columns on DeepSeek.
  const S=Math.min(h-176,w*.46),cs=Math.min(S/gr,(w*.5)/cols),GW=cs*cols,top=36
  for(let e=0;e<E;e++){
    const x=(e%cols)*cs,y=top+Math.floor(e/cols)*cs,sel=ids.includes(e),t=norm(v[e])
    g.fillStyle=sel?GREEN:IVORY;g.globalAlpha=sel?.55+.45*t:.04+.5*t*t
    roundRect(g,x+1,y+1,cs-2,cs-2,2)
    if(e===scopeState.i){g.globalAlpha=1;g.strokeStyle=IVORY;g.lineWidth=1.6;g.strokeRect(x+.5,y+.5,cs-1,cs-1);g.lineWidth=1}
    hits.push([x,y,x+cs,y+cs,e])
  }
  g.globalAlpha=1
  // Ranks 1–2K with the cutoff between #K and #K+1.
  // DeepSeek's rank list keeps at least 13 px a row: on a phone it runs below the small grid and the sorted curve moves down.
  const LH=Math.max(S,gr*cs,E>256?(K+1)*13+18:0),RR=Math.min(E,E>256?cap(Math.floor((LH-18)/13),K+1,R):R)
  const rx=GW+28,rw=w-rx,rh=((E>256?LH:S)-(hasNext?18:0))/Math.max(1,RR),label=Math.min(64,rw*.28)
  for(let k=0;k<RR;k++){
    const e=order[k],y=top+k*rh+(hasNext&&k>=K?18:0),win=k<K,t=norm(v[e])
    ink(g,'E'+pad(e,3),rx,y+rh*.7,{size:11,color:e===scopeState.i?IVORY:win?GREEN:BODY,weight:e===scopeState.i?500:400})
    g.fillStyle=win?GREEN:IVORY;g.globalAlpha=win?.85:.34
    roundRect(g,rx+label,y+rh*.32,Math.max(2,(rw-label-58)*t),Math.max(3,rh*.36),2)
    g.globalAlpha=1
    ink(g,v[e].toFixed(3),w,y+rh*.7,{align:'right',size:11,color:BODY})
    hits.push([rx,y,w,y+rh,e])
  }
  if(hasNext){
    const cy=top+K*rh+9,cut=f.cut.tied?'CUTOFF · #'+K+' AND #'+(K+1)+' TIE AT Q8':'CUTOFF · #'+(K+1)+' MISSED BY '+f.cut.gap.toFixed(3)
    g.font='400 9.5px "IBM Plex Mono",monospace'
    const lw=g.measureText(cut).width
    g.strokeStyle=GREEN;g.setLineDash([4,3]);g.beginPath();g.moveTo(rx,cy);g.lineTo(w-lw-10,cy);g.stroke();g.setLineDash([])
    ink(g,cut,w,cy+3.5,{align:'right',size:9.5,color:GREEN})
  }
  // All E, sorted, square-root rank axis like the 3D view.
  const sy=top+(E>256?LH:Math.max(S,gr*cs))+40,sh=Math.max(40,h-sy-26),X=k=>E>1?Math.sqrt(k/(E-1))*(w-2)+1:w/2,bw=E>256?1:1.2
  g.strokeStyle='rgba(243,240,234,.14)';g.beginPath();g.moveTo(0,sy+sh+.5);g.lineTo(w,sy+sh+.5);g.stroke()
  for(let k=0;k<E;k++){
    const e=order[k],t=norm(v[e]),x=X(k)
    g.fillStyle=k<K?GREEN:IVORY;g.globalAlpha=e===scopeState.i?1:k<K?.9:.38
    g.fillRect(x-bw/2,sy+sh*(1-t),bw,sh*t)
    hits.push([x-2,sy,x+2,sy+sh,e])
  }
  g.globalAlpha=1
  if(hasNext){
    const cx=(X(K-1)+X(K))/2
    g.strokeStyle=GREEN;g.setLineDash([3,3]);g.beginPath();g.moveTo(cx,sy-8);g.lineTo(cx,sy+sh+6);g.stroke();g.setLineDash([])
  }
  ink(g,'ALL '+En+' · SORTED',0,sy-10,{color:SOFT,size:10});ink(g,'RANK · √ SCALE',w,sy+sh+18,{align:'right',color:SOFT,size:10})
  const sel=X(rankOf.get(scopeState.i))
  g.strokeStyle=IVORY;g.beginPath();g.moveTo(sel,sy-4);g.lineTo(sel,sy+sh+4);g.stroke()
}
function tileField(type,t){
  const owner=type==='router'?undefined:t.expert,s=slice(),x=s.inputVec,h=type==='down'?s.channels?.[owner]:null
  const term=k=>{const r=Math.floor(k/t.cols),c=k%t.cols,col=t.col0+c,input=type==='down'?h?.[col]:x?.[col];return finite(Math.abs(input))?input*t.data[k]:undefined}
  const {Hn,Mn}=arch()
  return {name:'W_'+type,desc:{gate:'This weight multiplies one input feature. The '+Hn+' products in its row add up to one gate value, which SiLU turns into a soft on/off switch.',up:'This weight multiplies one input feature. The '+Hn+' products in its row add up to one candidate feature that the gate then scales.',down:'This weight carries one SwiGLU channel into one coordinate of the residual update. Each output row sums '+Mn+' such terms.',router:'This weight lets one input feature vote for one expert. The '+Hn+' votes in a row add up to that expert’s router logit.'}[type],
    width:t.cols,height:t.rows,get:k=>t.data[k],origin:provenance(true,'tensor'),labels:['Row','Col'],tile:t,type,term,owner,
    current:'L'+pad(layer+1)+' · '+source.layers[layer],
    title:'W_'+type+(owner===undefined?'':' · '+(owner==='shared'?'shared':'E'+pad(owner,3)))+'  /  rows '+t.row0+'–'+(t.row0+t.rows-1)+' · cols '+t.col0+'–'+(t.col0+t.cols-1),
    short:'W_'+type+(owner===undefined?'':' · '+(owner==='shared'?'shared':'E'+pad(owner,3)))+' · ['+t.row0+'–'+(t.row0+t.rows-1)+', '+t.col0+'–'+(t.col0+t.cols-1)+']',
    coord:k=>'W['+(t.row0+Math.floor(k/t.cols))+', '+(t.col0+k%t.cols)+']',
    profile:(p,w,hh)=>bars(p,w,hh,many(t.cols,c=>term(Math.floor(scopeState.i/t.cols)*t.cols+c)),scopeState.i%t.cols,null)}
}
function tileStart(f,abs){
  // Enter at the requested cell when the tile holds it, otherwise at its strongest live term.
  const t=f.tile,dims=dimsOf(source)[f.type]
  if(abs>=0){
    const r=Math.floor(abs/dims[1]),c=abs%dims[1]
    if(f.type==='down'){if(c>=t.col0&&c<t.col0+t.cols)return Math.floor(t.rows/2)*t.cols+c-t.col0}
    else if(r>=t.row0&&r<t.row0+t.rows)return (r-t.row0)*t.cols+(c>=t.col0&&c<t.col0+t.cols?c-t.col0:best(f,r-t.row0))
  }
  return best(f)
}
function best(f,row){
  let k=0,m=-1
  for(let i=0;i<f.width*f.height;i++){if(row!==undefined&&Math.floor(i/f.width)!==row)continue;const v=Math.abs(f.term(i)??f.get(i));if(v>m){m=v;k=i}}
  return k
}
// Signed bars for the cross-section under a custom view.
function bars(p,w,h,vals,mark,color,cut){
  const m=Math.max(1e-9,...vals.map(v=>Math.abs(v??0))),n=vals.length,pos=vals.every(v=>!(v<0))
  p.fillStyle='#f3f0ea30';p.fillRect(0,pos?h-1:h/2,w,1)
  vals.forEach((v,i)=>{
    if(!finite(Math.abs(v)))return
    p.fillStyle=color??(v<0?PINK:GREEN);p.globalAlpha=i===mark?1:.72
    const bh=(pos?h-3:h*.45)*Math.abs(v)/m
    p.fillRect(i*w/n,pos?h-1-bh:v<0?h/2:h/2-bh,Math.max(1,w/n-1),bh)
  })
  p.globalAlpha=1
  if(cut){p.fillStyle=GREEN;p.fillRect(cut*w/n-.5,0,1,h)}
  if(mark>=0){p.fillStyle=IVORY;p.fillRect((mark+.5)*w/n,0,1,h)}
}

// ---------- DeepSeek-V4.1 · Engram microscope ----------
// Hashed 2-, 3- and 4-grams of the latest tokens fetch static rows from a 384M-row table in host RAM.
// Eight heads read the fetched rows; one gate decides how much joins the residual. All values come from the trace.
const ENGRAM_LINE='Static n-gram knowledge lives in host RAM so the GPU’s experts stay free for reasoning!'
function openEngram(l){
  if(!ds())return
  const banks=arch().engram
  if(!banks.includes(l))l=banks[0]
  if(l!==layer)markLayer(l)
  inspectPoint('engram',0,{l},!!scopeState&&scopeState.type!=='engram')
}
function engramField(){
  const l=layer,e=slice().engram,n=Math.max(1,e?.ngrams?.length??0)
  const run=rows.map(r=>r.slices?.[l]?.engram?.gate)
  return {custom:true,name:'Engram lookup',desc:ENGRAM_LINE+' Each n-gram hashes to one row of a 384M-row table; eight heads read it and a gate decides how much joins the residual.',
    width:n,height:1,count:n,labels:['N-gram'],origin:provenance(!!e,'engram'),current:'L'+pad(l+1)+' · '+source.layers[l],e,run,
    get:k=>e?.ngrams?.[k]?.norm,draw:drawEngram,
    profile:(p,w,h)=>{ink(p,'GATE ACROSS THE RUN',0,9,{size:9,color:SOFT});p.save();p.translate(0,14);bars(p,w,h-14,run,at,GREEN);p.restore()},activate:()=>{}}
}
function drawEngram(g,w,h,f){
  const {e,run}=f,hits=f.hits=[],l=layer,narrow=w<440
  ink(g,'L'+pad(l+1)+' · Engram lookup',0,16,{size:13,weight:500})
  ink(g,e?'Gate '+e.gate.toFixed(3):'No lookup recorded',w,16,{align:'right',color:GREEN,size:11})
  // The sentence that explains why Engram exists, set as the view's thesis.
  g.font='400 12.5px "Instrument Sans","Helvetica Neue",Helvetica,Arial,sans-serif'
  const words=ENGRAM_LINE.split(' '),lines=[''];for(const wd of words){const t=(lines.at(-1)+' '+wd).trim();if(g.measureText(t).width>w&&lines.at(-1))lines.push(wd);else lines[lines.length-1]=t}
  g.fillStyle=BODY;g.textAlign='left';lines.forEach((t,k)=>g.fillText(t,0,42+k*17))
  if(!e)return
  // N-gram rows: order, text, hash row in the 384M table, fetched-row norm.
  const ty=42+lines.length*17+22,rh=Math.min(30,(h*.42)/Math.max(3,e.ngrams.length)),peak=Math.max(1e-9,...e.ngrams.map(x=>x.norm??0))
  ink(g,'N',0,ty-8,{size:9.5,color:SOFT});ink(g,'TOKENS',28,ty-8,{size:9.5,color:SOFT})
  ink(g,'TABLE ROW',w*(narrow?.62:.56),ty-8,{size:9.5,color:SOFT});ink(g,'NORM',w,ty-8,{size:9.5,color:SOFT,align:'right'})
  e.ngrams.forEach((x,k)=>{
    const y=ty+k*rh,sel=k===scopeState.i
    if(sel){g.fillStyle='rgba(238,235,229,.08)';roundRect(g,-6,y-2,w+12,rh-2,8)}
    ink(g,x.n+'g',0,y+rh*.58,{size:11,color:GREEN})
    tokenInk(g,x.text,28,y+rh*.58,{size:12,color:sel?IVORY:BODY,max:w*(narrow?.62:.56)-40})
    ink(g,Number.isSafeInteger(x.hash)?'#'+(narrow?(x.hash/1e6).toFixed(1)+'M':x.hash.toLocaleString('en-US')):'—',w*(narrow?.62:.56),y+rh*.58,{size:10.5,color:SOFT,max:w*(narrow?.2:.26)})
    const v=(x.norm??0)/peak,bw=Math.min(54,w*.1)
    g.fillStyle='rgba(238,235,229,.09)';roundRect(g,w-bw,y+rh*.78,bw,2,1)
    g.fillStyle=GREEN;roundRect(g,w-bw,y+rh*.78,Math.max(2,bw*v),2,1)
    ink(g,finite(x.norm)?x.norm.toFixed(2):'—',w-bw-8,y+rh*.58,{size:10.5,align:'right',color:BODY})
    hits.push([-6,y-2,w+6,y+rh-2,k])
  })
  // The 384M-row table as one rail; each lookup lands at its hash row.
  const ry=ty+e.ngrams.length*rh+30
  ink(g,'HOST RAM TABLE · 384M ROWS',0,ry-9,{size:9.5,color:SOFT})
  g.fillStyle='rgba(238,235,229,.12)';g.fillRect(0,ry+6,w,2)
  e.ngrams.forEach((x,k)=>{
    if(!Number.isSafeInteger(x.hash))return
    const xx=1+(x.hash/384e6)*(w-2),sel=k===scopeState.i
    g.fillStyle=sel?IVORY:GREEN;g.globalAlpha=sel?1:.75
    g.fillRect(xx-.75,ry-2+(x.n-2)*1.5,1.5,14-(x.n-2)*1.5)
  })
  g.globalAlpha=1
  // Eight heads and the gate.
  const hy=ry+44,hh=cap(h-hy-24,28,150),hw=Math.min(w*.55,300),bw=hw/8,hp=Math.max(1e-9,...e.heads.map(Math.abs))
  ink(g,'8 HEADS',0,hy-8,{size:9.5,color:SOFT})
  e.heads.forEach((v,k)=>{
    const a=Math.abs(v)/hp,x=k*bw
    g.fillStyle=v<0?PINK:GREEN;g.globalAlpha=.35+.65*a
    roundRect(g,x+3,hy+hh*(1-a),bw-6,Math.max(2,hh*a),3)
    g.globalAlpha=1;ink(g,'H'+(k+1),x+bw/2,hy+hh+14,{size:9.5,color:SOFT,align:'center'})
  })
  const gx=hw+28,gw=w-gx
  if(gw>90){
    ink(g,'GATE',gx,hy-8,{size:9.5,color:SOFT})
    g.fillStyle='rgba(238,235,229,.09)';roundRect(g,gx,hy+hh/2-3,gw,6,3)
    g.fillStyle=GREEN;roundRect(g,gx,hy+hh/2-3,Math.max(4,gw*e.gate),6,3)
    ink(g,(e.gate*100).toFixed(1)+'% joins the residual',gx,hy+hh/2+22,{size:10.5,color:BODY,max:gw})
    ink(g,'Norm '+e.norm.toFixed(2),gx,hy+hh/2-12,{size:10.5,color:SOFT,max:gw})
  }
}

// ---------- DeepSeek-V4.1 · Sinkhorn stream mixer ----------
// H_res is the 4 × 4 Sinkhorn-20 matrix that blends the four Hyper-Connection streams at this layer. Twenty finite
// iterations end on a column normalisation: columns sum to 1 exactly, rows land close (about 5% on the real capture).

function mixerField(){
  const s=slice(),m=s.mixer,pre=s.hcPre,post=s.hcPost
  const rowSum=r=>m?m[r*4]+m[r*4+1]+m[r*4+2]+m[r*4+3]:NaN,colSum=c=>m?m[c]+m[4+c]+m[8+c]+m[12+c]:NaN
  let colWorst=0,rowWorst=0;if(m)for(let k=0;k<4;k++){colWorst=Math.max(colWorst,Math.abs(colSum(k)-1));rowWorst=Math.max(rowWorst,Math.abs(rowSum(k)-1))}
  const diag=rows.length?source.layers.map((_,l)=>{const x=dense(selected().slices?.[l]).mixer;return x?(x[0]+x[5]+x[10]+x[15])/4:undefined}):[]
  return {custom:true,name:'Sinkhorn stream mixer',desc:'Twenty Sinkhorn iterations alternate row and column normalisation and finish on the columns, so every column of H_res sums to 1 and the rows land close. The four Hyper-Connection streams trade signal without growing or shrinking. hcPre weights how each stream is read; hcPost weights how the output is written back.',
    width:4,height:4,count:16,labels:['From','To'],origin:provenance(!!m,'mixer'),current:'L'+pad(layer+1)+' · '+source.layers[layer],m,pre,post,rowSum,colSum,colWorst,rowWorst,diag,
    get:k=>m?.[k],draw:drawMixer,
    profile:(p,w,h)=>{ink(p,'SELF-MIX BY LAYER · DIAGONAL MEAN',0,9,{size:9,color:SOFT});p.save();p.translate(0,14);bars(p,w,h-14,diag,layer,IVORY);p.restore()},activate:()=>{}}
}
function drawMixer(g,w,h,f){
  const {m,pre,post,rowSum,colSum}=f,hits=f.hits=[],sel=scopeState.i
  ink(g,'L'+pad(layer+1)+' · H_res · 4 × 4',0,16,{size:13,weight:500})
  ink(g,m?'Columns ± '+f.colWorst.toExponential(1)+'  ·  rows ± '+f.rowWorst.toFixed(3):'Mixer not recorded',w,16,{align:'right',color:GREEN,size:11})
  if(!m)return
  const S=Math.min(w-150,h-150),cs=S/4,x0=Math.max(64,(w-S)/2-20),y0=Math.max(70,(h-S)/2+10)
  // hcPost over the columns: how strongly the layer writes into each stream.
  const pp=Math.max(1e-9,...(post??[1]).map(Math.abs)),pr=Math.max(1e-9,...(pre??[1]).map(Math.abs))
  ink(g,'POST',x0-10,y0-36,{size:9.5,color:SOFT,align:'right'})
  for(let c=0;c<4;c++){
    const v=post?.[c],a=finite(v)?Math.abs(v)/pp:0,x=x0+c*cs
    g.fillStyle=GREEN;g.globalAlpha=.3+.6*a;roundRect(g,x+cs*.2,y0-30,(cs*.6)*a,4,2);g.globalAlpha=1
    ink(g,'S'+(c+1)+(finite(v)?'  '+v.toFixed(2):''),x+cs/2,y0-10,{size:10,align:'center',color:SOFT})
  }
  // hcPre down the rows: how strongly each stream is read into the layer.
  ink(g,'PRE',x0-10,y0+S+20,{size:9.5,color:SOFT,align:'right'})
  for(let r=0;r<4;r++){
    const v=pre?.[r],a=finite(v)?Math.abs(v)/pr:0,y=y0+r*cs
    g.fillStyle=GREEN;g.globalAlpha=.3+.6*a;roundRect(g,x0-14-40*a,y+cs/2-2,40*a,4,2);g.globalAlpha=1
    ink(g,'S'+(r+1),x0-14,y+cs/2+16,{size:10,align:'right',color:SOFT})
  }
  for(let k=0;k<16;k++){
    const r=k>>2,c=k&3,x=x0+c*cs,y=y0+r*cs,v=m[k]
    g.fillStyle=r===c?IVORY:GREEN;g.globalAlpha=.06+.9*Math.sqrt(cap(v))
    roundRect(g,x+2,y+2,cs-4,cs-4,6)
    g.globalAlpha=1
    ink(g,v.toFixed(3),x+cs/2,y+cs/2+4,{size:Math.min(12.5,cs*.2),align:'center',color:v>.45?INK:IVORY})
    if(k===sel){g.strokeStyle=IVORY;g.lineWidth=1.6;g.strokeRect(x+1.5,y+1.5,cs-3,cs-3);g.lineWidth=1}
    hits.push([x,y,x+cs,y+cs,k])
  }
  // Row sums at the right, column sums below: both stay at 1.00.
  for(let k=0;k<4;k++){
    ink(g,'Σ '+rowSum(k).toFixed(3),x0+S+12,y0+k*cs+cs/2+4,{size:10.5,color:BODY})
    ink(g,'Σ '+colSum(k).toFixed(3),x0+k*cs+cs/2,y0+S+20,{size:10.5,color:BODY,align:'center'})
  }
  ink(g,'ROWS',x0+S+12,y0-10,{size:9.5,color:SOFT});ink(g,'COLUMNS',x0+S+12,y0+S+20,{size:9.5,color:SOFT})
}
