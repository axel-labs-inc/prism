// Prism v5 · insight lenses: provenance, token compare, expert biography, QSA attention beams, logit lens,
// all-256 router logits and real FP8 weight tiles. Every number is read from the trace; absent tensors stay absent.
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
  const gap=v[order[7]]-v[order[8]]
  return {v,order,gap,step,tied:step>0&&gap<step/2}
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
      const sa=wa.reduce((s,x)=>s+x,0),sb=wb.reduce((s,x)=>s+x,0)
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
  if(!row||!qwen()||!rows.length)return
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
  if(b){b.setAttribute('aria-pressed',!!compare);b.hidden=!qwen()}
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
  const l=hoverLayer>=0?hoverLayer:layer
  return source.layers[l]==='QSA'&&selected()?.slices?.[l]?.attn?.length?l:-1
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
  if(!t){if(beamKey){svg.innerHTML='';beamKey=''}bar.hidden=true;hideBeamTip();return}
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
  html('#beamLabel','L'+pad(t.l+1)+' · QSA<span class="long"> attention</span>')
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
    '<p>Sparse attention reads this exact earlier token. Gated DeltaNet layers keep only a compressed running memory, so these beams are how the model recalls something precisely.</p>')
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
    const lo=Math.min(...norms),hi=Math.max(...norms),X=i=>1+i*(70/(norms.length-1)),Y=v=>16-(v-lo)/Math.max(1e-9,hi-lo)*14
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
  return {custom:true,name:'Twin-stream divergence',desc:'Each column is a layer. Green is token A’s eight experts, pink is token B’s, ivory is an expert both used. The band narrows where the routes split.',
    width:source.layers.length,height:1,count:source.layers.length,labels:['Layer'],origin:provenance(true,'routes'),current:'',a,b,d,sharp,
    get:i=>d[i]?.jaccard,draw:drawRibbon,profile:(p,w,h)=>bars(p,w,h,d.map(x=>x?.jaccard),scopeState.i,IVORY),activate:i=>{if(i!==layer)setLayer(i)}}
}
function drawRibbon(g,w,h,f){
  const {a,b,d,sharp}=f,n=d.length,x0=30,x1=w-6,cw=(x1-x0)/n
  const top=58,ch=Math.max(6,Math.min(17,(h-200)/18.5)),gap=Math.max(26,ch*2.4)
  const yA=top,yMid=top+8*ch+gap/2,yB=top+8*ch+gap,yEnd=yB+8*ch
  const hits=f.hits=[]
  tokenInk(g,'A  '+tokenLabel(a),0,16,{color:GREEN,size:13,weight:500})
  const wa=g.measureText('A  '+tokenLabel(a)).width
  ink(g,'vs',wa+16,16,{color:SOFT,size:11})
  tokenInk(g,'B  '+tokenLabel(b),wa+42,16,{color:PINK,size:13,weight:500})
  const wb=g.measureText('B  '+tokenLabel(b)).width
  if(wa+42+wb+190<w)ink(g,'40 layers  ·  8 + 8 experts',w,16,{align:'right',color:SOFT,size:11})
  const wmax=Math.max(1e-9,...[a,b].flatMap(r=>(r.weights??[]).flat().filter(finite)))
  for(let l=0;l<n;l++){
    const x=x0+l*cw,row=d[l]
    for(const [r,y0,c] of [[a,yA,GREEN],[b,yB,PINK]]){
      const ids=r.routes[l],other=(r===a?b:a).routes[l]
      for(let j=0;j<8;j++){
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
  ink(g,'A',x0-10,yA+4*ch+4,{color:GREEN,align:'right',weight:500});ink(g,'B',x0-10,yB+4*ch+4,{color:PINK,align:'right',weight:500})
  ink(g,'BOTH',x0-8,yMid+3.5,{color:IVORY,align:'right',size:8.5})
  // Routing weight delta under the streams.
  const yD=yEnd+30,hD=Math.max(24,Math.min(46,h-yD-40))
  g.strokeStyle='rgba(243,240,234,.14)';g.beginPath();g.moveTo(x0,yD+hD+.5);g.lineTo(x1,yD+hD+.5);g.stroke()
  g.beginPath();let started=false
  for(let l=0;l<n;l++){const v=d[l]?.delta;if(!finite(v)){started=false;continue}const x=x0+(l+.5)*cw,y=yD+hD-v*hD;started?g.lineTo(x,y):g.moveTo(x,y);started=true}
  g.strokeStyle=BODY;g.lineWidth=1.4;g.stroke();g.lineWidth=1
  ink(g,'WEIGHT DELTA',x0,yD-6,{color:SOFT,size:10})
  for(let l=0;l<n;l+=4){
    const x=x0+(l+3.5)*cw
    ink(g,'L'+pad(l+4),x,yD+hD+18,{align:'center',size:10,color:source.layers[l+3]==='QSA'?PINK:SOFT})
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
    ink(g,'L'+pad(l+1),0,yb,{size:Math.min(10.5,size),color:source.layers[l]==='QSA'?PINK:SOFT})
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
function logitField(){
  const s=slice(),c=cutoff(),v=c.v,ids=route(),order=c.order,rankOf=new Map(order.map((e,k)=>[e,k]))
  const max=v[order[0]],z=v.reduce((t,x)=>t+Math.exp(x-max),0)
  // The profile is the cumulative softmax mass by rank: how much of the router's belief the top 8 actually hold.
  let run=0;const mass=order.map(e=>run+=Math.exp(v[e]-max)/z)
  return {custom:true,name:'Router logits',mass,cut:c,desc:'The router scores all 256 experts for this token. Only the eight highest scores open a switch, so the gap between #8 and #9 decides who joins.',
    width:16,height:16,count:256,labels:['Expert'],origin:provenance(true,'logits'),v,order,rankOf,ids,soft:e=>Math.exp(v[e]-max)/z,
    get:e=>v[e],draw:drawLogits,profile:(p,w,h)=>{bars(p,w,h,mass,rankOf.get(scopeState.i),SOFT,8);ink(p,'CUMULATIVE SOFTMAX BY RANK',8*w/256+8,9,{size:9,color:SOFT})},activate:e=>{hoverExpert=e;highlight()}}
}
function drawLogits(g,w,h,f){
  const {v,order,rankOf,ids}=f,hits=f.hits=[],lo=v[order.at(-1)],hi=v[order[0]],norm=x=>(x-lo)/Math.max(1e-9,hi-lo)
  ink(g,'L'+pad(layer+1)+' · 256 router logits',0,16,{size:13,weight:500})
  ink(g,'Top 8 open',w,16,{align:'right',color:GREEN,size:11})
  const S=Math.min(h-176,w*.46),cs=S/16,top=36
  for(let e=0;e<256;e++){
    const x=(e%16)*cs,y=top+(e>>4)*cs,sel=ids.includes(e),t=norm(v[e])
    g.fillStyle=sel?GREEN:IVORY;g.globalAlpha=sel?.55+.45*t:.04+.5*t*t
    roundRect(g,x+1,y+1,cs-2,cs-2,2)
    if(e===scopeState.i){g.globalAlpha=1;g.strokeStyle=IVORY;g.lineWidth=1.6;g.strokeRect(x+.5,y+.5,cs-1,cs-1);g.lineWidth=1}
    hits.push([x,y,x+cs,y+cs,e])
  }
  g.globalAlpha=1
  // Ranks 1–16 with the cutoff between #8 and #9.
  const rx=S+28,rw=w-rx,rh=(S-18)/16,label=Math.min(64,rw*.28)
  for(let k=0;k<16;k++){
    const e=order[k],y=top+k*rh+(k>=8?18:0),win=k<8,t=norm(v[e])
    ink(g,'E'+pad(e,3),rx,y+rh*.7,{size:11,color:e===scopeState.i?IVORY:win?GREEN:BODY,weight:e===scopeState.i?500:400})
    g.fillStyle=win?GREEN:IVORY;g.globalAlpha=win?.85:.34
    roundRect(g,rx+label,y+rh*.32,Math.max(2,(rw-label-58)*t),Math.max(3,rh*.36),2)
    g.globalAlpha=1
    ink(g,v[e].toFixed(3),w,y+rh*.7,{align:'right',size:11,color:BODY})
    hits.push([rx,y,w,y+rh,e])
  }
  const cy=top+8*rh+9,cut=f.cut.tied?'CUTOFF · #8 AND #9 TIE AT Q8':'CUTOFF · #9 MISSED BY '+f.cut.gap.toFixed(3)
  g.font='400 9.5px "IBM Plex Mono",monospace'
  const lw=g.measureText(cut).width
  g.strokeStyle=GREEN;g.setLineDash([4,3]);g.beginPath();g.moveTo(rx,cy);g.lineTo(w-lw-10,cy);g.stroke();g.setLineDash([])
  ink(g,cut,w,cy+3.5,{align:'right',size:9.5,color:GREEN})
  // All 256, sorted, square-root rank axis like the 3D view.
  const sy=top+S+40,sh=Math.max(40,h-sy-26),X=k=>Math.sqrt(k/255)*(w-2)+1
  g.strokeStyle='rgba(243,240,234,.14)';g.beginPath();g.moveTo(0,sy+sh+.5);g.lineTo(w,sy+sh+.5);g.stroke()
  for(let k=0;k<256;k++){
    const e=order[k],t=norm(v[e]),x=X(k)
    g.fillStyle=k<8?GREEN:IVORY;g.globalAlpha=e===scopeState.i?1:k<8?.9:.38
    g.fillRect(x-.6,sy+sh*(1-t),1.2,sh*t)
    hits.push([x-2,sy,x+2,sy+sh,e])
  }
  g.globalAlpha=1
  const cx=(X(7)+X(8))/2
  g.strokeStyle=GREEN;g.setLineDash([3,3]);g.beginPath();g.moveTo(cx,sy-8);g.lineTo(cx,sy+sh+6);g.stroke();g.setLineDash([])
  ink(g,'ALL 256 · SORTED',0,sy-10,{color:SOFT,size:10});ink(g,'RANK · √ SCALE',w,sy+sh+18,{align:'right',color:SOFT,size:10})
  const sel=X(rankOf.get(scopeState.i))
  g.strokeStyle=IVORY;g.beginPath();g.moveTo(sel,sy-4);g.lineTo(sel,sy+sh+4);g.stroke()
}
function tileField(type,t){
  const owner=type==='router'?undefined:t.expert,s=slice(),x=s.inputVec,h=type==='down'?s.channels?.[owner]:null
  const term=k=>{const r=Math.floor(k/t.cols),c=k%t.cols,col=t.col0+c,input=type==='down'?h?.[col]:x?.[col];return finite(Math.abs(input))?input*t.data[k]:undefined}
  return {name:'W_'+type,desc:{gate:'This weight multiplies one input feature. The 2,048 products in its row add up to one gate value, which SiLU turns into a soft on/off switch.',up:'This weight multiplies one input feature. The 2,048 products in its row add up to one candidate feature that the gate then scales.',down:'This weight carries one SwiGLU channel into one coordinate of the residual update. Each output row sums 512 such terms.',router:'This weight lets one input feature vote for one expert. The 2,048 votes in a row add up to that expert’s router logit.'}[type],
    width:t.cols,height:t.rows,get:k=>t.data[k],origin:provenance(true,'tensor'),labels:['Row','Col'],tile:t,type,term,owner,
    current:'L'+pad(layer+1)+' · '+source.layers[layer],
    title:'W_'+type+(owner===undefined?'':' · '+(owner==='shared'?'shared':'E'+pad(owner,3)))+'  /  rows '+t.row0+'–'+(t.row0+t.rows-1)+' · cols '+t.col0+'–'+(t.col0+t.cols-1),
    short:'W_'+type+(owner===undefined?'':' · '+(owner==='shared'?'shared':'E'+pad(owner,3)))+' · ['+t.row0+'–'+(t.row0+t.rows-1)+', '+t.col0+'–'+(t.col0+t.cols-1)+']',
    coord:k=>'W['+(t.row0+Math.floor(k/t.cols))+', '+(t.col0+k%t.cols)+']',
    profile:(p,w,hh)=>bars(p,w,hh,many(t.cols,c=>term(Math.floor(scopeState.i/t.cols)*t.cols+c)),scopeState.i%t.cols,null)}
}
function tileStart(f,abs){
  // Enter at the requested cell when the tile holds it, otherwise at its strongest live term.
  const t=f.tile,dims={gate:[512,2048],up:[512,2048],down:[2048,512],router:[source.experts,2048]}[f.type]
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
