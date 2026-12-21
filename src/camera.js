function heading(){
  const l=indexLayer(),k=source.layers[l],r=activeTree(),s=selected().stats
  const title=[source.model.replace('-35B-A3B-FP8',''),k==='QSA'?'Sparse attention':'Gated DeltaNet','Speculative decoding',tiers?'Expert residency':'511K state reuse'][view]
  const cmp=compare&&view===0?divergence(selected(),compare.b):null,sharp=cmp&&sharpest(cmp)
  const sub=[cmp?'A “'+tokenLabel(selected())+'”   /   B “'+tokenLabel(compare.b)+'”   /   '+(sharp?'Sharpest divergence L'+pad(sharp.l+1)+' · '+sharp.shared.length+' of 8 shared':'No overlapping layers'):'35B-A3B · FP8   /   40 hybrid layers   /   4 streams',
    'L'+pad(l+1)+'  /  '+(k==='QSA'?'QSA · 512 groups':'GDN · recurrent state')+'  /  '+(!simulation()&&!(selected().slices?.[l]?.[k==='QSA'?'pages':'surface']||k!=='QSA'&&selected().slices?.[l]?.surface32)?'state unavailable':route().length?'8 of 256 experts':'route unavailable'),
    (qwen()&&simulation()?'M-007 v3 · 0 B draft KV  /  ':'')+(r.parents?(simulation()?'Best-first · N = ':'Reported tree · N = ')+r.parents.length:'Tree unavailable'),
    tiers?'L'+pad(l+1)+' residency   /   Run totals   /   Swap '+(s?.swapBytes===undefined?'—':s.swapBytes+' B'):'M23 · RTX PRO 6000   /   Cold and warm TTFT on different turns'][view]
  const deep=ds()?deepHeading(l,cmp,sharp):null
  txt('h1',deep?.t??title);html('#subtitle',ruled(deep?.s??sub))
  const accepted=r.verdicts?.filter(s=>s==='accepted').length,pruned=r.verdicts?.filter(s=>s==='pruned').length
  const items=ds()?deepLegend(k):[compare?[[G,'Token A'],[A,'Token B'],[W,'Shared expert']]:[[W,'GDN'],[A,'QSA'],[G,'Active routes']],[[W,'Residual'],[G,'Routed'],[A,k==='QSA'?'Sparse KV':'Negative state']],[[G,(accepted??'—')+' accepted'],[R,(pruned??'—')+' pruned']],tiers?[[W,'NVMe'],[A,'Host'],[G,'GPU']]:[[W,'Measured receipt · 1,337× TTFT ratio · 67.48 GiB peak']]][view]
  html('#legend',items.map(([c,t])=>'<span><i style="color:'+cssColor(c)+'"></i>'+t+'</span>').join(''))
  if(film)filmTitle();else zoomHeading()
}

let crumbKey=''
const microName=()=>micro==='expert'?expName(rank)+' · SwiGLU':micro==='router'?'Router · top '+source.topK:ds()?isSparse()?'Indexer · 512 groups':'Window · 128 tokens':isSparse()?'Lightning Indexer':'Delta rule'
function zoomHeading(){
  const q=isSparse(),id=rank===SH()?'shared':route()[rank],n=stageSize.w<600
  stage.dataset.level=view===1?(micro?'3':'2'):'1'
  stage.dataset.micro=micro||''
  const path=view===1?'<button data-view="0">'+arch().short+'</button>'+glyph('right')+(micro?'<button data-view="1">'+esc(layerName(layer,n))+'</button>'+glyph('right')+'<span>'+esc(microName())+'</span>':'<span>Layer '+pad(layer+1)+' / 40</span>'):view>1&&rich3d()?'<button class="backbone" data-view="0" aria-label="Back to Backbone">'+glyph('left')+'Backbone</button>':''
  if(crumbKey!==path){
      if(path&&micro==='expert'&&$('#crumb [data-view="1"]')&&$('#crumb span')){txt('#crumb span',microName());txt('#crumb [data-view="1"]',layerName(layer,n))}
      else html('#crumb',path)
      crumbKey=path
    }
  if(view>1)return
  if(view!==1)return
  const s=slice(),plane=!ds()&&!q&&(micro==='state'||!micro)?statePlane():null
  if(ds())return deepZoom(q,s,id)
  const sub=!micro?(q?'QSA · 16 Q / 2 KV · 512 groups':'GDN · 128 × 128 state · 4 streams')+'  /  '+(route().length?'8 routed + 1 shared':'Route unavailable'):
    micro==='expert'?(rank===8?'BF16':'FP8')+'  /  2,048 → 512 → 2,048':
    micro==='router'?s.logits?'256 logits   →   Softmax   →   Top 8   →   Normalize':gridScores()?'256 scores   →   Top 8':'Top 8 by recorded share   /   248 excluded · schematic, no logits':
    q?(s.attn?'Attention beams on the token tape':'Attention weights unavailable')+'   /   512 groups × 4 entries   /   16 Q · 2 KV':plane?.block?'32 × 32 block-avg · 32 value heads':'128 × 128 · 32 value heads'
  // One provenance badge per micro view: real tensors say so, simulated ones say so, absent ones are worked examples.
  const prov=!micro?q?provenance(!!s.pages||simulation(),'groups'):provenance(plane?.measured,'state'):
    micro==='expert'?provenance(!!s.channels?.[id],'channels'):micro==='router'?provenance(!!s.logits,'logits'):q?provenance(!!s.pages,'groups'):provenance(plane?.measured,'state')
  if(view===1){
    txt('h1',micro?micro==='expert'?'SwiGLU expert':micro==='router'?'Expert selection':q?'Sparse attention':'Recurrent state':q?'Sparse attention':'Gated DeltaNet')
    html('#subtitle',ruled(sub)+'<i class="sep"><span class="sr"> / </span></i>'+provBadge(micro==='router'&&!s.logits&&gridScores()?'Simulated scores':micro==='router'&&!s.logits?'Schematic profile':prov))
    const k=micro==='expert'?['Positive','Negative']:micro==='router'?['Recorded weights','Top 8 profile']:!micro?['Routed',q?'KV + shared':'Shared']:q?['Readout','Selected KV']:['Positive','Negative']
    html('#legend',compare&&!micro?'<span><i class="green"></i>Token A</span><span><i class="pink"></i>Token B</span><span><i></i>Shared expert</span>':'<span><i class="green"></i>'+k[0]+'</span><span><i class="pink"></i>'+k[1]+'</span>')
    if(micro==='expert'&&$('#rank')&&!$('#rank').matches(':focus')){
      Array.from($('#rank').options).forEach((el,i)=>{el.textContent=expName(i)})
    }
  }
}
function drillChoices(){
  const btn=(kind,label)=>'<button data-micro="'+kind+'" '+(micro===kind?'aria-pressed="true"':'')+'>'+label+'</button>'
  const layerButtons='<button data-jump="-1" aria-label="Previous layer" title="Previous layer">'+icon('left')+'</button><button data-jump="1" aria-label="Next layer" title="Next layer">'+icon('right')+'</button>'
  const field=(id,n,fn,current)=>'<select id="'+id+'" aria-label="'+(id==='head'?'Value head':'Expert rank')+'">'+many(n,i=>'<option value="'+i+'" '+(i===current?'selected':'')+'>'+fn(i)+'</option>').join('')+'</select>'
  const focus=micro==='expert'?field('rank',SH()+1,expName,rank):micro==='state'&&!isSparse()&&!ds()?field('head',32,i=>'V '+pad(i+1)+' / 32 · 16 QK',head):''
  html('#choices',(!micro?layerButtons+'<button data-only="1" aria-pressed="'+only+'">Only this layer</button><button data-matrix="0" aria-pressed="'+!matrix+'">Matrix flow</button><button data-matrix="1" aria-pressed="'+matrix+'">Matrices</button>':focus))
  html('#microbar',btn('state',ds()?isSparse()?'Indexer':'Window':isSparse()?'Sparse KV':'State')+btn('router','Router')+btn('expert','Expert'))
}
let chapter=0
function filmTitle(){
  const i=chapter
  txt('h1',['One token through 40 layers.','Inside layer 18.','One expert, three projections.','A fixed memory for every head.','One path survives.','The next turn keeps its state.'][i])
  html('#subtitle',ruled(['Embedding → 30 Gated DeltaNet + 10 sparse attention → Cert-LM','Gated DeltaNet   /   4 streams   /   8 routed experts + 1 shared',expName(rank)+'   /   FP8 SwiGLU   /   2,048 → 512 → 2,048','Gated DeltaNet   /   32 value heads × 128 × 128   /   No KV cache','M-007 v3   /   0 B persistent draft KV   /   N = 8','128.614 s cold → 96.20 ms warm   /   1,337× across different turns'][i]))
  html('#caption','<span>0'+(i+1)+' / 06 &nbsp; '+['Backbone','Layer 18','Expert','Delta rule','Best-first verification','M23 §3B · PRO 6000'][i]+'</span><span>Measured receipts · Schematic activation geometry</span>')
}
function options(){
  if(inRun())return runOptions()
  const btn=(label,k,i,v)=>'<button data-'+k+'="'+i+'" aria-pressed="'+(v===i)+'">'+label+'</button>'
  const tree=activeTree()
  const n=tree.parents?.length||0
  const set=[
    ['Iso','Axial','Exploded',...(fourUp||returnRun?[stageSize.w<600?'Streams':'4 Streams']:[])].map((s,i)=>btn(s,'pose',i,pose)).join(''),
    '<button data-jump="-1" aria-label="Previous layer">'+icon('left')+'</button><span class="mono">L'+pad(layer+1)+' · '+source.layers[layer]+'</span><button data-jump="1" aria-label="Next layer">'+icon('right')+'</button>',
    (sourceKind==='demo'?'<label class="mono"> N <select aria-label="Tree nodes" id="count">'+many(13,i=>'<option '+(nodes===i+4?'selected':'')+'>'+(i+4)+'</option>').join('')+'</select></label>':'')+
      '<span class="mono"> '+(!n?'No tree reported':!simulation()?'Reported topology · N = '+n:n>8?'DFS · N > 8 illustrative':'Heavy-child-last DFS · ≤ 2 snapshots')+' </span>',
    ds()?'<span class="mono">Architecture budget · 475.24 GiB</span>':qwen()?['511K GPU state reuse','3-tier NVMe'].map((s,i)=>btn(s,'tier',i,+tiers)).join(''):'<span class="mono">Expert residency · '+source.layers.length+'L × '+source.experts+'E</span>'
  ]
  html('#choices',set[view]);if(view===1)drillChoices();else html('#microbar','')
  all('nav [data-view]').forEach((b,i)=>{b.setAttribute('aria-current',i===view);b.disabled=!rich3d()&&i<2})
  all('[data-filter]').forEach(b=>{
    b.setAttribute('aria-pressed',switches[b.dataset.filter])
    b.hidden=b.dataset.filter!=='labels'&&view!==0
  })
  glide()
}
const cssColor=c=>'rgb('+c.map(x=>Math.floor(x*255)).join(',')+')'
const inset={t:0,r:0,b:0},insetTo={t:0,r:0,b:0}
function frameTargets(snap){
  const desk=!film&&innerWidth>940,cine=document.body.classList.contains('cinema'),gap=12
  const dock=desk?$('footer').offsetHeight+gap:0
  insetTo.r=desk&&!cine&&!document.body.classList.contains('folded')?$('aside').offsetWidth+gap*2:0
  // Attention beams lift the stage controls; in an open Layer X-Ray the frame lifts with them so the layer never slides
  // under its own controls. Backbone framing never moves for beams: the camera stays put however the cursor sweeps the stack.
  const beaming=view===1&&!micro&&document.body.classList.contains('beaming')
  // DeepSeek's Engram banks stand in front of its stack, so its Backbone always keeps the 130 px beam band clear. The band is
  // a constant: no hover and no layer choice ever moves the Backbone frame.
  const band=view===0&&!film&&!inRun()&&ds()&&rich3d()
  const beamH=beaming?parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--beamH'))||130:band?130:0
  insetTo.b=desk?(cine?gap:dock+gap+beamH):0
  // On a short screen the lifted beams leave no room beside the heading, so the layer is framed below it instead.
  const head=$('#heading'),below=desk&&!cine&&beaming&&innerHeight<860&&head?.offsetWidth?head.getBoundingClientRect().bottom+6:0
  insetTo.t=desk?Math.max($('header').offsetHeight,$('nav').getBoundingClientRect().bottom,below):0
  document.documentElement.style.setProperty('--dock',dock+'px')
  if(snap||reduced)Object.assign(inset,insetTo)
  redraw=true
}
function glide(){
  const nav=$('nav'),g=nav?.querySelector('.glide'),b=nav?.querySelector('[aria-current=true]')
  if(!g||!b||film)return
  g.style.clipPath='inset(0 '+(nav.clientWidth-b.offsetLeft-b.offsetWidth)+'px 0 '+b.offsetLeft+'px round 11px)'
  if(!nav.classList.contains('ready'))requestAnimationFrame(()=>nav.classList.add('ready'))
}
function size(){
  const w=stage.clientWidth,h=stage.clientHeight
  const ratio=film?1:Math.min(2,devicePixelRatio||1)
  Object.assign(stageSize,{w,h,ratio})
  renderer.setPixelRatio(ratio);renderer.setSize(w,h,false)
  frameTargets(true);glide()
  dirty()
}
function aim(){
  const narrow=stageSize.w<600
  const [y,t]=view===0?[[narrow?.71:.63,narrow?.415:.32],[1.49,.07],[.7,.46],[.72,.1]][pose]:[[0,0],[micro==='router'?.32:micro==='state'?.33:.48,micro==='state'?.49:micro==='router'?.095:.232],[.2,.19],[.32,.5]][view]
  destYaw=y;destTilt=t;resetMagnification()
}
function camera(){
  const {w,h,ratio}=stageSize,small=w<600
  const u=cap(depth),v=cap(depth-1)
  const sx=view===2?21.4:view===3?23:view===0&&pose===1?9.2:mix(mix(pose===2?26.9:22.67,only?19.66:24.62,u),21.46,v)
  const sy=view===2?10.4:view===3?11.4:view===0&&pose===1?7.2:mix(11.65,10,u)
  const fw=w-inset.r,fh=h-inset.t-inset.b
  const scale=Math.min(fw*(small?.96:.95)/sx,fh*(film?.72:small?.72:.76)/sy)*zoom
  const shift=fh*(film?.072:view===1?small?.043:.062:.039)+(small&&ds()&&!film?31*u*(1-v):0)
  let cx=fw/2+panX,cy=inset.t+fh/2+shift+panY,D=54,tg=[0,0,0],sc=scale
  // The 4-stream stage takes over the framing by weight: look-at target, distance and scale all blend toward it.
  if(stageCam){const c=stageCamera(scale,cx,cy);cx=c.cx;cy=c.cy;D=c.D;tg=c.T;sc=c.scale}
  Object.assign(stageSize,{scale:sc,cx,cy})
  // Subtle telephoto perspective anchored at the target plane (z_eye = -D): preserves exact (scale, cx, cy)
  // while gently tapering distant layers so long stacks never trigger the orthographic reverse-perspective illusion.
  const near=2,far=220,k=near/(D*sc)
  cam.isPerspectiveCamera=true;cam.isOrthographicCamera=false;cam.near=near;cam.far=far
  cam.projectionMatrix.makePerspective(-cx*k,(w-cx)*k,cy*k,(cy-h)*k,near,far)
  cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert()
  cam.position.set(tg[0]-D*sin(yaw)*cos(tilt),tg[1]+D*sin(tilt),tg[2]+D*cos(yaw)*cos(tilt))
  cam.lookAt(...tg);cam.updateMatrixWorld()
  uniforms.px.value=ratio;uniforms.magnify.value=cap(sc/42,.44,2.65)*(view===0&&pose===1?.49:1)
}
function drawText(){
  const {w,h,scale}=stageSize,x1=w-inset.r,y0=inset.t,y1=h-inset.b,fh=y1-y0
  const text=[],paths=[],used=[]
  if(!film){
    const detail=zoom>1.4
    stage.classList.toggle('magnified',detail)
    $('#resetZoom').hidden=orbitCap||Math.abs(zoom-1)<.03&&Math.abs(panX)+Math.abs(panY)<1
    txt('#resetZoom',w<460&&fourUp?'Fit':zoom.toFixed(1)+'× · Fit')
  }
  const sb=stage.getBoundingClientRect(),rg=document.createRange()
  const hud=film?[]:['#crumb','h1','#subtitle','#microbar','.tele','#legend','#options','#beamTip','#keyCap'].map(s=>{
    const e=$(s);if(!e||!e.offsetWidth||e.hidden)return null
    if(s==='h1'||s==='#subtitle'||s==='#crumb')rg.selectNodeContents(e)
    const r=(s==='h1'||s==='#subtitle'||s==='#crumb'?rg:e).getBoundingClientRect()
    return r.width?[r.left-sb.left-14,r.top-sb.top-6,r.right-sb.left+14,r.bottom-sb.top+6]:null
  }).filter(Boolean)
  // Expanded Verify takes the frame: the scene's labels step back while it is open.
  if(switches.labels&&!(fourUp&&vcOpen>.15)){
    for(const {p,s,c,dx,dy,role} of labels){
      const [x,y]=project(p),color=cssColor(c),u=film?w*.0125:w<600?9:role==="part"?13:12
      const half=Math.max(...s.split('\n').map(t=>t.length))*u*.308+(role?u:2),hh=u*(role==="share"?.63:role==="part"?.67:role==="bank"?1.8:role?1.05:.78)
      const margin=['input','output'].includes(role)?Math.max(52,half+14):half+10
      const a=cap(x+dx*scale,margin,x1-margin),raw=y-dy*scale-(w<600&&dy?Math.sign(dy)*10:0)
      const b=film?cap(raw,h*.28,h*.86):cap(raw,y0,y1-(w<600?94:125))
      if(zoom>1.4&&y<y0+116||x<0||x>x1||y<y0||y>y1||b<(film?h*.263:y0+fh*.12)||b>(film?h*.90:y0+fh*.87)||used.some(([l,t,r,v])=>a+half>=l&&a-half<=r&&b+hh>=t&&b-hh<=v))continue
      if(hud.some(([l,t,r,v])=>a+half>l&&a-half<r&&b+hh>t&&b-hh<v))continue
      used.push([a-half-4,b-hh-3,a+half+4,b+hh+3])
      if(dx||dy){
        const end=b+Math.sign(y-b)*(hh+2)
        paths.push('<path stroke="'+color+'" opacity=".62" fill="none" d="M'+x+' '+y+' L'+a+' '+mix(y,end,.72)+' V'+end+'"/><circle fill="'+color+'" cx="'+x+'" cy="'+y+'" r="2"/>')
      }
      text.push('<span class="tag '+role+'" '+(dx||dy?'data-link="'+(paths.length*2-2)+'"':'')+' style="color:'+color+';left:'+a+'px;top:'+b+'px">'+rich(s)+'</span>')
    }
  }
  html('#labels',text.join(''));html('#leaders',paths.join(''))
  if(hoverHit){
    const [x,y]=project(hoverHit.p),tip=$('#tip')
    if(tip.hidden||tip.classList.contains('leaving')){
      const fresh=tip.hidden
      clearTimeout(tipTimer);tip.classList.remove('leaving');tip.hidden=false
      if(fresh){tipSide='';if(!reduced)$('#elbow').animate([{strokeDashoffset:1},{strokeDashoffset:0}],{duration:230,easing:'cubic-bezier(.16,1,.3,1)'})}
    }
    tipContent(hoverHit)
    const tw=tip.offsetWidth,th=tip.offsetHeight,D=46,G=58,A=Math.min(24,th/2)
    const over=(r,q)=>Math.max(0,Math.min(r[2],q[2])-Math.max(r[0],q[0]))*Math.max(0,Math.min(r[3],q[3])-Math.max(r[1],q[1]))
    const tags=all('.tag').map(e=>{const cx=parseFloat(e.style.left),cy=parseFloat(e.style.top),hw=e.offsetWidth/2+5,hh=e.offsetHeight/2+4;return [cx-hw,cy-hh,cx+hw,cy+hh,e]})
    const room=[12,y0+10,x1-12,y1-10],sides={ru:['r',-1],rd:['r',1],lu:['l',-1],ld:['l',1],a:['a',0],b:['b',0]}
    const spot=k=>{const [s,v]=sides[k];return [s==='r'?x+G:s==='l'?x-G-tw:x-tw/2,s==='a'?y-D-th:s==='b'?y+D:y+v*D-A]}
    const cost=k=>{
      const [L,T]=spot(k),r=[L,T,L+tw,T+th]
      let c=(tw*th-over(r,room))*24+over(r,[x-12,y-12,x+12,y+12])*60+Object.keys(sides).indexOf(k)*900
      for(const q of hud)c+=over(r,q)*10
      for(const q of tags)c+=over(r,q)*3
      return c
    }
    let best=Object.keys(sides).reduce((m,k)=>{const c=cost(k);return c<m[1]?[k,c]:m},['',Infinity])[0]
    if(tipSide&&cost(tipSide)<=cost(best)+2600)best=tipSide
    tipSide=best
    const overGate=micro==='router'&&hoverHit.kind==='router'&&hoverHit.id!==undefined
    const [s,v]=overGate?['a',0]:sides[best],[L0,T0]=overGate?[x1*.314,y0+61]:spot(best),left=cap(L0,room[0],room[2]-tw),top=cap(T0,room[1],room[3]-th)
    for(const [l,t,r,b,e] of tags)if(over([left,top,left+tw,top+th],[l,t,r,b])>0){e.hidden=true;const key=e.getAttribute('data-link');if(key!==null){const links=$('#leaders').children;links[+key].style.display=links[+key+1].style.display='none'}}
    tip.style.left=left+'px';tip.style.top=top+'px'
    if(s==='r'||s==='l'){
      const ay=cap(y+v*D,top+14,top+th-14),ex=s==='r'?left:left+tw,kx=ex+(s==='r'?-18:18)
      $('#elbow').setAttribute('d','M'+x+' '+y+' L'+kx+' '+ay+' H'+ex)
    }else{
      const ey=s==='a'?top+th:top,bx=cap(x,left+15,left+tw-15)
      $('#elbow').setAttribute('d','M'+x+' '+y+' L'+bx+' '+mix(y,ey,.67)+' V'+ey)
    }
    $('#pin').setAttribute('visibility','visible');$('#pin').setAttribute('cx',x);$('#pin').setAttribute('cy',y)
  }
}
let tipTimer,tipSide=''
function clearTip(){
  zoomPointer=null
  gl.removeAttribute('data-hot');hoverHit=null
  const tip=$('#tip')
  if(!tip.hidden&&!tip.classList.contains('leaving')){tip.classList.add('leaving');clearTimeout(tipTimer);tipTimer=setTimeout(()=>{tip.hidden=true;tip.classList.remove('leaving')},reduced?0:150)}
  $('#elbow').removeAttribute('d');$('#pin').setAttribute('visibility','hidden')
  if(hoverExpert!==-1||hoverLayer!==-1){hoverExpert=hoverLayer=-1;dirty()}
  redraw=true
}

// DeepSeek-V4.1-Flash headings. Every count comes from the loaded topology; legends name the semantic colours.
function deepHeading(l,cmp,sharp){
  const {En,kv,engram,K,routed}=arch(),k=source.layers[l],K6=K
  const t=['DeepSeek-V4.1-Flash',DEEP_NAMES[k]??k,'Speculative decoding','Memory budget'][view]
  const unit=k.startsWith('KVS')?'KV source · indexer 512':k==='IDX'?'Indexer 512 · shared KV':k==='ENG'?'Engram · window 128':'Window 128 · shared KV'
  const s=[cmp?'A “'+tokenLabel(selected())+'”   /   B “'+tokenLabel(compare.b)+'”   /   '+(sharp?'Sharpest divergence L'+pad(sharp.l+1)+' · '+sharp.shared.length+' of '+K6+' shared':'No overlapping layers'):
      (source.model.match(/(\d{4})$/)?.[1]??'Flash')+'   /   '+source.layers.length+' layers   /   '+En+' '+routed+' experts   /   '+kv.length+' KV sources   /   '+engram.length+' Engram banks',
    'L'+pad(l+1)+'  /  '+unit+'  /  '+(route().length?K6+' of '+En+' experts':'route unavailable'),
    selected().parents?'Reported tree · N = '+selected().parents.length:'Tree unavailable',
    '286.4 GiB neural weights   /   188.8 GiB host RAM   /   '+kv.length+' KV sources · 1M context'][view]
  return {t,s}
}
function deepLegend(k){
  return [compare?[[G,'Token A'],[A,'Token B'],[W,'Shared expert']]:[[W,'Window layer'],[A,'KV source · indexer'],[G,'Routes · Engram']],
    [[W,'Residual'],[G,'Routed'],[A,attnLayer(indexLayer())?'Shared KV':'KV link']],[[G,'Accepted'],[R,'Pruned']],[[W,'Host RAM'],[G,'GPU'],[A,'Shared KV']]][view]
}
function deepZoom(q,s,id){
  const {Hn,Mn,En,K,routed}=arch(),k=source.layers[layer],kvs=k.startsWith('KVS'),eng=arch().engram.includes(layer)
  const sub=!micro&&stageSize.w<=1366?(kvs?'Indexer 512':k==='IDX'?'Shared KV':eng?'Engram · 128':'Window 128')+(stageSize.w<=1160&&stageSize.w>940?'':'  /  '+(route().length?K+' + 1 experts':'Route unavailable')):!micro?(kvs?'KV source · indexer 512 · '+(layer<arch().boundary?'2×':'1×')+' KV':k==='IDX'?'Sparse indexer · 512 of shared KV':eng?'Engram · window 128 · 4 streams':'Window 128 · 4 HC streams')+'  /  '+(route().length?K+' routed + 1 shared':'Route unavailable'):
    micro==='expert'?(rank===SH()?'Shared':routed)+'  /  '+Hn+' → '+Mn+' → '+Hn:
    micro==='router'?s.logits?En+' scores (√softplus + bias)   →   Top '+K+'   →   Unbiased × 1.5':'Top '+K+' by recorded share   /   '+(source.experts-K)+' excluded · schematic, no logits':
    q?(s.attn?realGPU()?'Real attention beams':'Attention beams':'Indexer budget')+'   /   512 groups   /   shared KV':'128-token window   /   shared KV   /   schematic'
  const prov=!micro?q?provenance(!!s.pages,'groups'):'Architecture':micro==='expert'?provenance(!!s.channels?.[id],'channels'):micro==='router'?provenance(!!s.logits,'scores'):q?s.pages?provenance(true,'groups'):'Budget only':'Architecture'
  if(view!==1)return
  txt('h1',micro?micro==='expert'?'SwiGLU expert':micro==='router'?'Expert selection':q?'Sparse indexer':'Sliding window':DEEP_NAMES[k]??k)
  html('#subtitle',ruled(sub)+'<i class="sep"><span class="sr"> / </span></i>'+provBadge(micro==='router'&&!s.logits?'Schematic profile':prov))
  const lg=micro==='expert'?['Positive','Negative']:micro==='router'?['Recorded weights','Top '+K+' profile']:!micro?['Routed',q?'KV + shared':'Shared']:q?['Readout','Selected KV']:['Window','Shared KV']
  html('#legend',compare&&!micro?'<span><i class="green"></i>Token A</span><span><i class="pink"></i>Token B</span><span><i></i>Shared expert</span>':'<span><i class="green"></i>'+lg[0]+'</span><span><i class="pink"></i>'+lg[1]+'</span>')
  if(micro==='expert'&&$('#rank')&&!$('#rank').matches(':focus'))Array.from($('#rank').options).forEach((el,i)=>{el.textContent=expName(i)})
}
