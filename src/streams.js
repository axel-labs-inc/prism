// Prism · DeepSeek-V4.1-Flash (4 Streams). A C=4 run on 4× RTX PRO 6000 drives Verify, the rails
// and all four panes. Its stack is schematic. Inspect layers switches to a separate one-GPU recording. Each round offers 1 to 7 DSpark
// drafts; the target accepts a prefix of them and adds its own token, and only those accepted tokens ride the rail. The
// rejected drafts, recorded word for word in rejected_tokens, die at Verify.
let C4=null,fourUp=false,stageClock=0,stageCam=null,filmSpread=null,stageT=0,vClock=T=>T
const QS={W:2.6,capH:.74,textH:3.7,py:1.48,lane:.52,turn2:.42,port:.055,lead:7.5,xs:.26,dz:2.6,turn:-.38,lift:.5,flight:.62,cols:32,floorY:-3.45,slots:8,fresh:.16,tau:.075,D:34,aim:[.72,.1]}
const C4_SHORT=['CUDA Blackwell GEMM','Rust Lock-Free MPMC','PCIe Gen5 Collective','Raft Consensus']
const C4_HOLD=2.6
const ARROWS=new Set(['→','←','↔','⇒','⟶'])

// Inspector fold: probabilities and the logit lens stay folded until asked for.
{const b=$('#moreFold');if(b)b.onclick=()=>{const on=document.body.classList.toggle('more');b.setAttribute('aria-expanded',on);b.textContent=on?'Fold probabilities':'Probabilities and logit lens'}}

// ---------- Recording ----------
function adaptStreams(raw){
  requireThat(raw&&raw.kind==='multi_stream_dspark'&&raw.truth==='RECORDED TRACE','choose a recorded multi-stream DSpark trace')
  requireThat(Array.isArray(raw.streams)&&raw.streams.length===4,'expected four streams')
  requireThat(raw.model===deepseekShape.model&&raw.concurrency===4&&raw.version===2,'expected DeepSeek four-stream v2')
  requireThat(raw.revision==='1589ebaad349'&&raw.hardware==='4x NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB GDDR7)'&&
    raw.weights_unmodified===true&&[raw.p50_user_tps,raw.p10_user_tps,raw.max_tokens_per_stream,raw.wall_agg_tps].every(Number.isFinite),'unsupported four-stream recording')
  const streams=raw.streams.map((s,k)=>{
    requireThat(Array.isArray(s.rounds)&&s.rounds.length>0&&typeof s.title==='string','stream '+k+' has no rounds')
    let prev=-Infinity,n=0,text=''
    const rounds=s.rounds.map(r=>{
      requireThat(Number.isFinite(r.t_ms)&&r.t_ms>=0&&r.t_ms>prev&&Number.isFinite(r.dt_ms),'stream '+k+' clock regressed');prev=r.t_ms
      // v2 round: offered drafts (1 to 7), the accepted prefix, the target's own token, and every rejected draft word.
      const o=r.offered,a=r.accepted_drafts,str=x=>Array.isArray(x)&&x.every(w=>typeof w==='string')
      requireThat(Number.isInteger(o)&&o>=1&&o<QS.slots&&Number.isInteger(a)&&a>=0&&a<=o,'offered or accepted drafts out of range')
      requireThat(r.accepted_len===a+1&&r.pruned_slots===o-a,'accepted length or pruned slots disagree with the drafts')
      requireThat(str(r.tokens)&&r.tokens.length===a+1&&str(r.draft_tokens)&&r.draft_tokens.length===o&&str(r.rejected_tokens)&&r.rejected_tokens.length===o-a,'round shape')
      requireThat(r.tokens.slice(0,a).every((w,i)=>w===r.draft_tokens[i])&&r.rejected_tokens.every((w,i)=>w===r.draft_tokens[a+i]),'drafts disagree with tokens')
      const c0=text.length
      text+=r.tokens.join('');n+=r.accepted_len
      return {t:r.t_ms/1000,dt:r.dt_ms,al:r.accepted_len,a,offered:o,c0,c1:text.length,n,tok:r.tokens.slice(),rej:r.rejected_tokens.slice()}
    })
    requireThat(s.id===k&&Number.isInteger(s.completion_tokens)&&s.completion_tokens>=n&&Number.isFinite(s.decode_tps)&&Number.isFinite(s.ttft_ms)&&Number.isFinite(s.mean_accepted_len)&&Number.isFinite(s.median_round_ms),'invalid stream receipt')
    const lines=wrapText(text,QS.cols),starts=Int32Array.from(lines,l=>l[0])
    return {id:s.id??k,title:s.title,short:C4_SHORT[k]??s.title,prompt:s.prompt_tokens,receiptTokens:s.completion_tokens,ttft:s.ttft_ms/1000,
      wall:s.wall_s,tps:s.decode_tps,meanAL:s.mean_accepted_len,roundMs:s.median_round_ms,rounds,text,lines,starts,
      tokens:n,end:rounds.at(-1).t,first:rounds[0].t}
  })
  const end=Math.max(...streams.map(s=>s.end)),first=Math.min(...streams.map(s=>s.first))
  // Lockstep ticks: the four streams' rounds that leave Verify together (identical timestamp), in order.
  const ev=[];streams.forEach((s,k)=>s.rounds.forEach((r,i)=>ev.push([r.t,k,i])));ev.sort((a,b)=>a[0]-b[0])
  const ticks=[]
  for(const [t,k,i] of ev){const g=ticks.at(-1);if(g&&t===g.t&&g.idx[k]<0)g.idx[k]=i;else{const idx=[-1,-1,-1,-1];idx[k]=i;ticks.push({t,idx})}}
  const count=f=>streams.reduce((a,s)=>a+s.rounds.reduce((b,r)=>b+f(r),0),0)
  const rejRounds=count(r=>r.rej.length?1:0),offered=count(r=>r.offered),rejected=count(r=>r.rej.length)
  requireThat(count(()=>1)===raw.total_verify_rounds&&count(r=>r.al)===raw.total_committed_in_rounds&&
    offered===raw.total_offered_drafts&&rejected===raw.total_rejected_drafts&&offered-rejected===raw.total_accepted_drafts&&
    streams.reduce((n,s)=>n+s.receiptTokens,0)===raw.total_completion_tokens&&Number.isFinite(raw.wall_s)&&raw.wall_s>0&&
    Math.abs(raw.total_completion_tokens/raw.wall_s-raw.wall_agg_tps)<.1,'inconsistent four-stream totals')
  return {raw,streams,end,first,ticks,rejRounds,offered,rejected,unmodified:raw.weights_unmodified===true,model:raw.model,rev:raw.revision,hardware:raw.hardware,precision:raw.precision,concurrency:raw.concurrency,
    wall:raw.wall_s,agg:raw.wall_agg_tps,p50:raw.p50_user_tps,p10:raw.p10_user_tps,total:raw.total_completion_tokens,
    method:raw.speculative_method,sha:raw.source_trace_sha256,paired:raw.paired_receipts??{},tokens:streams.reduce((a,s)=>a+s.tokens,0)}
}
// Soft wrap at word boundaries in a fixed monospace column; hard newlines start a new line. Lines hold [start, end) indices.
function wrapText(text,cols){
  const out=[];let a=0
  while(a<text.length){
    let nl=text.indexOf('\n',a);if(nl<0)nl=text.length
    if(nl-a<=cols){out.push([a,nl]);a=nl+1;continue}
    let cut=text.lastIndexOf(' ',a+cols)
    if(cut<=a)cut=a+cols
    out.push([a,cut]);a=text[cut]===' '?cut+1:cut
  }
  if(!out.length||text.endsWith('\n'))out.push([text.length,text.length])
  return out
}
// Rounds landed by run time R (t ≤ R), and the line holding character c.
const landed=(s,R)=>{let lo=0,hi=s.rounds.length;while(lo<hi){const m=(lo+hi)>>1;if(s.rounds[m].t<=R)lo=m+1;else hi=m}return lo}
const lineAt=(s,c)=>{let lo=0,hi=s.starts.length-1;while(lo<hi){const m=(lo+hi+1)>>1;if(s.starts[m]<=c)lo=m;else hi=m-1}return lo}
const tokensBy=(s,R)=>{const i=landed(s,R);return i?s.rounds[i-1].n:0}
// Live counters read only the itemized rounds: tokens in the 1 s window ending at R.
const rolling=(s,R)=>R<=0?0:tokensBy(s,R)-tokensBy(s,R-1)
function streamState(s,R){
  const i=landed(s,R),r=s.rounds[i-1],c=r?r.c1:0,done=i===s.rounds.length&&R>=s.end
  return {i,r,c,done,n:r?r.n:0,tps:rolling(s,R)}
}

// ---------- Stage geometry ----------
// The four panes share nearly one x and fan wide front to back in z (stream 1 nearest, stream 4 farthest), each turned
// toward the orbit and centred on Verify's height. Every rail pours down out of Verify to a floor lane beneath the panes,
// runs to its own pane, turns up and climbs the pane's left edge into the port at its vertical centre: no rail ever
// crosses a pane's header or its text.
const verifyX=()=>plate(39)+1.89+.96+2
// A point on pane k's plane: u across from its left edge, y up from the cap line (the pane's centre sits at world y = 0).
const paneAt=(p,u,y)=>[p.x+u*cos(p.fan),y+QS.py,p.z-u*sin(p.fan)]
const laneY=()=>QS.py-QS.textH-QS.lane
function stageLayout(){
  const V=verifyX()
  const panes=many(4,k=>{
    const p={k,x:V+QS.lead-k*QS.xs,z:(1.5-k)*QS.dz,fan:QS.turn}
    p.top=paneAt(p,QS.W/2,QS.capH);p.mid=paneAt(p,QS.W/2,(QS.capH-QS.textH)/2)
    // The port sits in the pane's empty left margin at its vertical centre, a hair in front of the glass, so the climbing
    // rail only ever crosses its own pane's margin.
    const e=paneAt(p,QS.port,(QS.capH-QS.textH)/2)
    p.port=[e[0]+.03*sin(p.fan),e[1],e[2]+.03*cos(p.fan)]
    return p
  })
  const c=[0,1,2].map(i=>panes.reduce((a,p)=>a+p.mid[i],0)/4)
  return {V,panes,center:c,floor:[c[0]-1.5,QS.floorY,0]}
}
function stagePoints(L,tight=false){
  const pts=tight?[]:[[L.V,.7,0],[L.V,-.7,0],[L.V+1.05,laneY(),0]]
  for(const p of L.panes){for(const u of [0,QS.W])for(const y of [QS.capH,-QS.textH])pts.push(paneAt(p,u,y));pts.push([p.port[0],laneY(),p.port[2]])}
  return pts
}
// Rails: one path per stream, sampled once per layout with an arc-length table. All four pour out of Verify's face
// together, reach the floor lane, splay to their panes and arrive along the pane's own direction, then a quarter turn
// lifts each one up the pane's left edge into its port.
let railCache=null
function rails(L){
  if(railCache?.V===L.V)return railCache.list
  const yF=laneY(),r=QS.turn2
  const list=L.panes.map(p=>{
    const d=[cos(p.fan),0,-sin(p.fan)],P=p.port,C=[P[0]-r*d[0],yF,P[2]-r*d[2]],pts=[]
    const cub=(a,b,c,e,n,skip)=>{for(let i=skip?1:0;i<=n;i++){const t=i/n,u=1-t;pts.push([0,1,2].map(j=>u*u*u*a[j]+3*u*u*t*b[j]+3*u*t*t*c[j]+t*t*t*e[j]))}}
    const A=[L.V+.16,0,0],Q=[L.V+1.05,yF,0],D=Math.hypot(C[0]-Q[0],C[2]-Q[2])
    cub(A,[A[0]+.5,0,0],[Q[0]-.5,yF,0],Q,22)
    cub(Q,[Q[0]+D*.4,yF,0],[C[0]-D*.4*d[0],yF,C[2]-D*.4*d[2]],C,44,true)
    for(let i=1;i<=12;i++){const a=i/12*pi/2;pts.push([C[0]+r*sin(a)*d[0],yF+r*(1-cos(a)),C[2]+r*sin(a)*d[2]])}
    for(let i=1;i<=10;i++)pts.push([P[0],mix(yF+r,P[1],i/10),P[2]])
    const acc=[0]
    for(let i=1;i<pts.length;i++)acc.push(acc[i-1]+Math.hypot(pts[i][0]-pts[i-1][0],pts[i][1]-pts[i-1][1],pts[i][2]-pts[i-1][2]))
    return {pts,acc,len:acc.at(-1)}
  })
  railCache={V:L.V,list}
  return list
}
function railAt(r,s){
  s=cap(s,0,r.len)
  let lo=0,hi=r.acc.length-1
  while(hi-lo>1){const m=(lo+hi)>>1;if(r.acc[m]<=s)lo=m;else hi=m}
  const f=(s-r.acc[lo])/((r.acc[hi]-r.acc[lo])||1),a=r.pts[lo],b=r.pts[hi]
  return [mix(a[0],b[0],f),mix(a[1],b[1],f),mix(a[2],b[2],f)]
}
// Target-centred projection: proj = (v · right, v · up) · D / depth, independent of scale.
function projector(yaw,tilt,D,T){
  const cy=cos(yaw),sy=sin(yaw),ct=cos(tilt),st=sin(tilt),dir=[-sy*ct,st,cy*ct],right=[cy,0,sy],up=[sy*st,ct,-cy*st]
  return p=>{const v=[p[0]-T[0],p[1]-T[1],p[2]-T[2]],d=D-(v[0]*dir[0]+v[1]*dir[1]+v[2]*dir[2]),k=D/d
    return [(v[0]*right[0]+v[2]*right[2])*k,(v[0]*up[0]+v[1]*up[1]+v[2]*up[2])*k]}
}
function boxOf(pts,f){
  let a=Infinity,b=-Infinity,c=Infinity,d=-Infinity
  for(const p of pts){const [x,y]=f(p);a=Math.min(a,x);b=Math.max(b,x);c=Math.min(c,y);d=Math.max(d,y)}
  return {x0:a,x1:b,y0:c,y1:d}
}
function stageBox(yaw,tilt,D,T,tight){
  const L=stageLayout(),f=projector(yaw,tilt,D,T??L.center)
  return {L,f,...boxOf(stagePoints(L,tight),f)}
}
// The free frame for the stage: below the lockup and telemetry, inside the drawer while it is open.
// In the explorer the heading and the pose bar stay, so the stage fits between the subtitle and the controls. In the film
// the caption owns the upper left: points that would sit under it must clear its box (nx, ny).
function stageRegion(){
  const {w,h}=stageSize,top=inset.t+88,right=w-inset.r
  if(capture)return {l:40,r:right-40,t:top,b:h-34,nx:capBox.r+28,ny:capBox.b+22}
  const sb=stage.getBoundingClientRect(),edge=(sel,side)=>{const e=$(sel),r=e&&!e.hidden&&e.offsetWidth?e.getBoundingClientRect():null;return r?r[side]-sb.top:null}
  // With Verify expanded the heading steps back, so the tree may rise to just under the telemetry pill.
  const sub=verifyOpen?edge('.tele','bottom'):edge('#subtitle','bottom'),opt=(!verifyOpen&&edge('#legend','top'))||edge('#options','top')
  const t=Math.max(top,sub==null?top:sub+(verifyOpen?22:28))
  // On short windows, reclaim the spare margin above the controls before shrinking the stage to zero.
  const b=Math.min(Math.max(h-inset.b-34,t+120),opt==null?h:opt-22)
  return {l:40,r:right-40,t:Math.min(t,b-96),b}
}
// Place projected points (unit scale, y up) at scale s: centred, then pushed down just enough that anything under the
// caption clears it. The push weighs each point by a soft ramp across the caption's right edge, so the framing stays
// continuous as points slide past it. Returns the screen offset and whether everything fits.
function placeAt(P,s,R){
  let a=Infinity,b=-Infinity,c=Infinity,d=-Infinity
  for(const [x,y] of P){a=Math.min(a,x);b=Math.max(b,x);c=Math.min(c,y);d=Math.max(d,y)}
  const cx=(R.l+R.r)/2-s*(a+b)/2,cy0=(R.t+R.b)/2+s*(c+d)/2,room=R.b+s*c-cy0
  let need=0
  if(R.nx!=null)for(const [x,y] of P){const k=cap((R.nx+60-(cx+s*x))/120);need=Math.max(need,k*(R.ny-(cy0-s*y)))}
  const ok=s*(b-a)<=R.r-R.l+.5&&s*(d-c)<=R.b-R.t+.5&&need<=room+.5
  return {cx,cy:cy0+Math.max(0,Math.min(need,room)),ok}
}
function fitPoints(P,R,scale){
  if(scale!=null){const q=placeAt(P,scale,R);return {scale,cx:q.cx,cy:q.cy}}
  let lo=0,hi=4000
  for(let i=0;i<34;i++){const m=(lo+hi)/2;if(placeAt(P,m,R).ok)lo=m;else hi=m}
  const q=placeAt(P,lo,R)
  return {scale:lo,cx:q.cx,cy:q.cy}
}
// Screen placement of a target T for the stage at a given scale (or the scale that fits).
function stageFit(yaw,tilt,D,scale,T,tight){
  const L=stageLayout(),f=projector(yaw,tilt,D,T??L.center),F=fitPoints(stagePoints(L,tight).map(f),stageRegion(),scale)
  return {scale:F.scale,cx:F.cx,cy:F.cy,f}
}
// Fixed stage scale for an orbit: the tightest fit across its yaw and tilt range, so the orbit never pumps the zoom.
function orbitFitScale(keys,full=true,tight=false){
  const keep=inset.r;if(full)inset.r=0
  let s=Infinity
  for(const [y,t] of keys)s=Math.min(s,stageFit(y,t,QS.D,undefined,undefined,tight).scale)
  inset.r=keep
  return s
}
// Explorer framing at one pose: the biggest stage that clears the heading's text on the left and the telemetry pill
// above it, sitting on the pose bar. Returns the scale and where the orbit target lands on screen.
const explorerD=QS.D*2
function explorerFit(yaw,tilt){
  const L=stageLayout(),f=projector(yaw,tilt,explorerD,L.center),R=stageRegion(),sb=stage.getBoundingClientRect(),rg=document.createRange()
  const ext=sel=>{const e=$(sel);if(!e||e.hidden||!e.offsetWidth)return null;rg.selectNodeContents(e);const r=rg.getBoundingClientRect();return r.width?r:null}
  const headR=Math.max(0,...['h1','#subtitle','#crumb'].map(ext).filter(Boolean).map(r=>r.right-sb.left))+28
  const tele=$('.tele')?.getBoundingClientRect(),t0=tele?tele.bottom-sb.top+26:R.t
  const pts=[[L.V-1,0,-1]]
  for(const p of L.panes){for(let i=0;i<=4;i++)pts.push(paneAt(p,QS.W*i/4,QS.capH));for(const u of [0,QS.W])pts.push(paneAt(p,u,-QS.textH));pts.push([p.port[0],laneY(),p.port[2]])}
  const P=pts.map(f),minx=Math.min(...P.map(p=>p[0])),maxx=Math.max(...P.map(p=>p[0])),miny=Math.min(...P.map(p=>p[1]))
  const fits=(s,cx,cy)=>P.every(([px,py])=>{const x=cx+s*px,y=cy-s*py;return y>=(x<headR?R.t:t0)})
  let lo=1,hi=600,best=null
  for(let it=0;it<28;it++){
    const s=(lo+hi)/2,cy=R.b+s*miny,a=R.l-s*minx,b=R.r-s*maxx
    let ok=null
    if(b>=a)for(let k=0;k<=32&&ok===null;k++){const cx=mix(a,b,.5+(k%2?1:-1)*Math.ceil(k/2)/32);if(fits(s,cx,cy))ok=cx}
    if(ok===null)hi=s;else{lo=s;best={scale:s,at:[ok,cy]}}
  }
  return best
}
// Pull back from the output panes far enough to see the input, stack, Verify and every lane.
// A longer camera distance keeps the near end of the stack from filling the frame.
function streamsOverview(L,R,scale){
  const pts=stagePoints(L),g=lattice()
  pts.push([plate(0)-4.25,0,0])
  for(const l of [0,39])for(const y of [-g.h-1,g.h+1])for(const z of [-g.d,g.d])pts.push([plate(l),y,z])
  const {x0,x1,y0,y1}=boxOf(pts,projector(yaw,tilt,explorerD,L.center))
  const fit=Math.min((R.r-R.l)/(x1-x0),(R.b-R.t)/(y1-y0),scale*MIN_ZOOM)
  return {yaw,tilt,minZoom:fit/scale,at:[(R.l+R.r-fit*(x0+x1))/2,(R.t+R.b+fit*(y0+y1))/2]}
}
// Framings the camera blends between: the four panes (fan) and Expanded Verify (the tree, owning the stage).
function fanFrame(yaw,tilt,D,scale,tight=false){
  const L=stageLayout(),S=stageFit(yaw,tilt,D,scale,L.center,tight)
  return {T:L.center,scale:S.scale,at:[S.cx,S.cy]}
}
function treeFrame(yaw,tilt,D){
  const T=treeCentre(),f=projector(yaw,tilt,D,T),F=fitPoints(treePoints().map(f),stageRegion())
  return {T,scale:F.scale*.97,at:[F.cx,F.cy]}
}
// Camera override: blend Prism's own framing toward the stage by w. Called from camera().
// The film's framing is computed here, at camera time, after the frame's layout has settled: never from seek history.
function stageCamera(scaleP,cxP,cyP){
  const c=stageCam.film!=null?filmFrame(stageCam.film,stageCam.w):stageCam
  const w=c.w,D=c.D,T=c.T??stageLayout().center,Tw=T.map(v=>v*w)
  const o=projector(yaw,tilt,D,Tw)([0,0,0]),cxO=cxP-scaleP*o[0],cyO=cyP+scaleP*o[1]
  const s=c.scale*zoom
  let at=c.at
  if(!at){const S=stageFit(yaw,tilt,D,s,Tw);at=[S.cx,S.cy]}
  return {T:Tw,D,scale:Math.exp(mix(Math.log(scaleP),Math.log(s),w)),cx:mix(cxO,at[0]+panX,w),cy:mix(cyO,at[1]+panY,w)}
}

// ---------- Clocks ----------
// One timeline T (film seconds, or explorer seconds since the loop began) and one verify clock: vClock(T) is the run time
// whose rounds have just left Verify. A round departs at the T where vClock reaches its recorded time, rides its rail for
// QS.flight seconds and lands. The panes and the pill read the landing clock vClock(T - flight).
function vInv(R,T){
  let lo=T-QS.flight-1.2,hi=T
  if(vClock(lo)>=R)return lo
  for(let i=0;i<26;i++){const m=(lo+hi)/2;if(vClock(m)>=R)hi=m;else lo=m}
  return hi
}
const landAge=r=>stageT-vInv(r.t,stageT-QS.flight)-QS.flight
// Lockstep ticks: the cycle the expanded card is showing at verify clock R, and how far through it is (0 to 1).
function vcCycle(R){
  const T=C4.ticks
  let lo=0,hi=T.length
  while(lo<hi){const m=(lo+hi)>>1;if(T[m].t<=R)lo=m+1;else hi=m}
  if(lo>=T.length)return {j:T.length-1,q:1}
  const prev=lo?T[lo-1].t:T[lo].t-.0104
  return {j:lo,q:cap((R-prev)/(T[lo].t-prev))}
}

// ---------- Drawing ----------
const stLines=batch('lines',-1.6),stDots=batch('dots',-1.5)
const ROSE=[216/255,100/255,140/255]
let stageRail=1,stagePane=1,orbitDrawer=0
function stLine(a,b,c,al){stLines.vertex(a,c,al,1,-1);stLines.vertex(b,c,al,1,-1)}
// Point sizes in CSS pixels, independent of Prism's zoom magnifier.
function stDot(p,c,px,al){stDots.vertex(p,c,al,px/uniforms.magnify.value)}
function glassMesh(order){
  const cv=document.createElement('canvas'),ctx=cv.getContext('2d',{willReadFrequently:true})
  const tex=new T.CanvasTexture(cv)
  // The bundled Three build exports no filter names: 1008 is LinearMipmapLinearFilter, 1006 LinearFilter.
  tex.generateMipmaps=true;tex.minFilter=1008;tex.magFilter=1006
  tex.anisotropy=renderer.capabilities.getMaxAnisotropy()
  const mat=new T.ShaderMaterial({transparent:true,depthWrite:true,depthTest:true,uniforms:{map:{value:tex},fade:{value:1}},
    vertexShader:'varying vec2 vUv; void main(){ vUv=uv; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }',
    fragmentShader:'uniform sampler2D map; uniform float fade; varying vec2 vUv; void main(){ vec4 c=texture2D(map,vUv,-.6); c.a*=fade; if(c.a<.035)discard; gl_FragColor=c; }'})
  const geo=new T.BufferGeometry(),mesh=new T.Mesh(geo,mat)
  mesh.renderOrder=order;mesh.frustumCulled=false;mesh.visible=false;scene.add(mesh)
  const quad=(x0,x1,y0,y1)=>{geo.setAttribute('position',new T.Float32BufferAttribute([x0,y0,0,x1,y0,0,x1,y1,0,x0,y0,0,x1,y1,0,x0,y1,0],3));geo.setAttribute('uv',new T.Float32BufferAttribute([0,0,1,0,1,1,0,0,1,1,0,1],2))}
  return {cv,ctx,tex,mat,mesh,quad,u:0}
}
const panes=[]
function stageMeshes(){
  if(panes.length)return
  for(let k=0;k<4;k++){const g=glassMesh(-8);g.quad(0,QS.W,-QS.textH,QS.capH);panes.push({k,...g})}
}
// Texture density follows the stage's on-screen scale so the type stays crisp at the film's resolution and at @2x.
// One density per mode, from the largest scale the stage reaches, so a seek never depends on the frames before it.
// A size change reallocates the texture: its GPU storage is immutable.
function paneDensity(pxPerUnit){
  if(!Number.isFinite(pxPerUnit))pxPerUnit=120
  const u=Math.min(480,Math.max(120,8*Math.round(pxPerUnit*1.4/8)))
  for(const p of panes)if(p.u!==u){p.u=u;p.cv.width=Math.round(QS.W*u);p.cv.height=Math.round((QS.capH+QS.textH)*u);p.tex.dispose()}
}
function stageFrame(){
  stLines.reset();stDots.reset()
  const show=fourUp&&C4&&(stageRail>0||vcOpen>0)&&view===0&&depth<.02
  for(const p of panes)p.mesh.visible=false
  if(!show){stLines.commit();stDots.commit();treeTags(null);return}
  const L=stageLayout(),RL=rails(L),T=stageT,Rv=vClock(T),Rp=vClock(T-QS.flight),keep=opacity;opacity=1
  // Expanded Verify owns the stage: while it is open the rails and the panes step back.
  const te=easing(vcOpen),rail=stageRail*(1-te),pane=stagePane*(1-te)
  // Floor: the dot-matrix horizon continues under the panes at Prism's own floor height, on its grid.
  const fx=Math.round(L.floor[0]),fy=QS.floorY,fr=cap(pane*1.6)
  if(fr>0)for(let i=-18;i<=18;i++)for(let j=-18;j<18;j++){
    const a=.07*cap(1-(i*i+j*j)/260)*fr
    if(a<=0)continue
    stLine([fx+i,fy,j],[fx+i,fy,j+1],S,a);stLine([fx+j,fy,i],[fx+j+1,fy,i],S,a)
  }
  // Rails draw out of Verify: a soft ivory core with a faint green underglow.
  for(const r of RL){
    const tip=r.len*rail
    let prev=r.pts[0]
    for(let i=1;i<r.pts.length&&r.acc[i-1]<tip;i++){
      const q=r.acc[i]<=tip?r.pts[i]:railAt(r,tip)
      stLine(prev,q,W,.42);stLine([prev[0],prev[1]-.016,prev[2]],[q[0],q[1]-.016,q[2]],G,.2);stLine([prev[0],prev[1]+.016,prev[2]],[q[0],q[1]+.016,q[2]],G,.08)
      prev=q
    }
    if(rail>0&&rail<1)stDot(prev,W,9,.9)
  }
  // Bursts: only accepted tokens travel. Each round leaves Verify as one luminous burst whose length and brightness are its
  // recorded accepted length, glides down its rail and lands at its pane's port at its recorded time. Rejected drafts die
  // at Verify, so nothing else rides the rails.
  const gap=.052
  for(const p of L.panes){
    const s=C4.streams[p.k],r0=RL[p.k]
    if(rail>0)for(let i=landed(s,Rp);i<s.rounds.length&&s.rounds[i].t<=Rv;i++){
      const r=s.rounds[i],u=(T-vInv(r.t,T))/QS.flight
      if(u<0||u>1)continue
      const sPos=r0.len*(u*.62+.38*(1-(1-u)**2))
      if(sPos>r0.len*rail)continue
      const k=r.al/QS.slots,head=railAt(r0,sPos),tail=railAt(r0,sPos-(r.al-1)*gap-.02)
      stLine(tail,head,G,.22+.5*k)
      for(let j=0;j<r.al;j++){const q=railAt(r0,sPos-j*gap);stDot(q,G,7.5,.05+.06*k);stDot(q,j?G:W,j?2.9:3.4,.62+.35*k)}
      stDot(head,G,13+10*k,.035+.07*k)
    }
    // The port: a steady green node on the pane's left edge, and a crisp commit pulse per landing.
    if(pane>0){
      const last=s.rounds[landed(s,Rp)-1],age=last?landAge(last):Infinity,a=age<.14?1-age/.14:0,e=pane
      stDot(p.port,G,5.4,.75*e);stDot(p.port,G,14,.08*e)
      if(a>0){stDot(p.port,G,30,.22*a*e);stDot(p.port,W,7.5,.9*a*e)}
      p.flash=a
    }
  }
  // Verify flashes as each recorded round departs; the four streams' rounds leave in lockstep.
  const ti=vcCycle(Rv).j-1
  if(ti>=0&&rail>0){const age=T-vInv(C4.ticks[ti].t,T);if(age>=0&&age<.08)stDot([L.V,0,0],G,30,(.1+.24*(1-age/.08))*(1-te))}
  if(vcOpen>0)treeDraw(L);else treeTags(null)
  stLines.commit();stDots.commit()
  opacity=keep
  if(pane>0){
    stageMeshes();paneDensity((capture?orbitScaleAt(ORBIT.T):Math.max(interactiveScale?.scale??0,stageSize.scale)*Math.min(2,Math.max(1,zoom)))*stageSize.ratio)
    const rise=1-easing(stagePane)
    for(const p of panes){
      const pp=L.panes[p.k]
      p.mesh.position.set(pp.x,QS.py-.55*rise,pp.z);p.mesh.rotation.set(0,pp.fan,0);p.mesh.updateMatrixWorld()
      p.mat.uniforms.fade.value=pane;p.mesh.visible=true
      paneDraw(p,C4.streams[p.k],capture?Rp:stageClock,pp.flash??0)
      p.tex.needsUpdate=true
    }
  }
}
// Static stage parts that belong to the rebuilt scene: the fibers from the output token to the Verify port and its label.
// The fibers follow the backbone when it steps back; the Verify emitter itself never does.
function stageStatic(right){
  if(!fourUp||!C4||(stageRail<=0&&vcOpen<=0))return
  const V=verifyX(),keep=opacity,g=ghost
  opacity=keep*cap(Math.max(stageRail,vcOpen)*3)
  for(let j=0;j<12;j++){const t=2*pi*j/12;curve(right,[V-.14,.55*cos(t),.55*sin(t)],j%3?G:W,.36,j/12,0,12)}
  ghost=1
  slab([V,0,0],.26,.92,.92,G,.9,8)
  lens([V,0,0],G,9)
  const n=x=>x.toLocaleString('en-US')
  pick([V,0,0],[.4,2,2],{stage:true,verify:true,title:'Verify · DSpark',dims:C4.concurrency+' streams · lockstep rounds',desc:'Each round, DSpark offers 1 to 7 draft tokens per stream and the target model checks all four chains and adds its own token in one batched forward pass. Accepted tokens leave on that stream’s rail; rejected drafts die here.',metric:n(C4.rejected)+' of '+n(C4.offered)+' offered drafts rejected · every word recorded'})
  if(vcOpen>.5)pick(treeCentre(),[TR.x0+8*TR.dx+TR.gap+TR.tail+1.2,4.8,1.6],{stage:true,verify:true,title:'Expanded Verify',dims:'Root, D01 to D07, Target · 4 streams',desc:'Recorded verification rounds: drafts grow along each track, accepted drafts turn green, rejected drafts bend off on rose arcs with their recorded words, and the target’s own token lights the Target orb.',metric:'Slow motion · recorded rounds'})
  if(vcOpen<.5)tag([V,1.05,-.95],'Verify',G,.2,.95,capture?'':'verify')
  ghost=g
  if(stagePane>.5&&vcOpen<.5)for(const p of stageLayout().panes){
    const s=C4.streams[p.k]
    const hit=pick(p.mid,[QS.W,QS.capH+QS.textH,.1],{stage:true,lane:p.k,title:s.title,dims:'Stream '+(p.k+1)+' · C='+C4.concurrency+' · 4× RTX PRO 6000',
      desc:n(s.rounds.length)+' verify rounds carry '+n(s.tokens)+' itemized tokens. Time to first token '+fmt(s.ttft*1000,1)+' ms. Mean accepted length '+fmt(s.meanAL,2)+', median round '+fmt(s.roundMs,2)+' ms.',
      metric:'Recorded decode '+fmt(s.tps,2)+' tok/s'})
    if(hit){hit.rotation.y=p.fan;hit.updateMatrixWorld()}
  }
  opacity=keep
}

// ---------- Expanded Verify ----------
// Clicking Verify (or beat 5A of the film) zooms into it in 3D: the backbone steps back and Verify owns the obsidian
// stage. Luminous fibers branch out of the Verify emitter into four tracks, one per stream, over column guides for Root,
// D01 to D07 and Target. One recorded lockstep round plays per 1.25 s: its DSpark drafts grow along each track, the target
// model checks all four chains in one pass, accepted drafts turn green, and from the first mismatch the rejected drafts
// bend off the axis on rose arcs into crossed squares that carry their recorded words, then snap off. The target's own
// token lights the Target orb and the accepted run leaves along the track toward the stream's rail.
const TR={x0:1.3,dx:.7,gap:.32,ys:[1.575,.525,-.525,-1.575],zs:[.6,.2,-.2,-.6],drop:.5,back:.42,tail:.95,round:1.25,film:2}
const TR_NAMES=['CUDA','Rust','PCIe','Raft']
let vcOpen=0,verifyOpen=false,treeHTML=''
const trX=c=>verifyX()+TR.x0+c*TR.dx+(c>7?TR.gap:0)
const treeCentre=()=>[verifyX()+(TR.x0+8*TR.dx+TR.gap+TR.tail)/2+.25,-.1,0]
function treePoints(){
  const V=verifyX(),pts=[[V-.4,.8,0],[V-.4,-.8,0]]
  for(let c=0;c<=8;c++){pts.push([trX(c),TR.ys[0]+.66,TR.zs[0]]);pts.push([trX(c),TR.ys[3]-TR.drop-.8,TR.zs[3]-TR.back])}
  for(let k=0;k<4;k++)pts.push([trX(8)+TR.tail+1.05,TR.ys[k],TR.zs[k]])
  return pts
}
// The film plays curated rounds: the run's first lockstep round of all four streams, then the most readable rounds of the
// rest (every stream offering drafts, with accepted and rejected words that read as words), in run order.
let curated=null
function filmRounds(){
  if(curated?.C===C4)return curated.list
  const T=C4.ticks,A=T.findIndex(k=>k.idx.every(i=>i>=0)),clean=w=>!/[\n\t`*]/.test(w)&&w.trim().length>0&&w.length<=11
  const score=x=>x.idx.reduce((a,i,k)=>{const r=C4.streams[k].rounds[i],n=r.rej.length;return a+(r.a>=1)+(r.a>=2)+1.5*(n>=1)+(n>=2)+([...r.tok,...r.rej].every(clean)?1:-4)},0)
  const order=T.map((x,j)=>j>A&&x.idx.every(i=>i>=0)?[score(x),j]:null).filter(Boolean).sort((a,b)=>b[0]-a[0]||a[1]-b[1])
  const list=[A]
  for(const [,j] of order){if(list.length>=TR.film)break;if(list.every(p=>Math.abs(T[p].t-T[j].t)>=.5))list.push(j)}
  curated={C:C4,list:list.sort((a,b)=>a-b)}
  return curated.list
}
// The rounds on show, one per stream, and how far through each is (0 to 1); R is the run time, r the playback rate
// (1 is real time), h how far the tree has gone over to its high-speed look, flow and fan the phases of its moving beads.
// The explorer groups simultaneous rounds by timestamp. The film plays its first two curated rounds in slow motion, then
// from the end of the second the run clock carries on through the rounds that follow, easing from that slow rate up to
// real time between A0 and A1 and holding it until the tree folds.
function treeAt(){
  if(capture)return filmTreeAt(stageT)
  const j=currentTick(),tk=C4.ticks[j],next=C4.ticks[j+1]
  const q=playing&&next&&!reduced?mix(.4,.86,cap((stageClock-tk.t)/(next.t-tk.t))):.72
  return {rows:tk.idx.map(i=>({i,q})),R:tk.t,r:0,h:0,flow:0,fan:.55*stageT}
}
const roundMs=()=>Math.round(C4.streams.reduce((a,s)=>a+s.roundMs,0)/C4.streams.length)
const treeR0=()=>C4.streams.reduce((a,s)=>a+s.roundMs,0)/C4.streams.length/1000/TR.round
const treeRate=t=>t<=ORBIT.A0?treeR0():t>=ORBIT.A1?1:Math.exp(mix(Math.log(treeR0()),0,easing((t-ORBIT.A0)/(ORBIT.A1-ORBIT.A0))))
// Past about a twentieth of real time a round lasts a few frames, so each row settles to its verdict state (q 0.72).
const treeFast=r=>smooth(.02,.15,r)
// Integrals over the ramp by a fixed midpoint rule, so every value is a function of t alone.
function rampInt(t,f){const a=ORBIT.A0,b=Math.min(t,ORBIT.A1);if(b<=a)return 0;const n=96,d=(b-a)/n;let v=0;for(let i=0;i<n;i++)v+=f(a+(i+.5)*d);return v*d}
function filmTreeAt(t){
  const F=filmRounds(),T=C4.ticks
  if(t<ORBIT.A0){const x=(t-ORBIT.R0)/TR.round,n=x<1?0:1,tk=T[F[n]],q=x<0?0:cap(x-n);return {rows:tk.idx.map(i=>({i,q})),R:tk.t,r:treeR0(),h:0,flow:0,fan:.55*t}}
  const runR=x=>T[F[1]].t+rampInt(x,treeRate)+Math.max(0,x-ORBIT.A1),R=runR(t),r=treeRate(t)
  const hi=rampInt(t,x=>treeFast(treeRate(x)))+Math.max(0,t-ORBIT.A1)
  // Each stream shows the round it is building: the next one to leave Verify, at its own recorded time.
  const rowsAt=R=>C4.streams.map(s=>{const i=landed(s,R);if(i>=s.rounds.length)return {i:-1,q:1};const t0=i?s.rounds[i-1].t:s.rounds[i].t-.013;return {i,q:cap((R-t0)/(s.rounds[i].t-t0))}})
  return {rows:rowsAt(R),R,r,h:treeFast(r),flow:hi,fan:.55*t+2.2*hi,at:d=>rowsAt(runR(Math.max(ORBIT.A0,t-d)))}
}
// Camera-facing helpers: rings, crossed squares and fibers drawn into the stage batches.
function billboard(){const cy=cos(yaw),sy=sin(yaw),ct=cos(tilt),st=sin(tilt);return [[cy,0,sy],[sy*st,ct,-cy*st]]}
const bbAt=(p,B,x,y)=>[p[0]+x*B[0][0]+y*B[1][0],p[1]+x*B[0][1]+y*B[1][1],p[2]+x*B[0][2]+y*B[1][2]]
function stRing(p,r,c,al,B,n=30){if(al<=.004)return;let q=bbAt(p,B,r,0);for(let i=1;i<=n;i++){const a=2*pi*i/n,v=bbAt(p,B,r*cos(a),r*sin(a));stLine(q,v,c,al);q=v}}
function stCross(p,h,c,al,B,x=1){
  if(al<=.004)return
  const k=[[-h,-h],[h,-h],[h,h],[-h,h]].map(([a,b])=>bbAt(p,B,a,b))
  for(let i=0;i<4;i++)stLine(k[i],k[(i+1)%4],c,al)
  if(x>0){stLine(k[0],k[2],c,al*x);stLine(k[1],k[3],c,al*x)}
}
// A fiber from a to b leaving and arriving along the track (x), sampled into n segments.
function fib(a,b,n=16){const h=(b[0]-a[0])*.5;return many(n+1,i=>{const t=i/n,u=1-t;return [0,1,2].map(j=>u*u*u*a[j]+3*u*u*t*(a[j]+(j?0:h))+3*u*t*t*(b[j]-(j?0:h))+t*t*t*b[j])})}
function along(P,u){const x=cap(u)*(P.length-1),i=Math.min(P.length-2,Math.floor(x)),f=x-i;return P[i].map((v,j)=>mix(v,P[i+1][j],f))}
function strands(P,c,al,upto=1,glow=G){
  if(al<=.004||upto<=0)return
  const n=Math.max(1,Math.ceil(upto*(P.length-1)))
  const offs=[[0,0,1],[.022,.014,.32],[-.022,-.014,.32],[.011,-.028,.2],[-.011,.028,.2]]
  for(const [dy,dz,w] of offs){
    let q=[P[0][0],P[0][1]+dy,P[0][2]+dz]
    for(let i=1;i<=n;i++){
      const f=Math.min(1,upto*(P.length-1)-(i-1)),b=P[i],a=P[i-1],v=[mix(a[0],b[0],f),mix(a[1],b[1],f)+dy,mix(a[2],b[2],f)+dz]
      stLine(q,v,w===1?c:glow,al*w);q=v
    }
  }
}
// Token text as the tree shows it: a leading space drops, newlines and tabs read as escapes, blank tokens as a dot.
function showTok(w){if(!w.trim())return '·';return w.replace(/^ (?=\S)/,'').replace(/\n/g,'\\n').replace(/\t/g,'\\t')}
function treeDraw(L){
  const e=easing(vcOpen),V=L.V,B=billboard(),T=stageT,TA=treeAt(),tags=[],qf=q=>mix(q,.72,TA.h)
  const q0=qf((TA.rows.find(w=>w.i>=0)??{q:0}).q),E=[V+.14,0,0],fl=Math.exp(-(((q0-.275)/.022)**2))
  // The tree grows out of Verify as it opens and collapses back into it as it folds.
  const g0=mix(.06,1,e),Z=p=>[E[0]+(p[0]-E[0])*g0,E[1]+(p[1]-E[1])*g0,E[2]+(p[2]-E[2])*g0]
  // Verify glows while it owns the stage and flashes as the target pass runs.
  stDot(E,G,48,(.07+.06*TA.h)*e);stDot(E,G,110,(.03+.16*fl+.1*TA.h)*e);stDot(E,W,9,(.45+.5*fl+.3*TA.h)*e)
  // Column guides: hairlines behind the tracks and ticks on the floor.
  const compact=!capture&&innerWidth<=640
  const gy0=TR.ys[3]-TR.drop-.42,gy1=TR.ys[0]+.4
  for(let c=0;c<=8;c++){
    const x=trX(c)
    stLine(Z([x,gy0,-1.1]),Z([x,gy1,-1.1]),S,.05*e);stLine([x,QS.floorY,-1.7],[x,QS.floorY,1.7],S,.14*e)
    tags.push({p:Z([x,gy0-.1,-1.1]),s:c===0?'ROOT':c===8?'TARGET':compact?String(c):'D0'+c,cls:'col axis',a:.9*e,dx:compact?(c===0?-9:c===8?13:0):0})
  }
  // The corner tag reads slow motion with the run time, and switches to real time once the film's clock reaches 1×.
  const kp=Z([trX(8)+TR.tail+1.05,TR.ys[0]+.62,TR.zs[0]]),rt=capture?smooth(ORBIT.A1-.12,ORBIT.A1,T):0
  tags.push({p:kp,s:(capture?'Slowed '+slowK(Math.max(1.01,1/TA.r))+'× · recorded round · run ':runPace()+' · ')+fmt(TA.R*1000,1)+' ms',cls:'kick rt',a:e*(1-rt)})
  if(rt>0)tags.push({p:kp,s:'Real-time · '+roundMs()+' ms / round',cls:'kick rt',a:e*rt})
  // At real time each frame shows a new round, so two fading echoes (the rounds one and two frames back) give the chains
  // an afterglow instead of a strobe. Echoes draw geometry only; words and labels come from the current rounds.
  const eT=e,layers=[{rows:TA.rows,m:1}]
  if(TA.h>0&&TA.at)for(const [n,m] of [[1,.5],[2,.25]])layers.push({rows:TA.at(n/60),m:m*TA.h})
  for(let lay=layers.length-1;lay>=0;lay--)for(let k=0;k<4;k++)((e,main,rows)=>{
    const push=main?x=>tags.push({...x,lane:k}):()=>{}
    const y=TR.ys[k],z=TR.zs[k],R0=Z([trX(0),y,z]),Tp=Z([trX(8),y,z]),end=Z([trX(8)+TR.tail,y,z]),s=C4.streams[k],i=rows[k].i,q=qf(rows[k].q),r=i>=0?s.rounds[i]:null
    // Fan: a bundle of strands from the emitter to the track's root, drawn out as Verify opens, with a steady flow.
    if(main){
      const fan=fib(E,R0,26)
      strands(fan,W,.3*e,e)
      for(let i=0;i<=26;i+=2)if(i/26<=e)stDot(fan[i],G,15,.03*e)
      for(let m=0;m<3;m++)stDot(along(fan,(TA.fan+k*.23+m/3)%1),G,3.4,.5*e)
      const pp=cap((q-.25)/.04);if(r&&pp>0&&pp<1){const pt=along(fan,pp);stDot(pt,G,18,.28*e);stDot(pt,W,4.5,.95*e)}
      // The track: a faint axis from the root through the Target to its tail.
      stLine(R0,end,W,.07*e)
      push({p:end,s:TR_NAMES[k],cls:'n l',a:e,dx:14})
      stRing(R0,.062,W,.9*e,B);stRing(R0,.1,W,.26*e,B);stDot(R0,W,4.5,.95*e);stDot(R0,W,18,.1*e)
    }
    if(!r){
      if(!main)return
      const done=landed(s,vClock(T))>=s.rounds.length
      push({p:R0,s:landed(s,vClock(T))?showTok(s.rounds[landed(s,vClock(T))-1].tok.at(-1)):'…',cls:'i',a:.8*e,dy:-26})
      push({p:Z([trX(1),y,z]),s:done?'Done':'No round this step',cls:'col l',a:.75*e})
      return
    }
    const a=r.a,o=r.offered,word=c=>c<=a?r.tok[c-1]:r.rej[c-a-1],prev=i>0?s.rounds[i-1].tok.at(-1):null
    const ap=c=>cap((q-(.03+.028*(c-1)))/.05),vt=c=>cap((q-(.31+.022*(c-1)))/.04),vMiss=.31+.022*a
    const peel=c=>easing(cap((q-vMiss-.012*(c-a-1))/.1))
    const corr=cap((q-vMiss-.05)/.08),tIn=cap((q-.27)/.04),snap=cap((q-.8)/.1),launch=cap((q-.86)/.14),out=cap((q-.92)/.08),rin=cap(q/.04)*(1-cap((q-.95)/.05))
    const A=c=>c?Z([trX(c),y,z]):R0
    const O=c=>{const n=c-a-1,p=peel(c);return Z([trX(c)+.05*p,y-(TR.drop+.05*n+.16*snap)*p,z-(TR.back+.1*n+.4*snap)*p])}
    const pos=c=>c<=a?A(c):O(c)
    push({p:R0,s:prev==null?'Prompt':showTok(prev),cls:prev==null?'col':'i',a:rin*e,dy:-26})
    for(let c=1;c<=o;c++){
      const al=ap(c)*e
      if(al<=0)continue
      const p0=pos(c-1),p1=pos(c),link=fib(p0,p1,10)
      if(c<=a){
        // Accepted: a dim draft link, then green strands with a flow once the verdict lands.
        const g=vt(c),f=1-out
        strands(link,W,.24*al*(1-g)*f+.6*al*g*f,1,G)
        if(g>0)for(let m=0;m<=10;m+=2)stDot(link[m],G,15,.04*g*al*f)
        if(g>0)for(let m=0;m<2;m++)stDot(along(link,(T*1.1+c*.37+m*.5)%1),G,3,.55*g*al*f)
        const col=[0,1,2].map(d=>mix(W[d],G[d],g))
        stRing(p1,.058,col,(.55+.4*g+.3*fl*(1-g))*al*f,B);stRing(p1,.092,G,.3*g*al*f,B);stDot(p1,col,4,.9*al*f);stDot(p1,G,18,.16*g*al*f)
        push({p:p1,s:showTok(word(c)),cls:g>.5?'g':'i',a:al*f*(g>.5?1:.78),dy:-26})
      }else{
        // Rejected: from the first mismatch the chain bends off on a rose arc into crossed squares, then snaps off.
        const pe=peel(c),f=1-snap,col=[0,1,2].map(d=>mix(W[d],ROSE[d],pe))
        let lk=link
        if(c===a+1&&pe>0)lk=fib(A(a),p1,14)
        strands(lk,col,(.22*(1-pe)+.5*pe)*al*f,1,ROSE)
        stRing(p1,.058,W,(.55+.3*fl)*al*(1-cap(pe*2.5)),B);stDot(p1,W,4,.9*al*(1-pe))
        stCross(p1,.052,col,.9*cap(pe*2.5)*al*f,B,cap(pe*1.6-.4))
        stDot(p1,ROSE,14,.12*pe*al*f)
        push({p:p1,s:showTok(word(c)),cls:pe>.4?'r':'i',a:al*f*(pe>.4?1:.78),dy:-24})
      }
    }
    // Target: computed in the same pass. The correction (or bonus) path glows green from the last accepted node into it.
    if(tIn>0){
      const f=1-out,lit=cap(corr*1.4)
      if(corr>0)strands(fib(A(a),Tp,16),G,.7*e*f,corr)
      stRing(Tp,.075,G,(.5+.45*lit)*tIn*e*f,B);stRing(Tp,.118,G,(.15+.25*lit)*tIn*e*f,B);stDot(Tp,G,28,(.06+.18*lit)*tIn*e*f);stDot(Tp,W,5,.95*tIn*e*f)
      const lk=cap((q-vMiss-.13)/.07);if(lk>0&&lk<1)stRing(Tp,.075+.16*lk,G,.8*(1-lk)*e,B)
      if(corr>=1)strands(fib(Tp,end,10),G,.32*e*f,1)
      push({p:Tp,s:showTok(r.tok[a]),cls:'g t',a:tIn*e*f,dy:-28})
      push({p:end,s:'AL '+r.al,cls:'al l',a:cap(corr*2)*e*f,dx:14,dy:20})
    }
    // Launch: the accepted run (accepted drafts plus the target's token) leaves along the track toward its rail.
    if(launch>0){
      const x0=R0[0],x1=end[0]+.6
      for(let b=0;b<r.al;b++){
        const x=x0+launch*(x1-x0+b*.24)-b*.24
        if(x<x0||x>x1)continue
        const p=Z([(x-E[0])/g0+E[0],y,z]),fade=cap((x1-x)/.6)
        stDot(p,G,14,.12*fade*e);stDot(p,b?G:W,b?4:5,.95*fade*e)
      }
    }
    // At real time the rounds outrun the frame rate: accepted runs stream along each track as a steady bead flow.
    if(main&&TA.h>0){
      const x0=R0[0],x1=end[0]+.6
      for(let m=0;m<9;m++){
        const x=x0+((TA.flow*1.4+m/9+k*.13)%1)*(x1-x0),p=Z([(x-E[0])/g0+E[0],y,z]),fade=cap((x1-x)/.6)*cap((x-x0)/.25)
        stDot(p,G,13,.1*fade*TA.h*e);stDot(p,G,3.6,.85*fade*TA.h*e)
      }
    }
  })(eT*layers[lay].m,lay===0,layers[lay].rows)
  // Words change every frame at real time: they shimmer at reduced strength while the nodes carry the motion.
  if(TA.h>0)for(const t of tags)if(/^(g|i|r|g t|al l)$/.test(t.cls))t.a*=1-.45*TA.h
  treeTags(tags)
}
function treeTags(list){
  let h=''
  if(list){
    const r=stageSize.ratio||1,snap=v=>Math.round(v*r)/r
    // Give the selected lane first choice of space. The inspector always keeps every string.
    const used=[],compact=!capture&&stageSize.w-inset.r<650,phone=!capture&&innerWidth<=640&&verifyOpen
    const priority=t=>t.lane==null?0:t.cls==='n l'?1:t.lane===replay?.lane?2:3
    if(!capture)list.sort((a,b)=>priority(a)-priority(b))
    for(const t of list){
      if(t.a<=.01)continue
      const [x,y]=project(t.p)
      if(!capture){
        if(compact&&t.lane!=null&&t.lane!==replay.lane&&t.cls!=='n l')continue
        // Include the phone layout's vertical offsets in the overlap test.
        const offset=phone?(t.cls==='kick rt'?-56:t.cls==='col axis'?12:0):0
        const u=x+(t.dx||0),v=y+(t.dy||0)+offset,left=t.cls.endsWith(' l'),right=t.cls.endsWith(' rt')
        const width=Array.from(t.s).length*(compact?8:11)+(t.cls==='n l'?4:10),l=u-(left?0:right?width:width/2),b=l+width
        if(l<1||b>stageSize.w-inset.r||used.some(([a,c,d])=>a<b&&l<c&&Math.abs(v-d)<22))continue
        used.push([l,b,v])
      }
      h+='<span class="'+t.cls+'" style="left:'+snap(x+(t.dx||0))+'px;top:'+snap(y+(t.dy||0))+'px;opacity:'+Math.min(1,t.a).toFixed(3)+'">'+esc(t.s)+'</span>'
    }
  }
  if(h!==treeHTML){treeHTML=h;const el=$('#vtags');if(el)el.innerHTML=h}
}

// ---------- Panes ----------
const PANE_IVORY=[228,224,216],PANE_GREEN=[159,210,122]
const rgb=(c,a=1)=>'rgba('+c.map(Math.round).join(',')+','+a+')'
function paneRect(ctx,x,y,w,h,r){ctx.beginPath();ctx.moveTo(x+r,y);ctx.arcTo(x+w,y,x+w,y+h,r);ctx.arcTo(x+w,y+h,x,y+h,r);ctx.arcTo(x,y+h,x,y,r);ctx.arcTo(x,y,x+w,y,r);ctx.closePath()}
function drawArrow(ctx,ch,x,y,cw,fs,color){
  const m=y-fs*.3,a=x+cw*.12,b=x+cw*.88,h=fs*.17
  ctx.save();ctx.strokeStyle=color;ctx.lineWidth=fs*.075;ctx.lineCap='round';ctx.lineJoin='round';ctx.beginPath()
  ctx.moveTo(a,m);ctx.lineTo(b,m)
  if(ch!=='←'){ctx.moveTo(b-h,m-h);ctx.lineTo(b,m);ctx.lineTo(b-h,m+h)}
  if(ch==='←'||ch==='↔'){ctx.moveTo(a+h,m-h);ctx.lineTo(a,m);ctx.lineTo(a+h,m+h)}
  ctx.stroke();ctx.restore()
}
// Monospace cells: a run of text fills consecutive cells; typed arrows become drawn arrows in their cells.
function drawRun(ctx,str,x,y,cw,fs,color){
  ctx.fillStyle=color
  let s0=0
  for(let i=0;i<str.length;i++)if(ARROWS.has(str[i])){
    if(i>s0)ctx.fillText(str.slice(s0,i),x+s0*cw,y)
    drawArrow(ctx,str[i],x+i*cw,y,cw,fs,color);s0=i+1
  }
  if(s0<str.length)ctx.fillText(str.slice(s0),x+s0*cw,y)
}
const MONO='"IBM Plex Mono",ui-monospace,monospace',SANS='"Instrument Sans",system-ui,sans-serif'
function paneMetrics(p){
  if(p.m?.u===p.u)return p.m
  const u=p.u,ctx=p.ctx,padX=.12*u,textW=QS.W*u-2*padX
  let fs=textW/QS.cols/.6
  ctx.font='400 '+fs+'px '+MONO
  fs*=textW/QS.cols/ctx.measureText('0').width
  ctx.font='400 '+fs+'px '+MONO
  const cw=ctx.measureText('0').width,lh=fs*1.38,top=QS.capH*u+.1*u,bottom=(QS.capH+QS.textH)*u-.14*u
  return p.m={u,padX,fs,cw,lh,top,bottom,vis:Math.floor((bottom-top)/lh)}
}
function scrollAt(s,m,R,n){
  const S=i=>i?Math.max(0,lineAt(s,s.rounds[i-1].c1)-(m.vis-3)):0
  let o=S(n)
  for(let i=n-1;i>=0;i--){const age=landAge(s.rounds[i]);if(age>QS.tau*12)break;const d=S(i+1)-S(i);if(d)o-=d*Math.exp(-age/QS.tau)}
  return Math.max(0,o)
}
function paneDraw(p,s,R,flash=0){
  const ctx=p.ctx,u=p.u,W=p.cv.width,H=p.cv.height,m=paneMetrics(p),st=streamState(s,R)
  ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,W,H)
  // Smoked glass, a polished top lip and a tonal cap. Depth replaces borders.
  paneRect(ctx,0,0,W,H,.09*u)
  const g=ctx.createLinearGradient(0,0,0,H);g.addColorStop(0,'rgb(27,27,25)');g.addColorStop(.16,'rgb(19,19,18)');g.addColorStop(1,'rgb(12,12,11)')
  ctx.fillStyle=g;ctx.fill()
  ctx.save();ctx.clip()
  ctx.fillStyle='rgba(255,255,255,.035)';ctx.fillRect(0,0,W,QS.capH*u)
  const lip=ctx.createLinearGradient(0,0,W,0);lip.addColorStop(0,'rgba(255,255,255,0)');lip.addColorStop(.5,'rgba(255,255,255,.2)');lip.addColorStop(1,'rgba(255,255,255,0)')
  ctx.fillStyle=lip;ctx.fillRect(0,0,W,Math.max(1,.008*u))
  ctx.restore()
  // The cap's hairline, and the port on the left edge at the pane's vertical centre where the rail climbs in; it pulses
  // as each round commits.
  const y0=QS.capH*u,yp=(QS.capH+QS.textH)/2*u
  ctx.fillStyle='rgba(243,240,234,.12)';ctx.fillRect(m.padX*.5,y0-Math.max(1,.004*u),W-m.padX,Math.max(1,.008*u))
  const nh=.34*u,notch=ctx.createLinearGradient(0,yp-nh,0,yp+nh)
  notch.addColorStop(0,'rgba(159,210,122,0)');notch.addColorStop(.5,'rgba(159,210,122,'+(.55+.45*flash)+')');notch.addColorStop(1,'rgba(159,210,122,0)')
  const nw=Math.max(1.5,(.012+.01*flash)*u);ctx.fillStyle=notch;ctx.fillRect(QS.port*u-nw/2,yp-nh,nw,2*nh)
  // Cap: title and the stream's committed count; live 1 s tok/s and the latest round's AL. Once done, the stream's
  // recorded decode rate and mean AL from the same file, each labelled as such.
  const muted='rgba(214,209,199,.66)',mono=k=>'400 '+(k*u)+'px '+MONO
  ctx.textBaseline='alphabetic'
  ctx.font='500 '+(.134*u)+'px '+SANS;ctx.fillStyle='#f3f0ea'
  if('letterSpacing' in ctx)ctx.letterSpacing=(-.025*.134*u)+'px'
  ctx.fillText(s.short,m.padX,.262*u)
  if('letterSpacing' in ctx)ctx.letterSpacing='0px'
  if('fontVariantNumeric' in ctx)ctx.fontVariantNumeric='tabular-nums'
  ctx.font=mono(.08);ctx.fillStyle=muted;ctx.textAlign='right'
  ctx.fillText(R<s.first?'Prefill':st.done?'Done '+s.end.toFixed(2)+' s':st.n.toLocaleString('en-US')+' tok',W-m.padX,.255*u)
  ctx.textAlign='left'
  // The 1 s rate shows once a full second of the stream has landed; before that it reads as a dash, never a partial rate.
  const num=st.done?fmt(s.tps,1):R<s.first+1?'–':String(st.tps),yb=.6*u
  ctx.font='500 '+(.2*u)+'px '+MONO;ctx.fillStyle='#f3f0ea'
  ctx.fillText(num,m.padX,yb)
  const tw=ctx.measureText(num).width
  ctx.font=mono(.086);ctx.fillStyle=muted
  ctx.fillText(st.done?'TOK/S AVG':'TOK/S · 1 S',m.padX+tw+.055*u,yb)
  if(st.done){
    ctx.textAlign='right';ctx.fillText('MEAN AL '+fmt(s.meanAL,2),W-m.padX,yb);ctx.textAlign='left'
  }else{
    // AL meter: the latest round's accepted tokens in green. Pruned drafts died at Verify, so their slots stay empty.
    const al=st.r&&landAge(st.r)<.25?st.r.al:0,sz=.058*u,gap=.022*u,x1=W-m.padX,x0=x1-QS.slots*sz-(QS.slots-1)*gap,yc=yb-.036*u
    for(let j=0;j<QS.slots;j++){
      const x=x0+j*(sz+gap)
      ctx.fillStyle=j<al?'#9fd27a':'rgba(255,255,255,.055)';paneRect(ctx,x,yc-sz/2,sz,sz,sz*.22);ctx.fill()
    }
    ctx.font=mono(.086);ctx.fillStyle=muted;ctx.textAlign='right'
    ctx.fillText(al?'AL '+al:'AL',x0-.05*u,yb);ctx.textAlign='left'
  }
  // Text: committed characters only, scrolled so the caret stays in view; the newest rounds glow green, then settle.
  ctx.save();ctx.beginPath();ctx.rect(0,m.top-.06*u,W,m.bottom-m.top+.06*u);ctx.clip()
  ctx.font='400 '+m.fs+'px '+MONO
  const o=scrollAt(s,m,R,st.i),first=Math.max(0,Math.floor(o)),last=Math.min(s.lines.length-1,first+m.vis+2)
  let fi=st.i;while(fi>0&&landAge(s.rounds[fi-1])<QS.fresh)fi--
  const cFresh=fi<st.i?s.rounds[fi].c0:st.c
  for(let li=first;li<=last;li++){
    const [a,b]=s.lines[li],e=Math.min(b,st.c)
    if(a>st.c)break
    const rel=li-o,yTop=m.top+rel*m.lh,base=yTop+m.lh*.74
    // Lines that arrive faster than the scroll settles rise in through a soft bottom fade instead of a hard clip.
    const fadeTop=mix(1,cap((rel+1)/1.6),cap(o))*cap((m.vis-.35-rel)/1.4)
    if(e<=a)continue
    ctx.globalAlpha=fadeTop
    const ivory=rgb(PANE_IVORY,.93)
    if(e<=cFresh)drawRun(ctx,s.text.slice(a,e),m.padX,base,m.cw,m.fs,ivory)
    else{
      if(cFresh>a)drawRun(ctx,s.text.slice(a,cFresh),m.padX,base,m.cw,m.fs,ivory)
      for(let j=fi;j<st.i;j++){
        const r=s.rounds[j],ra=Math.max(a,r.c0),rb=Math.min(e,r.c1)
        if(rb<=ra)continue
        const k=cap(landAge(r)/QS.fresh),c=PANE_GREEN.map((v,q)=>mix(v,PANE_IVORY[q],k))
        drawRun(ctx,s.text.slice(ra,rb),m.padX+(ra-a)*m.cw,base,m.cw,m.fs,rgb(c,mix(1,.93,k)))
      }
    }
  }
  ctx.globalAlpha=1
  // Caret at the next character while the stream is live.
  if(!st.done&&R>=s.first-.02){
    const li=lineAt(s,st.c),col=st.c-s.lines[li][0],rel=li-o,yTop=m.top+rel*m.lh
    if(col<QS.cols){ctx.fillStyle='rgba(159,210,122,.92)';ctx.fillRect(m.padX+col*m.cw+m.cw*.06,yTop+m.lh*.16,m.cw*.88,m.lh*.72)}
  }
  ctx.restore()
}


// ---------- Telemetry ----------
function c4Telemetry(R){
  const S=C4.streams,done=S.every(s=>R>=s.end)
  let tok=0,tps=0,al=0,nr=0
  const dts=[]
  for(const s of S){
    const st=streamState(s,R);tok+=st.n;tps+=st.tps
    for(let i=st.i-1;i>=0&&s.rounds[i].t>R-1;i--){al+=s.rounds[i].al;nr++;if(i>0)dts.push(s.rounds[i].dt)}
  }
  if(done){al=0;nr=0;dts.length=0;for(const s of S)s.rounds.forEach((r,i)=>{al+=r.al;nr++;if(i)dts.push(r.dt)})}
  dts.sort((a,b)=>a-b)
  return {tok,tps,done,al:nr?al/nr:NaN,round:dts.length?dts[dts.length>>1]:NaN}
}
function pillLabels(...names){['#al','#round','#kv'].forEach((q,i)=>{const e=$(q)?.previousElementSibling;if(e&&e.textContent!==names[i])e.textContent=names[i]})}
// The C=4 pill: the run's receipts (aggregate, mean AL, median round) until a full second of the run has landed, then the
// live 1 s window, then the receipts again once every stream is done. The label always says which.
function c4Pill(R,{spark=true}={}){
  const m=c4Telemetry(R),run=m.done||R<C4.first+1,tel=C4.runTel,narrow=stageSize.w<600
  txt('#truth',capture?'Recorded trace · One AWS g7e.24xlarge · 4× RTX PRO 6000 · C=4':narrow?'Recorded trace · C=4':'Recorded trace · 4× RTX PRO 6000 · C=4');$('#truth').className='badge file'
  if(capture)$('#rateLabel').parentElement.style.display=''
  const rl=$('#rateLabel');rl.textContent=run?'Tok/s · run':'Tok/s · 1 s';rl.title='Four DSpark streams on 4× RTX PRO 6000 Blackwell, recorded at C=4'
  pillLabels(narrow?'Avg len':'Accepted len',narrow?'ms':'Round ms',capture?'Tokens':'Itemized')
  txt('#rate',run?fmt(C4.agg,1):String(m.tps));txt('#al',fmt(run?tel.al:m.al));txt('#round',fmt(run?tel.round:m.round,1))
  txt('#kv',m.tok.toLocaleString('en-US'))
  if(spark){
    const pts=many(32,i=>{const t=R-(31-i)*.2;return t<C4.first+1?NaN:C4.streams.reduce((a,s)=>a+rolling(s,t),0)})
    const hi=Math.max(1,...pts.filter(finite))
    $('#spark').setAttribute('d',pts.map((y,i)=>finite(y)?((i&&finite(pts[i-1])?'L':'M')+(i*2.1).toFixed(2)+' '+(19-y/hi*16).toFixed(2)):'').join(' '))
  }
}
function microPill(){pillLabels('Accepted len','Round ms','Draft KV')}
// Film beats 1 to 4: the microscope framed by its architecture and its replay pace, never its capture-time readings.
// The playback cell (playbackPill) takes the place of the replay-pace cell here.
function scopePill(t){
  txt('#truth','Recorded trace · 1× PRO 6000');$('#truth').className='badge file'
  $('#rateLabel').parentElement.style.display='none'
  pillLabels('Params','Layers','Experts');txt('#al','748B');txt('#round','40');txt('#kv','384')
}
// Film playback speed, every frame, in one place: how many times slower than real time the recording is playing, with
// its pace. Beats 1 to 4 replay tokens at 8 tok/s, ramping to the C=4 run's per-stream p50 (real time for one stream);
// Expanded Verify plays rounds at 1.25 s each (the run's median round is 13 ms), ramping to 1×; the streams play at 1×.
const slowK=k=>k>=9.95?String(Math.round(k)):k>=1.095?k.toFixed(1):k.toFixed(2)
const meanRoundMs=()=>C4.streams.reduce((a,s)=>a+s.roundMs,0)/C4.streams.length
function playbackPill(t,c4){
  let s,real
  if(!c4){const p=microPace(t),k=ORBIT.real/p;real=k<1.005;s=real?'Real-time speed · '+Math.round(p)+' tok/s':'Slowed '+slowK(k)+'× · '+Math.round(p)+' tok/s'}
  else{
    const r=t<ORBIT.C1?treeRate(t):1,k=1/r,rps=r*1000/meanRoundMs();real=k<1.005
    s=real?(t<ORBIT.C0?'Real-time speed':'Real-time'):'Slowed '+slowK(k)+'× · '+(rps<9.95?rps.toFixed(1):String(Math.round(rps)))+' rounds/s'
  }
  // The cell holds its widest reading for each stretch, so nothing beside it moves as the numbers change; it narrows to
  // the orbit's short reading while the tree folds (C0 to C1).
  const el=$('#pb');txt('#pb',s);el.style.color=real?'var(--green)':''
  el.style.minWidth=(c4?mix(26,9.5,smooth(ORBIT.C0,ORBIT.C1,t)):27).toFixed(3)+'ch'
  el.title=c4?'Playback against the run’s own clock: '+fmt(meanRoundMs(),2)+' ms median round':'Playback against the C=4 run’s per-stream p50 of '+fmt(C4.p50,1)+' tok/s'
}
function c4Receipt(){
  const sec=$('#c4Receipt');if(!sec)return
  sec.hidden=!fourUp||!C4
  if(!C4)return
  const n=x=>Number(x).toLocaleString('en-US'),code=x=>'<code>'+esc(x)+'</code>'
  html('#c4Receipt','<small>Four streams · '+esc(C4.model)+' · '+esc(String(C4.rev).slice(0,8))+'</small>'+
    '<p>We ran four coding prompts on one AWS g7e.24xlarge with '+code('4× RTX PRO 6000')+' Blackwell GPUs over PCIe. We used NVIDIA HyperFlare with Axel Labs patches and native DSpark speculative decoding. We used the official weights as released, including native MXFP4 routed experts.</p>'+
    '<p>'+code(n(C4.total))+' output tokens in '+code(C4.wall+' s')+' wall time, or '+code(fmt(C4.agg,1)+' tok/s')+' across all four streams. Each stream generated '+code(n(C4.raw.max_tokens_per_stream))+' tokens. Per-stream decode rates exclude time to first token. The run reported '+code(fmt(C4.p50,1)+' tok/s p50')+' and '+code(fmt(C4.p10,1)+' tok/s p10')+' across these four streams.</p>'+
    '<p>'+C4.streams.map(s=>esc(s.title)+' · '+code(fmt(s.tps,2)+' tok/s')).join('<br>')+'</p>'+
    '<p>Verify replays '+code(n(C4.raw.total_verify_rounds))+' rounds from this run. Of '+code(n(C4.offered))+' draft tokens, the model rejected '+code(n(C4.rejected))+'. Select Verify in the four-stream view to see them in slow motion. Its rounds account for '+code(n(C4.tokens))+' of the '+code(n(C4.total))+' output tokens. The moving counters reflect those rounds only.</p>'+
    '<p>The layer views use a separate recording of the same checkpoint on one RTX PRO 6000. The paths illustrate how the data moves.</p>'+
    (!C4.imported&&bundled===null?'<p><a href="./traces/deepseek_v41_c4_streams.json" download>Download the four-stream trace (JSON)</a></p>':'<p>Use Export trace to download this recording.</p>'))
}

// ---------- Film: DeepSeek-V4.1-Flash · 4 Streams (?capture=1&trace=deepseek4) ----------
// One clock: every state below is a function of t alone, so any seek order paints the same frame.
// Beats: 1 backbone 0 to 2.6 s, 2 exploded 2.6 to 4.8, 3 Layer X-Ray 4.8 to 8.2 (8 tok/s ramps to the run's p50 pace),
// 4 MXFP4 SwiGLU expert 8.2 to 10.8, 5A the zoom into Verify 10.8 to 18.9: the backbone steps back, two recorded rounds
// play in slow motion from 12.6, then the rounds that follow speed up to real time (15.1 to 16.3) and blaze at 1× until
// the tree folds at 18.4. 5B the camera pulls out along the rails while the whole run replays from its first round at
// 1× from 19.0; 6 the orbit as the run plays to its last landing near 28.5 s, closing hold to 32.2.
const ORBIT={T:32.2,real:247.4,pill:12.55,F0:11.25,F1:12.6,G0:11.35,G1:12.35,O0:11.85,O1:12.6,R0:12.6,A0:15.1,A1:16.3,C0:18.4,C1:18.9,B0:18.6,B1:19.7,G2:29.1,G3:30.1,
  rail0:18.5,rail1:19.45,pane0:18.95,pane1:19.65,M0:18.55,M1:20.3,N0:20.6,N1:23.4,ramp0:19.0,ramp:0,Z0:30.3,Z1:31.0}
// Monotone cubic through keys: no overshoot, continuous velocity, flat ends.
function pchip(keys){
  const n=keys.length,x=keys.map(k=>k[0]),y=keys.map(k=>k[1]),h=[],d=[],m=new Array(n).fill(0)
  for(let i=0;i<n-1;i++){h[i]=x[i+1]-x[i];d[i]=(y[i+1]-y[i])/h[i]}
  for(let i=1;i<n-1;i++)if(d[i-1]*d[i]>0){const w1=2*h[i]+h[i-1],w2=h[i]+2*h[i-1];m[i]=(w1+w2)/(w1/d[i-1]+w2/d[i])}
  return t=>{
    if(t<=x[0])return y[0];if(t>=x[n-1])return y[n-1]
    let i=0;while(t>x[i+1])i++
    const s=(t-x[i])/h[i],s2=s*s,s3=s2*s
    return (2*s3-3*s2+1)*y[i]+(s3-2*s2+s)*h[i]*m[i]+(-2*s3+3*s2)*y[i+1]+(s3-s2)*h[i]*m[i+1]
  }
}
const ORBIT_YAW=pchip([[0,.62],[2.6,.67],[3.6,.73],[4.8,.725],[5.9,.5],[7.6,.45],[8.2,.46],[9.2,.47],[10.6,.42],[11.4,.6],[12.6,.17],[18.5,.29],[20.5,.36],[28.6,.82],[30.2,.85],[32.2,.86]])
const ORBIT_TILT=pchip([[0,.31],[2.6,.32],[3.6,.42],[4.8,.41],[5.9,.25],[7.6,.235],[8.2,.225],[9.2,.22],[10.6,.22],[11.4,.36],[12.6,.16],[18.5,.14],[20.5,.2],[23.2,.15],[28.6,.14],[30.2,.15],[32.2,.15]])
const smooth=(a,b,t)=>easing((t-a)/(b-a))
// Microscope pace: 8 tok/s, then a smoothstep ramp to the C=4 run's p50 cadence per stream.
function microPos(t){
  const a=6.4,b=7.4,lo=8,hi=ORBIT.real
  if(t<=a)return lo*t
  const u=cap((t-a)/(b-a)),ramp=(hi-lo)*(b-a)*(u**3-u**4/2)
  return lo*t+ramp+(t>b?(hi-lo)*(t-b):0)
}
const microPace=t=>8+(ORBIT.real-8)*easing(t-6.4)
// Pulse clock: flow speeds up with the pace so the fibers ignite, then holds that speed.
function pulseClock(t){const a=6.4,b=7.4,k=2.4,u=cap((t-a)/(b-a));return t+k*(b-a)*(u**3-u**4/2)+(t>b?k*(t-b):0)}
// The run clock: the whole recording replays from its first round at 1× from ramp0, so the streams pick up the real-time
// pace Expanded Verify has just reached (ramp, if set, eases it in from rest instead). The tree keeps its own clock.
function filmRv(t){const L=ORBIT.ramp,d=t-ORBIT.ramp0;if(d<=0||L<=0)return d;const x=cap(d/L);return L*(x**3-x**4/2)+Math.max(0,d-L)}
let orbitScale=null
function orbitScaleAt(t){
  if(!orbitScale){
    const n=72,t0=ORBIT.N0,ts=many(n,i=>t0+(ORBIT.T-t0)*i/(n-1)),fit=ts.map(x=>orbitFitScale([[ORBIT_YAW(x),ORBIT_TILT(x)]],true,true))
    for(let i=n-2;i>=0;i--)fit[i]=Math.min(fit[i],fit[i+1])
    orbitScale={ts,fit:fit.map(v=>v*.97)}
  }
  const {ts,fit}=orbitScale,x=cap((t-ts[0])/(ts.at(-1)-ts[0]))*(ts.length-1),i=Math.min(ts.length-2,Math.floor(x))
  return mix(fit[i],fit[i+1],x-i)
}
const orbitW=t=>smooth(ORBIT.F0,ORBIT.F1,t)
const orbitD=t=>mix(54,QS.D,orbitW(t))
// The stage camera: the zoom into Expanded Verify (with a slow push through its rounds), then the pull out to the right
// along the rails to the four panes, then the closing hold eases the fan up and back so the receipts sit beneath it.
function filmFrame(t,w){
  const D=orbitD(t),m=smooth(ORBIT.M0,ORBIT.M1,t),n=smooth(ORBIT.N0,ORBIT.N1,t),C=treeFrame(yaw,tilt,D),Fw=fanFrame(yaw,tilt,D),Ft=fanFrame(yaw,tilt,D,orbitScaleAt(t),true)
  const F={T:Fw.T,scale:Math.exp(mix(Math.log(Fw.scale),Math.log(Ft.scale),n)),at:[mix(Fw.at[0],Ft.at[0],n),mix(Fw.at[1],Ft.at[1],n)]}
  const push=1+.035*smooth(ORBIT.R0,ORBIT.C0,t),e=easing(m)
  const T=C.T.map((v,i)=>mix(v,F.T[i],e)),at=[mix(C.at[0],F.at[0],e),mix(C.at[1],F.at[1],e)]
  let scale=Math.exp(mix(Math.log(C.scale*push),Math.log(F.scale),e))
  // Blends of two clear framings can still clip the caption: the composed frame is pushed down just enough to clear it,
  // weighing each part by how present it is, so the push stays continuous in t.
  const capW=1-smooth(ORBIT.Z0-.45,ORBIT.Z0-.15,t)
  if(capW>0){
    const R=stageRegion(),f=projector(yaw,tilt,D,T)
    let need=0
    const clear=(pts,wt)=>{if(wt>0)for(const p of pts){const [px,py]=f(p),x=at[0]+scale*px,y=at[1]-scale*py;need=Math.max(need,wt*cap((R.nx+60-x)/120)*(R.ny-y))}}
    clear(treePoints(),cap(vcOpen*4));clear(stagePoints(stageLayout()),cap(Math.max(stageRail,stagePane)*4))
    at[1]+=capW*need
  }
  const z=smooth(ORBIT.Z0-.3,ORBIT.Z1,t);scale*=mix(1,.76,z);at[1]-=z*stageSize.h*.2
  return {w,D,T,scale,at}
}
function pxSnap(v){const r=stageSize.ratio||1;return Math.round(v*r)/r}
// Captions: one editorial line and its subline per beat, crossfading by opacity and a pixel-snapped rise.
let capEls=null,capBox={r:0,b:0}
function captionList(){
  const n=x=>fmt(x,1)
  return [
    [0,2.55,'748B model. One AWS g7e.24xlarge.','Unmodified DeepSeek-V4.1-Flash-1214 · 4× RTX PRO 6000 (96 GB) · Zero NVLink'],
    [2.55,4.75,'40 layers. 384 experts. Zero NVLink.','Opening layer 15 · 188.8 GiB Engram memory · All weights unmodified'],
    [4.75,8.15,'Replaying layer 15 at up to 247 tok/s','Inside layer 15 · 4-stream hyper-connections · 384-expert MXFP4 router'],
    [8.15,10.75,'MXFP4 expert · 247 tok/s playback','5,120 → 2,304 → 5,120 SwiGLU channels · Real Blackwell activations'],
    [10.75,ORBIT.C1-.05,'4 streams verified in '+roundMs()+' ms','DSpark drafts up to 7 tokens per stream · One AWS g7e.24xlarge checks all 4 at once'],
    [ORBIT.C1-.05,ORBIT.Z0-.15,n(C4.agg)+' tok/s across 4 parallel streams',n(C4.p50)+' p50 / '+n(C4.p10)+' p10 tok/s each · One AWS g7e.24xlarge (4× RTX PRO 6000)']
  ]
}
// Built once, after the fonts load: the caption box the stage framing clears is measured here and never from seek history.
function captionsBuild(){
  const el=$('#keyCap');if(!el||!C4||!capture)return
  const list=captionList()
  el.innerHTML=list.map(([,,t,s])=>'<div class="kline"><b>'+esc(t)+'</b><span>'+esc(s)+'</span></div>').join('')
  capEls=[...el.children].map((e,i)=>({e,a:list[i][0],b:list[i][1]}))
  const sb=stage.getBoundingClientRect(),eb=el.getBoundingClientRect()
  let r=0,b=0
  for(const {e} of capEls){const q=e.getBoundingClientRect();r=Math.max(r,q.right-sb.left);b=Math.max(b,q.bottom-sb.top)}
  capBox={r,b}
  el.style.width=Math.ceil(r-(eb.left-sb.left))+'px';el.style.height=Math.ceil(b-(eb.top-sb.top))+'px'
}
function captionAt(t){
  if(!capEls)return
  capEls.forEach(({e,a,b},i)=>{
    const fin=i===0?1:smooth(a,a+.45,t),fout=smooth(b-.3,b,t),al=fin*(1-fout)
    e.style.opacity=al.toFixed(4);e.style.visibility=al<.002?'hidden':''
    e.style.transform='translate(0,'+pxSnap((1-fin)*14-fout*8)+'px)'
  })
}
// Chrome: the film never shows the explorer's tabs, tools, pose pills, transport or inspector. Only the lockup and the
// telemetry pill stay, and the captions say what each beat shows.
function orbitChrome(t){
  const gap=12
  inset.t=insetTo.t=$('header').offsetHeight;inset.r=insetTo.r=0;inset.b=insetTo.b=gap
  captionAt(t)
  // Closing hold: the lockup and receipts take the frame; the header lockup and the pill step back so nothing reads twice.
  const z=smooth(ORBIT.Z0,ORBIT.Z1,t),cl=$('#c4Close')
  for(const el of [$('header .brand'),$('.tele')])if(el){el.style.opacity=(1-z).toFixed(4);el.style.visibility=z>.995?'hidden':''}
  if(cl){cl.hidden=z<=0;cl.style.opacity=z.toFixed(4);cl.style.transform='translate(0,'+pxSnap(14*(1-z))+'px)'}
  return 1
}
function c4Close(){
  const el=$('#c4Close');if(!el||!C4)return
  const logo=$('header .logo')?.src??''
  html('#c4Close','<div class="truth">Recorded trace · C='+C4.concurrency+'</div><div class="big">'+fmt(C4.agg,1)+'<small>tok/s</small></div>'+
    '<div class="line">'+C4.concurrency+' streams · '+fmt(C4.p50,1)+' p50 / '+fmt(C4.p10,1)+' p10 tok/s each · '+(C4.unmodified?'Unmodified ':'')+'748B '+esc(C4.model)+' · One AWS g7e.24xlarge (4× RTX PRO 6000)</div>'+
    '<div class="lock">'+(logo?'<img alt="Axel Labs" src="'+logo+'">':'<b>Axel Labs</b>')+'<i></i><span>Prism</span></div>')
}
// The backbone's presence: it steps back while Expanded Verify owns the stage, in the film and in the explorer.
let backGhost=1
const stageGhost=()=>fourUp&&C4&&view===0?(capture?backGhost:1-easing(vcOpen)):1
let filmT=0
function seekOrbit(t){
  t=cap(Number.isFinite(t)?t:0,0,ORBIT.T);filmT=t
  // Microscope token and pace.
  at=Math.floor(microPos(t))%rows.length;runClock=timeOrigin()
  // Structure: exploded backbone, Layer X-Ray of L15, its top-ranked expert, then the pull back to the exploded backbone.
  const ex=smooth(2.6,3.6,t),xin=smooth(4.8,5.9,t),ein=smooth(8.2,9.2,t),back=smooth(10.6,11.4,t)
  depth=t<10.6?xin+ein:2*(1-back)
  view=depth>1e-4?1:0;micro=depth>1?'expert':null;rank=0;layer=14
  filmSpread=1.86*ex;pose=view===0&&ex>.5?2:0;only=false;matrix=false;chosen=-1;hoverLayer=hoverExpert=-1;tiers=false;head=0
  // Stage: Verify opens into the tree and plays three recorded rounds in slow motion while the backbone steps back; the
  // tree folds, the backbone returns, the rails draw out, the panes rise and the run replays from its first round.
  stageT=t;vClock=filmRv
  stageRail=smooth(ORBIT.rail0,ORBIT.rail1,t);stagePane=smooth(ORBIT.pane0,ORBIT.pane1,t)
  vcOpen=smooth(ORBIT.O0,ORBIT.O1,t)*(1-smooth(ORBIT.C0,ORBIT.C1,t))
  // The backbone steps back for Expanded Verify, returns for the orbit, and clears the closing frame for the receipts.
  backGhost=(1-smooth(ORBIT.G0,ORBIT.G1,t)*(1-smooth(ORBIT.B0,ORBIT.B1,t)))*(1-smooth(ORBIT.G2,ORBIT.G3,t))
  stageClock=filmRv(t-QS.flight)
  // Camera: Prism's own framing through beat 4, then the zoom into Verify, the pull out along the rails and the orbit.
  yaw=destYaw=ORBIT_YAW(t);tilt=destTilt=ORBIT_TILT(t);zoom=destZoom=1
  // Beat 2 lifts the stack clear of the caption so the L15 label reads; beat 3 nudges right so the Router label clears it.
  const lift2=ex*(1-xin),nudge3=xin*(1-ein);panX=toX=70*lift2+40*nudge3;panY=toY=46*lift2
  const p=orbitDrawer=orbitChrome(t),w=orbitW(t)
  stageCam=w>0?{w,film:t}:null
  dirty();options()
  paint(pulseClock(t))
  const uiAt=Math.floor(microPos(Math.floor(t*10)/10))%rows.length
  if(t>6&&uiAt!==at&&view<2){const keep=at;at=uiAt;heading();inspector();at=keep}
  // HUD: the pill reads the microscope's architecture and replay pace, then the C=4 run from the moment the camera reaches Verify.
  const pace=microPace(t)
  txt('#pace',Math.round(pace)+' tok/s')
  const c4=c4PillOn();if(c4)c4Pill(stageClock);else scopePill(t)
  playbackPill(t,c4)
  return {t,at,view,micro,depth:+depth.toFixed(4),yaw:+yaw.toFixed(4),tilt:+tilt.toFixed(4),w:+w.toFixed(4),Rv:+filmRv(t).toFixed(4),R:+stageClock.toFixed(3),tree:+vcOpen.toFixed(3),ghost:+backGhost.toFixed(3),pace:Math.round(pace)}
}

// ---------- Explorer: DeepSeek-V4.1-Flash (4 Streams) ----------
// The run loops at 1× in the Streams pose: a short prefill beat, the recording, then a hold on the receipts. Clicking
// Verify zooms into it and slows the clock to one lockstep round per 1.25 s; Escape or a second click folds it back.
const LOOP={hold:1.6}
let interactiveScale=null,interactiveKey='',vcCam=0,lastMs=0
// The film hands the pill to the C=4 run when the camera reaches Verify; the explorer shows it whenever the stage is framed.
const c4PillOn=()=>fourUp&&C4&&(capture?stageT>=ORBIT.pill:pose===3&&view===0&&depth<.02)
function toggleVerify(on=!verifyOpen){
  if(!fourUp||!C4||capture||on===verifyOpen)return
  verifyOpen=on
  if(on){replay.previousRate=replay.rate;setRunRate(.01)}
  else setRunRate(replay.previousRate??1)
  $('[data-pose="3"]')?.setAttribute('aria-pressed',String(!on))
  clearTip()
  if(on){destYaw=.2;destTilt=.12;resetMagnification()}else aim()
  document.body.classList.toggle('verifying',on)
  $('[data-verify]')?.setAttribute('aria-pressed',String(on))
  dirty()
}
function streamsTick(ms){
  if(!fourUp||!C4||capture)return
  const elapsed=lastMs?Math.max(0,(ms-lastMs)/1000):0,dt=Math.min(.1,elapsed);lastMs=ms
  if(playing&&!inspectPress){
    stageClock+=elapsed*replay.rate
    if(stageClock>C4.end+(replay.rate===1?LOOP.hold:.04)){
      if(reduced||verifyOpen){stageClock=C4.end;pause()}
      else stageClock=C4.first
    }
    redraw=true
  }
  // Decorative pulses trail committed output. No pane can read ahead of the playhead.
  stageT=stageClock;runUI()
  const on=pose===3&&view===0?1:0,was=stagePane
  stageRail=stagePane=reduced?on:Math.abs(on-was)<.004?on:was+(on-was)*(1-Math.exp(-dt*6))
  if(stagePane!==was)dirty()
  const vo=vcOpen
  vcCam=reduced?+verifyOpen:vcCam+((verifyOpen?1:0)-vcCam)*(1-Math.exp(-dt*5.5))
  vcOpen=vcCam<.002?0:vcCam>.998?1:vcCam
  // The backbone steps back with the zoom: rebuild while it is moving.
  if(vcOpen!==vo&&Math.abs(vcOpen-vo)>1e-4||vcOpen>0&&vo===0||vcOpen===0&&vo>0)dirty()
  if(pose===3&&view===0){
    // Measure the run's own heading and geometry, including on return from the microscope.
    if(changed)rebuild()
    // Fit the free frame beside the open drawer; refit only when the frame itself changes, never while orbiting.
    const g=stageRegion(),key=[g.l,g.r,g.t,g.b,stageSize.w,stageSize.h].map(Math.round).join('|')
    if(key!==interactiveKey){interactiveKey=key;interactiveScale=explorerFit(...QS.aim)??fanFrame(...QS.aim,explorerD)}
    const L=stageLayout(),fan=interactiveScale
    // Holding distance and target steady keeps the cursor anchored at every depth.
    // Reframing the full model is a separate action at the outer stop.
    let wide=fan.wide
    if(!wide||wide.yaw!==yaw||wide.tilt!==tilt)wide=fan.wide=streamsOverview(L,g,fan.scale)
    if(overview){
      destZoom=wide.minZoom
      toX=wide.at[0]-fan.at[0];toY=wide.at[1]-fan.at[1]
    }
    if(vcOpen>0){
      const C=treeFrame(yaw,tilt,QS.D),e=easing(vcOpen)
      stageCam={w:1,D:mix(explorerD,QS.D,e),T:L.center.map((v,i)=>mix(v,C.T[i],e)),scale:Math.exp(mix(Math.log(fan.scale),Math.log(C.scale),e)),at:fan.at.map((v,i)=>mix(v,C.at[i],e))}
    }else{
      stageCam={w:1,D:explorerD,T:L.center,scale:fan.scale,at:fan.at,minZoom:wide.minZoom}
    }
  }else stageCam=null
}
async function loadStreams(url){
  // Keep the exact file that passed validation. Re-encoding numbers changes the published checksum.
  let file
  if(bundled===null){
    const response=await fetch(url)
    if(!response.ok)throw Error('HTTP '+response.status)
    file=await response.blob()
  }else{
    const b64=bundled.deepseek_v41_c4_streams
    const z=Uint8Array.fromBase64?Uint8Array.fromBase64(b64):Uint8Array.from(atob(b64),c=>c.charCodeAt(0))
    file=await new Response(new Blob([z]).stream().pipeThrough(new DecompressionStream('gzip'))).blob()
  }
  const run=adaptStreams(JSON.parse(await file.text()))
  run.file=file
  return run
}
function useStreams(c4){
  C4=c4;C4.runTel=c4Telemetry(Infinity);ORBIT.real=C4.p50;fourUp=true;lastMs=0;vClock=t=>t;interactiveScale=null;interactiveKey='';orbitScale=null;railCache=null;verifyOpen=false;vcCam=vcOpen=0
  layer=14;pose=capture?0:3;aim();yaw=destYaw;tilt=destTilt;options();dirty()
  c4Receipt();c4Close();captionsBuild()
}
function leaveStreams(){
  returnRun=null
  document.body.classList.remove('paired')
  if(!fourUp)return
  document.body.classList.remove('verifying','run')
  replay=null;stagePane=stageRail=0
  txt('#compare b','Compare')
  $('#scrub').setAttribute('aria-label','Token position')
  $('#scrub').removeAttribute('aria-valuetext')
  $('#compare').title='Compare two tokens'
  $('#prev').title='Previous token';$('#next').title='Next token'
  fourUp=false;stageCam=null;filmSpread=null;verifyOpen=false;vcCam=vcOpen=0;treeTags(null);microPill();c4Receipt();dirty()
}

// Interactive replay owns a single recorded clock. The film has its own deterministic seek path.
const inRun=()=>fourUp&&!capture
let replay=null,returnRun=null
function currentTick(){
  let lo=0,hi=C4.ticks.length
  while(lo<hi){const i=(lo+hi)>>1;if(C4.ticks[i].t<=stageClock)lo=i+1;else hi=i}
  return Math.max(0,lo-1)
}
function seekRound(index){
  lastMs=0;clearTip()
  stageClock=C4.ticks[cap(index,0,C4.ticks.length-1)].t
  replay.last=-1;redraw=true
}
function chooseLane(k,inspect=false){
  if(!inRun())return
  if(inspect&&panelFolded&&innerWidth>940){panelFolded=false;syncPanel()}
  replay.lane=k;replay.last=-1;clearTip();redraw=true
  if(inspect&&innerWidth<=940)$('#runPanel').scrollIntoView({block:'nearest',behavior:reduced?'instant':'smooth'})
}
function setRunRate(rate){
  replay.rate=rate;lastMs=0
  txt('#pace',runPace())
}
const runPace=()=>replay.rate===1?'Real time':replay.rate+'×'
function runRateMenu(){
  const rate=replay.rate
  txt('#rateTitle','Replay speed');txt('#rateNow',runPace())
  const slider=$('#velocity')
  slider.value=100*(Math.log10(rate)+2)/2
  slider.setAttribute('aria-valuetext',runPace())
  html('#rateset',[.01,.1,.25,.5,1].map(r=>'<button data-rate="n'+r+'" aria-pressed="'+(r===rate)+'">'+(r===1?'Real time':r+'×')+'</button>').join(''))
  txt('#rateNote','Speed follows the recorded clock. Each step groups the streams verified together.')
}
function runUI(){
  const i=currentTick(),k=replay.lane,s=C4.streams[k],tick=C4.ticks[i]
  if(replay.last===i)return
  const switched=replay.shown!==k
  replay.last=i;replay.shown=k
  const slider=$('#scrub'),ts=fmt(tick.t,3)+' s'
  slider.max=C4.ticks.length-1;slider.value=i
  slider.style.setProperty('--pos',100*i/(C4.ticks.length-1)+'%')
  slider.setAttribute('aria-valuetext',ts+', group '+(i+1)+' of '+C4.ticks.length)
  txt('#position',ts)
  c4Pill(tick.t)
  const n=landed(s,tick.t),r=s.rounds[n-1]
  for(const [j,b] of all('#lanes button').entries()){
    const lane=C4.streams[j],m=landed(lane,tick.t)
    if(switched)b.setAttribute('aria-pressed',j===k)
    b.lastChild.textContent=(lane.rounds[m-1]?.n??0).toLocaleString('en-US')
  }
  if(switched){
    txt('#laneName',s.title);txt('#laneRate',fmt(s.tps,1)+' tok/s avg')
    txt('#laneCount',s.tokens.toLocaleString('en-US')+' itemized / '+s.receiptTokens.toLocaleString('en-US')+' output tokens')
  }
  const out=$('#laneText'),follow=switched||out.scrollHeight-out.scrollTop-out.clientHeight<24
  const text=s.text.slice(0,r?.c1??0)
  if(switched||out.textContent!==text){
    out.textContent=text
    if(follow||!playing||switched)out.scrollTop=out.scrollHeight
  }
  txt('#laneRound',r?'Round '+n+' / '+s.rounds.length:'Awaiting first round')
  txt('#streamExcerpt',r?text.slice(-110):'Waiting for '+TR_NAMES[k]+'…')
  txt('#laneTime',r?fmt(r.t*1000,1)+' ms':'')
  const words=a=>a.map(t=>'<span>'+rich(showText(t))+'</span>').join('')||'—'
  html('#acceptedWords',r?words(r.tok.slice(0,r.a)):'—')
  html('#targetWord',r?words([r.tok[r.a]]):'—')
  html('#rejectedWords',r?words(r.rej):'—')
}
function runOptions(){
  html('#choices','<button data-pose="3" aria-pressed="'+!verifyOpen+'">4 Streams</button><button data-verify aria-pressed="'+verifyOpen+'">Verify</button><button data-layers title="Separate recording on one GPU">Layers · 1 GPU</button>')
  html('#microbar','')
  all('nav [data-view]').forEach((b,i)=>{b.setAttribute('aria-current',i===0);b.disabled=false})
  for(const b of all('[data-filter]')){
    b.hidden=b.dataset.filter==='tree'
    b.setAttribute('aria-pressed',switches[b.dataset.filter])
  }
  glide()
}
// The four-stream recording contains no layer tensors. Keep the architecture visible without
// borrowing selected experts, token labels or weights from another forward pass.
function runStack(){
  const g=lattice(),start=plate(0)-1.98,end=plate(39)+1.89
  const port=[start,0,0],head=[end,0,0],right=[end+.96,0,0]
  slab(port,.38,1.89,1.58,G,.86,22);slab(head,.37,1.69,1.35,A,.92,21)
  tag(port,'Embedding',G,-.8,3,'embedding');tag(head,'LM head',A,0,3,'lm')
  const input=[start-2.27,0,0]
  lens(input,G,7);lens(right,A,8)
  const output={title:'LM head',desc:'The head scores vocabulary candidates. The logit lens shows how those scores change across layers.'}
  pick(head,[.4,3.4,2.7],output);pick(right,[.6,.6,.6],output)
  pick(port,[.4,3.8,3.16],{title:'Embedding',desc:'The embedding table turns each input token into a vector.'})
  pick(input,[.8,.8,.8],{title:'Input token',desc:'A token ID selects one row of the embedding table.'})
  for(let l=0;l<40;l++){
    const x=plate(l),c=arch().engram.includes(l)?G:attnLayer(l)?A:W
    slab([x,0,0],.254,g.h,g.d,c,c===W?.53:1)
    pick([x,0,0],[.254,g.h*2,g.d*2],{l,title:layerName(l),desc:deepLayerDesc(l)})
    for(let id=0;id<arch().E;id++)dot(cell(l,id),c,2.6,.28)
  }
  if(switches.fibers)for(let j=0;j<32;j++){
    const a=j*pi/16,y=1.36*cos(a),z=1.15*sin(a)
    curve(input,[start,y,z],G,.45,j/32,0,12)
    edge([start,y,z],[end,y,z],W,.13)
    curve([end,y,z],right,A,.42,j/32,0,12)
  }
  stageStatic(right)
}
function runHeading(){
  txt('h1','DeepSeek-V4.1-Flash')
  html('#subtitle',ruled('1214   /   4 streams   /   40 layers · schematic'))
  html('#legend','<span><i style="color:var(--green)"></i>Accepted</span><span><i style="color:var(--pink)"></i>Target</span><span><i style="color:var(--rose)"></i>Rejected</span>')
  html('#crumb','');crumbKey=''
}
function mountRun(c4,saved){
  disconnect();leaveFlight();dismissScope();resetInsights();resetLog();leaveStreams()
  source={...deepseekShape,layers:deepseekLayers,truth:c4.raw.truth,hardware:c4.hardware,rev:c4.rev}
  sourceKind='file';fileData=null;transport='';rows=[];at=0;states=new Map();events=[]
  view=depth=0;transition=micro=null;chosen=hoverExpert=hoverLayer=-1;tiers=false
  activePreset=c4.imported?'':'deepseek4';presetLabel=c4.imported?'DeepSeek · 4 Streams · Imported':'DeepSeek-V4.1-Flash (4 Streams)';window.syncPresets()
  document.body.classList.remove('observed','beaming','travel')
  document.body.classList.add('run')
  txt('#traceState','');clearTip()
  $('#specEmpty').hidden=true
  replay={rate:1,lane:c4.ticks[0].idx.findIndex(i=>i>=0),...saved,last:-1,shown:-1}
  stageClock=saved?.time??c4.first
  stageT=stageClock
  useStreams(c4);stagePane=stageRail=1;lastMs=0
  txt('#sourceText',presetLabel);txt('#pace',runPace())
  const slider=$('#scrub')
  slider.step=1;slider.setAttribute('aria-label','Verification group')
  $('#prev').title='Previous verification group';$('#next').title='Next verification group'
  txt('#compare b','Compare layers')
  $('#compare').hidden=false;$('#compare').title='Compare tokens in the separate 1 GPU recording'
  html('#lanes',C4.streams.map((s,i)=>'<button data-lane="'+i+'" title="'+esc(s.title)+'"><b>'+esc(TR_NAMES[i])+'</b><span></span></button>').join(''))
  if(saved?.verify){toggleVerify(true);replay.previousRate=saved.previousRate;setRunRate(saved.rate)}
  if(saved?.camera){
    const c=saved.camera
    yaw=destYaw=c.yaw;tilt=destTilt=c.tilt;zoom=destZoom=c.zoom
    panX=toX=c.panX;panY=toY=c.panY;overview=c.overview
    vcCam=vcOpen=+verifyOpen
  }
  syncPlayback();runUI();frameTargets(true)
}
async function inspectLayers(action){
  if(!inRun())return
  const saved={data:C4,time:stageClock,lane:replay.lane,rate:replay.rate,previousRate:replay.previousRate,verify:verifyOpen,
    camera:{yaw,tilt,zoom,panX,panY,overview}}
  if(!await window.__loadPreset('deepseek',true,()=>inspectLayers(action)))return
  returnRun=saved;options()
  document.body.classList.add('paired')
  txt('#sourceText',presetLabel)
  action?.()
  dirty()
}
function resumeStreams(){
  if(returnRun)mountRun(returnRun.data,returnRun)
}
