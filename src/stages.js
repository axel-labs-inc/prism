function gridScores(){
  const supplied=slice().logits
  if(supplied)return supplied
  if(!simulation()||!route().length||!selected().weights?.[layer])return
  const floor=Math.log(Math.max(1e-12,Math.min(...selected().weights[layer])))
  return many(source.experts,i=>{
    const j=route().indexOf(i)
    return j<0?floor-.24-5*noise(i)**.68:Math.log(Math.max(1e-12,weightOf(j)))
  })
}
const NUM_WORDS=['zero','one','two','three','four','five','six','seven','eight','nine','ten']
const numWord=(n,cap=false)=>{const w=NUM_WORDS[n]??String(n);return cap?w[0].toUpperCase()+w.slice(1):w}
// The rectilinear switchboard: one pin per expert, 16 × 16 on Qwen4 and 16 rows × 24 columns on DeepSeek.
function gateBoard(x,h,d,microView=false){
  const logits=gridScores(),max=logits&&Math.max(...logits),low=logits&&Math.min(...logits)
  const g=lattice(),cz=16/g.cols,{En,Hn,scoring}=arch(),K=source.topK
  slab([x,0,0],.32,h,d,W,.92)
  const twin=compare?.b.routes[layer]
  const pin=i=>microView?[x-.18,((g.rows-1)/2-Math.floor(i/g.cols))*h*.113,(i%g.cols-(g.cols-1)/2)*d*.113*cz]:gatePin(i)
  for(let i=0;i<source.experts;i++){
    const r=route().indexOf(i),sel=i===focusId(),inB=!!twin?.includes(i),both=inB&&r>=0
    const c=sel||both?W:r<0?inB?A:S:G
    if(inB&&r<0&&!sel)lens(pin(i),A,8.5)
    const p=pin(i)
    const val=logits?cap((logits[i]-low)/(max-low||1)):0
    rect(p,h*.045,d*.044*cz,c,r>=0||sel?1:.36,0,sel?.76:r>=0?.53:.02+.31*val,.009)
    if(r>=0||sel)lens(p,c,sel?13:both?11:8.5)
    else if(logits)dot(p,c,3.1*Math.sqrt(cz),val*.92);else if(microView)dot(p,W,2.4,.34)
    pick(p,[.08,h*.119,d*.121*cz],{kind:'router',id:i,title:'Router · E'+pad(i,3),dims:En+' × '+Hn+' · gate '+(i+1),desc:'The gate scores each expert and forwards the '+numWord(K)+' winners.',metric:(logits?(ds()?'Score ':'Logit ')+logits[i].toFixed(2)+' · ':'')+(r<0?route().length?'Outside top '+K:'No route':weightLabel(weightOf(r))+(ds()?' multiplier':' share'))})
  }
  pick([x+.055,0,0],[.29,2*h,2*d],{kind:'router',title:'Router',dims:En+' × '+Hn+' · '+scoring.toLowerCase(),desc:'Each row scores one expert. '+numWord(K,true)+' switches open for this token.',metric:route().length?expName(0)+' · '+weightLabel(weightOf(0)):'No route'})
}
function planePoint(i,j,wide){
  const field=waveCache,g=field.grid32,u=(i-15.5)/16,v=(j-15.5)/16
  const raw=g[i*32+j]*field.scale32,z=Math.tanh(raw*.74)
  const p=wide?[u*4.08,z*.96,v*3.7]:[-4.14+z*.46,u*2.21,v*1.58]
  return [p,z]
}
function manifold(wide){
  // Unified 32 × 32 sculpted topographic sheet across all steps (exact 4 × 4 block mean on 128 × 128 steps) so playback
  // flows with no density strobing; clicking any point on a 128 × 128 step still opens the full unpooled 128 × 128 microscope.
  const field=statePlane(),full128=field.n===128
  const pts=[],zs=[]
  for(let i=0;i<32;i++){
    const row=[],zrow=[]
    for(let j=0;j<32;j++){
      const [p,z]=planePoint(i,j,wide)
      row.push(p);zrow.push(z)
      if(wide&&!film&&depth===2)fieldPoints.push({kind:'surface',i:full128?(i*4+2)*128+(j*4+2):i*32+j,p})
    }
    pts.push(row);zs.push(zrow)
  }
  for(let i=0;i<32;i++){
    for(let j=0;j<32;j++){
      const p=pts[i][j],z=zs[i][j],az=Math.abs(z)
      const c=z>.08?G:z<-.08?A:S
      if(i&&j){
        const zAvg=(z+zs[i-1][j]+zs[i][j-1]+zs[i-1][j-1])*.25,azAvg=Math.abs(zAvg)
        const fc=zAvg>.05?G:zAvg<-.05?A:S
        quad(pts[i-1][j-1],pts[i][j-1],p,pts[i-1][j],fc,(wide?.065+.21*azAvg:.045+.13*azAvg))
      }
      if(i)edge(p,pts[i-1][j],c,j%4?(.12+.22*az):(.34+.38*az))
      if(j)edge(p,pts[i][j-1],c,i%4?(.11+.20*az):(.30+.34*az))
      if(!(i%4)&&!(j%4))dot(p,c,wide?3.6:2.6,.48+.42*az)
      else if(wide&&az>.55)dot(p,c,2.8,.45+.45*az)
    }
  }
}
function sparsePages(wide){
  for(let i=0;i<512;i++){
    const u=i%32-15.5,v=(i>>5)-7.5,value=slice().pages?.[i]??(simulation()?noise(i)*.72+.28:0)
    const p=wide?[u*.263,-.84,v*.47]:[-4.14,u*.132,v*.2]
    const c=value||!simulation()&&!slice().pages?A:S
    rect(p,wide?.206:.052,wide?.105:.083,c,value?.55:.39,wide?1:0,cap(value)*.27,.014)
    if(wide&&depth===2)fieldPoints.push({kind:'pages',p:[p[0],p[1]+1.96*cap(value),p[2]],i})
    if(value){
      const top=wide?[p[0],-.84+1.96*cap(value),p[2]]:[p[0]+.21*cap(value),p[1],p[2]]
      edge(p,top,A,.64);dot(top,A,wide?4:2.8,.58)
    }
  }
}
function pipeline(){
  const q=isSparse(),deep=ds(),c=q?A:deep?W:G,m=stageSize.w<600,u=cap(depth),v=cap(depth-1),ids=route(),K=source.topK,{Hn,Mn,routed}=arch()
  opacity=easing(u*1.5)*(1-easing(v*1.6))
  matScale=.035+.965*u+.62*v;anchor=v?targetPoint():[originX(layer),0,0]
  const label=(p,s,color,dy,dx=0)=>{
    if(m&&['4 streams','Proj.','Mix × 4','Merge','HC write'].includes(s))return
    tag(p,s,color,dx,dy,'part')
  }
  const wire=(a,b,col,n,h,z,bend,spread)=>bundle(a,b,col,n,h,z,bend,spread)
  const item=(p,w,h,d,title,dims,desc,metric,kind,slot)=>{
    pick(p,[w,2*h,2*d],{title,dims,desc,metric,kind,slot})
    if(hcFocus?.title===title&&hcFocus.slot===slot){
      rect([p[0],p[1],p[2]+d+.02],w*.5+.06,h+.04,W,.93,2,.07)
      rect([p[0]-w*.5-.03,p[1],p[2]],h+.04,d+.03,W,.68)
    }
  }
  if(!only){
    if(layer){tag([plate(layer-1),1.72,-1.65],layer===1?'01':'01–'+pad(layer),S,m?-1.36:-.75,.84,'node');wire([plate(layer-1),0,0],[-8.15,0,0],W,18,1,.43)}
    if(layer<39){if(!deep||!m)tag([plate(layer+1),1.72,-1.65],layer===38?'40':pad(layer+2)+'–40',S,m?1.35:.91,.84,'node');wire([8.05,0,0],[plate(layer+1),0,0],G,20,1,.4)}
  }
  const streamsX=only?-9.18:-8.06,mixP=[-.56,0,0]
  const branch=deep||!slice().mixer?[.43,0,0]:mixP
  if(deep)deepFront(streamsX,c,q,label,wire,item,branch)
  else{
  for(let j=0;j<4;j++){
    const p=[streamsX,1.5-j,0]
    slab(p,.34,.42,.99,W,.9,8)
    item(p,.44,.48,1,'Incoming stream '+(j+1),'2,048 channels · 1 of 4','One of four vectors carrying this token’s state. A gated mean of the four streams feeds the '+(q?'attention':'recurrent')+' block.','Token '+selected().token,undefined,j)
    wire(p,[-6.48,(1.5-j)*1.16,0],c,12,.32,.69,.1,1)
  }
  label([streamsX,-1.95,.58],'4 streams',W,-.94)
  const n=q?3:4
  for(let j=0;j<n;j++){
    const y=(.5*(n-1)-j)*4.54/n,p=[-6.48,y,0]
    slab(p,.39,2/n,1.31,c,.98,12)
    item(p,.49,2/n,1.31,['Query','Key','Value','Gates'][j]+' projection',q?'16 Q · 2 KV heads':'16 QK · 32 V heads',['Queries describe what the token needs to retrieve.','Keys describe how to find the stored information.','Values carry the information returned to the residual.','Gates control how much memory persists and how much is written.'][j],q?'512 groups':j===3?'Write β '+percent(gate('beta')):'128 channels per head')
    wire(p,[-4.2,y*.93,0],c,18,1.8/n,1.06,.08,1.36)
  }
  label([-6.48,2.26,-1],q?'Q · K · V':'QKV + gates',c,.96)
  if(q)sparsePages(false);else manifold(false)
  rect(stateAnchor,2.25,1.64,c,.67,0,.025)
  label([-4.12,-2.26,1.5],m?q?'Sparse KV':'State':q?'Sparse attention':'Recurrent state',c,-.98)
  item(stateAnchor,1.04,2.28,1.57,q?'Sparse attention':'Gated DeltaNet',q?'512 slots × 4 entries':'128 × 128 · 32 V heads',q?'The indexer selects context groups before attention reads their keys and values.':'Each head updates a fixed-size memory in place as tokens arrive.',q?simulation()||slice().pages?'512 scores · 2,048 entries':'512 slots · schematic':'α '+percent(gate('alpha'))+'   β '+percent(gate('beta')),'state')
  const proj=[-2.15,0,0]
  wire(stateAnchor,proj,c,45,1.98,1,.06,.87)
  slab(proj,.29,1.94,1.18,W,.79,22)
  label([-2.15,1.97,-1],m?'Proj.':'Projection',W,1.05)
  item(proj,.48,1.96,1.2,'Output projection','→ 2,048 channels','The projection combines head outputs into one residual update.',q?'16 query heads':'32 value heads')
  if(slice().mixer){
    wire(proj,mixP,W,26,1.52,.8,-.12,.92)
    for(let j=0;j<16;j++){
      const p=[-.56,(1.5-(j>>2))*.76,(j%4-1.5)*.54],val=slice().mixer[j]
      slab(p,.16,.339,.25,W,.52,2);if(val)dot(p,W,6+val*5,.32+val*.64)
      item(p,.36,.37,.26,'Stream mixer','4 × 4 · Hyper-Connection','Each row starts at one stream. Each column collects the contributions to a destination stream.','S'+((j>>2)+1)+' into S'+((j%4)+1)+' · '+coefficient(val),undefined,j)
    }
    label([-.56,-1.5,.96],'Mix × 4',W,-1.33)
  }else{
    // Qwen4 applies an independent sigmoid gate per stream and channel,
    // then divides the sum by four. No scalar transfer matrix is reported.
    for(let j=0;j<4;j++){
      const p=[-.78,(1.5-j)*.93,0]
      wire([proj[0],p[1],0],p,W,7,.22,.42,0,.77)
      const path=curve([streamsX,1.5-j,-.9],[p[0],p[1],-.53],W,.19,j/4,2.96+.58*j,42)
      if(!matrix)pulse(path,W,3.5,j/4,.37)
      slab(p,.3,.37,.64,W,.87,7)
      item(p,.4,.41,.67,'Gated stream '+(j+1),'2,048 gates · S'+(j+1),'The layer adds a scaled update to this stream. It gates a normalized copy channel by channel, then averages all four copies.','Architecture · gate values unreported',undefined,j)
      wire(p,branch,W,7,.19,.42,0,.15)
      const residual=curve(p,[8.04,p[1],-.4],W,.28,j/4,3.68+.81*j,46)
      if(!matrix)pulse(residual,W,3.4,j/4,.39)
    }
    lens(branch,W,8)
    label([-.78,-1.84,.54],'Gated mean',W,-1)
  }
  }
  const sumX=deep?7.26:8.04
  // The FFN residual mixer bypasses the experts. Their input comes from the attention path.
  wire(branch,[1.31,0,0],W,27,branch===mixP?1.36:.13,branch===mixP?.69:.1,0,branch===mixP?1.39:9)
  gateBoard(1.39,2.22,1.61)
  label([1.32,2.25,-1.48],'Router',G,1,deep?1.32:0)
  // Compare: token B's experts that A did not use run as a pink stream past the bank; shared experts turn ivory.
  const twin=compare?.b.routes[layer]
  if(twin)for(const [k,e] of twin.entries())if(!ids.includes(e))wire(gatePin(e),[sumX,(1.5-k*.43)*.68,0],A,6,.12,.5,(k%2?1:-1)*.32,.5)
  for(let i=0;i<=K;i++){
    const shared=i===K,p=block(i),active=shared||ids[i]!==undefined,sel=!shared&&focusId()===ids[i],both=!shared&&twin?.includes(ids[i]),col=shared?A:sel||both?W:active?G:S
    const w=shared?1.49:.88,h=shared?.395:.416,d=shared?.85:.76
    if(active){
      const from=shared?branch:gatePin(ids[i]),y=shared?-1.69:(i%2?1:-1)*.14
      wire(from,[p[0]-w/2,p[1],p[2]],shared?A:sel?W:beam,sel?15:8,.074,.113,y,3.5)
      if(!matrix)lens(from,col,sel?13:4.4)
      wire([p[0]+w/2,p[1],p[2]],[sumX,p[1]*.68,0],col,7,.29,.46,.08,.32)
    }
    slab(p,w,h,d,col,sel?1.41:.98,10)
    for(let j=0;j<3;j++){const z=p[2]+d+.012,x=p[0]+(j-1)*w*.23;edge([x,p[1]-h*.78,z],[x,p[1]+h*.78,z],col,.63);dot([x,p[1]+h*.78,z],col,4.8,.82)}
    const id=shared?undefined:ids[i]
    if(!shared&&compare?.b.routes[layer]?.includes(ids[i]))for(const k of [1.12,1.3])rect([p[0]-w/2-.02,p[1],p[2]],h*k,d*k,W,k<1.2?.9:.4,0,0,.04)
    const size=3*arch().H*arch().M/1e6
    pick(p,[w,2*h,2*d],{id,rank:i,kind:active?'expert':undefined,title:expName(i),dims:(size<10?size.toFixed(2):size.toFixed(1))+'M weights · '+(shared?deep?'':'BF16 ':routed+' ')+'SwiGLU',desc:shared?deep?'The shared expert runs on every token, beside the routed six.':'An independent gate adds this expert to every token.':'The expert transforms the token and returns a weighted update to the residual.',metric:shared&&deep?'Always on':(shared?'Shared gate ':'Route '+(i+1)+' · ')+weightLabel(weightOf(i))})
  }
  label([5.02,2.46,-.62],'Experts × '+K,G,deep?.91:1.14,deep?.43:0)
  label([5,-3.09,.59],'Shared + 1',A,-.86)
  const merge=[sumX,0,0]
  slab(merge,.35,2.13,1.27,W,.92,19)
  if(deep){
    item(merge,.42,2.16,1.32,'Expert sum',Hn+' channels','The weighted expert outputs and the shared path form one feed-forward update.',ids.length+' routed + 1 shared')
    deepWrites(label,item,wire,merge)
  }else{
    item(merge,.42,2.16,1.32,'Residual merge','4 × '+Hn,'Weighted expert outputs and the shared path rejoin the residual.',ids.length+' routed + 1 shared')
    label([8.04,-2.13,1.21],'Merge',W,-1.03)
  }
  matScale=opacity=1
}


function anatomy(){
  const wide=stageSize.w>600,sim=simulation(),s=slice(),r=selected(),id=rank===SH()?'shared':route()[rank],deep=ds()
  const col=rank===SH()?A:G,{E,K,H,M,En,Hn,Mn,routed,scoring}=arch()
  const part=(x,y,h,d,t,c,title,dims,desc,metric,detail=18)=>{
    const p=[x,y,0]
    slab(p,t,h,d,c,.9,detail)
    pick(p,[t+.13,h*2,d*2],{title,dims,desc,metric})
    return p
  }
  const note=(x,y,t,c=G,u=.95,z=0)=>tag([x,y,z],t,c,0,u,'part')
  const vector=(x,h,c=G)=>{
    const real=s.inputVec,peak=real?Math.max(1e-6,...Array.from(real.subarray(0,64),Math.abs)):1
    for(let i=0;i<64;i++){
      const y=(i-31.5)*h/32,v=real?real[i]/peak:s.taps?.find(t=>t.matrix==='input'&&t.col===i)?.value
      const a=[x,y,0],b=[x+.06,y,(v||0)*.85]
      edge(a,b,v<0?A:c,.94);dot(b,v<0?A:c,4.6,finite(Math.abs(v))?.92:.23)
    }
    pick([x,0,0],[.41,2*h,1.5],{title:'Input vector',dims:Hn+' channels',desc:'Each channel carries one coordinate of the token representation.',metric:'First 64 coordinates · '+(real?provenance(true):s.taps?.some(t=>t.matrix==='input')?'sparse sample':'unsampled')})
    note(x,-h,wide?'x · '+Hn:'x',W,-1.06)
    return [x,0,0]
  }
  if(micro==='expert'){
    const x=vector(-10.2,2.08),weight=weightOf(rank),act=s.channels?.[id]
    const precision=rank===SH()?deep?'':'BF16':routed,tail=precision?' · '+precision:''
    const values=channels().values
    const max=values?Math.max(...values.map(Math.abs),.00001):1
    for(let j=0;j<2;j++){
      const y=j?-1.59:1.59,c=j?A:G
      const p=part(-6.56,y,1.12,1.77,.69,c,j?'Up projection':'Gate projection',Mn+' × '+Hn+tail,j?'The up projection produces candidate features.':'SiLU turns the gate projection into a signed scale for each feature.',(M*H).toLocaleString('en-US')+' weights',23)
      note(p[0]+(j?1.04:0),y*1.53,(j?'W_up':'W_gate')+(wide?tail:''),c,j?-1.16:1.19,j?1.46:-1)
      bundle(x,p,c,35,1.75,.43,0,.55);bundle(p,[-3.58,0,0],c,37,1.03,1.35,0,.33)
    }
    const centre=[-3.58,0,0]
    for(let j=0;j<5;j++)rect([centre[0]+j*.052,0,0],.72,.73,W,.74,0,.061)
    lens(centre,W,16)
    pick(centre,[.45,1.52,1.52],{title:'SiLU(gate) ⊙ up',dims:Mn+' products',desc:'Each gate scales the corresponding up channel.',metric:'Elementwise multiplication'})
    bundle(centre,[-2.66,0,0],W,24,.34,.35,0,.1)
    // 512 channels sit in 4 rows of 128; DeepSeek's 2,304 in 6 rows of 384.
    const x0=-2.68,extent=5.75,nr=M>512?6:4,per=Math.ceil(M/nr),zs=nr===4?.69:.46,gc=M>512?48:32,gr=Math.ceil(M/gc),fine=M>512?.72:1
    for(let j=0;j<M;j++){
      const x=x0+(j%per)*extent/(per-1),z=(Math.floor(j/per)-(nr-1)/2)*zs
      const y=values?values[j]/max:0,c=y<0?A:G
      if(!values){
        const p=[x0+(j%gc)*extent/(gc-1),(Math.floor(j/gc)-(gr-1)/2)*.246*16/gr,0]
        dot(p,W,5.3*fine,.87)
        if(j%gc<gc-1)edge(p,[p[0]+extent/(gc-1),p[1],0],G,.34)
        if(j%gc===0)curve(centre,p,G,.46,j/M)
        if(j%gc===gc-1)curve(p,[4.91,0,0],G,.45,j/M)
        continue
      }
      const a=[x,0,z],b=[x,Math.sign(y)*Math.sqrt(Math.abs(y))*2.58,z]
      edge(a,b,c,.68*fine);dot(b,c,3.6*fine,.46)
      if(Math.abs(y)>.15){dot(b,c,7*fine,.59);dot(b,c,18*fine,.13)}
      if(!film&&depth===2)fieldPoints.push({kind:'channels',i:j,p:b})
    }
    if(values)for(let k=0;k<nr;k++)edge([x0,0,(k-(nr-1)/2)*zs],[x0+extent,0,(k-(nr-1)/2)*zs],S,.51)
    note(.16,2.52,'SiLU(gate) ⊙ up',W,1.2,-.87)
    note(.16,-2.36,values?Mn+' channels':Mn+' channel slots · unsampled',W,-1.08,.93)
    const down=part(5.57,0,2.13,1.82,.66,col,'Down projection',Hn+' × '+Mn+tail,'The projection returns the activated channels to residual width.',(M*H).toLocaleString('en-US')+' weights',29)
    note(5.57,2.15,'W_down',col,1.13,-1.31)
    bundle([3.18,0,0],down,col,38,.22,.95,.05,8)
    bundle(down,[8.31,0,0],col,38,1.87,1.22,0,.32)
    const m=part(8.36,0,.66,.77,.28,col,rank===SH()?deep?'Shared path':'Shared gate':'Router share',Hn+' channels',rank===SH()&&deep?'The shared expert joins the residual without a gate.':'The scalar weights this contribution before it joins the residual.',rank===SH()&&deep?'Always on':weightLabel(weight),8)
    bundle(m,[10.17,0,0],W,23,.49,.5,0,.21);lens([10.17,0,0],col,9);pick([10.17,0,0],[1,1,1],{title:'Residual merge',dims:Hn+' values',desc:'Weighted outputs rejoin the residual.'})
    note(8.36,-.75,deep?rank===SH()?'× 1':weightLabel(weight):'× '+percent(weight),col,-1.41)
    note(10.17,1.17,'Residual',W,.98)
    return
  }
  if(micro==='router'){
    const x=vector(-9.85,2.24,W),scores=gridScores(),ids=route()
    const cut=slice().logits?cutoff():null
    const sorted=cut?cut.order:scores?many(E,i=>i).sort((a,b)=>scores[b]-scores[a]||a-b):ids.slice().sort((a,b)=>weightOf(ids.indexOf(b))-weightOf(ids.indexOf(a)))
    bundle(x,[-7.01,0,0],G,48,2.03,.62,0,1.16)
    gateBoard(-7.02,2.79,2.05,true)
    note(-7.02,2.83,wide?'W_router · '+En+' × '+Hn:'W_router',W,.91,-1.45)
    const min=scores?scores[sorted[E-1]]:0,max=scores?scores[sorted[0]]:1
    // Relative router belief per expert: softmax on Qwen4, sqrtsoftplus affinity on DeepSeek. Peak is 1.
    const probs=scores&&relBelief(scores),sum=probs?.reduce((a,b)=>a+b)
    const start=-4.42,finish=5.55
    const loc=i=>start+(scores?Math.sqrt(i/Math.max(1,E-1)):i<=K?.30*Math.sqrt(i/Math.max(1,K)):.30+.70*(i-K)/Math.max(1,E-1-K))*(finish-start)
    let prev
    const height=i=>scores?5.12*(scores[sorted[i]]-min)/(max-min||1):4.89*(weightOf(ids.indexOf(sorted[i]))||0)/Math.max(.000001,...ids.map((_,j)=>weightOf(j)||0))
    for(let j=0;j<6;j++)edge([start,-2.47+j,0],[finish,-2.47+j,0],S,.14)
    for(let i=0;i<sorted.length;i++){
      const k=sorted[i],j=ids.indexOf(k),x=loc(i),c=j>=0?G:S
      const p=[x,-2.47,0],a=[x,-2.47+height(i),0]
      edge(p,a,c,j>=0?.97:.43)
      if(j>=0||k===focusId()){
        for(let m=-3;m<=3;m++)edge([x+.014*m,p[1],0],[x+.014*m,a[1],0],c,.49)
        lens(a,c,k===focusId()?13:6)
      }
      if(probs){
        const point=[x,-2.36+probs[k]*4.94,.22]
        if(prev)curve(prev,point,A,1,-1,0,6)
        if(i<10)lens(point,A,5)
        prev=point
      }
      pick([x,-2.47+height(i)/2,0],[.035*(E>256?.8:1),height(i)+.16,.24],{id:k,title:'E'+pad(k,3)+' · '+(j<0?'Excluded':'Selected'),dims:'Affinity rank '+(i+1),desc:scores?(deep?'Selection score (√softplus + noaux_tc bias); shares renormalize unbiased √softplus × 1.5.':'Softmax probability '+percent(probs[k]/sum)+' before top-'+numWord(K)+' normalization.'):'Full logits unavailable.',metric:(scores?(deep?'Score ':'Logit ')+scores[k].toFixed(3)+' · ':'')+(j<0?'No contribution':weightLabel(weightOf(j))+' routed')})
    }
    if(scores&&ids.length&&K<E){
      const cutoff=loc(K-.5)
      for(let i=0;i<24;i++)edge([cutoff,-2.61+i*.243,0],[cutoff,-2.48+i*.243,0],G,.93)
      const margin=scores[sorted[K-1]]-scores[sorted[K]]
      note(cutoff,3.12,'Top '+K,G,.53)
      note(cutoff+.06,-2.47,cut?.tied?'#'+K+' and #'+(K+1)+' tie at Q8':'#'+(K+1)+' missed by '+margin.toFixed(3),G,-1.42)
      note(2.32,2.12,(E-K)+' excluded',W,1.38)
      note(-2.42,-2.47,scoring,A,-1.04);if(wide)note(3.28,-2.47,'Rank · √ scale',W,-1.04)
    }else if(ids.length===K){
      const cutoff=loc(K-.35)
      for(let i=0;i<24;i++)edge([cutoff,-2.61+i*.243,0],[cutoff,-2.48+i*.243,0],G,.93)
      note(cutoff,3.12,'Top '+K,G,.53)
      note(2.24,2.05,(E-K)+' excluded · schematic',W,1.38)
      note(-2.69,-2.47,'Relative weight',G,-1.04)
      note(2.4,-2.47,'Logits not recorded',W,-1.04)
      for(let i=0;i<K;i++){
        const point=[loc(i),-2.47+height(i),.12]
        if(prev)curve(prev,point,A,.9,-1,0,12)
        prev=point
      }
      // No rank, identity, probability or tooltip is assigned to an unobserved gate.
      for(let i=K;i<E;i++){
        const u=(i-K)/(E-1-K),h=.13+3.05*(1-u)**1.75
        edge([loc(i),-2.47,0],[loc(i),-2.47+h,0],W,.29)
      }
    }
    for(let j=0;j<ids.length;j++){
      const y=2.24-j*.64,x=6.66,w=weightOf(j),hot=ids[j]===focusId()
      const p=[x,y,0],k=ids[j]
      edge(p,[10.28,y,0],S,.28)
      const b=[x+Math.min((w||0)*10,3.7),y,0]
      for(let m=-3;m<=3;m++)edge([x,y+m*.025,0],[b[0],y+m*.025,0],G,hot?1:.64)
      lens(b,G,hot?10:5)
      pick([8.36,y,0],[3.95,.53,.6],{id:k,title:expName(j),dims:'Rank '+(j+1),desc:'This weight multiplies the expert output.',metric:weightLabel(w)})
      if(wide)tag([8.37,y+.31,0],'E'+pad(k,3)+'   '+weightLabel(w),W,0,0,'share')
    }
    note(8.34,2.88,deep?'Output multiplier':'Route share',G,.82)
    return
  }
  if(deep){deepAttention(part,note,wide);return}
  if(isSparse()){
    const ix=part(-7.16,0,2.48,1.98,.64,A,'Lightning Indexer','4 × 128','The indexer scores compressed groups of four context entries before the sparse read.','Budget · 2,048 entries',30)
    note(-7.16,2.48,'Lightning Indexer',A,1.06,-1.56)
    for(let i=0;i<160;i++){
      const p=[-10+Math.floor(i/40)*.34,(i%40-19.5)*.121,0]
      dot(p,W,3.7,.65);if(!(i%4))curve(p,ix,A,.29,i/160)
    }
    pick([-9.5,0,0],[1.5,5,.4],{title:'Context groups',dims:'Example budget',desc:'The indexer searches the available context before selecting groups.'});note(-9.42,-2.45,'Context',W,-.86)
    bundle(ix,[-4.15,-.84,0],A,48,2.17,1.5,0,.15)
    sparsePages(true)
    note(0,1.04,wide?'512 slots × 4 entries':'512 × 4',A,1.43,-3.42)
    pick([0,.06,0],[8.2,1.98,7.42],{title:'Selected KV groups',dims:'512 slots × 4 entries',desc:'The height shows the reported score in each slot. The trace does not identify the original group.',metric:sim||s.pages?'512 slots':'512 slots · schematic'})
    for(let i=0;i<16;i++){
      const y=(i-7.5)*.319,p=[7.04,y,0]
      slab(p,.68,.108,.94,i<8?G:A,.82,3)
      pick(p,[.68,.23,1.88],{slot:i,title:'Query head '+(i+1),dims:'KV head '+(1+(i>>3)),desc:'This query shares keys and values with seven other heads.',metric:'Weighted sum · 256 channels'})
      const a=[4.17,-.62,(i-7.5)*.45]
      pulse(curve(a,p,A,.7,i/16),A,5,i/16)
      curve(p,[9.65,0,0],W,.66,i/16)
    }
    lens([9.65,0,0],G,12);pick([9.65,0,0],[1,1,1],{title:'Value sum',dims:'16 heads',desc:'Each output is the sum of selected values weighted by attention.'})
    note(7.04,2.56,'16 Q / 2 KV',W,1.07)
    note(9.35,-.45,'Value sum',G,-1.44)
    pick([7.04,0,0],[.68,5,1.88],{title:'Grouped-query attention',dims:'16 Q · 2 KV',desc:'Eight query heads share each KV head to compute a weighted sum.',metric:'256 channels per head'})
  }else{
    const available=sim||(s.head??0)===head,plane=statePlane()
    for(let i=0;i<2;i++){
      const y=i?-1.39:1.39,c=i?A:G,actual=available&&!sim?gate(i?'beta':'alpha'):undefined
      const example=actual==null&&!plane.measured,v=example?(i?plane.beta:plane.decay):actual
      const p=part(-7.23,y,.86,1.65,.32,c,i?'Write gate β':'Decay α','V head '+pad(head+1),i?'The write gate scales the key and value correction.':'Decay determines how much of the previous memory remains.',(example?'Example · ':'')+coefficient(v),14)
      bundle(p,[-4.05,0,0],c,24,.65,1.48,0,1.36)
      for(let j=0;j<32;j++){
        const x=-10.38+j*.076
        edge([x,y-.28,0],[x,y+.28,0],c,j<v*32?.94:.2)
      }
      note(-8,y*1.63,(i?'β · ':'α · ')+percent(v),c,i?-1.2:1.2)
    }
    manifold(true)
    rect([0,-1.71,0],3.87,4.21,W,.47,1,.021)
    const blk=statePlane().block
    note(0,1.57,blk?wide?'State · 32 × 32 block-avg':'32 × 32 block-avg':wide?'State · 128 × 128':'128 × 128',W,.79,-3.43)
    note(0,-1.71,'Fixed state · 0 KV',G,-.76,3.81)
    pick([0,0,0],[8.24,3.46,7.5],{title:'Recurrent state',dims:(blk?'32 × 32 block-avg of 128 × 128':'128 × 128')+' · V head '+pad(head+1),desc:'After decay, the write gate scales the correction between the incoming value and the current prediction.',metric:blk?provenance(true,'state')+' · 1,024 block means':available&&(s.surface||sim)?'16,384 entries per head':'Schematic · 16,384 entries per head'})
    const o=part(7.31,0,2.1,1.88,.42,G,'Readout','128 channels','The query reads the updated memory for this head.','Value head '+pad(head+1),23)
    bundle([4.18,0,0],o,G,42,.54,2.55,0,3.22)
    bundle(o,[9.92,0,0],W,28,1.86,.94,0,.09)
    note(7.31,2.17,'Readout',G,.97,-1)
  }
}
function machine(){
  if(depth<1||depth<1.42&&!only)backbone()
  if(depth>0&&depth<1.64)pipeline()
  if(depth>1){
    const u=depth-1
    anchor=targetPoint();matScale=.04+.96*u;opacity=easing(u*1.5)
    anatomy()
    matScale=opacity=1
  }
}

function branchTree(small,start=-7){
  const r=activeTree()
  if(!r.parents)return
  const p=r.parents,states=r.verdicts??[],depth=[],pos=[],siblings={},maxByDepth={}
  let max=1
  for(let i=0;i<p.length;i++){
    const d=depth[i]=i===0?0:depth[p[i]]+1
    max=Math.max(max,d)
    if(states[i]!=='accepted'&&i)maxByDepth[d]=(maxByDepth[d]||0)+1
  }
  const end=small?start+3.12:8.4,spacing=d=>small||max===1?d/max:!d?0:.24+.76*(d-1)/(max-1)
  if(!small){
    iris(-9.7,1.68,W,'Draft model',simulation()?'M-007 v3 · five layers':'Reported tree input')
    for(let k=0;k<(simulation()?5:0);k++){
      const x=-9+k*.29
      rect([x,0,0],1.68,1.68,G,.68,0,.042)
      for(let j=0;j<144;j++)dot([x,((j%12)-5.5)*.265,Math.floor(j/12)*.265-1.46],G,3.5,.64)
      ring([x,0,0],1.38,W,.33)
    }
    for(let j=0;j<36;j++){
      const t=j*pi/18
      curve([-9.4,1.32*cos(t),1.32*sin(t)],[start,0,0],j%3?W:G,.38,j/36)
    }
    for(let i=0;i<=max;i++){
      const x=mix(start,end,spacing(i))
      edge([x,-3.7,0],[x,3.7,0],S,.18)
      if(!film&&stageSize.w>620)tag([x,-4.08,0],i?'D'+pad(i):'Root',S)
    }
  }
  for(let i=0;i<p.length;i++){
    const d=depth[i],win=states[i]==='accepted',prune=states[i]==='pruned',c=win?G:prune?R:W
    const n=siblings[d]=(siblings[d]??0)+(win?0:1)
    const x=mix(start,end,spacing(d))
    const offset=win||!i?0:Math.ceil(n/2)*(n%2?-1:1)*Math.min(1.72,3.28/Math.ceil(maxByDepth[d]/2))
    const a=pos[i]=[x,offset*(small?.36:.93),win||!i?0:(n%2?1:-1)*(small?.24:.67)]
    if(i){
      const b=pos[p[i]],u=curve(b,a,c,win?.98:.72,win?0:-1,0,36)
      if(win){pulse(u,G,small?4:9,d*.32,.52);if(!small)for(const pt of u)dot(pt,G,22,.089)}
      if(!small)for(let j=0;j<9;j++){
        const v=(j-4)*.032
        curve([b[0],b[1]+v,b[2]],[a[0],a[1]+v,a[2]],c,win?.25:.128,-1,v*1.75,28)
      }
    }
    const rad=small?.083:win||!i?.255:.17
    if(prune){
      rect(a,rad,rad,c,.88,2,.01,.008)
      edge([x-rad,a[1]-rad,a[2]],[x+rad,a[1]+rad,a[2]],c,1)
      edge([x-rad,a[1]+rad,a[2]],[x+rad,a[1]-rad,a[2]],c,1)
    }else{ring(a,rad,c,.92,2,36);ring(a,rad*1.38,c,.3,2,36)}
    lens(a,c,small?prune?3.5:6:win||!i?15:5,prune?.57:1)
    pick(a,[rad*3,rad*3,rad*3],{node:i,title:'Node '+i+' · '+(states[i]??'unreported'),desc:showText(r.nodeText?.[i])})
    if(!small&&(stageSize.w>600||!prune))tag(a,showText(r.nodeText?.[i]??'#'+i).slice(0,14),c,0,win||!i?.82:.66,'node')
  }
}
function memory(){
  if(ds())return memoryDeep()
  const s=selected().stats??{},snapshot=stateOf(selected())?.tiers
  const modes=tiers?['NVMe','Host RAM','GPU VRAM']:['Cold prefill','KV + GDN state','Warm append']
  const cols=tiers?[W,A,G]:[A,W,G]
  for(let t=0;t<3;t++){
    const x=(t-1)*7.7,c=cols[t],layers=tiers?[8,6,4][t]:[6,4,1][t]
    if(!tiers&&t===1){
      for(let j=0;j<10;j++){
        const r=2.72+j*.058
        ring([x,0,0],r,j%3?W:G,j%3?.135:.66,1,140)
      }
      for(let j=0;j<84;j++){
        const a=j*pi/42
        dot([x+3.45*cos(a),0,3.45*sin(a)],G,4,.8)
      }
    }
    if(!tiers&&t===2){
      for(let j=0;j<6;j++)rect([x,(j-3)*.095,0],1.43,1.26,G,.51,1,.04)
      for(let j=0;j<24;j++){
        const u=j*pi/12
        pulse(curve([x-1.4,.54*cos(u),.56*sin(u)],[x,0,0],G,.3,j/24),G,4,j/24,.4)
      }
      lens([x,0,0],W,19)
    }
    for(let z=0;z<layers&&(tiers||t!==2);z++){
      const y=z*.39-(layers-1)*.195
      rect([x,y,0],2.55,2.25,c,.64,1,.029,.2)
      rect([x,y+.04,0],2.39,2.1,c,.28,1,.012,.16)
      const count=tiers?Math.min(1024,source.experts):256,side=Math.ceil(Math.sqrt(count)),mid=(side-1)*.5
      for(let i=0;i<count;i++){
        const p=[x+(i%side-mid)*.25*(16/side),y+.055,(Math.floor(i/side)-mid)*.289*(16/side)]
        const slot=(indexLayer()*source.experts+i)
        const active=tiers?snapshot?.[slot]==='NRG'[t]&&z===i%layers:(i*71+z*17)%53<4
        if(active&&tiers)fieldPoints.push({p,kind:'residency',i})
        if(active&&i===focusId()&&tiers){ring(p,.24,W,.95,1);lens(p,W,13)}
        else if(active)lens(p,c,5.2,.88)
        else dot(p,c,2.4,.37)
      }
    }
    const stat=tiers?[s.promotions,s.ramHits,s.gpuHits][t]:['128.6 s','511,055 tok','96.2 ms'][t]
    tag([x,1.5,-2],modes[t],c,0,.89)
    tag([x,-1.4,2],tiers?(stat?.toLocaleString('en-US')??'—')+[' promotions',' hits',' hits'][t]:stat,c,0,-1.04,'node')
    pick([x,0,0],[4.4,layers*.39,5.1],{tier:t,title:modes[t],desc:tiers?['A miss brings expert weights in from disk.','The host cache can serve the GPU without another disk read.','Resident experts run without a host transfer.'][t]:['The GPU builds state for the initial prompt.','The next turn can reuse the saved state.','Only the new input needs a prefill.'][t],
      metric:tiers?(stat?.toLocaleString('en-US')??'—')+[' promotions',' RAM hits',' GPU hits'][t]+(simulation()?' · simulated':''):['128.614 s · cold TTFT','511,055 cached tokens','96.20 ms · warm TTFT'][t]})
    if(t===2)break
    for(let j=0;j<32;j++){
      const z=(j%8-3.5)*.41,y=((j>>3)-1.5)*.4
      const path=curve([x+2.12,y,z],[x+(!tiers&&t===1?6.4:5.58),.58*y,z*.66],cols[t+1],.35,j/32,.25*sin(j*.48),28)
      if(j%4===0&&(!tiers||simulation()&&s.promotions>0))pulse(path,cols[t+1],5,j/32,.5)
    }
  }
}




// ---------- DeepSeek-V4.1-Flash · X-Ray front half, attention anatomy and the memory budget ----------
// A row is one source, a column is one destination. Keep the bypass clear of the router.
const mixCell=(r,c)=>[-.26+(c-1.5)*.51,3.97+(1.5-r)*.49,0]
function deepFront(streamsX,c,q,label,wire,item,branch){
  const s=slice(),{Hn,kv,engram}=arch(),kind=source.layers[layer],kvs=kind.startsWith('KVS'),pre=s.hcPre,mx=s.mixer
  for(let j=0;j<4;j++){
    const p=[streamsX,1.5-j,0]
    slab(p,.34,.42,.99,W,.9,8)
    item(p,.44,.48,1,'Incoming stream '+(j+1),Hn.toLocaleString('en-US')+' channels · 1 of 4','One of four vectors carrying this token’s state into the layer. Attention reads a weighted sum of all four. Its update joins a separate, unrecorded mix of the streams.','Architecture · attention read weights unreported',undefined,j)
    wire(p,[-6.48,(1.5-j)*.38,(j-1.5)*.08],W,12,.26,.5,.1,.52)
  }
  label([streamsX,-1.95,.58],'4 streams',W,-.94)
  if(engram.includes(layer))engramDock(label,item)
  else lens([-6.48,0,0],W,9)
  wire([-6.48,0,0],[-4.2,0,0],c,30,1.25,1.05,.06,1.32)
  if(q)sparsePages(false);else slidingWindow(false)
  rect(stateAnchor,2.25,1.64,c,.67,0,.025)
  const src=kv.filter(x=>x<=layer).at(-1)
  label([-4.12,-2.26,1.5],q?kvs?'KV source · 512':'Indexer · 512':'Window · 128',c,-.98)
  item(stateAnchor,1.04,2.28,1.57,q?kvs?'KV source':'Sparse indexer':'Sliding window',q?'512 groups · shared KV':'128 tokens · shared KV',
    q?kvs?'This layer writes shared keys and values. Its indexer selects up to 512 groups.':'The indexer scores the shared cache and selects up to 512 groups.':'Attention reads at most 128 recent positions.',
    q?s.pages?'512 scores · '+provenance(true,'groups'):'512 slots · schematic':src===undefined?'Own window cache':'Shared KV from L'+pad(src+1),'state')
  // KV sharing: sources send their cache downstream; readers take it from the latest source above them.
  const floorKV=(a,b,t)=>{for(let j=0;j<5;j++){const path=curve([a[0],a[1],a[2]+(j-2)*.09],[b[0],b[1],b[2]+(j-2)*.09],A,.5,j/5,-.55,22);pulse(path,A,4.2,j/5,.34)};label([(a[0]+b[0])/2,-2.75,-1.25],t,A,-.55)}
  if(kvs)floorKV([-4.14,-1.72,-1.1],[10.8,-1.9,-1.1],'KV to L'+pad(layer+2)+'+')
  else if(src!==undefined)floorKV([-11.2,-1.9,-1.1],[-4.14,-1.72,-1.1],'Shared KV · L'+pad(src+1))
  const proj=[-2.15,0,0]
  wire(stateAnchor,proj,c,45,1.98,1,.06,.87)
  slab(proj,.29,1.94,1.18,W,.79,22)
  // Lean the tag right of its plate so the leader never runs up through the heading's provenance line.
  label([-2.15,1.97,-1],stageSize.w<600?'Proj.':'Projection',W,.8,stageSize.w<600?0:.24)
  item(proj,.48,1.96,1.2,'Output projection','→ '+Hn+' channels','The projection returns the attention output to residual width.',q?'Up to 512 groups':'128-token window')
  // Attention writes back to the incoming residuals. This update is schematic.
  // The measured read and FFN mixer both take these *post*-attention streams.
  for(let r=0;r<4;r++){
    const p=[-.85,(1.5-r)*.93,0]
    wire([proj[0],p[1],0],p,W,7,.25,.52,0,.9)
    const skip=curve([streamsX,1.5-r,-.8],[p[0],p[1],-.61],W,.14,r/4,2.9+.61*r,44)
    if(!matrix)pulse(skip,W,3,r/4,.31)
    slab(p,.28,.37,.63,W,.92,7)
    item(p,.39,.41,.66,'HC stream '+(r+1),Hn.toLocaleString('en-US')+' channels · 1 of 4','One of four vectors after attention. Its read weight scales the vector for the feed-forward input. The same vector also enters the mixer.','Read S'+(r+1)+' · '+coefficient(pre?.[r]),undefined,r)
    wire(p,branch,W,7,.19,.42,0,.15)
    const fork=curve([p[0],p[1],-.5],mixCell(r,0),W,.45,r/4,0,24)
    if(!matrix)pulse(fork,W,3.8,r/4,.46)
    for(let col=0;col<4;col++){
      const cell=mixCell(r,col),j=r*4+col,v=mx?.[j]
      slab(cell,.36,.19,.22,W,.54,2)
      if(finite(v))dot(cell,W,4+v*10,.24+.76*v)
      item(cell,.42,.22,.24,'Stream mixer','4 × 4 · Sinkhorn-20','Each row starts at one post-attention stream. Each column collects the residual for one destination.','S'+(r+1)+' into S'+(col+1)+' · '+coefficient(v),undefined,j)
    }
  }
  lens(branch,W,8)
  label([-.85,-1.81,.54],'Read · 4 → 1',W,-.92,.58)
  if(stageSize.w<600)label(mixCell(1,3),'Mixer',W,0,2.54)
  else label(mixCell(0,3),'Sinkhorn 4 × 4',W,.5,1.86)
}
function deepWrites(label,item,wire,merge){
  const post=slice().hcPost
  for(let j=0;j<4;j++){
    const v=post?.[j],p=[8.44,(1.5-j)*.84,0]
    wire([merge[0],p[1],0],p,G,7,.19,.6,0,.79)
    // The residual bypass joins the scaled FFN output at each destination.
    const path=curve(mixCell(0,j),p,W,.4,j/4,1.21+j*.47,50)
    if(!matrix)pulse(path,W,4,j/4,.39)
    slab(p,.22,.2,.55,G,.7,3)
    if(finite(v)){const a=[8.31,p[1]+.24,-.5],b=[8.31,p[1]+.24,-.5+.5*v];edge(a,b,G,.95);dot(b,G,4,.85)}
    item(p,.36,.24,.56,'HC write','Stream '+(j+1)+' · post weight','The write weight scales the update added to this destination’s mixed residual.','Write S'+(j+1)+' · '+coefficient(v),undefined,j)
  }
  label([8.44,-1.6,.56],'HC write',G,-1.46)
}
// Engram on L02 and L15: eight head bars on the dock's face and one fetch line per looked-up n-gram.
function engramDock(label,item){
  const e=slice().engram,x=-6.48,hp=Math.max(1e-6,...(e?.heads??[1]))
  slab([x,0,0],.5,1.6,.9,W,.82,10)
  for(let h=0;h<8;h++){
    const y=1.26-h*.36,v=e?e.heads[h]/hp:0
    rect([x-.27,y,0],.11,.72,W,.16,0,0,.02)
    if(e&&v>0)rect([x-.27,y,-.72+.72*v],.11,.72*v,G,.92,0,.34,.02)
  }
  // Host RAM sits below the floor, as the Engram banks do under the Backbone; the fetch lines rise into the head bars.
  const host=[x-.3,-3.05,-1.9]
  lens(host,W,9,.8)
  for(const [k,g] of (e?.ngrams??[]).entries()){
    const path=curve([host[0]+(k-1)*.36,host[1],host[2]],[x-.26,1.3-k*.48,-.75],G,.25+.55*Math.min(1,(g.norm??.6)/2),k/3,.32,16)
    pulse(path,G,3.5+g.n*.6,k/3,.28+.45*e.gate)
  }
  lens([x+.32,0,0],G,6+14*(e?.gate??0),.9)
  item([x,0,0],.56,1.6,.9,'Engram lookup','8 heads · n = 2, 3, 4','Hashed 2-, 3- and 4-grams of the latest tokens fetch static embeddings from host RAM. A gate decides how much joins the residual.',e?'Gate '+e.gate.toFixed(3)+' · norm '+e.norm.toFixed(2):'No lookup recorded')
  // Below the dock the attention stage's own label already sits, so the dock is named above it and Host RAM leans right.
  label([x,1.62,0],'Engram · 8 heads',G,1.05,-.45)
  label(host,'Host RAM',W,-.75,.6)
}
// Sliding-window attention is architecture here: the trace records no window weights, so nothing is lit by value.
function slidingWindow(wide){
  for(let i=0;i<128;i++){
    const a=.16+.62*(i/127)**2
    if(wide){
      const u=i%16-7.5,v=(i>>4)-3.5,p=[u*.52,-.84,v*.47]
      rect(p,.2,.18,W,.3+.6*a,1,a*.22,.014)
      if(i>=120){edge(p,[p[0],-.84+.9,p[2]],W,.5);dot([p[0],.06,p[2]],W,4,.7)}
    }
    else rect([-4.14,(i%32-15.5)*.132,((i>>5)-1.5)*.62],.052,.24,W,a,0,a*.25,.01)
  }
}
function deepAttention(part,note,wide){
  const s=slice(),{kv}=arch(),kind=source.layers[layer],q=isSparse(),kvs=kind.startsWith('KVS'),src=kv.filter(x=>x<=layer).at(-1)
  const from=kvs?'Written here · L'+pad(layer+1):src===undefined?'Own window cache':'Shared KV · L'+pad(src+1)
  if(q){
    for(let i=0;i<96;i++){
      const p=[-10.1+Math.floor(i/32)*.3,(i%32-15.5)*.15,0]
      dot(p,A,3.4,.62)
    }
    pick([-9.8,0,0],[1.1,5,.4],{title:'Shared KV',dims:kvs?'Written by this layer':'Read from L'+pad((src??layer)+1),desc:'Four layers publish shared keys and values for later layers to read.'})
    note(-9.8,-2.5,from,A,-.86)
    const ix=part(-7.16,0,2.3,1.9,.6,A,'Sparse indexer','index_topk 512','The indexer scores compressed blocks of the shared KV cache and selects up to 512 for attention.',s.pages?'512 scores · '+provenance(true,'groups'):'512 slots · schematic',28)
    for(let i=0;i<96;i+=4)curve([-10.1+Math.floor(i/32)*.3,(i%32-15.5)*.15,0],ix,A,.28,i/96)
    note(-7.16,2.32,'Sparse indexer',A,1.06,-1.5)
    bundle(ix,[-4.15,-.84,0],A,48,2.17,1.5,0,.15)
    sparsePages(true)
    note(0,1.04,wide?'512 index slots':'512',A,1.43,-3.42)
    pick([0,.06,0],[8.2,1.98,7.42],{title:'Selected KV groups',dims:'512 groups',desc:'The height shows the reported score in each slot. The trace does not identify the original group.',metric:s.pages?'512 slots · '+provenance(true,'groups'):'512 slots · schematic'})
    const read=part(6.9,0,2.1,1.5,.5,A,'Attention read','512 groups','Attention weighs the selected keys and sums their values.',s.attn?'Top '+s.attn.length+' targets on the token tape':'Weights not recorded',18)
    for(let i=0;i<16;i++)pulse(curve([4.17,-.62,(i-7.5)*.45],read,A,.6,i/16),A,4.6,i/16)
    bundle(read,[9.65,0,0],W,20,1.2,.9,0,.1)
    lens([9.65,0,0],G,12);pick([9.65,0,0],[1,1,1],{title:'Value sum',dims:'Attention output',desc:'The weighted sum of selected values returns to the residual.'})
    note(6.9,2.12,s.attn?'Beams on the token tape':'Attention read',W,1.04)
    note(9.35,-.45,'Value sum',G,-1.44)
    return
  }
  // A window of 128 tokens slides with every step; older context is reachable only through the indexer layers.
  // Older context lies outside the window: faint, unread.
  for(let i=0;i<96;i++)dot([-9.6+(i%24)*.2,-.84,((i/24|0)-1.5)*.47],W,2.4,.12)
  note(-7.3,-.84,'Outside the window',W,-1.05)
  slidingWindow(true)
  note(0,1.2,wide?'Sliding window · 128 tokens':'128 tokens',W,1.05,-1.9)
  note(3.64,.25,'Newest 8',W,.9,1.9)
  pick([0,-.6,0],[8.6,1.2,4],{title:'Sliding window',dims:'128 most recent tokens',desc:'Attention here sees only the last 128 positions. Far context arrives through the four KV sources and their indexers.',metric:'Architecture · window weights not recorded'})
  if(src!==undefined){
    for(let j=0;j<5;j++){const path=curve([-10.4,-2.3,-1.9+j*.12],[-4.2,-.9,-1.6+j*.12],A,.5,j/5,-.4,20);pulse(path,A,4,j/5,.32)}
    note(-10.4,-2.3,from,A,-.7,-1.6)
  }
  for(let i=0;i<16;i++){const u=i%16-7.5;curve([u*.52,-.84,1.65],[6.9,0,0],W,.32,i/16,.25)}
  lens([6.9,0,0],G,12);pick([6.9,0,0],[1,1,1],{title:'Window read',dims:'128 positions',desc:'The query reads keys and values inside the window only.'})
  bundle([6.9,0,0],[9.65,0,0],W,20,1.2,.9,0,.1)
  lens([9.65,0,0],G,10);pick([9.65,0,0],[1,1,1],{title:'Value sum',dims:'Attention output',desc:'The weighted sum of window values returns to the residual.'})
  note(6.9,-.7,'Window read',W,-1.2)
}
// View 3 for DeepSeek: where 475.24 GiB lives. Host-RAM Engram, the neural weight budget, and four shared KV sources.
function memoryDeep(){
  const r=selected(),l=indexLayer(),ids=r.routes[l]??[],{engram,kv}=arch(),xs=[-7.7,0,7.7]
  // Host RAM: the two Engram banks, their gates from this token's lookups.
  for(const [k,el] of engram.entries()){
    const p=[xs[0]+(k-.5)*1.9,-.2,0],e=r.slices?.[el]?.engram
    slab(p,1.1,1.55,.9,W,.82,12)
    if(e)lens([p[0],1.62,0],G,5+12*e.gate,.9)
    tag([p[0],-1.75,.9],'L'+pad(el+1),G,0,-.7,'node')
    pick(p,[1.4,3.4,2.2],{engram:el,title:'Engram bank · L'+pad(el+1),desc:'This bank reads short token sequences from host memory.',metric:e?'Gate '+coefficient(e.gate):'Unreported'})
  }
  tag([xs[0],1.5,-2],'Host RAM',W,0,.89)
  tag([xs[0],-1.4,2],'188.8 GiB Engram',W,0,-1.04,'node')
  pick([xs[0],0,0],[.42,3.4,2.2],{tier:0,title:'Host RAM · Engram',dims:'188.8 GiB · 2 n-gram tables',desc:'Short token sequences select rows from two tables in host memory.',metric:engram.map(el=>{const e=r.slices?.[el]?.engram;return 'L'+pad(el+1)+' gate '+(e?e.gate.toFixed(2):'—')}).join(' · ')})
  // Neural weights, independent of physical placement. The top plate lights this token's experts at the selected layer.
  for(let z=0;z<5;z++){
    const y=z*.39-.78,top=z===4
    rect([xs[1],y,0],2.6,1.8,G,.64,1,.029,.2)
    for(let i=0;i<384;i++){
      const p=[xs[1]+(Math.floor(i/24)-7.5)*.21,y+.055,(i%24-11.5)*.21]
      if(top&&ids.includes(i))lens(p,G,5.6,.95)
      else if(top)dot(p,G,2.2,.42)
      else if(i%3===0)dot(p,G,1.8,.22)
    }
  }
  tag([xs[1],1.5,-2],'Weights',G,0,.89)
  tag([xs[1],-1.4,2],'286.4 GiB neural model',G,0,-1.04,'node')
  pick([xs[1],0,0],[3.8,2.4,5.4],{tier:1,title:'Neural model',dims:'286.4 GiB · 384 MXFP4 experts per layer',desc:'This is the full neural weight budget. The single-GPU recording does not report per-expert residency.',metric:ids.length+' of 384 routed at L'+pad(l+1)})
  // Shared KV: four source layers serve every other layer across a million tokens.
  for(const [k,s] of kv.entries()){
    const y=-.9+k*.6
    ring([xs[2],y,0],2.15-k*.12,A,.62,1,120);ring([xs[2],y,0],1.95-k*.12,A,.18,1,120)
    tag([xs[2]+2.2-k*.12,y,0],'L'+pad(s+1),A,.4,0,'share')
  }
  for(let j=0;j<72;j++){const a=j*pi/36;dot([xs[2]+2.6*cos(a),-1.2,2.6*sin(a)],A,2.6,.42)}
  tag([xs[2],1.5,-2],'Shared KV',A,0,.89)
  tag([xs[2],-1.4,2],'4 sources · 1M context',A,0,-1.04,'node')
  pick([xs[2],0,0],[5,2.6,5],{tier:2,title:'Shared KV cache',dims:'4 KV sources · 1M context',desc:'Four layers publish shared keys and values. Later layers can reuse the latest source through a window or a sparse indexer.',metric:'Sources '+kv.map(s=>'L'+pad(s+1)).join(' · ')})
  // Engram fetches flow into the GPU; the GPU writes and reads the shared cache.
  const gate=Math.max(0,...engram.map(el=>r.slices?.[el]?.engram?.gate??0))
  for(let j=0;j<24;j++){
    const z=(j%6-2.5)*.42,y=((j/6|0)-1.5)*.4
    const a=curve([xs[0]+1.15,y,z],[xs[1]-1.9,.6*y,.66*z],G,.18+.5*gate,j/24,.2*sin(j*.5),24)
    if(j%4===0&&gate>.02)pulse(a,G,4.6,j/24,.3+.4*gate)
    const b=curve([xs[1]+1.9,y,z],[xs[2]-2.2,.6*y,.66*z],A,.32,j/24,.2*sin(j*.5),24)
    if(j%4===2)pulse(b,A,4.6,j/24,.36)
  }
}
