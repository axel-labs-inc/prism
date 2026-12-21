// Signal examples are isolated from transport. They never enter the recording.
let waveCache,channelCache,fieldPoints=[]
// Q8 tensors decode once per slice. The raw recording is never mutated, so export stays byte-faithful.
const denseCache=new WeakMap(),EMPTY=Object.freeze({})
function dense(s){
  if(!s)return EMPTY
  let d=denseCache.get(s)
  if(d)return d
  d={...s}
  for(const k of ['logits','surface','surface32','pages','inputVec','mixer','hcPre','hcPost'])if(s[k]!==undefined)d[k]=decodeQ8(s[k])
  if(s.channels)d.channels=Object.fromEntries(Object.entries(s.channels).map(([k,v])=>[k,decodeQ8(v)]))
  if(s.tiles)d.tiles=s.tiles.map(t=>({...t,data:decodeQ8(t.data)}))
  denseCache.set(s,d)
  return d
}
// In motion compare the same 4 × 4 region on each step of a mixed-resolution run.
// Keep full-only recordings and worked examples at their original resolution.
function poolStateInMotion(a){
  if(!playing||!a.measured||a.block)return false
  return rows.some(r=>{
    const s=r.slices?.[layer]
    return s?.surface32&&!s.surface&&(s.head??0)===head
  })
}
function meanGrid(v){
  const g=new Float64Array(1024)
  for(let i=0;i<v.length;i++)g[(i>>9)*32+((i>>2)&31)]+=v[i]/16
  return new Float32Array(g)
}
// Consecutive captures can have different resolutions. Compare at the
// common 4 × 4 mean only. The difference includes recording error.
function memoryBlocks(){
  const s=slice(),prev=rows[at-1],now=s.surface32??(s.surface&&meanGrid(s.surface))
  if(!now)return
  const p=prev&&prev.seq+1===selected().seq&&slice(prev)
  if(!p||p.head!==s.head||!Number.isFinite(s.alpha))return {now}
  const prior=p.surface32??(p.surface&&meanGrid(p.surface))
  if(!prior)return {now}
  const kept=prior.map(v=>v*s.alpha)
  // Rounding to Q8 costs at most half a step per value, including
  // after averaging. The prior's rounding contribution decays too.
  const scale=r=>{
    const a=r.slices[layer]
    return (a.surface32??a.surface)?.scale
  }
  const rounding=(scale(selected())+s.alpha*scale(prev))/2
  const change=now.map((v,i)=>v-kept[i])
  return {prior,kept,now,change,rounding,allWithin:change.every(v=>Math.abs(v)<=rounding)}
}
function statePlane(){
  const r=selected()
  if(waveCache?.r===r&&waveCache.l===layer&&waveCache.h===head)return waveCache
  // Full 128 × 128 wins; otherwise the real 32 × 32 block average; otherwise a labelled worked example.
  const s=slice(),own=(s.head??0)===head,full=own&&s.surface,block=own&&!full&&s.surface32,observed=full||block||null
  const a=waveCache={r,l:layer,h:head,measured:!!observed,values:observed,n:block?32:128,block:!!block}
  if(!observed){
    // A worked delta correction for a smooth prior and a normalized synthetic key.
    const phase=r.seq*.082+head*1.4+layer*.39
    const key=many(128,i=>cos(i*.069+phase)),norm=Math.hypot(...key)
    key.forEach((k,i)=>key[i]=k/norm)
    const decay=.81+.12*cos(phase),beta=.56+.24*sin(phase)
    const prior=new Float32Array(16384),values=new Float32Array(16384),error=[]
    for(let i=0;i<128;i++){
      const x=(i-63.5)/64
      let pred=0
      for(let j=0;j<128;j++){
        const z=(j-63.5)/64
        const v=2.05*sin(x*6+1.7*z+phase)*cos(4*z-1.5*x+phase*.5)*Math.exp(-1.22*(x*x+z*z))+.17*sin(13*z+phase)
        prior[128*i+j]=v
        pred+=v*key[j]
      }
      error.push(2*sin(i*.13-phase)-pred)
      for(let j=0;j<128;j++)values[i*128+j]=decay*prior[i*128+j]+beta*error[i]*key[j]
    }
    Object.assign(a,{key,prior,decay,beta,error,values})
  }
  if(observed){let m=1e-6;for(const v of observed)m=Math.max(m,Math.abs(v));a.scale=1.8/m}else a.scale=1
  // One 32 × 32 sheet for every step: the exact 4 × 4 block mean of a 128 × 128 state, so playback never strobes in density.
  if(a.n===32){a.grid32=a.values;a.scale32=a.scale}
  else{
    const g=meanGrid(a.values),m=Math.max(1e-6,...g.map(Math.abs))
    a.grid32=g;a.scale32=observed?1.8/m:1
  }
  return a
}
function channels(){
  const r=selected(),owner=rank===SH()?'shared':route()[rank]
  if(channelCache?.r===r&&channelCache.l===layer&&channelCache.owner===owner)return channelCache
  const values=slice().channels?.[owner]
  const a=channelCache={r,l:layer,owner,measured:!!values,values}
  if(!values){
    const M=arch().M,p=layer*.31+rank+r.seq*.095
    a.gate=many(M,j=>2.65*sin(2.38*j+p)*cos(j*.25+p*.42)-.56)
    a.up=many(M,j=>sin(j*.69+p*.6)*cos(j*18.18+p))
    a.values=a.gate.map((g,j)=>g/(1+Math.exp(-g))*a.up[j])
  }
  return a
}
const coordName=(kind,i)=>kind==='surface'?(waveCache?.block?'Block [':'State [')+Math.floor(i/(waveCache?.n??128))+', '+i%(waveCache?.n??128)+']':kind==='channels'?'Channel '+pad(i,3):kind==='pages'?'Sparse slot '+i:'Expert E'+pad(i,3)
const signed=x=>!Number.isFinite(x)?'Unreported':String(+x.toPrecision(6))
function nearestPoint(x,y){
  // Project once per pick with one matrix and no per-sample mesh allocations.
  if(!fieldPoints.length)return
  const m=new T.Matrix4().multiplyMatrices(cam.projectionMatrix,cam.matrixWorldInverse).elements
  let best=100,hit
  for(const pt of fieldPoints){
    const [a,b,c]=pt.p,iw=1/(m[3]*a+m[7]*b+m[11]*c+m[15])
    const dx=((m[0]*a+m[4]*b+m[8]*c+m[12])*iw+1)*stageSize.w/2-x
    if(dx*dx>best)continue
    const dy=(1-(m[1]*a+m[5]*b+m[9]*c+m[13])*iw)*stageSize.h/2-y
    if(dx*dx+dy*dy<best){hit=pt;best=dx*dx+dy*dy}
  }
  if(!hit)return
  const {kind,i,p}=hit
  if(kind==='residency')return {point:kind,i,p,id:i,title:coordName(kind,i),dims:source.layers[layer]+' · L'+pad(layer+1),desc:'Residency locates the weights. Routing determines whether this token used them.',metric:route().includes(i)?'Routed':'Outside the route'}
  const a=kind==='surface'?statePlane():kind==='channels'?channels():{values:slice().pages,measured:!!slice().pages}
  if(kind==='surface'){
    const row=a.block?i>>5:i>>9,col=a.block?i%32:(i%128)>>2
    const metric=(a.measured?provenance(true,'state'):'Worked example')+' · mean '+signed(a.grid32[row*32+col])
    return {p,i,point:kind,title:'State block ['+row+', '+col+']',dims:'4 × 4 mean · V head '+pad(head+1),
      desc:'This height summarizes values '+(4*row)+'–'+(4*row+3)+' against keys '+(4*col)+'–'+(4*col+3)+'.',
      metric,pooled:!a.block&&!poolStateInMotion(a)}
  }
  return {p,i,point:kind,title:coordName(kind,i),dims:kind==='channels'?expName(rank)+' · SiLU(gate) × up':'512 index slots',
    desc:kind==='channels'?'A signed feature contributes to the down projection.':'A budget slot holds a group of keys and values.',
    metric:(a.measured?provenance(true):a.values?'Worked example':'No score')+(a.values?' · '+signed(a.values[i]):'')}
}
