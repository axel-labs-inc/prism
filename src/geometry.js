// Optical drawing. World units belong to the diagram. All route endpoints are real lattice coordinates.
const T=THREE,gl=$('#gl'),stage=$('#stage'),renderer=new T.WebGLRenderer({canvas:gl,alpha:true,antialias:true,preserveDrawingBuffer:film})
renderer.setClearColor(0,0);renderer.outputColorSpace=T.SRGBColorSpace
const scene=new T.Scene(),cam=new T.OrthographicCamera(-1,1,1,-1,.01,180),ray=new T.Raycaster()
const V=a=>new T.Vector3(...a),pi=Math.PI,cos=Math.cos,sin=Math.sin
const G=[159/255,210/255,122/255],beam=[.34,.68,.19],A=[242/255,166/255,200/255],R=[201/255,93/255,120/255],W=[244/255,241/255,234/255],S=[228/255,224/255,216/255]
let depth=0,transition=null,micro=null,only=false,matrix=false,head=0,rank=0,matScale=1,opacity=1,anchor=[0,0,0]
const warp=p=>matScale===1?p:p.map((x,i)=>mix(anchor[i],x,matScale))
const easing=t=>cap(t)**2*(3-2*cap(t))
const stageSize={w:0,h:0,scale:1,ratio:1}
let yaw=.54,tilt=.48,zoom=1,destYaw=yaw,destTilt=tilt,destZoom=zoom,spread=0
let labels=[],picks=[],streams=[],hoverHit=null,drag=null,frameT=0,rawTime=0
const matPick=new T.MeshBasicMaterial({side:T.DoubleSide}),unit=new T.BoxGeometry()
function pick(p,sz,meta){
  if(opacity<.5||matScale<.8)return
  const mesh=new T.Mesh(unit,matPick)
  mesh.position.set(...p);mesh.scale.set(...sz);mesh.updateMatrixWorld()
  mesh.userData=meta;picks.push(mesh)
}
function project(p){
  const v=V(p).project(cam)
  return [(v.x+1)*stageSize.w/2,(1-v.y)*stageSize.h/2]
}
function tag(p,s,c=W,dx=0,dy=0,role=''){
  if(opacity>.65&&matScale>.9&&matScale<1.05)labels.push({p,s,c,dx,dy,role})
}
const uniforms={phase:{value:0},px:{value:1},magnify:{value:1}}
// Batch translucent glass, glass edge lines and lens-shaped points. Linear pulse phase never changes route identity.
function batch(kind,order){
  const points=kind==='dots'||kind==='etch',line=kind==='lines'||kind==='trim',physical=order<0
  const geo=new T.BufferGeometry()
  const mat=new T.ShaderMaterial({transparent:true,depthWrite:kind==='body',depthTest:physical,blending:kind==="body"?T.NormalBlending:T.AdditiveBlending,side:T.DoubleSide,uniforms,
    vertexShader:'attribute vec4 pigment; attribute vec2 optical; varying vec4 v; varying float u; uniform float px,magnify; void main(){ v=pigment;u=optical.y; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);'+(physical&&kind!=='body'?'gl_Position.z-=.00021;':'')+'gl_PointSize=max(1.,optical.x*px*magnify); }',
    fragmentShader:'varying vec4 v; varying float u; uniform float phase; void main(){ float a=v.a; if(u>=0.){ float q=fract(u-phase); a*=.7+2.7*exp(-q*30.); }'+(points?'float d=length(gl_PointCoord-.5)*2.; if(d>1.)discard; a*=exp(-d*d*5.0)*(1.-smoothstep(.78,1.,d));':'')+' gl_FragColor=vec4(v.rgb,a); }'})
  mat.forceSinglePass=true
  const obj=points?new T.Points(geo,mat):line?new T.LineSegments(geo,mat):new T.Mesh(geo,mat)
  obj.frustumCulled=false;obj.renderOrder=order;scene.add(obj)
  let capacity=0,count=0,P,C,O
  function allocate(n){
    capacity=n
    const attr=(name,width,old)=>{
      const a=new T.Float32BufferAttribute(new Float32Array(n*width),width)
      if(old)a.array.set(old.array)
      geo.setAttribute(name,a);return a
    }
    if(P)geo.dispose()
    P=attr('position',3,P);C=attr('pigment',4,C);O=attr('optical',2,O)
  }
  function vertex(p,c,a,size=1,u=-1){
    if(count>=capacity)allocate(Math.max(count*2,4096))
    p=warp(p);a*=opacity*(kind==="body"||stageSize.w>=600?1:kind==="lines"?.38:kind==="dots"?.54:.76)
    P.setXYZ(count,p[0],p[1],p[2]);C.setXYZW(count,c[0],c[1],c[2],a);O.setXY(count,size,u);count++
  }
  function commit(){
    geo.setDrawRange(0,count);obj.visible=!!count
    if(count)for(const attr of [P,C,O]){
      attr.clearUpdateRanges();attr.addUpdateRange(0,count*attr.itemSize);attr.needsUpdate=true
    }
  }
  return {vertex,commit,reset(){count=0}}
}
let physicalInk=false
const bodyGlass=batch('body',-4),trim=batch('trim',-3),etch=batch('etch',-2),glass=batch('triangles',0),lines=batch('lines',1),dots=batch('dots',2),moving=batch('dots',3)
function edge(a,b,c=S,alpha=.4,u=-1,v=u){const pool=physicalInk?trim:lines;pool.vertex(a,c,alpha,1,u);pool.vertex(b,c,alpha,1,v)}
function quad(a,b,c,d,h,alpha){
  for(const p of [a,b,c,a,c,d])glass.vertex(p,h,alpha)
}
function dot(p,c=W,sz=5,a=1){(physicalInk?etch:dots).vertex(p,c,a,sz)}
function lens(p,c=W,sz=6,a=1){dot(p,c,sz*5,a*.145);dot(p,c,sz*1.9,a*.5);dot(p,W,sz,a)}
function ring(p,r,c,a,plane=0,segments=80){
  let prev
  for(let i=0;i<=segments;i++){
    const t=i*2*pi/segments,pt=p.slice()
    pt[(plane+1)%3]+=cos(t)*r;pt[(plane+2)%3]+=sin(t)*r
    if(i)edge(prev,pt,c,a)
    prev=pt
  }
}
function rect(p,w,h,c,a,plane=0,fill=0,cut=.06){
  const x=(plane+1)%3,y=(plane+2)%3
  const v=[[w-cut,h],[cut-w,h],[-w,h-cut],[-w,cut-h],[cut-w,-h],[w-cut,-h],[w,cut-h],[w,h-cut]].map(([s,t])=>{const b=p.slice();b[x]+=s;b[y]+=t;return b})
  v.forEach((b,i)=>edge(b,v[(i+1)%8],c,a))
  if(fill)quad(v[0],v[1],v[4],v[5],c,fill)
}
const mix=(a,b,t)=>a+(b-a)*t
function curve(p,q,c,a,flow=-1,bend=0,steps=16){
  const pts=[p]
  for(let i=1;i<=steps;i++){
    const t=i/steps,k=t*t*(3-2*t)
    const b=[mix(p[0],q[0],t),mix(p[1],q[1],k)+bend*sin(pi*t),mix(p[2],q[2],k)]
    edge(pts[i-1],b,c,a,flow<0?-1:flow+(i-1)/steps,flow<0?-1:flow+t)
    pts.push(b)
  }
  return pts
}
function pulse(path,c,size=5,offset=0,rate=.38){if(opacity>.35)streams.push({path:matScale===1?path:path.map(warp),c,size:size*opacity,offset,rate})}
function animatePulses(t){
  moving.reset()
  for(const {path,c,size,offset,rate} of streams){
    const f=((t*rate+offset)%1)*(path.length-1),i=Math.floor(f)
    const p=path[i].map((x,j)=>mix(x,path[i+1][j],f-i))
    moving.vertex(p,c,.22,size*4.8);moving.vertex(p,c,.9,size*1.65);moving.vertex(p,W,1,size)
  }
  if(flight&&view===0&&depth===0&&switches.fibers){
    const f=flight.progress-layer,x=plate(layer)
    const a=[layer?(x+plate(layer-1))/2:x-1.98,0,0],b=[layer<39?(x+plate(layer+1))/2:x+1.89,0,0]
    for(const id of route()){
      const mid=cell(layer,id)
      const p=mid.map((v,j)=>f<.5?mix(a[j],v,f*2):mix(v,b[j],(f-.5)*2))
      moving.vertex(p,G,.22,38);moving.vertex(p,G,.83,12);moving.vertex(p,W,1,6)
    }
  }
  moving.commit()
}
function floorGrid(){
  const y=view===2?-4.1:-3.45
  for(let i=-23;i<=23;i++){
    for(let j=-24;j<24;j++){
      const a=.077*cap(1-(i*i+j*j)/240)
      if(a<=0)continue
      edge([i,y,j],[i,y,j+1],S,a);edge([j,y,i],[j+1,y,i],S,a)
    }
  }
}
function iris(x,r,c,title,desc){
  for(let k=0;k<7;k++)ring([x+.08*k,0,0],r*(1-.03*k),c,k===0||k===6?.7:.18)
  for(let k=0;k<64;k++){
    const t=2*pi*k/64
    const a=[x,r*cos(t),r*sin(t)],b=[x+.48,r*.82*cos(t),r*.82*sin(t)]
    edge(a,b,c,.38);dot(a,W,k%4?2:4,.7)
  }
  for(let k=1;k<8;k++)ring([x+.06,0,0],r*k/9,c,.27)
  pick([x+.2,0,0],[.55,2*r,2*r],{title,desc})
}

// A bevel has two shoulders. The broad faces are smoked, the polished lip carries a thin line of light.
function slab(p,t,h,d,c,intensity=1,detail=0){
  physicalInk=true
  const [x,y,z]=p,b=Math.min(.105,t*.21,h*.14,d*.14)
  function rim(u,k){
    const v=h-k,w=d-k,r=b*1.5
    return [[v-r,w],[r-v,w],[-v,w-r],[-v,r-w],[r-v,-w],[v-r,-w],[v,r-w],[v,w-r]].map(([j,l])=>[x+u,y+j,z+l])
  }
  const rims=[rim(-t*.5,b),rim(-t*.5+b,0),rim(t*.5-b,0),rim(t*.5,b)]
  function side(a,b,j,e,color,v){
    for(const q of [a,b,j,a,j,e]){
      const reflect=.93+.29*(q[1]-y)/h-.12*(q[2]-z)/d
      bodyGlass.vertex(q,color.map(t=>t*reflect),v)
    }
  }
  const tint=k=>c.map(v=>Math.pow(v,c===W?1:2.35)*k+.023)
  const f=rims[0]
  side(f[0],f[1],f[4],f[5],tint(c===W?.092:.205),.98)
  for(let j=0;j<3;j++)for(let i=0;i<8;i++){
    const m=(i+1)%8,a=rims[j][i],b=rims[j][m],u=rims[j+1][i],v=rims[j+1][m]
    side(a,b,v,u,tint(j===1?(i===6?.295:i===0?.149:.079):j?.36:.47),.94)
    edge(a,b,c,intensity*(j===1?.19:j?.31:.62));edge(a,u,c,.4*intensity)
    if(j===2)edge(u,v,c,intensity*.45)
  }
  rect([x-t/2,y,z],h*.935,d*.935,c,.33*intensity,0,0,b)
  for(let i=0;i<16;i++){
    const a=(i-7.5)/8
    edge([x-t*.31,y+h,z+a*d],[x+t*.31,y+h,z+a*d],i%4?c:W,intensity*(i%4?.36:.87))
    edge([x-t*.32,y+a*h,z+d],[x+t*.32,y+a*h,z+d],i%4?c:W,intensity*(i%4?.29:.8))
  }
  if(detail)for(let i=0;i<detail*detail;i++){
    const a=(i%detail+.5)/detail*2-1,k=(Math.floor(i/detail)+.5)/detail*2-1
    const loc=[x-t*.5-.001,y+h*k*.89,z+d*a*.89]
    const u=(sin(i*21+x*7)*.5+.5)**2
    dot(loc,c,2.4+u*2.8,intensity*(.36+.78*u))
    if(i%detail===0)edge(loc,[loc[0],loc[1],z+d*.9],c,intensity*.17)
  }
  physicalInk=false
}
const originX=l=>-8.06+.342*l+Math.floor(l/4)*.184+Math.sign(l-indexLayer())*spread
function plate(l){
  const span=l<layer?layer:39-layer,j=Math.abs(l-layer)-1
  const x=l===layer?0:Math.sign(l-layer)*(9.39+j*Math.min(.223,3.32/Math.max(1,span-1)))
  return mix(originX(l),x,cap(depth))
}
const lift=l=>hoverLayer===l&&view===0?.29:0
// Plate lattice: Qwen4 carries 16 × 16 experts on square plates; DeepSeek 16 rows × 24 columns on lower, wider plates.
const LATTICE={qwen:{deep:false,rows:16,cols:16,py:.283,pz:.283,h:2.45,d:2.45,dot:1},deep:{deep:true,rows:16,cols:24,py:.26,pz:.225,h:2.2,d:2.85,dot:.84}}
const lattice=()=>arch().deep?LATTICE.deep:LATTICE.qwen
const cell=(l,id)=>{const g=lattice();return [plate(l)-.1,lift(l)+((g.rows-1)/2-Math.floor(id/g.cols))*g.py,(id%g.cols-(g.cols-1)/2)*g.pz]}
function backbone(){
  const focus=indexLayer(),id=focusId(),ids=route(),start=plate(0),end=plate(39),u=cap(depth)
  const g=lattice(),E=source.experts,K=source.topK,kvs=arch().kv
  for(let l=39;l>=0;l--){
    const x=plate(l)+Math.sign(l-layer)*cap(depth-1)*9,sel=focus===l,sparse=g.deep?kvs.includes(l):l%4===3,c=sparse?A:sel?G:W
    const k=mix(1,.61-.008*Math.abs(layer-l),u),y=lift(l)
    opacity=l===layer?1-easing(u*2.5):only?1-u:1-.29*u
    if(opacity<=0)continue
    opacity*=1-easing((depth-1)*2.4)
    const h=g.h*k,d=g.d*k,p=[x,y,0],w=mix(.254,.094,u)
    slab(p,w,h,d,c,(sel?1.18:sparse?1.09:.53)*(u?.86:1))
    const act=selected().routes[l]??[],twin=compare?.b.routes[l]??[]
    for(let j=0;j<E;j++){
      const loc=u?[x-w/2,y+((g.rows-1)/2-Math.floor(j/g.cols))*g.py*k,(j%g.cols-(g.cols-1)/2)*g.pz*k]:cell(l,j)
      physicalInk=true
      dot([x-w*.51,loc[1],loc[2]],c,(sel||!l?4.25:3.24)*k*g.dot,(sel?.91:l===0?.78:.36)*(.67+.32*cos(l+j*33)))
      physicalInk=false
      if((sel||!l||spread&&Math.abs(l-focus)===1)&&u<.2)rect(loc,g.py/3,g.pz/3,c,sel?.22:.13,0,.033,0)
      if(act.includes(j))lens(loc,sel||twin.includes(j)?W:G,(sel?7.8:twin.includes(j)?6.4:4.8)*k,sel?.88:.64)
      else if(twin.includes(j))lens(loc,A,(sel?7.8:4.8)*k,sel?.88:.6)
    }
    if(sparse||sel){
      for(let j=0;j<4;j++){
        const a=x-w*(.4-j*.21)
        edge([a,y+h,-d+.08],[a,y+h,d-.08],sel?G:A,sel?.61:.37)
        edge([a,y+h-.09,d],[a,y-h+.09,d],sel?G:A,sel?.68:.46)
      }
    }
    // DeepSeek's four indexer layers read the shared KV cache: a quiet pink halo, never a slab colour.
    if(g.deep&&attnLayer(l)&&!sparse){rect([x,y,0],h+.2,d+.2,A,sel?.5:.36,0,0,.36);rect([x,y,0],h+.33,d+.33,A,.13,0,0,.42)}
    if(sel){
      rect([x-.14,y,0],h+.04,d+.04,G,.95,0,.028,.14)
      for(const v of [-h,h])for(const z of [-d,d])lens([x,y+v,z],G,4.8,.88)
      if(id!==-1&&u===0){rect(cell(l,id),.15,.15,W,1);lens(cell(l,id),ids.includes(id)?G:A,12)}
    }
    pick(p,[w,h*2,d*2],{l,title:layerName(l),desc:g.deep?deepLayerDesc(l):sparse?'Sparse attention reads selected groups of earlier keys and values.':'Gated DeltaNet updates a fixed-size state before expert routing.',dims:'Layer '+pad(l+1)+' / 40',metric:act.length?act.length+' of '+arch().En+' experts routed':'Route unavailable'})
  }
  opacity=1
  if(u>=1)return
  opacity=1-easing(u*1.35)
  if(!opacity){opacity=1;return}
  const port=start-1.98,headX=end+1.89
  slab([port,0,0],.38,1.89,1.58,G,.86,22)
  slab([headX,0,0],.37,1.69,1.35,A,.92,21)
  if(g.deep){
    deepStructures(g,port,headX)
    pick([port,0,0],[.4,3.8,3.16],{title:'Embedding',desc:'Token features enter four Hyper-Connection residual streams.',metric:'Hidden '+arch().Hn+' · 4 streams'})
    pick([headX,0,0],[.4,3.4,2.7],{title:'LM head',desc:'The head scores vocabulary candidates. L38 to L40 also feed the DSpark draft.',metric:'Next · '+showText(selected().probs?.[0]?.text)})
  }else{
  pick([port,0,0],[.4,3.8,3.16],{title:'Embedding & PLE',desc:'Token features enter four residual streams.',metric:'Bigram and trigram · PLE at L02'})
  pick([headX,0,0],[.4,3.4,2.7],{title:'Cert-LM',desc:'The target head scores vocabulary candidates.',metric:'Next · '+showText(selected().probs?.[0]?.text)})
  }
  const left=[port-2.27,0,0],right=[headX+.96,0,0]
  for(let j=0;j<54;j++){
    const t=2*pi*j/54,r=sin(31*j)*.33+.67
    const p=[port,1.78*cos(t)*r,1.48*sin(t)],q=[start-.09,1.8*cos(t),2*sin(t)]
    const h=[headX,1.55*cos(t)*r,1.19*sin(t)]
    const a=curve(left,p,j%4?G:W,.42,j/54),b=curve(p,q,j%4?G:W,.27,j/54)
    curve([end,2*cos(t),2*sin(t)],h,j%3?A:W,.29,j/54)
    const d=curve(h,right,j%3?A:W,.37,j/54)
    if(!(j%6)){pulse(a.concat(b.slice(1)),G,4,j/54);pulse(d,A,4,j/54)}
  }
  lens(left,G,11);lens(right,A,10)
  const lookup=lookupToken()
  pick(left,[1,1,1],{title:'Input token',desc:'The vocabulary ID selects one learned row in the embedding table.',metric:showText(lookup.text)+(lookup.id==null?'':' · ID '+lookup.id)})
  pick(right,[1,1,1],{title:'Output token',desc:'The next recorded step can differ from the highest-scoring prediction.',metric:showText(rows[at+1]?.text)})
  if(flight&&switches.fibers){
    // Merge into the residual at every boundary. No direct expert-to-expert transfer.
    for(let l=0;l<40;l++){
      const x=plate(l),a=[l?(x+plate(l-1))/2:port,0,0],b=[l<39?(x+plate(l+1))/2:headX,0,0]
      const ids=selected().routes[l]??[]
      for(const [j,id] of ids.entries()){
        const mid=cell(l,id),w=selected().weights?.[l]?.[j]
        const lit=l===layer&&(focusId()<0||id===focusId())
        const c=lit?G:l<=layer?beam:W,alpha=lit?1:l<layer?.57:.17
        curve(a,mid,c,alpha,-1,.02,6);curve(mid,b,c,alpha,-1,-.02,6)
        if(lit)lens(mid,G,7+16*(w??0))
      }
      dot(b,W,4,l<=layer?.94:.37)
    }
  }else if(switches.fibers&&compare){
    // Twin streams: token A in green, token B in pink, ivory wherever both routed through the same expert.
    const a=selected(),b=compare.b
    for(const [r,c,base] of [[b,A,.72],[a,G,.9]]){
      for(let j=0;j<K;j++){
        const path=[]
        for(let l=0;l<39;l++){
          if(!r.routes[l]||!r.routes[l+1])continue
          const s=curve(cell(l,r.routes[l][j]),cell(l+1,r.routes[l+1][j]),c,base*(j<3?1:.5),-1,.065*sin(l+j)+(r===b?.05:0),9)
          path.push(...s.slice(0,-1))
        }
        if(path.length===351){path.push(cell(39,r.routes[39][j]));pulse(path,c,5,j*.09+(r===b?.5:0),.21)}
      }
    }
    for(let l=0;l<40;l++){
      const ra=a.routes[l],rb=b.routes[l]
      if(ra&&rb)for(const e of ra)if(rb.includes(e)){lens(cell(l,e),W,10,1);dot(cell(l,e),W,26,.16)}
    }
  }else if(switches.fibers){
    for(let j=0;j<K;j++){
      if(selected().routes[0])pulse(curve([port,((j%4)-1.5)*.64,0],cell(0,selected().routes[0][j]),G,.7),G,4,j/8,.67)
      if(selected().routes[39])pulse(curve(cell(39,selected().routes[39][j]),[headX,0,0],G,.77),G,4,j/8,.62)
    }

    const hist=history(),stride=Math.max(1,Math.ceil(hist.length/(simulation()?30:9)))
    for(let h=0;h<hist.length;h+=stride){
      const r=hist[h],age=h?(selected().tUs-r.tUs)/1e6/trail:0,alpha=h?(id>=0||pose===1?.012:.093)*(1-age)**1.65:1
      for(let j=0;j<K;j++){
        const path=[]
        for(let l=0;l<39;l++){
          if(!r.routes[l]||!r.routes[l+1])continue
          const a=cell(l,r.routes[l][j]),b=cell(l+1,r.routes[l+1][j])
          const selectedRank=id>=0&&ids[j]===id
          const c=h?j%4?beam:G:selectedRank?W:j%4?beam:W
          const weight=h?(stageSize.w<600?.44:1)*alpha:id>=0&&!selectedRank?.12:selectedRank?1:pose===1?.44:.78
          const s=curve(a,b,c,weight,-1,.065*sin(l+j),h?4:9)
          if(!h){
            path.push(...s.slice(0,-1))
            if((id<0&&pose!==1)||selectedRank){
              for(const p of s)dot(p,beam,selectedRank?10:7.8,selectedRank?.2:.082)
              if(j%3&&id<0)curve([a[0],a[1]+.024,a[2]], [b[0],b[1]+.024,b[2]],beam,.26,-1,.065*sin(l+j),9)
            }
            if(selectedRank&&(l===focus||l+1===focus)){
              for(const p of s)dot(p,G,12,.25)
            }
          }
        }
        if(!h&&path.length===351){
          path.push(cell(39,r.routes[39][j]))
          for(let k=0;k<3;k++)pulse(path,j%2?W:G,5.6,j*.073+k/3,.21)
        }
      }
    }
  }

  if(switches.tree)branchTree(true,right[0])
  if(pose!==1){
    const mobile=stageSize.w<600
    tag(left,(writes()?showText(readText()):tokenLabel(selected())).slice(0,12),G,-.12,-1.31,'input')
    tag(right,showText(writes()?selected().text:selected().probs?.[0]?.text??rows[at+1]?.text).slice(0,12),A,mobile?.68:1.31,mobile?-2.74:-2.16,'output')
    tag([plate(focus),lift(focus)+g.h+.03,-g.d+.01],layerName(focus,mobile),G,0,.86)
    tag([port,1.85,-1.28],g.deep?mobile?'Embed':'Embedding':mobile?'PLE':'Embedding · PLE',W,-.92,1.45)
    tag([headX,1.67,-1.1],g.deep?'LM head':'Cert-LM',A,.27,.94)
    if(!mobile&&switches.tree&&activeTree().parents)tag([right[0]+2,0,0],simulation()?'M-007 v3':'Verify',G,.64,1.73)
  }
  opacity=1
}
const DEEP_NAMES={SWA:'Sliding window',ENG:'Engram memory',KVS:'KV source','KVS+ENG':'KV source + Engram',IDX:'Sparse indexer'}
const layerName=(l,short=false)=>'L'+pad(l+1)+' · '+(short?source.layers[l]:ds()?DEEP_NAMES[source.layers[l]]??source.layers[l]:source.layers[l]==='QSA'?'Sparse attention':'Gated DeltaNet')
function deepLayerDesc(l){
  const k=source.layers[l],{kv,boundary}=arch(),from=kv.filter(s=>s<l).at(-1)
  const shared=from===undefined?'its own window cache':'the KV cache written by L'+pad(from+1)
  return {SWA:'Sliding-window attention over the last 128 tokens, reading '+shared+'.',
    ENG:'Sliding-window attention plus an Engram lookup: hashed n-grams fetched from host RAM.',
    KVS:'A KV source writes '+(l<boundary?'2× compressed':'full-width')+' keys and values that the following layers share. Its sparse indexer keeps 512 groups.',
    'KVS+ENG':'A KV source and an Engram bank in one layer: shared 2× KV for downstream layers, plus a host-RAM n-gram lookup.',
    IDX:'A sparse indexer scores '+shared+' and keeps the top 512 groups for attention.'}[k]??'Layer '+(l+1)}
const slice=(r=selected(),l=layer)=>dense(r?.slices?.[l])
const isSparse=()=>attnLayer(layer)
const noise=i=>Math.abs(sin(i*17.76+selected().seq*.34+layer*2.12))
const percent=v=>finite(v)?(100*v).toFixed(2)+'%':'—'
const gate=k=>(k==="sharedGate"||(slice().head??0)===head?slice()[k]:undefined)??(simulation()?.32+.65*noise(k==='alpha'?head+191:k==='beta'?head:474):undefined)
// The shared expert sits after the routed ranks: rank 8 on Qwen4, rank 6 on DeepSeek, where it has no gate.
const SH=()=>source.topK
// DeepSeek's recorded top-six coefficients include the model's output gain.
// Preserve the exact coefficient for the FFN and never present it as a probability.
const weightLabel=w=>ds()&&finite(w)?'×'+w.toFixed(4):percent(w)
const weightOf=i=>i===SH()?ds()?1:gate('sharedGate'):selected().weights?.[layer]?.[i]
const expName=i=>i===SH()?'Shared expert':route()[i]===undefined?'Rank '+(i+1):'Expert E'+pad(route()[i],3)
const block=i=>i===SH()?[5.04,-2.66,0]:ds()?[4.18+i%2*1.83,1.74-Math.floor(i/2)*1.42,(i%2)*.32-.16]:[4.18+i%2*1.83,2.03-Math.floor(i/2)*1.12,(i%2)*.32-.16]
const gatePin=id=>{const g=lattice();return [1.22,((g.rows-1)/2-Math.floor(id/g.cols))*.249,(id%g.cols-(g.cols-1)/2)*.18*16/g.cols]}
const stateAnchor=[-4.14,0,0]
const targetPoint=()=>micro==='expert'?block(rank):micro==='router'?[1.3,0,0]:stateAnchor
function bundle(a,b,c,n=24,dy=1,dz=.5,bend=0,spread=1){
  for(let i=0;i<n;i++){
    const y=dy*((i+.5)/n*2-1),z=dz*sin(i*2.37),f=i/n
    const p=[a[0],a[1]+y,a[2]+z],q=[b[0],b[1]+y*spread,b[2]+z*Math.min(1.33,spread)]
    const path=curve(p,q,i%5?c:W,matrix?.076:.386,matrix?-1:f,bend+.09*sin(i*4),22)
    if(!matrix&&i%6===0)pulse(path,c,4.9,f,.4)
  }
}

// DeepSeek-V4.1-Flash around the stack: Hyper-Connection rails, shared-KV buses, the compression boundary and two Engram banks.
// Rails cross by each layer's recorded Sinkhorn mixer; conduits pulse by each Engram bank's recorded gate and norm.
function deepStructures(g,port,headX){
  const a=arch(),r=selected(),railY=-g.h-.5,rz=j=>(j-1.5)*.46,x0=plate(0)-.32,x1=plate(39)+.32,mobile=stageSize.w<600
  for(let j=0;j<4;j++){
    const s=curve([port,-1.3,rz(j)*.7],[x0,railY,rz(j)],W,.34,j/4,0,10)
    const t=curve([x0,railY,rz(j)],[x1,railY,rz(j)],W,.46,j/4+.1,0,60)
    const e=curve([x1,railY,rz(j)],[headX,-1.15,rz(j)*.7],W,.34,j/4+.2,0,10)
    if(j%2===0)pulse(s.concat(t.slice(1),e.slice(1)),W,3.4,j/4,.11)
  }
  for(let l=0;l<40;l++){
    const x=plate(l),m=dense(r.slices?.[l]).mixer
    edge([x,railY+.06,0],[x,-g.h+.05,0],W,.1)
    if(!m)continue
    for(let i=0;i<4;i++)for(let j=0;j<4;j++){
      const v=m[i*4+j]
      if(i===j)dot([x,railY,rz(i)],W,2+4.5*v,.28+.55*v)
      else if(v>.04)edge([x-.08,railY,rz(j)],[x+.08,railY,rz(i)],G,Math.min(.9,.08+1.5*v))
    }
  }
  // Each KV source arches over the layers that reuse its cache until the next source takes over.
  const src=a.kv.slice().sort((p,q)=>p-q),zb=-g.d*.42,top=g.h+.05
  src.forEach((s,i)=>{
    const last=(src[i+1]??source.layers.length)-1
    if(last<=s)return
    const xs=plate(s),xe=plate(last),bend=.42+.052*(last-s)
    pulse(curve([xs,top,zb],[xe,top,zb],A,.6,i/4,bend,Math.max(16,(last-s)*3)),A,4.2,i/4,.24)
    lens([xs,top,zb],A,6,.9)
    for(let c=s+1;c<=last;c++){
      const xc=plate(c),yc=top+bend*sin(pi*(xc-xs)/(xe-xs||1))
      edge([xc,yc,zb],[xc,top,zb],A,.22);dot([xc,top,zb],A,3,.5)
    }
  })
  if(a.boundary>=0){
    const x=plate(a.boundary)
    rect([x-.16,0,0],g.h+.3,g.d+.3,W,.5,0,0,.32);rect([x-.16,0,0],g.h+.44,g.d+.44,W,.15,0,0,.38)
    if(!mobile)tag([x,-g.h-.3,g.d+.3],'KV 2× → 1×',W,.5,-1.1,'node')
  }
  // Engram banks stand on the floor beside their layers. Head bars and conduits follow the recorded lookup.
  const banks=a.engram.map(l=>({l,e:r.slices?.[l]?.engram})),peak=Math.max(1e-6,...banks.map(b=>b.e?.norm??0))
  for(const [n,{l,e}] of banks.entries()){
    const x=plate(l),p=[x,-3.45+1.1,g.d+1.4],face=p[2]+.47
    slab(p,1.1,1.1,.46,W,.78,8)
    const hp=Math.max(1e-6,...(e?.heads??[1]))
    for(let h=0;h<8;h++){
      const y=-3.12+h*.25,v=e?e.heads[h]/hp:0
      edge([x-.44,y,face],[x+.44,y,face],W,.14)
      if(e)edge([x-.44,y,face],[x-.44+.88*v,y,face],G,.95),dot([x-.44+.88*v,y,face],G,3.6,.85)
    }
    const gate=e?.gate??0,pace=.22+.5*gate
    for(let j=0;j<5;j++){
      const from=[x+(j-2)*.19,-1.25,p[2]-.1],to=[x-.07,-1.9+j*.12,g.d*.72]
      const path=curve(from,to,G,e?.16+.74*gate:.12,e?j/5:-1,.32,14)
      if(e&&gate>.02)pulse(path,G,3+4*(e.norm/peak),j/5,pace)
    }
    pick(p,[1.2,2.3,1],{engram:l,title:'Engram bank · L'+pad(l+1),dims:'Host RAM · 384M hashed n-grams',desc:'A static table of 2-, 3- and 4-gram embeddings kept in host RAM. A gate decides how much of each lookup joins the residual.',metric:e?'Gate '+e.gate.toFixed(3)+' · norm '+e.norm.toFixed(2):'No lookup recorded'})
    // Labels lean left of each bank, clear of the legend below and the KV boundary callout to the right.
    // The first bank carries the capacity line for both: 188.8 GiB is the total; each bank hashes into 384M rows.
    if(n===0&&!mobile)tag([x-.55,-1.4,p[2]+.46],'Engram L'+pad(l+1)+'\n188.8 GiB host RAM · 384M n-grams × 2',W,-.6,.95,'bank')
    else tag([x+.55,-1.4,p[2]+.46],'Engram L'+pad(l+1),G,.9,.3,'node')
  }
}
