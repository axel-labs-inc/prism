// The checkpoint and the run have separate identities. Only known preset captures
// get a sidecar. A local import or live producer supplies its own sparse table.
function attachTable(key,d){
  const b=tableBindings[key]
  if(d.embeddings||d.originTruth!=='LIVE ENGINE'||!b||d.boot_id!==b.boot||d.rev!==b.rev||d.model!==b.model)return
  const t=presetTables[d.model],rows={}
  const ids=new Set(d.steps.map(r=>r.id))
  if(b.promptLastId!==undefined){d.promptLastId=b.promptLastId;ids.add(b.promptLastId)}
  for(const id of ids)if(t.rows[id])rows[id]=t.rows[id]
  d.embeddings={...t,rows}
}
function lookupToken(r=selected(),index=rows.indexOf(r)){
  if(!writes())return {text:r?.text,id:r?.id}
  const prev=rows[index-1]
  const id=flight?.r===r?flight.inputId:r.seq===1?source.promptLastId:prev?.seq===r.seq-1?prev?.id:undefined
  return {text:readText(r),id}
}
const lookupCache=new WeakMap()
function lookupVector(id){
  const t=source.embeddings
  if(id==null||!t?.rows[id])return
  let cache=lookupCache.get(t)
  if(!cache){cache=new Map();lookupCache.set(t,cache)}
  if(cache.get(id)?.encoded!==t.rows[id]){
    const a=decodeEmbedding(t.rows[id],arch().H)
    let power=0,peak=0
    for(let k=0;k<a.length;k++){
      power+=a[k]*a[k]
      if(Math.abs(a[k])>Math.abs(a[peak]))peak=k
    }
    if(cache.size>=256)cache.delete(cache.keys().next().value)
    cache.set(id,{a,encoded:t.rows[id],norm:Math.sqrt(power),peak})
  }
  return cache.get(id)
}
function cosine(u,v){
  if(!u?.norm||!v?.norm)return
  let dot=0
  for(let j=0;j<u.a.length;j++)dot+=u.a[j]*v.a[j]
  return cap(dot/u.norm/v.norm,-1,1)
}
function lookupIndex(){
  const ss=scopeState
  if(ss.end===rows.at(-1)&&ss.start===rows[0]&&ss.index)return ss.index
  const all=new Map()
  rows.forEach((r,k)=>{
    const id=writes()?(r.seq===1?source.promptLastId:rows[k-1]?.seq===r.seq-1?rows[k-1].id:null):r.id
    if(id==null)return
    if(!all.has(id))all.set(id,[])
    all.get(id).push(r)
  })
  ss.end=rows.at(-1);ss.start=rows[0]
  return ss.index={ids:[...all.keys()].sort((a,b)=>a-b),all}
}
function lookupField(){
  const ss=scopeState,r=selected(),atStep=rows.indexOf(r),token=lookupToken(r,atStep),{Hn}=arch()
  const label=t=>showText(t.text??(t.id==null?'—':'ID '+t.id))
  const vec=lookupVector(token.id),index=lookupIndex(),channels=source.hcMult??4
  const shares=!r.layerNorms&&r.weights?.some(w=>w?.length)?r.weights.map(w=>{
    const total=w?.reduce((s,x)=>s+x,0)
    return total?Math.max(...w)/total:null
  }):null
  // Keep the same coordinate through playback. Its exact stored value changes by token.
  if(ss.coord==null&&vec)ss.coord=vec.peak
  if(ss.ref&&!rows.includes(ss.ref)){ss.ref=null;if(ss.i===3)toast('Pinned step expired · comparing the previous step')}
  if(!ss.ref&&rows.length>1)ss.ref=rows[atStep>0?atStep-1:atStep+1]
  const b=ss.ref,other=b&&lookupToken(b),vecB=other&&lookupVector(other.id)
  const sim=cosine(vec,vecB)
  const again=index.all.get(token.id)?.find(x=>x!==r)
  const repeat=again?[r,again]:[...index.all.values()].find(pair=>pair.length>1&&/[a-z]{2}/i.test(readText(pair[0])))??[...index.all.values()].find(pair=>pair.length>1)
  const same=token.id!=null&&token.id===other?.id
  const captured=source.embeddings,origin=simulation()?'Simulated':vec?'Checkpoint · BF16':'Schematic · No row'
  const sections=[
    {name:'Token',title:writes()?'Input token':'Selected token',value:label(token),
     desc:vec?'The table stays fixed. Each token selects one of '+captured.rowCount.toLocaleString('en-US')+' rows. Here you can browse the rows used in this run.':'An ID selects one learned vector. This trace omits the weights for this input.',
     facts:[token.id==null?'Vocabulary ID unavailable':'Vocabulary ID   '+token.id,writes()?'Wrote   '+tokenLabel(r):'Position   '+r.token]},
    {name:'Table row',title:'Embedding lookup',value:'E['+(token.id??'?')+', :]',
     desc:vec?'One row holds '+Hn+' weights. Green is positive, pink is negative. Select a cell to track it as tokens change.':'The lookup returns '+Hn+' coordinates. This trace omits the selected row, so its values are unavailable.'},
    {name:'Streams',title:'Residual streams',value:channels+' × '+Hn,
     desc:'The embedding seeds '+channels+' streams. Each layer reads a mixture and writes updates.'+(r.layerNorms?' The curve tracks the residual’s length after each layer.':shares?' Bars show the largest expert’s share of the routed weights in each layer.':' Select a layer to inspect its recorded route.')},
    {name:'Compare',title:'Cosine similarity',value:sim==null?'Unavailable':sim.toFixed(5),
     desc:sim==null?'Cosine similarity needs two nonzero embedding rows from the same checkpoint.':same?(r===b?'Both selections refer to the same step. Select another token to compare it with B.':'Same starting weights, different contexts. Select a layer to see how many experts both steps use.'):'At 1 the vectors point the same way. At 0 they’re perpendicular. Choose another token to change A.'}
  ]
  return {name:'Embedding lookup',sections,custom:true,draw:drawLookup,profile:null,labels:['Stage'],width:1,height:4,count:4,get:()=>undefined,
    origin,shares,current:'Step '+r.seq,r,atStep,token,channels,vec,vecB,b,other,repeat,index,sim,label}
}
function lookupReadout(f,ss,add){
  const i=ss.i,d=f.sections[i],k=ss.hover??ss.coord??0,v=f.vec?.a[k],t=source.embeddings
  const weight=x=>x===undefined?'Unavailable':String(x)
  const l=layer,stats=f.r.layerNorms,layerText='L'+pad(l+1)+'   '
  syncCompare()
  $('#map').setAttribute('aria-label',i===1?'Embedding weights. Arrow keys move the selected coordinate.':i===2?'Residual by layer. Arrow keys select a layer.':i===0?'Left and right select tokens. Up and down select table rows.':'Left and right select A. B stays pinned.')
  txt('#quantity',d.title);txt('#context',f.current+'  /  '+arch().short+(i===1&&t?'  /  '+t.revision.slice(0,8):''))
  f.desc=d.desc
  let lines=d.facts
  const control=$('#coordBox')
  control.hidden=i!==1||!f.vec
  if(!control.hidden){
    const el=$('#coord')
    el.max=arch().H-1
    if(el!==document.activeElement)el.value=k
    txt('#coordWeight',weight(v));$('#coordWeight').style.color=v===0?IVORY:v<0?PINK:GREEN
  }
  if(i===1){
    lines=f.vec?[]:['Row unavailable']
    add('peak','Peak magnitude',f.vec?'':'No weight values for this row')
    add('streams','Follow streams')
  }else if(i===2){
    lines=[layerText+source.layers[l]+(stats?'    Norm '+signed(stats[l]):''),'Top route   '+(f.r.routes[l]?.[0]!=null?'E'+pad(f.r.routes[l][0],3):'Unavailable')]
    add('open-layer','Open layer')
    add('travel',flight?'Exit trace':'Trace layers')
    add('map-route','Route map')
  }else if(i===3){
    const a=f.r.routes[l],b=f.b?.routes[l]
    const norms=f.r.layerNorms&&f.b?.layerNorms
    const stats=norms?'Norm   A '+fmt(f.r.layerNorms[l],3)+'    B '+fmt(norms[l],3):'A  '+f.r.seq+'  '+f.label(f.token)+'     B  '+(f.b?f.b.seq+'  '+f.label(f.other):'—')
    lines=[layerText+(a&&b?a.filter(id=>b.includes(id)).length+' of '+a.length+' experts shared':'No route comparison'),stats]
    add('pin-row','Swap A and B',f.b&&f.b!==f.r?'':'Pick a different step')
    if(f.repeat)add('repeat','Same token')
    add('routes-pair','Routes',f.b&&f.b!==f.r?'':'Pick a different step')
  }else{
    add('read-row','Inspect row')
    if(!flight)add('follow','Trace token')
  }
  return {value:d.value,lines}
}
function lookupAction(action){
  const ss=scopeState,f=field
  if(action==='read-row')ss.i=1
  else if(action==='streams')ss.i=2
  else if(action==='peak'){ss.coord=f.vec.peak;ss.hover=null}
  else if(action==='open-layer'){setLayer(layer,true);return true}
  else if(action==='travel'){traceToken();return true}
  else if(action==='routes-pair'){
    if(f.b&&f.r!==f.b){
      compare={b:f.b,read:readText(f.b)};syncCompare()
      inspectPoint('compare',layer,{},true)
    }
    return true
  }else if(action==='pin-row'||action==='repeat'){
    if(action==='repeat'&&!f.repeat)return true
    ss.ref=action==='repeat'?f.repeat[0]:f.r
    const next=action==='repeat'?f.repeat[1]:f.b
    if(next&&rows.includes(next))seek(rows.indexOf(next))
    dirty();return true
  }else return false
  renderSample()
  return true
}
// Signed, peak-preserving summaries group adjacent coordinates. A full grid is always unpooled.
function lookupBars(g,v,x,y,w,h,gain,bins){
  if(!v)return
  const a=v.a,n=Math.min(bins,a.length),dx=w/n
  for(let j=0;j<n;j++){
    let up=0,down=0
    for(let k=Math.floor(j*a.length/n);k<Math.floor((j+1)*a.length/n);k++){
      up=Math.max(up,a[k]);down=Math.max(down,-a[k])
    }
    const z=y+h*.5
    g.fillStyle=GREEN;g.fillRect(x+j*dx,z-.5,dx*.72,-up*gain*h*.49)
    g.fillStyle=PINK;g.fillRect(x+j*dx,z+.5,dx*.72,down*gain*h*.49)
  }
}
function drawLookup(g,w,h,f){
  if(w<=0||h<=0)return
  const hits=f.hits=[],ss=scopeState,i=ss.i,small=w<430,n=small?3:5,cw=w/n,mid=Math.floor(n/2),cx=w/2
  const H=Math.min(h,Math.max(312,w*1.02)),top=(h-H)/2,Y=t=>top+t*H
  const text=(s,x,t,color=IVORY,size=12,max=w,align='center')=>ink(g,s,x,Y(t),{base:'middle',align,size,color,max})
  const line=(x1,t1,x2,t2,c,alpha=1)=>{
    const m=Y((t1+t2)/2)
    g.strokeStyle=c;g.globalAlpha=alpha;g.beginPath();g.moveTo(x1,Y(t1));g.bezierCurveTo(x1,m,x2,m,x2,Y(t2));g.stroke();g.globalAlpha=1
  }
  const token=f.token,id=token.id??'?',v=f.vec,dim=arch().H,N=source.layers.length
  const peak=a=>a?Math.abs(a.a[a.peak]):0,gain=1/(Math.max(peak(v),i===3?peak(f.vecB):0)||1)
  const band=(x,t,b,q,k)=>hits.push([x,Y(t),b,Y(q),k])
  const dot=(x,t,c,r=2)=>{g.fillStyle=c;g.beginPath();g.arc(x,Y(t),r,0,Math.PI*2);g.fill()}
  const hdr=(s,t,other)=>{text(s,0,t,SOFT,11,w*.59,'left');text(other,w,t,SOFT,11,w*.41,'right')}
  hdr(writes()?'INPUT TOKEN':'SELECTED TOKEN',.033,'STEP '+f.r.seq)
  const pill=Math.min(18,H*.051)
  for(let j=-mid;j<=mid;j++){
    const x=cx+j*cw,k=f.atStep+j,r=j?rows[k]:f.r
    if(!r||j&&f.atStep<0)continue
    const u=j?lookupToken(r,k):token
    g.fillStyle=j?'#f3f0ea0d':GREEN+'25'
    roundRect(g,x-cw*.48,Y(.122)-pill,cw*.96,pill*2,8)
    text(f.label(u),x,.122,j?SOFT:GREEN,j?13:16,cw*.87)
    band(x-cw*.49,.066,x+cw*.49,.178,j?{step:r}:0)
  }
  f.grid=null
  if(i===0){
    const ids=f.index.ids,idx=ids.indexOf(token.id),count=small?5:7,start=Math.floor(Math.max(0,idx)/count)*count
    const left=small?84:108,dx=w-left-8,dy=.37/count
    line(cx,.122+pill/H,cx,.21,GREEN)
    text(id==='?'?'ID unavailable':'ID '+id,cx,.244,GREEN,14)
    text(small?'TABLE':'EMBEDDING TABLE',0,.326,SOFT,11,w*.33,'left')
    text(idx<0?'ID UNAVAILABLE':'ROWS '+(start+1)+'–'+Math.min(start+count,ids.length)+' OF '+ids.length+' USED',w,.326,SOFT,11,w*.64,'right')
    if(idx<0){text(id==='?'?'Input ID unavailable':'E['+id+']',cx,.57,SOFT,13);return}
    for(let j=0;j<count;j++){
      const cur=ids[start+j]
      if(cur==null)break
      const active=cur===id,y=.37+(j+.5)*dy,entry=f.index.all.get(cur)[0],row=lookupVector(cur)
      if(active){
        g.fillStyle=GREEN+'18';roundRect(g,0,Y(y-dy*.49),w,dy*H*.98,6)
        line(cx,.274,left-10,.342,GREEN,.8);line(left-10,.342,left-10,y,GREEN,.8)
        g.shadowColor=GREEN;g.shadowBlur=9;dot(left-10,y,GREEN,3);g.shadowBlur=0
      }
      text('E['+cur+']',4,y,active?GREEN:BODY,small?10:12,left-18,'left')
      if(row){
        g.globalAlpha=active?1:.46
        const bins=small?64:128
        for(let b=0;b<bins;b++){
          let p=0
          for(let a=Math.floor(b*dim/bins);a<Math.floor((b+1)*dim/bins);a++)if(Math.abs(row.a[a])>Math.abs(p))p=row.a[a]
          const s=Math.sqrt(Math.abs(p)/(peak(row)||1))
          g.fillStyle=(p===0?IVORY:p<0?PINK:GREEN)+Math.round(30+s*225).toString(16)
          g.fillRect(left+dx*b/bins,Y(y-dy*.32),dx/bins*.8,H*dy*.64)
        }
        g.globalAlpha=1
      }else text('Weights unavailable',left,y,SOFT,11,dx,'left')
      band(0,y-dy*.5,w,y+dy*.5,active?1:{step:entry})
    }
    text(v?'PEAKS PER '+dim/(small?64:128):'LOOKUP',0,.81,SOFT,11,w*.47,'left')
    if(v){text('+ Positive',w*.715,.81,GREEN,11,w*.255,'right');text('− Negative',w,.81,PINK,11,w*.255,'right')}
    if(v)lookupBars(g,v,0,Y(.847),w,H*.15,gain,small?64:128)
    else text('No row for this step',cx,.916,SOFT)
    band(0,.79,w,1,1)
    return
  }
  if(i===1){
    hdr('E['+id+', :]',.242,dim.toLocaleString('en-US')+' WEIGHTS')
    if(!v){text('Weights unavailable',cx,.56,SOFT,15);return}
    const cols=dim===5120?80:64,nrows=Math.ceil(dim/cols),dx=w/cols,dy=.52*H/nrows
    const k=ss.hover??ss.coord??0,left=k%cols*dx,t=Y(.292)+Math.floor(k/cols)*dy
    f.grid={x:0,y:Y(.292),dx,dy,cols,nrows}
    for(let j=0;j<dim;j++){
      const p=v.a[j]
      g.fillStyle=(p===0?IVORY:p<0?PINK:GREEN)+Math.round(18+237*Math.sqrt(Math.abs(p)*gain)).toString(16)
      g.fillRect(j%cols*dx,Y(.292)+Math.floor(j/cols)*dy,dx*.84,dy*.84)
    }
    g.fillStyle='#ffffff16';g.fillRect(0,t,w,dy);g.fillRect(left,Y(.292),dx,dy*nrows)
    g.strokeStyle=IVORY;g.lineWidth=1.65;g.strokeRect(left-1,t-1,dx+1,dy+1)
    const cells=small?9:15,first=cap(k-Math.floor(cells/2),0,dim-cells),step=w/cells
    for(let j=0;j<cells;j++){
      const a=first+j,p=v.a[a],color=p===0?IVORY:p<0?PINK:GREEN
      g.fillStyle=color;g.globalAlpha=.16+.84*Math.sqrt(Math.abs(p)*gain)
      roundRect(g,step*(j+.04),Y(.864),step*.92,H*.066,3);g.globalAlpha=1
      if(a===k){g.strokeStyle=IVORY;g.stroke()}
      text(a,(j+.5)*step,.969,a===k?IVORY:SOFT,small?10:11,step*.95)
      band(step*j,.85,step*(j+1),1,{coord:a})
    }
    return
  }
  if(i===2){
    hdr('E['+id+', :]',.228,arch().Hn+' WEIGHTS')
    if(v)lookupBars(g,v,0,Y(.26),w,H*.145,gain,small?64:128)
    else text('Values unavailable',cx,.33,SOFT)
    band(0,.2,w,.405,1)
    for(let j=0;j<f.channels;j++){
      const c=w*(j+.5)/f.channels,bw=w*.83/f.channels
      for(let k=-6;k<=6;k++)line(cx+k*w*.046,.411,c+k*bw*.07,.53,GREEN,k===0?.98:.3)
      if(v)lookupBars(g,v,c-bw/2,Y(.532),bw,H*.082,gain,small?20:32)
      text('S'+(j+1),c,.655,IVORY,12,bw)
    }
    band(0,.42,w,.68,{trace:true})
  }else{
    for(const [j,t,u,val] of [[0,f.token,v,f.r],[1,f.other,f.vecB,f.b]]){
      const p=.222+.25*j
      const pos=rows.indexOf(val)
      const snippet=offset=>{
        const r=rows[pos+offset]
        if(!r||!val||r.seq!==val.seq+offset||pos<0)return ''
        const token=lookupToken(r,pos+offset)
        return token.text?.replaceAll('\n','↵')??''
      }
      let before=[-3,-2,-1].map(snippet).join('').trimStart()
      while(before.length>(small?12:27)&&before.includes(' '))before=before.slice(before.indexOf(' ')+1)
      let after=[1,2,3].map(snippet).join('').trimStart()
      while(after.length>(small?12:27)&&after.includes(' '))after=after.slice(0,after.lastIndexOf(' '))
      const tokenText=t?f.label(t):'—',half=Math.min(w*.18,tokenText.length*(small?3.6:4.2))
      text(j?'B':'A',0,p,IVORY,13,16,'left')
      text(before,cx-half-5,p,SOFT,small?11:13,cx-half-23,'right')
      text(tokenText,cx,p,GREEN,small?12:14,2*half+3)
      text(after,cx+half+5,p,SOFT,small?11:13,cx-half-39,'left')
      text(val?'#'+val.seq:'—',w,p,SOFT,11,40,'right')
      if(u)lookupBars(g,u,0,Y(p+.038),w,H*.158,gain,small?64:128)
      else text('No weights',cx,p+.113,SOFT)
      if(!j)band(0,p-.02,w,p+.20,1)
      else if(val)band(0,p-.02,w,p+.20,{swap:true})
    }
  }
  const norms=i===2&&f.r.layerNorms,shares=i===2&&f.shares,paired=i===3&&f.b
  const values=norms||shares||source.layers.map((_,k)=>{
    const a=f.r.routes[k],b=f.b?.routes[k]
    return !a||paired&&!b?null:paired?a.filter(id=>b.includes(id)).length:a.length
  })
  const max=norms?Math.log1p(Math.max(...values))||1:shares?1:source.topK
  const dx=w/N,current=values[layer]
  const metric=norms?'RESIDUAL NORM · LOG(1 + x)':shares?'TOP ROUTE SHARE':paired?'SHARED EXPERTS':'ROUTED EXPERTS'
  const reading=current==null?'—':shares?fmt(100*current,2)+'%':norms?signed(current):current+' / '+source.topK
  hdr(metric,.745,'L'+pad(layer+1)+'   '+reading)
  if(norms){
    g.beginPath()
    for(let k=0;k<N;k++)g.lineTo((k+.5)*dx,Y(.942-.14*Math.log1p(values[k])/max))
    g.strokeStyle=IVORY;g.lineWidth=1.2;g.stroke()
    const grad=g.createLinearGradient(0,Y(.79),0,Y(.95))
    grad.addColorStop(0,'#f3f0ea45');grad.addColorStop(1,'#f3f0ea00')
    g.lineTo(w-dx/2,Y(.95));g.lineTo(dx/2,Y(.95));g.closePath();g.fillStyle=grad;g.fill()
  }
  for(let k=0;k<N;k++){
    const x=(k+.5)*dx,h=values[k]==null?0:(norms?Math.log1p(values[k]):values[k])/max
    g.fillStyle=k===layer?IVORY:attnLayer(k)?PINK:GREEN;g.globalAlpha=k===layer?1:.72
    if(norms){
      const color=attnLayer(k)?PINK:GREEN
      if(k===layer){g.fillStyle='#ffffff20';g.fillRect(x-dx*.43,Y(.785),dx*.86,H*.17)}
      dot(x,.942-.14*h,color,k===layer?4:2.25)
    }else if(values[k]!=null)g.fillRect(x-dx*.34,Y(.942),dx*.68,-Math.max(1,H*.14*h))
    g.globalAlpha=1
    if(k===layer)dot(x,.942-.14*h-(norms?0:.012),IVORY)
    if([0,9,19,29,N-1].includes(k))text(pad(k+1),cap(x,8,w-8),.982,BODY,10)
    band(k*dx,.785,(k+1)*dx,1,{focusLayer:k})
  }
}

function lookupCoord(e){
  const grid=field.grid
  if(!grid)return
  const b=$('#map').getBoundingClientRect(),{x,y,dx,dy,cols,nrows}=grid
  const col=Math.floor((e.clientX-b.left-20-x)/dx),row=Math.floor((e.clientY-b.top-20-y)/dy)
  if(col>=0&&col<cols&&row>=0&&row<nrows&&row*cols+col<arch().H)return row*cols+col
}
function lookupPick(e,pressed){
  const ss=scopeState,map=$('#map'),b=map.getBoundingClientRect()
  const hit=hitAt(field.hits,e.clientX-b.left,e.clientY-b.top)
  const k=lookupCoord(e)
  map.style.cursor=k!=null?'crosshair':hit===undefined?'default':'pointer'
  map.title=hit?.trace?(flight?'Exit layer trace':'Trace this token across layers'):hit?.swap?'Swap A and B':hit?.step?'Select step '+hit.step.seq:hit?.focusLayer!=null?'Select layer '+(hit.focusLayer+1):field.sections[hit]?.name??''
  if(k!=null&&(pressed||draggingMap)){
    ss.hover=null;ss.coord=k;renderSample();return
  }
  if(ss.hover!==k){ss.hover=k;renderSample()}
  if(hit?.focusLayer!=null&&draggingMap&&layer!==hit.focusLayer){setLayer(hit.focusLayer);return}
  if(!pressed||hit===undefined)return
  if(hit.trace){traceToken();return}
  if(hit.step){const pos=rows.indexOf(hit.step);if(pos>=0)seek(pos);return}
  if(hit.coord!=null)ss.coord=hit.coord
  else if(hit.focusLayer!=null){setLayer(hit.focusLayer);return}
  else if(hit.swap){lookupAction('pin-row');return}
  else ss.i=hit
  renderSample()
}
function lookupKeys(e){
  const ss=scopeState,cols=field.grid?.cols
  if(e.key==='Enter'){
    if(ss.i<2){ss.hover=null;ss.i++;renderSample()}
    else if(ss.i===2)lookupAction('open-layer')
    else lookupAction('routes-pair')
    return true
  }
  const d={ArrowLeft:-1,ArrowRight:1,ArrowUp:-(cols||1),ArrowDown:cols||1,Home:-arch().H,End:arch().H}[e.key]
  if(!d)return false
  ss.hover=null
  if(cols){ss.coord=cap((ss.coord??0)+d,0,arch().H-1);renderSample()}
  else if(ss.i===0&&['ArrowDown','ArrowUp'].includes(e.key))lookupScroll(d)
  else if(ss.i===2)setLayer(layer+d)
  else seek(at+d)
  return true
}
function lookupScroll(delta){
  const {ids,all}=field.index
  const row=ids[cap(ids.indexOf(field.token.id)+delta,0,ids.length-1)],s=all.get(row)?.[0]
  if(s&&row!==field.token.id)seek(rows.indexOf(s))
}
