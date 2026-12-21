// The microscope preserves source coordinates. Unknown samples stay empty.
let scopeState=null,scopeStack=[],renderedScope=null,field=null,heatBounds,draggingMap=false
const oneBased=t=>['journey','compare','lens','bio','engram'].includes(t)||['mixer','hcPre','hcPost','qRead','part','attention'].includes(t)
const axis=(label,n,id,start=oneBased(scopeState.type)?1:0)=>{
  return '<label>'+label+'<input type="number" min="'+start+'" max="'+(n-1+start)+'" id="'+id+'"></label>'
}
let returnMarks=null
function dismissScope(){
  if(!scopeState)return
  scopeState=renderedScope=field=null;scopeStack=[];clearTip()
  $('#scope').hidden=true;gl.inert=false;stage.classList.remove('studying');dirty()
}
function scopeBack(){
  if(scopeStack.length){
    const child=scopeState
    scopeState=scopeStack.pop()
    if(child.type==='compare'&&scopeState.type==='lookup')endCompare()
    if(child.type==='lens'&&scopeState.type==='prediction')markLayer(child.meta.returnLayer)
    if(child.meta.restore!=null)markLayer(child.meta.restore)
    $('#map').focus({preventScroll:true,focusVisible:false})
    alignScope();dirty()
  }
  else if(returnRun&&scopeState.meta.fromRun)resumeStreams()
  else{
    if((hcView(scopeState.type)||scopeState.meta.family==='incoming')&&!scopeState.meta.band&&view===1&&!micro){
      const {type,i}=scopeState
      hcFocus={title:hcTitle(type,i),slot:i,layer,source}
    }
    const restore=scopeState.meta.restore
    returnMarks=hcMarks(scopeState)
    dismissScope()
    if(restore!=null)markLayer(restore)
    gl.focus({preventScroll:true,focusVisible:false})
  }
}
function alignScope(){
  if(scopeState.type==='series'&&scopeState.meta.l!==layer&&scopeState.meta.type!=='residual'){
    scopeBack()
    return
  }
  if(scopeState.type==='bio'&&scopeState.meta.l!==layer){
    scopeState.meta.l=layer;bioPlay=null
    return
  }
  if(['lens','compare'].includes(scopeState.type)){if(scopeState.type==='compare'&&scopeState.i!==layer)ribbonGlide={from:scopeState.i,t:performance.now()};scopeState.i=layer;return}
  // A diagram of a specific component can't follow the spine into a different kind of layer.
  if(scopeState.type==='part'&&scopeState.meta.layer!==layer){dismissScope();return}
  if(ds()&&['pages','attention'].includes(scopeState.type)&&!isSparse()){dismissScope();return}
  if(scopeState.type==='attention'&&!slice().attn?.length){scopeBack();return}
  if(['surface','pages'].includes(scopeState.type)&&!ds()){
    const type=isSparse()?'pages':'surface'
    if(type!==scopeState.type){scopeState.type=type;scopeState.i=0;scopeState.mag=1;scopeState.meta={}}
  }
}
function inspectPoint(type,i=0,meta={},nested=false){
  if(!nested)scopeStack=[]
  else if(scopeState)scopeStack.push(scopeState)
  const entering=!scopeState&&(hcView(type)||meta.family==='incoming')&&!tour&&view===1&&!micro
  hcFocus=null
  if(!scopeState)all('.hcLandmark').forEach(el=>el.remove())
  clearTip();bioPlay=null
  $('#readout').scrollTop=0
  scopeState={type,i,meta,locked:['receipt','lookup','mixer','hcPre','hcPost','qRead','part','attention','routes','tree'].includes(type),mag:['gate','up','down','input','router'].includes(type)?32:1}
  scopeState.entering=entering
  // Capture the clicked frame before playback can advance to the next expert.
  if(['gate','up','down'].includes(type)&&!meta.exampleTile)matrixSample(type,selected())
  // Picks use the native capture coordinates, even when playback shows the pooled sheet.
  if(type==='surface')scopeState.n=statePlane().n
  // A lens or ribbon opened on a layer moves the whole page there, so spine and inspector agree.
  if(['lens','compare'].includes(type)&&i>=0&&i!==layer)markLayer(i)
  $('#scope').hidden=false;gl.inert=true;stage.classList.add('studying')
  // Auto-advancing chapters must not move keyboard focus away from the surrounding page.
  if(!query.has('embed')||document.hasFocus())$('#map').focus({preventScroll:true,focusVisible:false})
  dirty()
}
function openHit(h){
  if(h.point){
    inspectPoint(h.point,h.i)
    scopeState.locked=true
    if(h.pooled)scopeState.mag=32
    return
  }
  if(h.node!==undefined)return inspectPoint('tree',h.node)
  if(h.id!==undefined)return inspectPoint('routes',h.id)
  const t=h.title
  if(t==='Input token'||t==='Embedding'||t==='Embedding & PLE')return inspectPoint('lookup',t==='Input token'?0:1,{fromRun:h.fromRun})
  if((t==='LM head'||t==='Cert-LM')&&selected()?.logitLens)return inspectPoint('lens',source.layers.length-1,{fromRun:h.fromRun})
  if(t==='Output token'||t==='LM head'||t==='Cert-LM')return inspectPoint('prediction',0,h)
  const matrix={'Gate projection':'gate','Up projection':'up','Down projection':'down','Input vector':'input'}
  if(matrix[t])return inspectPoint(matrix[t],-1)
  if(h.engram!==undefined)return openEngram(h.engram)
  if(t==='Engram lookup')return openEngram(layer)
  if(t?.startsWith('Engram gate'))return openEngram(layer,h.slot)
  if(/^Gated stream/.test(t))return inspectPoint('qRead',h.slot)
  if(t==='Stream mixer')return inspectPoint('mixer',h.slot??0)
  if(t==='HC write')return inspectPoint('hcPost',h.slot)
  if(/^HC stream/.test(t))return inspectPoint('hcPre',h.slot)
  if(view===3&&ds()){
    if(h.tier===0)return openEngram(layer)
    if(h.tier===1)return inspectPoint('routes',route()[0]??0,{tier:1})
    return inspectCache()
  }
  if(view===3&&!tiers)return inspectPoint('receipt',h.tier??0,h)
  if(view===3){
    const plane=stateOf(selected())?.tiers,code='NRG'[h.tier]
    const inTier=e=>plane?.[layer*source.experts+e]===code
    const first=route().find(inTier)??Array.from({length:source.experts},(_,e)=>e).find(inTier)
    inspectPoint('residency',first??0,h);scopeState.locked=true;return
  }
  if(t==='Router'||t==='Router share')return inspectPoint('routes',route()[rank]??route()[0]??0)
  if(['Recurrent state','Decay α','Write gate β','Readout'].includes(t)){
    const n=statePlane().n
    return inspectPoint('surface',(n+1)*(n/2),{title:t})
  }
  if(t==='SiLU(gate) ⊙ up')return inspectPoint('channels',0)
  if(t==='Shared KV')return inspectCache()
  if(/Indexer|indexer|Selected KV groups|Context groups|KV source/.test(t))return inspectPoint('pages',0,{title:t})
  if(/Draft model/.test(t)&&activeTree().parents)return inspectPoint('tree',0)
  if(/^Incoming stream/.test(t))return inspectPoint('part',h.slot??0,{title:t,layer,family:'incoming'})
  if(['Expert sum','Shared gate','Shared path','Residual merge'].includes(t))
    return inspectPoint('part',micro==='expert'?rank:0,{title:t,layer,family:'merge'})
  if(ds()&&t==='Output projection')return inspectPoint('part',0,{title:t,layer,family:'output'})
  if(ds()&&!isSparse()&&['Window read','Sliding window','Value sum'].includes(t))
    return inspectPoint('part',0,{title:t,layer,family:'window'})
  if((t==='Attention read'||t==='Value sum')&&slice().attn?.length)
    return inspectPoint('attention',0,{title:t})
  if(/projection$|Query head|Grouped-query|Value sum|Attention read/.test(t))
    return inspectPoint('part',h.slot??0,{title:t,layer,family:'heads'})
}
function inspectCache(l=arch().kv.filter(k=>k<=layer).at(-1)??arch().kv[0]){
  if(l==null)return
  const restore=scopeState?.meta.restore??layer
  markLayer(l)
  inspectPoint('pages',0,{title:'Shared KV',restore})
}
const stepTitle=()=>showText(selected().text??'#'+selected().token).slice(0,24)
function ssExperiment(a){
  const trial=scopeState.trial
  if(a.measured||!trial)return i=>a.values[i]
  return i=>trial.decay*a.prior[i]+trial.write*a.error[i>>7]*a.key[i%128]
}
// A sparse capture belongs to one forward pass. Never combine a sampled
// weight with an input or expert activation from a different step.
function matrixSample(type,r){
  const owner=row=>rank===SH()?'shared':row.routes?.[layer]?.[rank]
  const has=row=>{
    const raw=row?.slices?.[layer]
    return type==='input'?raw?.inputVec:raw&&tileFor(type,owner(row),raw)
  }
  const ss=scopeState
  if(sourceKind==='file'&&['gate','up','down'].includes(type)){
    // A rank can resolve to a different expert every frame. Choose the
    // representation once on entry so a passing capture never moves a cell.
    const w=ss.weight
    if(w?.type===type&&w.layer===layer&&w.rank===rank&&w.rows===rows)return w.sample
    const tiles=[]
    for(const row of rows)for(const t of row.slices?.[layer]?.tiles??[]){
      if(t.matrix===type)tiles.push({row,owner:t.expert})
    }
    const own=tiles.filter(t=>t.owner===owner(r)),pool=own.length?own:tiles
    const example=pool.findLast(t=>t.row.seq<=r.seq)??pool[0]
    ss.weight={type,layer,rank,rows,example,owners:new Set(tiles.map(t=>t.owner)),sample:has(r)?r:null}
    return ss.weight.sample
  }
  if(has(r))return r
  if(!playing||flight||sourceKind!=='file'||r.slices?.[layer]?.taps?.length)return
  if(ss.captures?.layer!==layer||ss.captures.rows!==rows||ss.captures.type!==type)
    ss.captures={layer,rows,type,list:rows.filter(has)}
  return ss.captures.list.findLast(row=>row.seq<r.seq)
}
function followInput(type){
  const row=type==='router'&&micro==='expert'?route()[rank]??0:0
  inspectPoint(type,row*arch().H+scopeState.i,{},true)
}
function dataField(){
  const {type,meta}=scopeState,r=selected(),s=slice()
  const current='L'+pad(layer+1)+' · '+source.layers[layer]
  const status=provenance(true,'tensor')
  const result=(name,desc,width,height,get,origin=status,labels=['Row','Col'])=>({name,desc,width,height,get,origin,labels,current})
  if(type==='lookup')return lookupField()
  if(type==='series')return seriesField()
  if(type==='compare')return compareField()
  if(type==='match')return matchField()
  if(type==='bio')return bioField()
  if(type==='lens')return lensField()
  if(type==='engram')return engramField()
  if(type==='mixer')return mixerField()
  if(hcView(type))return streamField(type)
  if(type==='part')return instrumentField(meta)
  if(type==='attention'||type==='prediction')return distributionField(type)
  if(type==='routes'&&s.logits)return {...logitField(),current}
  if(type==='journey'){
    const N=source.layers.length
    return result('Token route','Columns are layers. Rows are route slots. Brighter tiles carry more weight. Expert IDs are local to each layer. The contributions merge before routing starts again.',N,source.topK,i=>{
      const l=i%N,j=Math.floor(i/N)
      return r.weights?.[l]?.[j]??(r.routes[l]?.[j]!==undefined?1:undefined)
    },provenance(true,'routes'),['Slot','Layer'])
  }
  if(type==='example')return result('One dot product','A weight multiplies one input feature. Summing those products gives one output before the activation. Change a weight to see its effect in this four-input example.',4,1,i=>scopeState.x[i]*scopeState.w[i],'Worked example',['Input'])
  if(type==='surface'){
    const plane=statePlane()
    const gateView=meta.title==='Decay α'||meta.title==='Write gate β'
    const a=(gateView&&plane.measured||poolStateInMotion(plane))?{...plane,block:true,n:32,values:plane.grid32}:plane
    const fn=ssExperiment(a)
    const f={...result('Recurrent state',a.block?'Each cell averages a 4 × 4 region of the 128 × 128 state. Playback keeps these regions aligned. Pause on a full sample to inspect individual values.':'Each entry connects one key coordinate to one value coordinate. The write gate scales the mismatch between the proposed value and memory’s prediction.',a.n,a.n,fn,a.measured?status+(a.block?' · 32×32 block-avg':' · 128×128'):'Worked example',a.block?['Value block','Key block']:['Value','Key']),...a}
    if(['Decay α','Write gate β','Readout'].includes(meta.title))focusMemory(f,meta.title)
    return f
  }
  if(type==='channels'){
    const a=channels()
    const {M}=arch(),cw=M===512?32:48
    return {...result('SwiGLU channels','The gate controls how much of the up projection reaches the output. Each signed product feeds one column of the down projection.',cw,Math.ceil(M/cw),i=>a.values[i],a.measured?status:'Worked example',['Channel']),...a,count:M}
  }
  if(type==='residual')return result(activePreset&&sourceKind==='file'?'Final residual':'Residual samples','Each bar is one reported sample of the token representation. These 64 values cannot reconstruct the intermediate layers.',8,8,i=>r.vector?.[i],r.vector?status:'Unreported',['Bin'])
  if(type==='pages'){
    const cache=['Shared KV','KV source'].includes(meta.title)
    const intro=cache?'This layer writes keys and values for later layers. The grid shows the indexer scores for this source. No cache vectors were recorded.':meta.title==='Context groups'?'The indexer groups four context entries at a time, then scores the groups for selection.':'Each slot holds a group score. The indexer narrows the search before attention weighs individual positions.'
    return result(meta.title??'Indexer slots',intro+' The 512 slots show capacity. Original group IDs are unavailable.',32,16,i=>s.pages?.[i],s.pages?provenance(true,'scores'):'Budget only',['Slot'])
  }
  if(type==='residency'||type==='routes'){
    const ids=route(),w=r.weights?.[layer],tier=stateOf(r)?.tiers
    const {cols:side,rows:tall}=arch()
    if(type==='residency'){
      const bank=meta.tier,code='NRG'[bank],at=i=>tier?.[layer*source.experts+i]
      const name=['NVMe','Host RAM','GPU VRAM'][bank]??'Expert residency'
      const why=['A miss here needs a disk read before the expert can run.','The GPU can fetch these weights from host memory without reading the disk.','These weights are ready to use without a transfer from host memory.'][bank]
      const desc=why?why+' Bright cells mark this tier. Select a cell to check its route.':'The color shows where each expert’s weights are stored. Routing determines whether this token used them.'
      const total=tier?many(source.experts,at).filter(t=>t===code).length:undefined
      return {...result(name,desc,side,tall,i=>at(i)?1:undefined,tier?provenance(true,'snapshot'):'Unreported',['Expert']),
        count:source.experts,location:at,code,total,profile:null}
    }
    return {...result('Routing map','The router chooses experts for this token. Each share scales an expert’s output before the outputs merge.',side,tall,i=>{
      if(i>=source.experts)return
      const j=ids.indexOf(i)
      return j>=0?w?.[j]??1:ids.length?0:undefined
    },ids.length?status:'Unreported',['Expert']),count:source.experts}
  }
  if(type==='tree'){
    const t=activeTree()
    return {...result('Verification tree','The target checks a proposed continuation. A child can survive only if its parent survives. Each branch here follows a reported parent link.',t.parents?.length??1,1,i=>({root:.3,accepted:1,pruned:-1})[t.verdicts?.[i]],t.parents?status:'Unreported',['Node']),tree:t}
  }
  if(type==='receipt')return {...result('GPU state reuse','',1,3,()=>undefined,'M23 · Separate receipt',['Stage']),count:3,custom:true,profile:null,draw:drawReuse,sections:reuseSteps}
  const {H,M,E,Hn}=arch()
  if(['gate','up','down','router','input'].includes(type)){
    if(meta.exampleTile?.layer===layer){
      const {row,owner}=meta.exampleTile,snap=slice(row)
      const f=tileField(type,tileFor(type,owner,snap),snap)
      return {...f,preview:true,origin:f.origin+' · Step '+row.seq}
    }
    const sample=matrixSample(type,r)
    if(sample){
      const snap=slice(sample),owner=rank===SH()?'shared':sample.routes[layer]?.[rank]
      const f=type==='input'?result('Router input','This vector enters the router and experts. Each gate, up and router row takes a dot product with these '+Hn+' values.',H===2048?64:80,H===2048?32:Math.ceil(H/80),i=>snap.inputVec[i],status,['Channel']):tileField(type,tileFor(type,owner,snap),snap)
      return {...f,sample,count:type==='input'?H:undefined,origin:f.origin+' · '+(sample===r?'Step ':'Held step ')+sample.seq}
    }
  }
  const dims={gate:[M,H],up:[M,H],down:[H,M],input:[1,H],router:[E,H]}[type]
  if(dims){
    const owner=rank===SH()?'shared':route()[rank],ffn=['gate','up','down'].includes(type)
    const found=new Map()
    for(const t of s.taps??[])if(t.matrix===type&&(!ffn||t.expert===owner))found.set(t.row*dims[1]+t.col,t.value)
    if(!found.size){
      const name={down:'Down projection',up:'Up projection',gate:'Gate projection',router:'Router projection',input:'Router input'}[type]
      return {...result(name,'',dims[1],dims[0],()=>undefined,'Architecture',type==='input'?['Input']:undefined),
        ffn,plan:type,custom:true,count:dims[0]*dims[1],profile:null,draw:drawProjection}
    }
    const desc={gate:'This row forms a gate by taking a dot product with the input. SiLU then turns that gate into a signed scale.',up:'This row projects the input onto one intermediate feature. The matching gate scales it.',down:'One row sums the gated features to produce a single output coordinate.',router:'One row scores one expert against all '+Hn+' input features. The routing share comes later, after selection.',input:'These are the input coordinates to this layer’s routing step. The final residual samples belong to a different location.'}[type]
    return {...result(type==='input'?'Router input':'W_'+type,desc,dims[1],dims[0],i=>found.get(i),status+' · Sparse'),found,ffn}
  }
  throw new Error('Unknown inspector '+type)
}
function canvas2d(el){
  const w=el.clientWidth,h=el.clientHeight,s=stageSize.ratio
  el.width=Math.round(w*s);el.height=Math.round(h*s)
  const g=el.getContext('2d');g.scale(s,s)
  return [g,w,h]
}
function scopeOrigin(origin){
  const short=origin.replace(/ (tensor|state) · /,' · ').replace(/ (routes|attention|state|gates) \+ diagram$/,' + diagram').replace('32×32 block-avg','4×4 means')
  txt('#proven',innerWidth<600?short:origin)
  $('#proven').dataset.kind=provKind(origin)
}
function drawScope(){
  if(!scopeState)return
  const arrival=renderedScope!==scopeState
  renderedScope=scopeState;field=dataField()
  const f=field,ss=scopeState
  if(f.tile!==ss.tileKey){
    // A tile-local index is not a full matrix offset.
    const t=ss.tileKey
    if(t)ss.i=(t.row0+Math.floor(ss.i/t.cols))*dimsOf(source)[ss.type][1]+t.col0+ss.i%t.cols
    ss.tileKey=f.tile;ss.window=null
    if(f.tile){ss.i=tileStart(f,ss.i);ss.mag=1}
    else ss.mag=32
  }
  if(ss.type==='input'&&!!f.sample!==!!ss.fit){ss.fit=!!f.sample;ss.mag=ss.fit?1:32;ss.window=null}
  if(f.plan)ss.mag=1
  // Stepping between a full 128 × 128 state and a 32 × 32 block average keeps the same place in the plane.
  if(ss.type==='surface'&&f.n){
    if(ss.n&&ss.n!==f.n&&ss.i>=0){
      const r=Math.floor(ss.i/ss.n),c=ss.i%ss.n,k=f.n/ss.n
      const mapped=Math.floor(r*k)*f.n+Math.floor(c*k)
      // Keep sub-block offsets when the next step only has a 4×4 mean.
      if(ss.n===128)ss.exact={id:ss.i,block:mapped,mag:ss.mag}
      const restore=f.n===128&&ss.exact?.block===ss.i
      ss.i=restore?ss.exact.id:mapped
      ss.window=null;ss.mag=restore?ss.exact.mag:1
    }
    ss.n=f.n
  }
  if(ss.i<0)ss.i=f.found?.keys().next().value??0
  if(ss.type==='journey'&&flight&&playing&&!ss.locked)ss.i=Math.floor(ss.i/f.width)*f.width+layer
  ss.i=cap(ss.i,0,(f.count??f.width*f.height)-1)
  scopeOrigin(f.origin)
  const table=ss.type==='lookup'&&source.embeddings
  $('#proven').title=table?[table.checkpoint,table.revision,table.tensor].join(' · '):''
  const scope=$('#scope')
  scope.dataset.view=f.custom||['surface','pages'].includes(ss.type)||f.tile?ss.type:''
  scope.classList.toggle('flowView',ss.type==='part'||hcView(ss.type))
  scope.classList.toggle('expandable',['part','pages','surface','routes','engram','gate','up','down'].includes(scope.dataset.view))
  if(arrival&&innerWidth<=940&&!query.has('embed')){
    // On a long phone page a link can be well below the chart it opens.
    const top=scope.getBoundingClientRect().top
    if(top<0||top>innerHeight*.45)window.scrollBy({top:top-12,behavior:'instant'})
  }
  const held=f.tile&&f.sample&&f.sample!==selected()&&f.owner!==undefined
  const crumb=held?(f.owner==='shared'?'Shared expert':'Slot '+(rank+1)+' · E'+pad(f.owner,3)+' held'):undefined
  html('#return',icon('left')+esc(crumb??scopeStack.at(-1)?.title??(scopeStack.at(-1)?.type==='compare'?'Where routes split':undefined)??(ss.meta.fromRun?'4 Streams':micro?microName():view===1?layerName(layer):['Backbone','','Spec Tree',tiers?'Residency':'Context'][view])))
  ss.title=f.sections?.[ss.i]?.title??f.name
  $('#map').setAttribute('aria-label',f.name+'. Move with arrow keys.'+(f.activate?' Enter to open.':''))
  const axes=$('#axes')
  const key=[ss.type,f.width,f.height,!!f.pathsMenu,f.tile?.row0,f.tile?.col0,f.labels,!!f.custom,!!f.e,f.sections?.map(d=>d.name)].join()
  if(axes.dataset.key!==key){
    $('#map').style.cursor='';$('#map').title=''
    axes.dataset.key=key
    axes.innerHTML=f.pathsMenu?'<label>Path<select id="sample">'+many(f.count,i=>'<option value="'+(i+1)+'">'+(i===f.count-1?'Shared':i+1)+'</option>').join('')+'</select></label>':f.sections?f.sections.map((d,k)=>'<button data-turn="'+k+'">'+esc(d.name)+'</button>').join(''):(f.labels.length===1?axis(f.labels[0],f.count??f.width*f.height,'sample'):axis(f.labels[0],f.height,'rowIndex',f.tile?.row0)+axis(f.labels[1],f.width,'columnIndex',f.tile?.col0))+(f.custom||f.tile?'':'<button id="magnify" title="Cycle magnification">1×</button>')
    if(ss.type==='engram'&&f.e)axes.insertAdjacentHTML('beforeend','<label>Stream<select id="engramStream"><option value="">All</option>'+[1,2,3,4].map(n=>'<option value="'+(n-1)+'">S'+n+'</option>').join('')+'</select></label>')
  }
  hcDiagram(ss.type)
  renderSample()
  if(ss.entering){ss.entering=false;unfoldHC(hcMarks(ss),false)}
}
function renderSample(){
  const f=field,ss=scopeState,i=ss.i,v=f.get(i),kind=ss.type
  const row=Math.floor(i/f.width),col=i%f.width
  const r=selected(),j=route().indexOf(i)
  const setIndex=(sel,n)=>{const e=$(sel);if(e&&(e.tagName==='SELECT'||document.activeElement!==e))e.value=n}
  const offset=oneBased(kind)?1:0
  const band=ss.meta.band
  setIndex('#sample',i+offset);setIndex('#rowIndex',band==='column'?'':row+(f.tile?.row0??offset));setIndex('#columnIndex',band==='row'?'':col+(f.tile?.col0??offset))
  if($('#magnify'))txt('#magnify',ss.mag+'×')
  const detail=kind==='surface'?'V head '+pad(head+1)+(f.block?innerWidth<600?' · 4 × 4 means':' · 32 × 32 block-avg':''):f.tile?(f.owner===undefined?arch().En+' experts':f.owner==='shared'?'Shared expert':'E'+pad(f.owner,3))+' · '+(ds()?f.owner===undefined?'router':f.owner==='shared'?'shared':'MXFP4':'FP8')+' tile':kind==='channels'||f.ffn?expName(rank):kind==='residual'?'64 bins':f.height+' × '+f.width
  txt('#context',(kind==='tree'||kind==='residual'?stepTitle():f.current)+'  /  '+detail)
  txt('#quantity',f.name)
  let value=signed(v),lines=[],links=[]
  const add=(action,label,unavailable='')=>links.push('<button data-action="'+action+'"'+(unavailable?' disabled title="'+esc(unavailable)+'"':'')+'>'+esc(label)+glyph('right')+'</button>')
  $('#experiment').hidden=kind!=='surface'||f.measured
  $('#profile').hidden=f.profile===null
  if(kind==='part'||kind==='attention'||kind==='prediction'){
    ({value,lines}=f.read(i,add))
    if(kind==='part')$('#map').setAttribute('aria-label',ss.title+'. '+value+'. '+lines.join('. ')+'. Use arrow keys to select.')
  }else if(kind==='series'){
    const m=ss.meta,h=f.run[i],probe=compare?.b
    txt('#context',f.current)
    value=Number.isFinite(v)?signed(v):'No sample'
    lines=['Step '+h.seq+'    '+stepPair(h)]
    if(m.type==='channels'&&m.owner!=='shared'){
      const slot=h.routes[m.l]?.indexOf(m.owner)
      lines.push(slot===undefined?'Route unreported':slot<0?'Expert inactive':'Slot '+(slot+1)+'  ·  '+weightLabel(h.weights?.[m.l]?.[slot]))
    }
    if(probe&&probe!==h){
      const b=measureAt(m,probe)
      lines.push('Pinned B   '+signed(b))
      if(Number.isFinite(v)&&Number.isFinite(b))lines.push('Difference from B   '+signed(v-b))
    }
    if(m.type==='surface'&&m.n===128)add('resolution',m.mean?'Exact cell':'4 × 4 mean')
    add('revisit',playing?'Inspect step':'Inspect step '+h.seq,Number.isFinite(v)?'':'No sample on this step')
  }else if(kind==='compare'){
    const x=f.d[i],a=f.a,b=f.b,only=(r,o)=>(r.routes[i]??[]).filter(e=>!o.routes[i]?.includes(e)).map(e=>'E'+pad(e,3)).join(' ')||'none'
    txt('#context','L'+pad(i+1)+' · '+source.layers[i]+'  /  A '+tokenLabel(a)+'  ·  B '+tokenLabel(b))
    value=x?'Jaccard '+(x.jaccard*100).toFixed(1)+'%':'Unreported'
    if(x)lines=['Shared  '+x.shared.length+' of '+source.topK+(finite(x.delta)?'  ·  weight shift '+(x.delta*100).toFixed(1)+'%':''),'Both    '+(x.shared.map(e=>'E'+pad(e,3)).join(' ')||'none'),'A only  '+only(a,b),'B only  '+only(b,a)]
    if(x)add('match','Match experts')
    if(f.sharp&&f.sharp.l===i)lines.push('Lowest overlap for this pair')
    if(f.sharp&&f.sharp.l!==i)links.push('<button data-action="sharpest" class="pill">'+esc('Jump to sharpest divergence · L'+pad(f.sharp.l+1))+glyph('arrow')+'</button>')
    add('open3d','L'+pad(i+1)+' in 3D');add('swap','Swap A/B');add('endcompare','End compare')
  }else if(kind==='match'){
    const t=f.pair[i],both=f.ra&&f.rb
    ss.id=t?.e
    highlight()
    txt('#context','L'+pad(layer+1)+' · '+source.layers[layer]+'  /  '+(both?f.both.length+' of '+source.topK+' shared':'Partial coverage'))
    value=t?'E'+pad(t.e,3)+' · '+(both?t.left<0?'B only':t.right<0?'A only':'Both steps':'Partial'):'Unreported'
    if(t){
      const side=(j,w)=>j===undefined?'Unreported':j<0?'Outside top '+source.topK:'Slot '+(j+1)+'    '+weightLabel(w)
      lines=['A   '+side(t.left,t.x),'B   '+side(t.right,t.y)]
      if(finite(t.x)&&finite(t.y)){
        const diff=t.x-t.y
        lines.push('A − B    '+(diff>0?'+':'')+(ds()?diff.toFixed(4)+' gain':(100*diff).toFixed(2)+' pp'))
      }
      if(ds())lines.push('Top-six outputs include the 1.5× gain.')
      add('matchbio','Follow E'+pad(t.e,3))
      add('matchexpert','Open expert',t.left>=0?'':'Not active on step A')
    }
    add('swap','Swap A/B');add('endcompare','End compare')
  }else if(kind==='bio'){
    const b=f.b,h=b.hits[i]
    txt('#context',f.current+'  /  E'+pad(b.e,3))
    value=b.n?b.hits.length+' / '+b.n+' steps':'Unreported'
    lines=b.n?['Fires on '+(100*b.hits.length/b.n).toFixed(1)+'% of reported steps']:[]
    if(b.hits.length)lines.push((ds()?'Mean multiplier ':'Mean share ')+weightLabel(b.mean)+'  ·  Peak '+weightLabel(b.hits[0].w)+' on '+stepPair(b.hits[0].r))
    if(b.partners.length)lines.push('Fires with  '+b.partners.slice(0,3).map(([e,c])=>'E'+pad(e,3)+' '+c+'×').join('  '))
    if(h){lines.push('#'+(i+1)+'  '+stepPair(h.r)+'  ·  #'+pad(h.r.token,4)+'  ·  slot '+(h.j+1)+'  ·  '+weightLabel(h.w));if(h.i!==at)add('jump','Jump to '+tokenLabel(h.r).slice(0,14))}
    if(b.hits.length>1)add('bioplay',bioPlay?'Stop':'Play its tokens')
    if(h&&route().includes(b.e)&&layer===b.l&&h.r===selected())add('expert','Open expert')
  }else if(kind==='lens'){
    const row=f.L?.[i],k=crystal(f.L,f.final)
    txt('#context','L'+pad(i+1)+' · '+source.layers[i]+'  /  '+stepTitle())
    value=row?.[0]?showText(row[0].text)+' · '+percent(row[0].p):'Unreported'
    lines=(row??[]).map((p,j)=>'#'+(j+1)+'  '+showText(p.text)+'  '+percent(p.p))
    if(selected().layerNorms)lines.push('Residual norm  '+fmt(selected().layerNorms[i],1)+'  after L'+pad(i+1))
    if(k>=0)lines.push('Final answer '+showText(f.final)+' locks in at L'+pad(k+1))
    add('open3d','Open L'+pad(i+1)+' in 3D')
  }else if(kind==='engram'){
    const e=f.e,gm=e?.ngrams?.[i],hi=e?e.heads.indexOf(Math.max(...e.heads)):-1
    txt('#context',f.current+'  /  '+(gm?gm.n+'-gram':'No lookup'))
    value=e?'Reported gate '+e.gate.toFixed(3):'Unreported'
    if(e){
      lines=['Individual stream gates unavailable.','Update norm '+e.norm.toFixed(3)]
      if(gm)lines.push(gm.n+'-gram  “'+showText(gm.text)+'”','Sample row '+(Number.isSafeInteger(gm.hash)?gm.hash.toLocaleString('en-US'):'unreported')+'  ·  norm '+(finite(gm.norm)?gm.norm.toFixed(3):'—'))
      lines.push('Strongest head H'+(hi+1)+'  '+e.heads[hi].toFixed(3))
    }else lines=[arch().engram.includes(layer)?'No lookup was recorded on this step.':'This layer has no Engram bank.']
    if(f.e)$('#engramStream').value=ss.meta.stream??''
    if(ss.meta.stream!=null&&arch().engram.includes(layer)){
      scopeOrigin(e?'Recorded lookup + diagram':'Architecture')
      const id='S'+(ss.meta.stream+1)
      txt('#quantity','Engram gate · '+id)
      value=id+' + gate × value'
      f.desc='The model compares '+id+' with its own key using a normalized dot product. A signed square root and sigmoid turn that match into a gate. '+id+' adds the scaled value before attention.'
      lines=e?['Bank summary  ·  reported gate '+e.gate.toFixed(3),id+' gate unavailable',...lines.slice(1)]:lines
      ss.title='Engram gate · '+id
    }
    for(const l of arch().engram)if(l!==layer)add('engram'+l,'Engram L'+pad(l+1))
    add('layer3d','L'+pad(layer+1)+' in 3D')
  }else if(hcView(kind)){
    value=showHC(f,ss,add,lines)
  }else if(kind==='routes'&&f.v){
    const k=f.rankOf.get(i),j=f.ids.indexOf(i),o=f.order,{E,K,deep}=arch(),hasNext=K<E
    value='E'+pad(i,3)+' · '+(deep?'score ':'logit ')+f.v[i].toFixed(3)
    lines=['Rank '+(k+1)+' / '+E+'  ·  '+(j>=0?'slot '+(j+1)+(deep?'  ·  gain ':'  ·  share ')+weightLabel(r.weights?.[layer]?.[j]):'excluded'),
      deep?'√softplus + bias  ·  Top '+K+' sum '+f.topSum.toFixed(3):'Softmax of all '+E+'  '+percent(f.soft(i))+(hasNext?'  ·  top '+K+' hold '+percent(f.mass[K-1]):''),
      hasNext?'Cutoff  #'+K+' '+f.v[o[K-1]].toFixed(3)+'  #'+(K+1)+' '+f.v[o[K]].toFixed(3)+'  gap '+gapText(f.cut):'All '+E+' experts routed']
    if(j<0&&hasNext)lines.push(f.v[o[K-1]]-f.v[i]<f.cut.step/2?'Tied #'+K+' at Q8; the engine’s FP32 logits ranked it out':'Missed the cutoff by '+(f.v[o[K-1]]-f.v[i]).toFixed(3))
    else if(deep)lines.push('Output weights use normalized √softplus × 1.5')
    if(ss.meta.tier===1)lines.unshift(K+' of '+E+' routed  ·  Residency unreported')
    add('bio','Follow E'+pad(i,3));add('expert','Open expert',j>=0?'':'Outside the selected experts')
    const tile=tileFor('router',undefined)
    add('router','W_router tile',!tile?'No router tile on this step':i<tile.row0||i>=tile.row0+tile.rows?'This expert falls outside the recorded tile':'')
  }else if(f.tile){
    const t=f.tile,R=t.row0+row,C=t.col0+col,term=f.term(i),x=f.type==='down'?f.s.channels?.[f.owner]?.[C]:f.s.inputVec?.[C]
    const terms=many(t.cols,c=>f.term(row*t.cols+c)),rowSum=terms.every(Number.isFinite)?terms.reduce((a,b)=>a+b,0).toFixed(5):'—'
    txt('#context',f.current+'  /  '+detail)
    value=signed(v)
    const L=(a,b)=>a.padEnd(17)+(b<0?'':' ')+b
    lines=[L((f.type==='down'?'channel h[':'input x[')+C+']',finite(Math.abs(x))?x.toFixed(6):'unreported'),
      L('× W['+R+', '+C+']',v.toFixed(6)),
      L('= contribution',finite(Math.abs(term))?term.toFixed(6):'—'),
      'Row '+(f.type==='router'?'E'+pad(R,3):R)+' tile sum  '+rowSum+'  ·  '+t.cols+' of '+(f.type==='down'?arch().Mn:arch().Hn)]
    $('#why').textContent=f.desc+' '+(Number.isFinite(term)?term===0?'This term contributes zero.':term>0?'Here the product is positive, so this term pushes '+(f.type==='down'?'that output coordinate':f.type==='router'?'the expert’s score':'the channel')+' up.':'Here the product is negative, so this term pulls '+(f.type==='down'?'that output coordinate':f.type==='router'?'the expert’s score':'the channel')+' down.':'')
    if(f.type==='router'){add('bio','Follow E'+pad(R,3));add('routes',ds()?'Router scores':'Router logits')}
    else if(f.preview)add('backDiagram','Back to diagram')
    else if(f.sample!==r&&f.sample)add('channel','Channel '+(f.type==='down'?C:R)+' · step '+f.sample.seq)
    else add('channel','Channel '+(f.type==='down'?C:R))
  }else if(kind==='input'&&f.sample){
    lines=['Input x['+i+']  ·  '+arch().Hn+' coordinates']
  }else if(kind==='example'){
    const sum=ss.w.reduce((s,v,i)=>s+v*ss.x[i],0)
    value='Sum  '+signed(sum)
    lines=['x['+i+'] × w['+i+']    '+ss.x[i]+' × '+ss.w[i],'Contribution    '+signed(v)]
    add('lower','−0.25');add('raise','+0.25');add('zero','Zero weight')
  }else if(kind==='journey'){
    const id=r.routes[col]?.[row],w=r.weights?.[col]?.[row]
    txt('#context','L'+pad(col+1)+' · '+source.layers[col]+'   /   Slot '+(row+1))
    value=id==null?'Unreported':'E'+pad(id,3)+(w===undefined?'':' · '+weightLabel(w))
    const prev=rows[at]===r&&at?rows[at-1]:null,prior=prev?.routes[col]
    lines=[(writes()?'Read → wrote  ':'Token ')+stepPair(r)+'  ·  '+r.routes.filter(Boolean).length+' layers reported']
    if(prior&&r.routes[col])lines.push(prior.filter(e=>r.routes[col].includes(e)).length+' of '+source.topK+' also routed on prior step')
    if(rich3d()&&id!=null){add('layer','Layer '+pad(col+1));add('winner','Expert '+pad(id,3));add('follow-id','Follow E'+pad(id,3))}
    if(!flight&&rich3d())add('follow','Trace token')
  }else if(kind==='surface'){
    lines=['S['+row+', '+col+'] · '+(f.measured?'Sample':'Example')]
    if(f.n===128&&f.measured){
      lines.push('4 × 4 mean  '+signed(f.grid32[(row>>2)*32+(col>>2)]))
      add('block',ss.mag===32?'Full matrix':'Inspect 4 × 4')
    }
    if(f.block)lines[0]='S̄['+row+', '+col+'] = mean of S['+4*row+'–'+(4*row+3)+', '+4*col+'–'+(4*col+3)+']'
    if(!f.measured){
      const decay=ss.trial?.decay??f.decay,write=ss.trial?.write??f.beta
      for(const [sel,num] of [['#decay',decay],['#write',write]]){
        const slider=$(sel);slider.value=num;slider.nextElementSibling.textContent=num.toFixed(3)
      }
      const retained=decay*f.prior[i],corr=write*f.error[row]*f.key[col]
      lines.push('Retain   α × S₀     '+retained.toFixed(6),'Write    β × e × k   '+corr.toFixed(6))
    }else if(!f.focus||f.focus==='Readout')lines.push('α '+signed(gate('alpha'))+'   β '+signed(gate('beta')))
    if(f.focus){
      const key=f.focus==='Decay α'?'alpha':f.focus==='Write gate β'?'beta':null
      if(key){
        lines[0]='After write  S̄['+row+', '+col+']  '+signed(v)
        if(f.blocks?.prior){
          const k=f.block?i:(row>>2)*32+(col>>2)
          const {prior,kept,change,rounding}=f.blocks
          lines.push('4×4 mean  ·  prior '+signed(prior[k]),'Retained '+signed(kept[k])+'  ·  change ≈ '+signed(change[k]))
          if(f.change&&Number.isFinite(rounding))lines.push((Math.abs(change[k])<=rounding?'Within':'Above')+' Q8 rounding  ±'+rounding.toPrecision(3))
        }
        value=(key==='alpha'?'α':'β')+'  '+signed(f.measured?gate(key):key==='alpha'?ss.trial?.decay??f.decay:ss.trial?.write??f.beta)
      }else{
        lines[0]=(f.block?'Mean  S̄':'State  S')+'['+row+', '+col+']  '+signed(v)
        value='Readout unreported'
      }
      add('stateGrid','State matrix')
    }
    const nextHead=(head+1)%32
    add('head',((slice().head??0)===nextHead&&(slice().surface||slice().surface32)?'Recorded V':'Example V')+pad(nextHead+1))
    if(ss.trial&&!f.measured)add('restore','Reset gates')
  }else if(kind==='channels'){
    lines=['Channel '+i+'  ·  SiLU(gate) × up']
    if(!f.measured&&Number.isFinite(f.gate?.[i])&&Number.isFinite(f.up?.[i]))lines.push('gate '+f.gate[i].toFixed(4)+'   up '+f.up[i].toFixed(4))
    lines.push(rank===SH()&&ds()?'Shared expert · always on':(rank===SH()?'Shared gate ':ds()?'Output weight ':'Route share ')+weightLabel(weightOf(rank)))
    for(const type of ['gate','up','down']){
      const t=tileFor(type,rank===SH()?'shared':route()[rank]),down=type==='down'
      const start=t&&(down?t.col0:t.row0)
      add(type,'W_'+type,t&&(i<start||i>=start+(down?t.cols:t.rows))?'This channel falls outside the recorded tile':'')
    }
  }else if(kind==='routes'||kind==='residency'){
    const tier=({G:'GPU',R:'Host RAM',N:'NVMe'})[stateOf(r)?.tiers[layer*source.experts+i]]
    const share=r.weights?.[layer]?.[j]
    value='E'+pad(i,3)+' · '+(kind==='residency'?tier??'Unknown':j<0?route().length?'Inactive':'Unknown':share===undefined?'Selected':weightLabel(share))
    lines=[j<0?route().length?'Outside top '+source.topK:'No route':'Slot '+(j+1)+' of '+route().length+'  ·  '+signed(share), 'Logit  '+signed(slice().logits?.[i])+'    Tier  '+(tier??'—')]
    if(f.code)lines.unshift(f.total===undefined?'No residency snapshot':f.total+' of '+source.experts+' on '+f.name+' at L'+pad(layer+1))
    if(rich3d()){add('bio','Follow E'+pad(i,3));add('expert','Open expert',j>=0?'':'Outside the selected experts');add('router','Router weights')}
  }else if(kind==='tree'){
    const t=f.tree,chain=[]
    if(t.parents)for(let n=i;n>=0;n=t.parents[n])chain.unshift(n)
    value=showText(t.nodeText?.[i]??'Node '+i)
    lines=['Path  '+chain.join(' → '),'Verdict  '+(t.verdicts?.[i]??'Unreported')]
    if(t.parents?.[i]>=0)add('parent','Parent')
  }else if(kind==='lookup'){
    const info=lookupReadout(f,ss,add)
    value=info.value;lines=info.lines
  }else if(kind==='receipt'){
    const d=reuseSteps[i]
    txt('#quantity',d.name);txt('#context','RTX PRO 6000   /   '+d.unit)
    value=d.value;lines=d.facts;f.desc=d.why
    add('ledger','M23 receipt')
    if(i===1&&qwen()){add('gdn-state','L18 · GDN');add('qsa-state','L20 · KV')}
  }else if(f.plan){
    value=describeProjection(f,row,col,lines,add)
    $('#map').setAttribute('aria-label',f.name+'. '+value+'. '+lines.join('. ')+'. Use arrow keys to change selection.')
  }else if(f.found){
    lines=[f.name+'['+row+', '+col+']',f.found.size+' supplied / '+(f.width*f.height).toLocaleString('en-US')]
    add('next','Next sample')
    if(f.ffn)add('channel','Channel '+(kind==='down'?col:row))
    if(kind!=='input')add('example','Try a dot product')
  }else if(kind==='pages'){
    lines=['Slot '+i+' of 0–511',ds()?'Up to 512 shared KV groups':'4 entries per group']
    if(ss.meta.title==='Shared KV'&&ss.meta.restore!=null)for(const l of arch().kv)if(l!==layer)add('kvSource'+l,'Source L'+pad(l+1))
    if(slice().attn?.length)add('targets','Attention by position')
  }
  else if(kind==='residual'){lines=['Bin '+i+' of 0–63','Token '+r.token+' · ID '+(r.id??'—')];if(rich3d())add('route','Token route')}
  else lines=['Stream '+(row+1)+' → '+(col+1)]
  if((hcView(kind)&&!ss.meta.band&&Number.isFinite(v))||(['channels','surface'].includes(kind)&&f.measured)||(kind==='residual'&&r.vector)||(kind==='routes'&&f.v))add('series',f.focus?'State history':'Across steps')
  if(f.sample&&f.sample!==r)add('capture','Go to step '+f.sample.seq)
  if(f.sections){
    ss.title=f.sections[i].title??f.sections[i].name
    all('#axes [data-turn]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.turn===i)))
  }
  txt('#value',value)
  $('#value').style.color=kind==='receipt'?reuseSteps[i].color:kind==='lookup'&&i===3?'var(--green)':f.custom||f.focus?'var(--text)':Number.isFinite(v)?v<0?'var(--pink)':'var(--green)':'var(--text)'
  if(!f.tile)$('#why').textContent=f.desc
  // A line wraps only at its · separators, so a phrase like “top 8 hold 12.13%” never splits.
  html('#calc',lines.map(l=>'<span>'+(l.includes('  ·  ')?l.split('  ·  ').map(s=>'<b>'+esc(s)+'</b>').join('  ·  '):esc(l))+'</span>').join(''))
  const actions=$('#further'),markup=links.join('')
  if(actions.dataset.key!==markup){
    const focus=actions.contains(document.activeElement)?document.activeElement.dataset.action:null
    actions.dataset.key=markup;actions.innerHTML=markup
    if(focus)Array.from(actions.children).find(b=>b.dataset.action===focus)?.focus({preventScroll:true})
  }
  if(hcView(kind)){
    syncHCTour(ss)
    $('#map').setAttribute('aria-label',f.name+'. '+value+'. Use arrow keys to change selection.')
  }
  renderGrid()
  // One brief transition per deliberate change, never on a playback tick.
  if(!reduced&&!capture&&['part','hcPre','mixer','hcPost','qRead'].includes(kind)&&ss.lastPick!==i){
    if(ss.lastPick!==undefined||ss.meta.from!==undefined||ss.meta.to!==undefined){
      for(const id of ['#map','#readout']){
        const el=$(id)
        el.studyMotion?.cancel()
        el.studyMotion=el.animate([{opacity:.65,transform:'translateY(5px)'},{opacity:1,transform:'translateY(0)'}],{duration:240,easing:'cubic-bezier(.16,1,.3,1)'})
      }
    }
    ss.lastPick=i
  }
}
function renderGrid(){
  const [g,w,h]=canvas2d($('#map')),[p,pw,ph]=canvas2d($('#profile'))
  if(field.custom){
    // Custom views lay out their own scene inside a quiet margin and register their own hit regions.
    const m=w<420&&(hcView(scopeState.type)||scopeState.type==='part'||field.plan)?8:20;field.margin=m;g.save();g.translate(m,m);field.draw(g,w-2*m,h-2*m,field);g.restore()
    field.hits=field.hits?.map(([a,b,c,d,k])=>[a+m,b+m,c+m,d+m,k])
    heatBounds=null
    if(field.profile&&pw&&ph)field.profile(p,pw,ph)
    return
  }
  const {width:cols,height:rows,name,found,count,tree}=field
  const get=field.change?k=>field.change[k]:field.get
  const {i,mag,type}=scopeState
  const cx=i%cols,cy=Math.floor(i/cols)
  const nx=Math.max(1,Math.ceil(cols/mag)),ny=Math.max(1,Math.ceil(rows/mag))
  const windowAt=(origin,v,size,n)=>origin!=null&&v>=origin&&v<origin+size?origin:cap(v-Math.floor(size/2),0,n-size)
  const prior=scopeState.window
  const block=type==='surface'&&cols===128&&nx===4
  const x0=block?cx-cx%4:windowAt(prior?.nx===nx?prior.x0:null,cx,nx,cols)
  const y0=block?cy-cy%4:windowAt(prior?.ny===ny?prior.y0:null,cy,ny,rows)
  scopeState.window={x0,y0,nx,ny}
  const width=Math.min(w-40,(h-70)*cap(nx/ny,.86,2.1)),height=Math.min(h-70,(w-40)*cap(ny/nx,type==='journey'?.42:.52,1.12))
  const left=(w-width)/2,top=(h-height)/2
  const xs=width/nx,ys=height/ny
  const X=j=>left+(j-x0+.5)*xs,Y=j=>top+(j-y0+.5)*ys
  heatBounds={left,top,xs,ys,x0,y0,nx,ny}
  const white='#f3f0ea',pink='#f2a6c8',green='#9fd27a'
  let max=0
  if(found){for(const v of found.values())max=Math.max(max,Math.abs(v))}
  else for(let k=0;k<rows*cols;k++)max=Math.max(max,Math.abs(get(k)??0))
  // Reserve signed color for estimates that exceed the uncertainty in both captures.
  const limit=field.change?field.blocks.rounding:undefined
  const scale=Math.max(max,limit||0)||1
  const stepX=Math.max(1,Math.ceil(2/xs)),stepY=Math.max(1,Math.ceil(2/ys))
  const journey=type==='journey'
  const dw=Math.max(1,xs*stepX-Math.min(4,xs*.2)),dh=Math.max(1,ys*stepY-Math.min(4,ys*.2))
  const mark=(x,y,v)=>{
    const a=Math.abs(v)/scale
    g.fillStyle=v===undefined?white:v<0||journey&&attnLayer(x)?pink:green
    g.globalAlpha=v===undefined?(x===cx||y===cy?.29:.105):.09+.91*Math.sqrt(a)
    if(Math.abs(v)<=limit){g.fillStyle=white;g.globalAlpha=.1+.16*a}
    if(field.readout&&!block&&y!==cy)g.globalAlpha*=.5
    if(field.location){
      const code=field.location(y*cols+x)
      g.fillStyle=({N:white,R:pink,G:green})[code]??white
      g.globalAlpha=code&&(!field.code||code===field.code)?.92:.12
    }
    g.fillRect(X(x)-dw/2,Y(y)-dh/2,dw,dh)
    if((found||block)&&v!==undefined&&xs>38&&ys>23){
      const dark=g.globalAlpha>.55
      g.globalAlpha=1;g.font='12px "IBM Plex Mono",monospace'
      g.fillStyle=dark?'#0a0a0a':white;g.textAlign='center';fitText(g,signed(v),X(x),Y(y)+4,dw-5)
    }
    if(journey&&xs>26&&ys>18){
      g.globalAlpha=1;g.font='11px "IBM Plex Mono",monospace';g.textAlign='center';g.fillStyle=a>.35?'#0a0a0a':white
      g.fillText(selected().routes[x]?.[y]??'–',X(x),Y(y)+4)
    }
    g.globalAlpha=1
  }
  if(tree){
    for(let j=x0;j<x0+nx;j++){
      const src=tree.parents?.[j]
      if(src>=0&&src>=x0){
        g.strokeStyle='#e4e0d86b';g.beginPath();g.moveTo(X(src),h/2)
        const y=h/2-height*.55*Math.sqrt((j-src)/nx)
        g.bezierCurveTo(X(src),y,X(j),y,X(j),h/2);g.stroke()
      }
      g.fillStyle=get(j)<0?pink:j?green:white
      g.beginPath();g.arc(X(j),h/2,j===i?10:6,0,2*pi);g.fill()
      g.fillStyle=white;g.font='12px '+getComputedStyle(document.body).getPropertyValue('--mono');g.textAlign='center'
      g.fillText('N'+j,X(j),h/2+32)
      fitText(g,showText(tree.nodeText?.[j]??'').slice(0,7),X(j),h/2+56,Math.max(5,xs-2))
    }
  }else{
    for(let y=y0;y<y0+ny;y+=stepY)for(let x=x0;x<x0+nx;x+=stepX){
      if(count&&y*cols+x>=count)continue
      mark(x,y,get(y*cols+x))
    }
    if(found)for(const [k,v] of found)if(k%cols>=x0&&k%cols<x0+nx&&Math.floor(k/cols)>=y0&&Math.floor(k/cols)<y0+ny)mark(k%cols,Math.floor(k/cols),v)
  }
  if(field.readout&&!block){
    g.strokeStyle=white;g.lineWidth=1
    g.strokeRect(left-2,Y(cy)-ys*.5-1,width+4,ys+2)
    junction(g,left+width+9,Y(cy),6,IVORY,'·')
  }else if(!block){
    g.strokeStyle='#f3f0ea75';g.beginPath();g.moveTo(X(cx),top-5);g.lineTo(X(cx),top+height+5)
    if(!tree&&ny>1){g.moveTo(left-5,Y(cy));g.lineTo(left+width+5,Y(cy))}
    g.stroke()
  }
  const sw=tree?30:Math.max(9,dw+3),sh=tree?30:Math.max(9,dh+3)
  g.strokeStyle=white;g.lineWidth=1.6
  g.strokeRect(X(cx)-sw/2,Y(cy)-sh/2,sw,sh)
  g.font='12px "IBM Plex Mono", monospace';g.fillStyle=white;g.textAlign='left'
  const title=block?'Values '+y0+'–'+(y0+3)+'  /  Keys '+x0+'–'+(x0+3):field.title??name+'  /  '+rows+' × '+cols
  fitText(g,field.short&&g.measureText(title).width>width?field.short:title,left,top-17,width)
  const coord=field.coord?field.coord(i):found?'Rows '+y0+'–'+(y0+ny-1)+'  /  Cols '+x0+'–'+(x0+nx-1):journey?'L'+pad(cx+1)+'   Slot '+(cy+1):field.labels.length===1?field.labels[0]+' '+i:'['+cy+', '+cx+']'
  fitText(g,coord,left,top+height+26,width*.5)
  const room=width-Math.min(width*.5,g.measureText(coord).width)-18
  g.textAlign='right';g.fillStyle='#d6d1c7'
  const legend=Number.isFinite(limit)?(field.blocks.allWithin?'All within Q8 rounding':'Gray within ±'+limit.toPrecision(3)):field.location?'Disk  /  RAM  /  GPU':field.tile?(g.measureText('1 cell = 1 weight · −  /  +').width*.8<=room?'1 cell = 1 weight · −  /  +':'1 cell = 1 weight'):null
  fitText(g,journey?ds()?'Window  /  KV · indexer':'GDN  /  QSA':legend?legend:found?(found.size?'Sparse samples':'Shape only'):tree?'Parent to child':max?'−  /  +':'Structure',left+width,top+height+26,room)
  // Show a signed cross-section of the selected row (all slots for vectors).
  if(field.profile===null)return
  if(field.profile){field.profile(p,pw,ph);return}
  const length=field.labels.length===1?cols*rows:cols,start=length===cols?cy*cols:0
  p.fillStyle='#f3f0ea30';p.fillRect(0,ph*.5,pw,1)
  for(let j=0;j<length;j++){
    const v=get(start+j)
    p.fillStyle=v<0?pink:green
    if(Number.isFinite(v))p.fillRect(j*pw/length,ph/2,Math.max(1,pw/length-1),-.45*ph*v/scale)
  }
  p.fillStyle=white;p.fillRect((i-start+.5)*pw/length,0,1,ph)
}
function scopeControls(){
  $('#journey').onclick=()=>inspectPoint('journey',layer)
  $('#experiment').oninput=()=>{
    scopeState.trial={decay:+$('#decay').value,write:+$('#write').value}
    field=dataField();renderSample()
  }
  $('#return').onclick=scopeBack
  const map=$('#map')
  function select(e,commit){
    if(!field||!scopeState||renderedScope!==scopeState)return
    if(scopeState.type==='lookup'){lookupPick(e,commit);return}
    if(field.hits){
      const r=map.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top
      let k=hitAt(field.hits,x,y)
      if(k===undefined&&field.paths){
        const g=map.getContext('2d')
        g.save();g.resetTransform();g.lineWidth=12
        k=field.paths.find(([path])=>g.isPointInStroke(path,x-field.margin,y-field.margin))?.[1]
        g.restore()
      }
      if(k===undefined)return
      if(k.plane){
        const ix=cap(Math.floor((x-field.margin-k.x)/k.dx),0,31)
        const iy=cap(Math.floor((y-field.margin-k.top)/k.dx),0,31)
        k=iy*32+ix
      }
      if(k.section!=null){scopeState.section=k.section;renderSample();return}
      if(k.attention!=null){if(commit)inspectPoint('attention',k.attention,{},true);return}
      if(k.action){if(commit)$('#further [data-action="'+k.action+'"]')?.click();return}
      if(k.projection){if(commit)followInput(k.projection);return}
      if(k.stream!==undefined){
        if(commit){scopeState.meta.stream=k.stream;dirty()}
        return
      }
      if(k.layer!==undefined){if(commit){setLayer(k.layer);dive('state')}return}
      if(k.step){if(commit){const pos=rows.indexOf(k.step);if(pos>=0)seek(pos)}return}
      if(k!==scopeState.i||scopeState.meta.band){
        delete scopeState.meta.band
        scopeState.i=k;renderSample()
        if(scopeState.type==='routes')field.activate?.(k)
      }
      if(commit||e.buttons===1&&['compare','lens'].includes(scopeState.type)){
        if(scopeState.type==='series')scopeState.locked=true
        field.activate?.(k)
      }
      return
    }
    if(!heatBounds)return
    const r=map.getBoundingClientRect(),{left,top,xs,ys,x0,y0,nx,ny}=heatBounds
    if(!draggingMap&&(e.clientX-r.left<left||e.clientX-r.left>left+xs*nx||e.clientY-r.top<top||e.clientY-r.top>top+ys*ny))return
    const x=cap(Math.floor((e.clientX-r.left-left)/xs),0,nx-1)+x0
    const y=cap(Math.floor((e.clientY-r.top-top)/ys),0,ny-1)+y0
    const k=y*field.width+x
    if(k>=(field.count??Infinity)||k===scopeState.i)return
    scopeState.i=k
    if(scopeState.type==='routes'||scopeState.type==='residency'){hoverExpert=k;highlight()}
    renderSample()
  }
  map.onblur=()=>map.classList.remove('keyFocus')
  map.onpointerdown=e=>{map.classList.remove('keyFocus');map.setPointerCapture(e.pointerId);draggingMap=true;select(e,true)}
  map.onpointermove=e=>{
    if(scopeState?.type==='lookup'&&scopeState===renderedScope){lookupPick(e,false);return}
    if(field?.sections&&scopeState===renderedScope){
      const b=map.getBoundingClientRect(),k=hitAt(field.hits,e.clientX-b.left,e.clientY-b.top)
      map.style.cursor=k===undefined?'default':'pointer'
      map.title=k===undefined?'':k.layer!==undefined?'Open '+layerName(k.layer)+' in this trace':k.step?'Inspect step '+k.step.seq:field.sections[k]?.name??''
      return
    }
    if(scopeState&&(draggingMap||e.buttons===1||scopeState.mag===1&&(!scopeState.locked||['bio','match'].includes(scopeState.type))))select(e)
  }
  map.onpointerup=e=>{
    if(['compare','lens'].includes(scopeState?.type))select(e,true)
    draggingMap=false;if(scopeState)scopeState.locked=true
  }
  map.onpointerleave=()=>{
    if(scopeState?.type==='lookup'&&scopeState===renderedScope&&scopeState.hover!=null){scopeState.hover=null;renderSample()}
    if(scopeState?.type==='series'&&scopeState===renderedScope&&!draggingMap&&!scopeState.locked){
      const k=field.run.indexOf(selected())
      if(k>=0){scopeState.i=k;renderSample()}
    }
  }
  map.onlostpointercapture=()=>draggingMap=false
  function magnify(factor,e){
    const limit=Math.min(256,2**Math.floor(Math.log2(Math.max(field.width,field.height))))
    const mag=cap(scopeState.mag*factor,1,Math.max(1,limit))
    if(e&&heatBounds&&mag!==scopeState.mag){
      // Anchor to the nearest whole cell. Keep 4×4 capture blocks aligned in renderGrid.
      const r=map.getBoundingClientRect(),{left,top,xs,ys,x0,y0,nx,ny}=heatBounds
      const u=(e.clientX-r.left-left)/(xs*nx),v=(e.clientY-r.top-top)/(ys*ny)
      if(u>=0&&u<1&&v>=0&&v<1){
        select(e)
        const w=Math.ceil(field.width/mag),h=Math.ceil(field.height/mag)
        scopeState.window={nx:w,ny:h,x0:cap(x0+Math.floor(u*nx)-Math.floor(u*w),0,field.width-w),
          y0:cap(y0+Math.floor(v*ny)-Math.floor(v*h),0,field.height-h)}
      }
    }
    scopeState.mag=mag
    renderSample()
  }
  map.ondblclick=e=>{if(!field.custom&&!field.tile)magnify(2,e)}
  map.onwheel=e=>{
    e.preventDefault()
    if(scopeState?.type==='lookup'&&scopeState===renderedScope&&scopeState.i===0){
      if(Math.abs(e.deltaY)>0&&performance.now()>=(map.lock??0)){map.lock=performance.now()+115;lookupScroll(Math.sign(e.deltaY))}
      return
    }
    if(scopeState?.type==='bio'){
      const ss=scopeState,now=performance.now()
      if(now-(ss.wheelTime??0)>180)ss.scroll=0
      ss.wheelTime=now;ss.scroll=(ss.scroll||0)+e.deltaY*(e.deltaMode?24:1)
      const steps=Math.trunc(ss.scroll/24);ss.scroll-=steps*24
      if(steps){
        ss.first=cap(ss.first+steps,0,Math.max(0,field.count-field.visible))
        ss.i=cap(ss.i,ss.first,ss.first+field.visible-1)
        renderSample()
      }
      return
    }
    if(Math.abs(e.deltaY)<1||performance.now()<(map.lock??0))return
    map.lock=performance.now()+170
    if(e.deltaY>0&&scopeState.mag===1){scopeBack();return}
    if(!field.custom&&!field.tile)magnify(e.deltaY<0?2:.5,e)
  }
  $('#coord').oninput=e=>{
    if(scopeState?.type!=='lookup'||!e.target.value)return
    scopeState.hover=null;scopeState.coord=cap(Math.trunc(+e.target.value),0,arch().H-1)
    renderSample()
  }
  $('#coord').onchange=e=>{if(scopeState?.type==='lookup')e.target.value=scopeState.coord??0}
  $('#coord').onblur=e=>{if(scopeState?.type==='lookup')e.target.value=scopeState.coord??0}
  map.onkeydown=e=>{
    // The canvas gets focus before the new field's first paint. Let Escape reach the global handler.
    if(!field||!scopeState||scopeState!==renderedScope)return
    $('#map').classList.add('keyFocus')
    if(scopeState?.type==='lookup'&&scopeState===renderedScope&&lookupKeys(e)){e.preventDefault();e.stopPropagation();return}
    if(e.key==='Enter'&&field.activate){
      e.preventDefault();e.stopPropagation();field.activate(scopeState.i);return
    }
    const count=field.count??field.width*field.height
    const d={ArrowLeft:-1,ArrowRight:1,ArrowUp:-field.width,ArrowDown:field.width,PageUp:-field.visible,PageDown:field.visible,Home:-count,End:count}[e.key]
    if(!d)return
    e.preventDefault();e.stopPropagation()
    if(scopeState.type==='mixer'&&e.key.startsWith('Arrow')){
      const {band}=scopeState.meta
      if(band&&(band==='column')===(Math.abs(d)===4)){
        delete scopeState.meta.band
        if(d<0)scopeState.i+=3*Math.abs(d)
        renderSample();return
      }
      const next=scopeState.i+d
      if(next<0||next>=field.width*field.height)return
      if(Math.abs(d)===1&&Math.floor(next/field.width)!==Math.floor(scopeState.i/field.width))return
    }
    if(!e.key.startsWith('Arrow'))delete scopeState.meta.band
    scopeState.i=cap(scopeState.i+d,0,count-1);renderSample()
    if(['compare','lens','routes'].includes(scopeState.type))field.activate?.(scopeState.i)
  }
  $('#axes').onchange=e=>{
    if(field.pathsMenu&&e.target.id==='sample'){
      scopeState.i=+e.target.value-1;renderSample();return
    }
    if(e.target.id==='engramStream'){
      scopeState.meta.stream=e.target.value===''?undefined:+e.target.value
      dirty();return
    }
    if(e.target.value===''){
      e.target.value=scopeState.meta.band?'' : (e.target.id==='columnIndex'?scopeState.i%field.width:e.target.id==='rowIndex'?Math.floor(scopeState.i/field.width):scopeState.i)+Number(e.target.min)
      return
    }
    if(scopeState.meta.band===(e.target.id==='columnIndex'?'row':'column'))delete scopeState.meta.band
    const offset=+e.target.min,v=cap(Math.floor(+e.target.value),offset,+e.target.max)-offset
    if(field.custom&&field.labels?.length===1){scopeState.i=v;e.target.value=v+offset;renderSample();if(scopeState.type!=='match')field.activate?.(v);return}
    e.target.value=v+offset
    scopeState.i=e.target.id==='sample'?v:e.target.id==='rowIndex'?v*field.width+scopeState.i%field.width:Math.floor(scopeState.i/field.width)*field.width+v
    e.target.value=v+offset;renderSample()
  }
  $('#axes').onclick=e=>{
    if(e.target.dataset.turn!==undefined){scopeState.i=+e.target.dataset.turn;renderSample();return}
    if(e.target.id==='magnify'){const prev=scopeState.mag;magnify(2);if(scopeState.mag===prev)magnify(1/prev)}}
  $('#further').onclick=e=>{
    const action=e.target.closest('[data-action]')?.dataset.action
    if(!action||e.target.closest('button')?.disabled)return
    const {type,i}=scopeState
    if(action==='recordedHead'){scopeState.i=field.recordedIndex;renderSample();return}
    if(action==='recordedTile'){
      const sample=scopeState.weight?.example
      if(sample)inspectPoint(type,-1,{exampleTile:{...sample,layer}},true)
      return
    }
    if(action==='backDiagram')return scopeBack()
    if(type==='lookup'&&lookupAction(action))return
    if(field.sample&&['capture','channel','routes','bio'].includes(action)){
      const k=rows.indexOf(field.sample)
      if(k<0)return
      seek(k)
      if(action==='capture')return
    }
    if(action.startsWith('port')){
      const title=['Query','Key','Value','Gates'][+action.slice(4)]+' projection'
      inspectPoint('part',0,{title,layer,family:'heads'},true)
    }
    else if(action==='pathExpert')dive('expert',i)
    else if(action==='windowNext'){
      const title={'Sliding window':'Window read','Window read':'Value sum','Value sum':'Output projection'}[field.name]
      const output=title==='Output projection'
      inspectPoint('part',output?0:i,{title,layer,family:output?'output':'window'},true)
    }
    else if(action==='windowCache'){
      const l=arch().kv.filter(k=>k<=layer).at(-1)
      inspectPoint('pages',0,{title:'KV source',restore:layer},true)
      markLayer(l)
    }
    else if(hcView(action))followHC(action)
    else if(action==='sourceStream'){
      const slot=scopeState.type==='qRead'?i:i>>2
      if(scopeStack.at(-1)?.meta.family==='incoming'){scopeBack();scopeState.i=slot}
      else inspectPoint('part',slot,{title:'Incoming stream '+(slot+1),layer,family:'incoming'},true)
    }
    else if(action==='first'){setLayer(0,true)}
    else if(action==='map-route'){inspectPoint('journey',layer,{},true)}
    else if(action==='ledger'){
      $('#receipts').click()
      $('#ledger #m23')?.scrollIntoView({block:'center'})
    }else if(action==='gdn-state'||action==='qsa-state'){
      setLayer(action==='gdn-state'?17:19);dive('state')
    }else if(action==='block'){scopeState.mag=scopeState.mag===32?1:32;scopeState.locked=true;renderSample()}
    else if(action==='series')openSeries()
    else if(action==='resolution'){
      const m=scopeState.meta
      m.mean=!m.mean;m.cache=new WeakMap();scopeState.locked=false;dirty()
    }else if(action==='revisit'){
      if(rows.includes(field.run[i])){field.activate(i);scopeBack()}
      else toast('Step has left the rolling buffer')
    }
    else if(action==='match')openMatch(i)
    else if(action==='matchbio')field.activate(i)
    else if(action==='matchexpert'){const j=route().indexOf(scopeState.id);if(j>=0)dive('expert',j)}
    else if(action==='sharpest'){const l=field.sharp.l;ribbonGlide={from:i,t:performance.now()};scopeState.i=l;setLayer(l)}
    else if(action==='open3d'){const l=i;dismissScope();setLayer(l,true)}
    else if(action==='layer3d'){const l=layer;dismissScope();setLayer(l,true)}
    else if(action.startsWith('engram'))openEngram(+action.slice(6))
    else if(action.startsWith('kvSource'))inspectCache(+action.slice(8))
    else if(action==='swap'){const a=selected(),k=rows.indexOf(compare.b);if(k>=0){compare={b:a,read:readText(a)};seek(k)}else toast('Pinned step has left the live buffer')}
    else if(action==='endcompare')endCompare()
    else if(action==='jump')field.activate(i)
    else if(action==='bioplay'){if(sourceKind!=='file')pause();bioPlay=bioPlay?null:{t:0};renderSample()}
    else if(action==='bio')openBio(layer,type==='router'?field.tile.row0+Math.floor(i/field.width):i,true)
    else if(action==='follow-id'){const n=field.width,id=selected().routes[i%n]?.[Math.floor(i/n)];openBio(i%n,id,true)}
    else if(action==='routes'){
      const id=field.tile.row0+Math.floor(i/field.width)
      if(scopeStack.at(-1)?.type==='routes'){scopeBack();scopeState.i=id}
      else inspectPoint('routes',id,{},true)
    }
    else if(action==='example'){inspectPoint('example',0,{},true);Object.assign(scopeState,{x:[.4,-1.5,.25,.8],w:[1,.5,-1.5,.25]})}
    else if(['lower','raise','zero'].includes(action)){scopeState.w[i]=action==='zero'?0:scopeState.w[i]+(action==='raise'?.25:-.25);renderSample()}
    else if(action==='follow'){dismissScope();traceToken()}
    else if(action==='winner'||action==='layer'){
      const n=field.width
      dismissScope();setLayer(i%n)
      if(action==='winner')dive('expert',Math.floor(i/n))
      else changeView(1)
    }
    else if(action==='restore'){delete scopeState.trial;dirty()}
    else if(action==='head'){head=(head+1)%32;delete scopeState.trial;drillChoices();dirty()}
    else if(action==='parent'){scopeState.i=field.tree.parents[i];renderSample()}
    else if(action==='next'){const keys=[...field.found.keys()];scopeState.i=keys[(keys.indexOf(i)+1)%keys.length];renderSample()}
    else if(action==='expert'){const id=type==='bio'?scopeState.meta.e:i,n=route().indexOf(id);if(n>=0)dive('expert',n)}
    else if(action==='route')inspectPoint('journey',layer,{},true)
    else if(action==='scores')inspectPoint('routes',route()[scopeState.meta.family==='merge'?i:rank]??route()[0]??0,{},true)
    else if(action==='stateGrid'||action==='decay'||action==='writeGate'){
      const title=action==='decay'?'Decay α':action==='writeGate'?'Write gate β':'Recurrent state'
      if(type==='part')head=slice().head??0
      const section=scopeState.section??16,col=columnSection(scopeState.meta.title?.split(' ')[0])
      const n=statePlane().n,scale=n/32
      const cell=((col?16:section)*n+(col?section:16))*scale
      inspectPoint('surface',type==='surface'?i:cell,{title},true)
      if(type==='surface')scopeState.n=field.n
    }
    else if(action==='groups'||action==='targets'){
      const next=action==='groups'?'pages':'attention'
      if(scopeStack.at(-1)?.type===next)scopeBack()
      else inspectPoint(next,0,{},true)
    }
    else if(action==='bins')inspectPoint('residual',0,{},true)
    else if(action==='outputLens')inspectPoint('lens',source.layers.length-1,{returnLayer:layer},true)
    else if(action==='inside')dive('state')
    else if(action==='channel'){
      const j=field.tile?field.tile[type==='down'?'col0':'row0']+(type==='down'?i%field.width:Math.floor(i/field.width)):type==='down'?i%arch().M:Math.floor(i/arch().H)
      if(scopeStack.at(-1)?.type==='channels'){scopeBack();scopeState.i=j}
      else inspectPoint('channels',j,{},true)
    }else if(type==='input'&&['gate','up','router'].includes(action))followInput(action)
    else if(action==='router'&&type==='routes')inspectPoint('router',i*arch().H+(tileFor('router',undefined)?.col0??0),{},true)
    else inspectPoint(action,action==='down'?i:i*arch().H,{},true)
  }
}
