// Architecture views explain one operation in context. The sketch encodes structure only.
// Only the middle step may carry a measured scalar. No inferred tensors or synthetic coordinates.
function lessonField(meta){
  const t=meta.title,{Hn,K,kv}=arch(),s=slice(),q=isSparse(),deep=ds()
  const src=kv.filter(l=>l<=layer).at(-1),sourceName=src==null?'Local cache':'L'+pad(src+1)+' cache'
  const context='L'+pad(layer+1)+' · '+source.layers[layer]+'  /  Step '+selected().seq
  let scalar,origin='Architecture',actions=[],note='Schematic · activations unreported'
  const state=()=>actions.push(['stateGrid','State matrix'])
  const groups=()=>actions.push(['groups',s.pages?'Indexer scores':'Selection budget'])
  const attn=()=>{if(s.attn?.length)actions.push(['targets','Attention by position'])}
  const measured=(v,what)=>{
    if(Number.isFinite(v)){scalar=v;origin=provenance(true,what);note='Diagram · schematic'}
  }
  function parts(){
    if(meta.tier!==undefined){
      const {engram,E}=arch(),layers=ids=>ids.map(l=>'L'+pad(l+1)).join(' · ')
      note='Architecture · memory layout'
      if(meta.tier===0){
        for(const l of engram)actions.push(['engram'+l,'Lookup L'+pad(l+1)])
        return [['Recent tokens','2, 3 or 4 tokens','The tokens ending at the current input form short sequences. Each sequence selects a table row by its hash.'],
          ['Engram banks',layers(engram),'Two banks keep 188.8 GiB of precomputed vectors in host memory. Only the selected rows need to be read.'],
          ['Gated update','8 heads','The heads read the retrieved vectors. A gate controls how much of the result enters the residual.']]
      }
      if(meta.tier===1){
        actions.push(['scores','Router at L'+pad(layer+1)])
        note='Weight budget · residency unreported'
        return [['Checkpoint','475.24 GiB','The checkpoint includes the Engram tables as well as the neural weights. The two have different access patterns.'],
          ['Neural weights','≈286.4 GiB','This is the total weight size after excluding the host tables. It exceeds the 96 GiB on the recording GPU. The trace does not locate each expert in memory.'],
          ['Selected experts',K+' of '+E,'Each token uses a subset of routed experts and a shared path. The lit points show which experts ran at this layer.']]
      }
      for(const l of kv)actions.push(['kvSource'+l,'L'+pad(l+1)+' scores'])
      return [['Keys and values','Context so far','Attention matches a query to keys. Their associated values carry the content that can be read.'],
        ['Shared KV sources',layers(kv),'These four layers publish keys and values for reuse. A later reader can use the latest source instead of building the same cache again. Choose a source to see its recorded indexer slots.'],
        ['Context read','Window or indexer','A sliding window limits the read to recent positions. A sparse indexer can select groups from farther back. Stored keys and values are not in the recording.']]
    }
    if(deep&&/^Incoming stream/.test(t)){
      actions.push(['inside',q?'Sparse attention':'Sliding window'])
      return [['Residuals','4 × '+Hn,'Four streams carry the token’s state into the layer. Each has its own vector.'],
        [t,Hn+' channels','Attention reads a weighted sum of the streams. The incoming vectors and the weights for this sum are unreported.'],
        ['Attention write','4 streams','The attention update joins the mixed residuals. The resulting four vectors feed both the expert path and the feed-forward mixer.']]
    }
    if(/^Incoming stream/.test(t)){
      if(!s.mixer){
        actions.push(['qRead','Gated read · S'+t.slice(-1)])
        return [['Incoming streams','4 × '+Hn,'Four vectors carry the state of this token through the layer.'],
          [t,Hn+' channels','A separate scale for each stream controls how much of the '+(q?'attention':'recurrent')+' update is added. The scales are unreported.'],
          ['Gated mean',Hn+' channels','Normalize a copy of each updated vector, gate each channel and average the four contributions for the expert network.']]
      }
      actions.push(['mixer','Mixer row '+t.slice(-1)])
      return [['Residuals','4 × '+Hn,'The token starts with four streams. Each carries its own vector through the network.'],
        [t,Hn+' channels','This is one of the four paths through this layer. Its individual coordinates were not recorded.'],
        ['Mix','4 × 4','Mixing lets information cross paths while keeping four distinct destinations.']]
    }
    if(/^(Query|Key|Value|Gates) projection$/.test(t)){
      const heads=t==='Value projection'?q?2:32:q&&t==='Key projection'?2:16
      const dim=heads+' × '+(q?256:128)
      const source=['Layer input',Hn+' channels','Each projection reads the same token representation through a different set of learned weights.']
      if(q){groups();attn()}else state()
      const end=q?['Attention','16 query heads','Each group of eight queries shares one key and value head. The attention weights determine which values contribute.']:
        ['Updated state','32 value heads','Each value head maintains a fixed 128 × 128 state. Two value heads share a query and key head.']
      if(t==='Gates projection')return [source,['Gate projection','32 value heads','Decay scales the old state. The write gate controls how much of the prediction error to store.'],end]
      if(t==='Query projection')return [source,['Query',dim,q?'The query scores candidate keys to decide which values to read.':'Each query reads the updated state. A matrix-vector product returns a value for each of its two value heads.'],end]
      if(t==='Key projection')return [source,['Key',dim,q?'A key is the address that queries score. Its paired value supplies the content.':'The key retrieves a prediction and sets the direction of the correction written to memory.'],end]
      return [source,['Value',dim,q?'Values supply content. Attention scales these vectors and adds them for each query.':'Each value head supplies the target for a memory update. The prediction error determines the correction.'],end]
    }
    if(t==='Decay α'||t==='Write gate β'||t==='Readout'){
      const a=statePlane(),decay=t==='Decay α'
      state()
      const previous=['Previous state','128 × 128','Each memory cell links one key coordinate to one value coordinate. The head reuses this sheet at every step.']
      const updated=['Updated state','128 × 128','Memory combines the retained state with a key-directed correction. The trace cannot separate those terms without the original vectors.']
      if(t==='Readout')return [updated,['Query read','S × q','Each row of the updated state takes a dot product with the query. The query and individual readout values are unreported.'],['Head output','128 channels','One scalar per value coordinate passes on to the output path.']]
      const v=gate(decay?'alpha':'beta')
      if(Number.isFinite(v)&&!simulation())measured(v,'gate')
      else if(!a.measured){origin='Worked example';scalar=decay?a.decay:a.beta;note='Illustrative gate · V'+pad(head+1)}
      const label=(decay?'α':'β')+' · V'+pad(head+1)
      if(origin!=='Worked example')note='V head '+pad(head+1)+'  ·  '+(scalar==null?'Gate unreported':'One scalar for this head')
      return decay?[previous,[label,'α × S previous','Multiply the old state by α before writing. Near one keeps most of the old signal. Near zero lets it fade.'],updated]:
        [['Prediction error','v − prediction','The key reads a prediction from decayed memory. Subtract that prediction from the incoming value.'],[label,'β × error × keyᵀ','β scales the correction across the whole head. At zero the write adds nothing. At one it applies the full correction.'],updated]
    }
    if(t==='Sliding window'||t==='Window read'||t==='Value sum'&&deep&&!q){
      const capacity=['Sliding window','Up to 128 tokens','Only the most recent positions are eligible. The window length is a limit. This capture gives no per-position weights for this layer.']
      const query=['Window read','Query × keys','The query scores keys inside the window. Normalizing the scores gives each value a weight.']
      const result=['Value sum','Σ weight × value','Multiply each value vector by its attention weight and add the results. The output projection uses this combination.']
      return t==='Sliding window'?[[sourceName,'Keys and values','The cache stores addresses and content from the context.'],capacity,query]:
        t==='Window read'?[capacity,query,result]:[query,result,['Output projection',Hn+' channels','The projection returns the result to the model width.']]
    }
    if(/Indexer|indexer|Shared KV|Context groups/.test(t)){
      groups();attn()
      const context=deep?[src===layer?'KV source':sourceName,src===layer?'L'+pad(layer+1)+' writes':'Shared KV','Four source layers write caches. Other indexed layers reuse them. Eight layers run an indexer, including the four writers.']:
        ['Context groups','4 entries each','The indexer works on groups so it can narrow the context before the query heads read it.']
      const index=[deep?'Sparse indexer':'Lightning Indexer','Up to 512 groups','The indexer scores groups for selection. A slot records a score, without the original group ID. A score is separate from the attention weight.']
      const read=['Attention','Selected keys','The query scores eligible keys. Those weights scale the values that enter the sum.']
      return /Indexer|indexer/.test(t)?[context,index,read]:[['Context','Earlier positions','The model retains keys and values so later tokens can retrieve context.'],context,index]
    }
    if(/Query head|Grouped-query|Value sum|Attention read/.test(t)){
      groups();attn()
      const j=Number(t.match(/\d+$/)?.[0]),kvHead=j<=8?1:2
      const input=[deep?'Shared KV':'Grouped KV',deep?sourceName:'2 KV heads','The indexer limits the set of keys the attention heads can read.']
      const read=j?[t,'KV head '+kvHead,'Queries '+(kvHead===1?'1 through 8':'9 through 16')+' share these keys and values. This head computes its own weights. The trace does not resolve them by head.']:
        [deep?'Attention read':'Grouped queries',deep?'Selected keys':'16 Q · 2 KV',deep?'The query compares keys within the selected set. The recorded token weights average across heads.':'Eight query heads share each key and value head. Each query computes its own distribution over the selected context.']
      const result=['Value sum',deep?'Σ weight × value':'256 per head','Each head adds the values scaled by their attention weights. Individual value vectors are unreported.']
      return t==='Value sum'?[read,result,['Output projection',Hn+' channels','The projection recombines the head outputs at model width.']]:[input,read,result]
    }
    if(t==='Output projection'){
      if(q)attn()
      if(deep)actions.push(['hcPre','Read weights'])
      else actions.push(['inside',q?'Sparse attention':'Recurrent state'])
      return [['Head outputs',deep?'Attention':q?'16 × 256':'32 × 128','Each head returns a vector. The projection combines information across those outputs.'],[t,Hn+' channels','A learned map returns the combined result to the model width. Each output coordinate draws from multiple head features.'],['Residual update','4 streams','The projected update feeds the residual paths. This capture does not include the projection weights.']]
    }
    const expertSum=['Expert sum',K+' routed + 1 shared','The router scales the selected expert outputs. The shared path contributes alongside them.']
    if(t==='Router share'||t==='Shared gate'||t==='Shared path'){
      const shared=t!=='Router share'
      if(!shared)actions.push(['scores',deep?'Selection score':'Router logit'])
      actions.push(['down','Down projection'])
      if(t!=='Shared path')measured(weightOf(shared?SH():rank),'multiplier')
      else note='Always active · no route required'
      return [[shared?'Shared expert':expName(rank),Hn+' channels','The down projection maps the activated channels back to model width.'],
        [t,t==='Shared path'?'Always on':scalar==null?'Unreported':'× '+coefficient(scalar),shared?deep?'This branch runs on every token. It does not compete for the six routed places.':'A separate scalar gate scales the shared expert independently of the routed experts.':deep?'Selection uses biased scores. The model normalizes the six unbiased affinities and multiplies by 1.5 to scale the outputs.':'The selected weights are normalized across the winning experts. This share scales every coordinate of this expert’s output.'],expertSum]
    }
    if(t==='Residual merge'||t==='Expert sum'){
      actions.push(['scores','Router weights'])
      if(deep)actions.push(['hcPost','Write weights'])
      const merge=['Residual merge','4 × '+Hn,deep?'Each destination combines the carried residual with its update. These vectors are not stored individually.':'The same expert update is added to four residuals. Each stream has its own write scale. The recording omits those four scales.']
      return t==='Expert sum'?[['Expert outputs',Hn+' channels','Routed and shared experts each supply one output vector.'],expertSum,merge]:
        [expertSum,merge,['Residual streams','4 paths','The four updated vectors carry this token’s representation forward.']]
    }
    return [['Token',stepTitle(),'The selected step supplies the input.'],[t,'Unreported','This component has no recorded values for the selected step.'],['Layer',layerName(layer),'Only reported signals appear in the inspector.']]
  }
  const steps=parts(),sections=['Input','Operation','Result'].map((name,i)=>({name,title:steps[i][0]}))
  return {name:t,custom:true,sections,width:1,height:3,count:3,labels:['Stage'],profile:null,origin,steps,
    get:k=>k===1?scalar:undefined,draw:drawLesson,read(i,add){
      const [name,size,desc]=steps[i]
      txt('#context',context);txt('#quantity',i===1?t:name)
      this.desc=desc
      for(const a of actions)add(...a)
      return {value:i===1&&scalar!=null?coefficient(scalar):size,lines:[i===1?note:'Schematic · '+sections[i].name]}
    }}
}
function drawLesson(g,w,h,f){
  const gap=Math.min(h*.31,146),x=w*.5,hits=f.hits=[],compact=w<390||h<350
  const cw=Math.min(w-6,388),ch=gap*.71
  for(let i=0;i<3;i++){
    const y=h*.5+(i-1)*gap,on=scopeState.i===i,left=x-cw/2
    if(i){
      g.strokeStyle='#e4e0d87a';g.beginPath();g.moveTo(x,y-gap+ch/2);g.lineTo(x,y-ch/2-4)
      g.moveTo(x-4,y-ch/2-8);g.lineTo(x,y-ch/2-4);g.lineTo(x+4,y-ch/2-8);g.stroke()
    }
    g.fillStyle=on?'#f3f0ea14':'#f3f0ea08';roundRect(g,left,y-ch/2,cw,ch,14)
    const center=left+cw*.14,scale=Math.min(1,ch/72),col=on?attnLayer(layer)?PINK:GREEN:SOFT
    // Structure, not activation magnitudes. Input fan, operation and output fan.
    for(let j=-2;j<=2;j++){
      g.strokeStyle=col;g.fillStyle=col;g.lineWidth=1;g.globalAlpha=on?.95:.55
      const dx=18*scale,dy=6*j*scale
      if(i===1){g.beginPath();g.roundRect(center+dy-2*scale,y-dx,4*scale,2*dx,2);g.stroke()}
      else{g.beginPath();g.moveTo(center-dx,y+(i?0:dy));g.lineTo(center+dx,y+(i?dy:0));g.stroke()}
    }
    g.globalAlpha=1
    const font=compact?13:16
    ink(g,f.steps[i][0],left+cw*.27,y-3,{size:font,color:on?IVORY:BODY,weight:500,max:cw*.68})
    ink(g,i===1&&f.get(i)!=null?coefficient(f.get(i)):f.steps[i][1],left+cw*.27,y+font,{size:font-2,color:col,max:cw*.68})
    hits.push([left,y-ch/2,left+cw,y+ch/2,i])
  }
}

// Indexer slots have no position IDs. Token attention is its own distribution.
function distributionField(type){
  const att=type==='attention',r=selected(),t=att?beamTargets(layer):null
  const list=(att?t?.attn:r.probs)??[],count=Math.max(1,list.length)
  const weight=k=>att?list[k]?.w:list[k]?.p
  const label=k=>att?t.label(list[k].pos):list[k].text
  const name=att?'Attention by position':'Output token'
  return {custom:true,width:1,height:count,count,name,profile:null,labels:['Rank'],get:weight,label,list,draw:drawDistribution,
    origin:list.length?provenance(true,att?'attention':'probabilities'):'Unreported',
    read(i,add){
      txt('#context',(att?'L'+pad(layer+1)+'  /  ':'')+'Step '+r.seq+' · '+stepTitle())
      const entry=list[i],lines=[]
      if(att){
        this.desc='These are the strongest reported attention weights by token position. Each scales a value vector. A position can be visible to many heads.'+(ds()?' This capture averages across heads.':'')
        if(entry)lines.push('Position '+entry.pos+'  ·  '+t.where(entry.pos))
        add('groups','Indexer scores')
      }else{
        this.desc=writes()?'The head scores vocabulary tokens after reading “'+showText(readText(r))+'”. The selected step wrote “'+tokenLabel(r)+'”.':'This recording identifies the token at this step. The candidate distribution may be absent.'
        lines.push('Token ID  '+(r.id??'Unreported')+'  ·  '+(r.spec==='accepted'?'Draft accepted':r.spec==='target'?'Target verified':'Verdict unreported'))
        if(r.logitLens)add('outputLens','Logit lens')
        if(r.vector)add('bins','Final residual')
      }
      if(entry)lines.push('Reported mass  '+percent(list.reduce((sum,_,k)=>sum+weight(k),0)))
      else lines.push('No distribution recorded')
      return {value:entry?showText(label(i))+' · '+percent(weight(i)):att?'Unreported':tokenLabel(r),lines}
    }}
}
function drawDistribution(g,w,h,f){
  const hits=f.hits=[],list=f.list,sel=scopeState.i
  if(!list.length){ink(g,scopeState.type==='attention'?'No attention sample':tokenLabel(selected()),w/2,h/2,{align:'center',size:23,max:w});return}
  const step=Math.min(64,(h-32)/list.length),left=w*.36,max=Math.max(...list.map((_,k)=>f.get(k)),1e-9)
  const top=(h-step*list.length)/2
  ink(g,'TOP '+list.length,0,top-5,{color:SOFT})
  for(let k=0;k<list.length;k++){
    const y=top+(k+.5)*step,col=sel===k?IVORY:scopeState.type==='attention'?PINK:GREEN
    const tall=Math.min(20,.5*step)
    g.fillStyle=col;g.globalAlpha=k===sel?1:.6
    roundRect(g,left,y-tall/2,(w-left-68)*f.get(k)/max,tall,2);g.globalAlpha=1
    const size=Math.min(13,step*.77)
    tokenInk(g,f.label(k),0,y+size*.34,{max:left-8,size,color:sel===k?IVORY:SOFT})
    ink(g,percent(f.get(k)),w,y+size*.34,{align:'right',size,color:col})
    hits.push([0,y-step/2,w,y+step/2,k])
  }
}
