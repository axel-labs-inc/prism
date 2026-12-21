// Each instrument has one selectable axis. Structural paths stay separate
// from the measurements below them, including when a tap is missing.
function instrumentField(meta){
  const f={incoming:incomingField,merge:mergeField,heads:headField,window:windowField,output:outputField}[meta.family](meta.title)
  const s=slice(),hasGates=Number.isFinite(s.alpha)&&Number.isFinite(s.beta)
  const chart=!!(s.attn?.length&&['heads','incoming','output'].includes(meta.family)||meta.title==='Gates projection'&&hasGates)
  const origin=chart?provenance(true,hasGates?'gates':'attention')+' + diagram':'Architecture'
  return {custom:true,name:meta.title,width:1,height:f.count,profile:null,get:()=>undefined,origin,chart,...f}
}
function instrumentTitle(title){
  txt('#context','L'+pad(layer+1)+' · '+source.layers[layer]+'  /  Step '+selected().seq+' · '+showText(readText(selected())))
  txt('#quantity',title)
  scopeState.title=title
}

// A single pulse follows the chosen path. Changing the token never restarts it.
function pathTime(){
  const ss=scopeState
  if(reduced||capture)return 1
  if(ss.branch!==ss.i){ss.branch=ss.i;ss.depart=performance.now()}
  const t=Math.min(1,(performance.now()-ss.depart)/820)
  if(t<1&&!ss.pulseFrame)ss.pulseFrame=requestAnimationFrame(()=>{
    ss.pulseFrame=0
    if(scopeState===ss&&renderedScope===ss)renderGrid()
  })
  return t
}
function junction(g,x,y,r,color,sign){
  g.save()
  g.fillStyle=color;g.shadowBlur=r*2;g.shadowColor=color
  g.beginPath();g.arc(x,y,r,0,2*pi);g.fill()
  g.shadowBlur=0
  if(sign)ink(g,sign,x,y,{align:'center',base:'middle',weight:500,size:r*1.02,color:INK})
  g.restore()
}
// Cubic ribbon with a separate pick path. Width encodes a multiplier only on the merge.
function filament(g,x,y,u,v,color,alpha,width=1,t=1){
  const c=(x+u)/2,p=new Path2D()
  p.moveTo(x,y);p.bezierCurveTo(c,y,c,v,u,v)
  g.save();g.lineCap='round';g.strokeStyle=color
  g.globalAlpha=.09*alpha;g.lineWidth=width+6;g.stroke(p)
  g.globalAlpha=alpha;g.lineWidth=width;g.stroke(p);g.restore()
  if(t>0&&t<1){
    const a=1-t
    junction(g,x*a*a*a+3*a*t*c+u*t*t*t,y+(v-y)*t*t*(3-2*t),3*Math.sin(pi*t),IVORY)
  }
  return p
}
function flowPlot(g,w,h,f){
  f.hits=[];f.paths=[]
  const small=w<420||h<355
  const label=(text,x,y,color=SOFT,align='left',size=small?10:12,max=w)=>ink(g,text,x,y,{color,align,size,max,base:'middle'})
  const hit=(x,y,u,v,k)=>f.hits.push([x,y,u,v,k])
  return {small,label,hit,t:pathTime(),sel:scopeState.i}
}

// A measurement from the block that consumes the input. Never draw
// attention averaged over heads as the weights of the selected head.
function witness(g,w,y,h,label,hit){
  const s=slice(),t=beamTargets(layer)
  if(t?.attn.length){
    const n=t.attn.length,dx=w/n,peak=t.attn.reduce((a,b)=>a.w>=b.w?a:b)
    label('ATTENTION · HEAD MEAN',0,y+7,PINK)
    label(showText(t.label(peak.pos))+'  '+percent(peak.w),w,y+7,IVORY,'right',12,w*.46)
    for(const [i,a] of t.attn.entries()){
      hit(i*dx,y+20,(i+1)*dx,y+h,{attention:i})
      const b=(h-26)*a.w/t.max
      g.fillStyle=a===peak?IVORY:PINK;g.globalAlpha=.42+.56*a.w/t.max
      g.fillRect(i*dx,y+h-3-b,dx-2,b)
    }
    g.globalAlpha=1
  }else if(Number.isFinite(s.alpha)&&Number.isFinite(s.beta)){
    label('V'+pad((s.head??0)+1),0,y+8,GREEN,'left',10,w*.21)
    for(const [j,k] of ['alpha','beta'].entries()){
      const x=w*j/2,dx=w*.46/rows.length,v=s[k],col=j?IVORY:GREEN
      label((j?'β  ':'1−α  ')+(j?v:1-v).toFixed(4),x+w*.46,y+8,col,'right',w<400?10:13)
      for(let i=0;i<rows.length;i++){
        const a=rows[i].slices?.[layer]
        if((a?.head??0)!==(s.head??0)||!Number.isFinite(a?.[k]))continue
        hit(x+i*dx,y+18,x+(i+1)*dx,y+h,{step:rows[i]})
        const b=(h-27)*(j?a[k]:1-a[k])
        g.fillStyle=col;g.globalAlpha=rows[i]===selected()?1:.32
        g.fillRect(x+i*dx,y+h-b,Math.max(1,dx-1),b)
      }
      g.globalAlpha=1;g.fillStyle=col;g.fillRect(x+(at+.5)*dx,y+19,1,h-17)
    }
  }
}

function incomingField(){
  const deep=ds(),q=isSparse(),{Hn}=arch(),s=slice(),bank=arch().engram.includes(layer)
  return {count:4,labels:['Stream'],draw(g,w,h,f){
    const {small,label,hit,t,sel}=flowPlot(g,w,h,f),col=q?PINK:GREEN
    const {chart}=f
    const end=h*(chart?(bank?.66:.74):bank?.82:.95),gap=(end-32)/4,mid=16+end/2
    const a=w*.29,b=w*.54,c=w*(deep?.78:.85)
    label(deep?'RESIDUALS':'CHANNEL GATES',0,10)
    label(deep?'WEIGHTED SUM':'GATED MEAN',b,10,col,'center')
    label(deep?'ATTENTION':'PROJECTIONS',w,10,SOFT,'right')
    for(let k=0;k<4;k++){
      const y=32+(k+.5)*gap,on=k===sel,color=on?GREEN:BODY
      label('S'+(k+1),0,y,on?GREEN:SOFT,'left',small?13:17)
      const len=Math.min(20,gap*.24)
      if(bank){
        const key=w*.155
        // The lookup supplies a common value. The gate is separate per stream.
        filament(g,key,end+6,a,y,IVORY,on?.8:.25,1.2)
        filament(g,26,y,a,y,color,on?1:.5,1.4)
      }
      for(let j=-5;j<=5;j++){
        const x=a*(.65+j*.055)
        g.fillStyle=color;g.globalAlpha=on?.88:.31
        if(!bank)roundRect(g,x,y-len,(small?2:3),2*len,1)
        g.globalAlpha=1
        filament(g,a,y+j*len/5,b,mid+j*.52,color,on?.6:.17,.8,on&&!j?t*1.75:1)
      }
      hit(0,y-gap*.47,a+5,y+gap*.47,k)
      f.paths.push([filament(g,a,y,b,mid,color,on?1:.24,1),k])
      if(bank)junction(g,a,y,small?8:12,on?GREEN:IVORY,'+')
    }
    if(bank){
      const x=w*.155
      junction(g,x,end+6,small?9:13,IVORY,'v')
      label('Engram · shared value',x+18,end+6,IVORY,'left',small?10:12,w-x-18)
      hit(0,end-6,w*.5,end+18,{action:'engram'+layer})
    }
    const ports=deep?[q?'Index':'Window']:q?['Q','K','V']:['Q','K','V','Gates']
    for(const [j,name] of ports.entries()){
      const y=32+(j+.5)*(end-32)/ports.length
      for(let k=-3;k<=3;k++)filament(g,b,mid,c,y+k*2.7,col,k?.36:.98,1,k?1:(t-.55)/.45)
      junction(g,c,y,2.5,col)
      label(name,w,y,col,'right',small?11:14,w-c-4)
      hit(c-22,y-gap*.45,w,y+gap*.45,{action:deep?'inside':'port'+j})
    }
    junction(g,b,mid,small?15:21,IVORY,deep?'Σ':'Σ/4')
    label(Hn,b,mid+(small?29:41),IVORY,'center')
    if(chart)witness(g,w,h*.8,h*.19,label,hit)
    else label('S'+(sel+1)+'   ·   '+Hn+' channels   ·   '+showText(readText(selected())),w/2,h-7,IVORY,'center')
  },read(i,add){
    instrumentTitle('Incoming stream '+(i+1))
    const block=q?'attention':deep?'window attention':'the recurrent block'
    this.desc=deep?(bank?'This stream first adds its gated Engram update. ':'')+'A weighted sum of the four streams feeds '+block+'. The input vectors and their read weights are unreported.':
      'Each stream keeps its own residual. The model normalizes a copy, gates each channel and averages the four copies. Every projection reads that same vector.'
    if(bank)add('engram'+layer,'Engram lookup')
    if(!deep)for(const [j,name] of (q?['Query','Key','Value']:['Query','Key','Value','Gates']).entries())add('port'+j,name)
    if(deep)add('inside',q?'Sparse attention':'Sliding window')
    add(deep?'hcPre':'qRead','After '+(deep||q?'attention':'recurrence')+' · S'+(i+1))
    return {value:'4 × '+Hn,lines:[bank?'Stream gates unreported':deep?'One input to '+block:'Channel gates unreported',s.attn?.length?'Chart · attention averaged across heads':deep?'Read '+showText(readText(selected())):'One vector feeds all four projections']}
  }}
}

function mergeField(title){
  const {K,Hn,deep}=arch(),s=slice(),output=title==='Residual merge',ids=route()
  const owner=i=>i===K?'Shared':ids[i]==null?'Slot '+(i+1):'E'+pad(ids[i],3)
  const value=i=>i===K?deep?'×1':Number.isFinite(s.sharedGate)?'×'+s.sharedGate.toFixed(3):'—':weightLabel(weightOf(i))
  return {count:K+1,labels:['Path'],pathsMenu:true,origin:ids.length?provenance(true,'routes')+' + diagram':'Architecture',get:weightOf,
    draw(g,w,h,f){
      const {small,label,hit,sel,t}=flowPlot(g,w,h,f),mid=h*.5
      const gap=(h-66)/(K+1.95),x=small?112:162,c=w*.614
      label(deep?'ROUTE GAINS':'ROUTE SHARES',0,10,GREEN)
      label('EXPERT SUM',c,10,IVORY,'center')
      label(output?'RESIDUALS':'UPDATE',w,10,SOFT,'right')
      for(let j=0;j<=K;j++){
        const y=31+gap*(j+.5+(j===K?.95:0)),v=weightOf(j),on=j===sel,col=j===K?IVORY:GREEN
        if(j===K&&!small)label(deep?'ALWAYS ON':'SHARED GATE',2,y-gap*.77,SOFT,'left',10)
        if(on){g.fillStyle='#f3f0ea12';roundRect(g,-4,y-gap*.43,x+5,gap*.86,7)}
        label(j===K&&small&&!deep?'Shared gate':owner(j),2,y-3,on?IVORY:SOFT,'left',small?10:14,x*.61)
        label(value(j),x-4,y-3,col,'right',small?10:14,x*.55)
        const b=Math.min(1,v??0),baseline=y+Math.min(10,gap*.33)
        g.fillStyle='#f3f0ea1c';g.fillRect(3,baseline,x-9,2)
        if(b){g.fillStyle=col;g.fillRect(3,baseline,b*(x-9),2)}
        const gain=Math.sqrt(Math.max(0,v??0))
        const p=filament(g,x+7,y,c,mid,col,v==null?.22:.4+gain*.55,.7+gain*6,on&&v?t*1.72:1)
        f.paths.push([p,j])
        hit(0,y-gap*.47,x+12,y+gap*.47,j)
        if(j===K&&!deep)junction(g,x+10,y,small?7:10,IVORY,'×')
        else if(on)junction(g,x+7,y,3,IVORY)
      }
      if(output){
        for(let j=0;j<4;j++){
          const y=32+(h-64)*(j+.5)/4,u=w-(small?31:52),v=deep?s.hcPost?.[j]:null
          filament(g,c,mid,u,y,GREEN,.84,Number.isFinite(v)?1+3*v:1.5,(t-.55)/.45)
          filament(g,u,y-22,u,y,IVORY,.67)
          junction(g,u,y,small?8:11,IVORY,'+')
          label('S'+(j+1),w,y,IVORY,'right',small?10:13)
          if(Number.isFinite(v))label('×'+v.toPrecision(3),w,y+19,SOFT,'right',10)
        }
      }else{
        for(let k=-12;k<=12;k++)filament(g,c,mid,w-9,mid+k*Math.min(5,h*.012),IVORY,k?.44:1,1,!k?(t-.55)/.45:1)
      }
      if(!output&&sel===K&&!deep&&Number.isFinite(s.sharedGate)){
        const a=c-w*.04,y=h*.86,dx=(w-a)/rows.length
        label('GATE BY STEP',a,y-h*.16,SOFT,'left',10)
        g.fillStyle=SOFT;g.fillRect(a,y,w-a,.6)
        for(const [i,r] of rows.entries()){
          const v=r.slices?.[layer]?.sharedGate
          if(!Number.isFinite(v))continue
          g.fillStyle=i===at?IVORY:'#73716a'
          g.fillRect(a+i*dx,y-v*h*.13,Math.max(1,dx-1),v*h*.13)
          hit(a+i*dx,y-h*.12,a+(i+1)*dx,y+2,{step:r})
        }
      }
      junction(g,c,mid,small?13:20,IVORY,'Σ')
      label(output?(deep?'Mixed residual + scaled update':'Write scales unreported'):'One update · '+Hn+' channels',w,h-8,SOFT,'right')
    },read(i,add){
      const shared=i===K
      instrumentTitle(title==='Shared gate'||title==='Shared path'?shared?title:'Expert sum':title)
      this.desc=shared?(deep?'The shared expert runs on every token. Its output joins the six weighted outputs directly.':'A separate gate scales the shared output. Its value is independent of the eight route shares.'):(deep?'The router scales each winning expert with its unbiased affinity. The six gains sum to about 1.5.':'The eight route shares divide the routed update. Each share scales an entire expert vector.')
      this.desc+=output?' Each residual adds its own scaled copy of the combined update.':' Adding the routed and shared vectors gives one update.'
      if(!shared)add('scores','Router · '+owner(i))
      add('pathExpert',shared?'Shared expert':'Inspect '+owner(i),!shared&&ids[i]==null?'No route on this step':'')
      if(deep)add('hcPost','Write scales')
      const weights=selected().weights?.[layer]
      return {value:owner(i)+'  '+value(i),lines:[weights?'Routed sum  '+weights.reduce((a,b)=>a+b,0).toFixed(4):'Weights unreported',deep?'Shared path  ×1':shared?'Separate from the eight shares':'Shared gate  '+coefficient(s.sharedGate),output?'4 residuals  ·  '+Hn+' channels each':'Output vectors unreported']}
    }}
}

// Grouping is structural. Qwen's GDN recording contains a state and a
// pair of scalars for one value head. QSA supplies a mean across heads.
function headField(title){
  const q=isSparse(),s=slice(),op=title.split(' ')[0],group=title.startsWith('Query head')
  const kv=q&&/^(Key|Value) projection$/.test(title),out=op==='Output',queries=q&&!kv&&!out
  const count=q?kv?2:16:['Key','Query'].includes(op)?16:32
  const n=kv?op[0]:q?'Q':['Key','Query'].includes(op)?op[0]:'V'
  const captured=s.head??0,measuredGates=Number.isFinite(s.alpha)&&Number.isFinite(s.beta)
  const explain=q?{
    Query:'A query scores the keys in its group. Eight queries use the same keys and values, but each computes its own attention weights.',
    Key:'One key gives eight queries an address to score. The matching value supplies the content.',
    Value:'Each query weights these shared values differently, then adds them to make a 256-channel result.',
    Output:'The projection combines the 16 head outputs into a single update for the four residual streams.'
  }:{
    Query:'The query reads two updated memories. Each memory returns 128 values, one per row of its state matrix.',
    Key:'The key retrieves a prediction from each of two memories. It also sets the direction for writing the prediction error back.',
    Value:'Subtract the memory’s prediction from the new value. The write gate controls how much of this error goes into memory.',
    Gates:'Decay scales the previous memory. The write gate scales the correction. The bars show the fraction forgotten (1−α) and the write gate (β).',
    Output:'The projection combines 32 gated readouts of 128 channels into one update for the four residual streams.'
  }
  const blocks=!q&&!out&&op!=='Gates'?memoryBlocks():null
  const observed=i=>q||out||(!blocks&&op!=='Gates')||i===(count===16?captured>>1:captured)
  const evidence=blocks?{origin:provenance(true,'state')+' + diagram'}:{}
  return {count,labels:[n+' head'],recordedIndex:count===16?captured>>1:captured,...evidence,draw(g,w,h,f){
    const {small,label,hit,t,sel}=flowPlot(g,w,h,f)
    const {chart}=f
    const tall=h*(blocks?.64:chart?.74:.91)-32,mid=32+tall/2,color=q?PINK:GREEN
    const x=w*(out?.23:.41),u=w*(out?.7:.745),dx=small?12:22
    const gates=op==='Gates'
    const spread=small?12:24
    const rightCount=out?1:queries?2:kv?16:32
    const start=gates?'32 GATE PAIRS':n+pad(sel+1)+' / '+count+' HEADS'
    const end=gates?'α      β':out?arch().Hn+' CHANNELS':queries?'2 KV GROUPS':kv?(op==='Value'?'16 SUMS':'16 QUERIES'):op==='Query'?'32 READOUTS':'32 MEMORIES'
    label(start,x,9,IVORY,'center');label(end,w,9,color,'right')
    if(!out){
      label('INPUT',0,9)
      for(let k=-7;k<=7;k++){
        g.fillStyle=BODY;g.globalAlpha=.38+.5*(1-Math.abs(k)/8)
        g.fillRect(2,mid+k*spread*.35,spread*.7,spread*.22)
      }
      g.globalAlpha=1
    }
    const Y=(j,N)=>32+tall*(j+.5)/N
    const port=(a,y,len,on,col)=>{
      const ht=Math.min(small?13:21,.71*len)
      g.save()
      g.translate(a,y)
      g.fillStyle=col;g.globalAlpha=on?1:.21
      roundRect(g,-dx,-ht/2,dx*2,ht,Math.min(3,ht*.28))
      g.fillStyle=INK;g.globalAlpha=.73
      for(let j=1;j<8;j++)g.fillRect(-dx+j*dx/4,-ht*.31,1,ht*.62)
      g.restore()
    }
    // Queries and KV are projected independently. The lines on the right
    // describe sharing, never a projection of the queries from a KV head.
    const source=j=>out||queries?j:kv?j>>3:count===16?j>>1:j
    const target=j=>out?0:queries?j>>3:j
    const links=out||queries?count:rightCount
    for(let j=0;j<links;j++){
      const k=source(j),on=k===sel,a=Y(k,count),b=Y(target(j),rightCount)
      const path=filament(g,x+dx,a,u-dx-5,b,on?color:SOFT,on?1:.34,on?2:.8,on?(out?t:(t-.4)/.6):1)
      if(on)junction(g,u-dx-5,b,2.4,color)
      f.paths.push([path,k])
    }
    for(let k=0;k<count;k++){
      const y=Y(k,count),on=sel===k,half=tall/count/2
      if(!out)filament(g,spread,mid,x-dx,y,color,on?.96:.22,on?1.7:.8,on?t/.42:1)
      port(x,y,half*2,on,color)
      if(out&&(on||half>=8||k%4===0&&Math.abs(k-sel)*half>7))
        label(n+pad(k+1),x-dx-10,y,on?IVORY:SOFT,'right',small?10:12)
      hit(0,y-half,x+dx,y+half,k)
    }
    if(out){
      port(u,mid,40,true,IVORY)
      for(let k=-9;k<=9;k++)filament(g,u+dx,mid,w-4,mid+k*tall/26,IVORY,.56)
    }else for(let j=0;j<rightCount;j++){
      const y=Y(j,rightCount),k=queries?j*8:source(j),half=tall/rightCount/2
      const on=queries?j===sel>>3:k===sel
      if(gates){
        const a=w-(small?45:52),b=w-10
        filament(g,u-dx-5,y,a,y-half*.4,GREEN,on?.96:.24,1.1)
        filament(g,u-dx-5,y,b,y+half*.4,IVORY,on?.96:.24,1.1)
        for(const [xx,yy,col] of [[a,y-half*.4,GREEN],[b,y+half*.4,IVORY]]){
          g.fillStyle=on?col:'#625f58';g.fillRect(xx-3,yy-1.5,6,3)
          if(on)junction(g,xx,yy,small?7:9,col,xx===a?'α':'β')
        }
        hit(u-dx-7,y-half,w,y+half,k)
        continue
      }
      if(queries)port(u,y,half*2,on,color)
      else{
        g.fillStyle=on?color:'#484740'
        roundRect(g,u-dx-5,y-half*.59,dx*2+4,half*1.18,1.2)
      }
      const pair=on&&!q&&count===16,active=kv?8*sel:count===16?2*sel:sel
      if(pair?j%2===0:on||(half>=7||j%4===0)&&(q||Math.abs(j-active-(count===16?.5:0))*half>9)){
        const cap=(queries?'KV':kv?'Q':'V')+pad(j+1)+(pair?'–'+pad(j+2):'')
        label(cap,w,y+(pair?half:0),on?color:SOFT,'right',small?10:12,w-u-dx-2)
      }
      hit(u-dx-7,y-half,w,y+half,queries&&on?sel:k)
    }
    if(!observed(sel)&&(blocks||chart)){
      const id='V'+pad(captured+1),x=w*.5
      label('No recording for '+n+pad(sel+1),x,h*.82,SOFT,'center',12)
      label(id+' recorded  ·  '+n+pad(f.recordedIndex+1),x,h*.93,SOFT,'center',11)
    }else if(blocks)memorySection(g,w,h,op,blocks,label,hit)
    else if(chart)witness(g,w,h*.8,h*.19,label,hit)
    else label('Head layout · activations unreported',w/2,h-6,SOFT,'center')
  },read(i,add){
    instrumentTitle(group?'Query head '+(i+1):title)
    if(!q)scopeOrigin(observed(i)||!blocks&&!measuredGates?this.origin:'Architecture')
    this.desc=title==='Value sum'?'Each query adds the value vectors from its KV group, weighting each by its own attention score.':explain[op]??explain.Query
    let value=n+pad(i+1)+'  ·  '+(q?256:128)+' channels',lines=[]
    if(q){
      const link=kv?'Queries '+(8*i+1)+'–'+(8*i+8):'KV head '+(1+(i>>3))
      if(group)value=link
      lines.push((group?'Q'+pad(i+1)+'  ·  256 channels':link),s.attn?.length?'Attention averaged across heads':'Attention weights unreported')
      if(s.attn?.length)add('targets','Attention by position')
      add('groups','Indexer slots')
    }else{
      const pair=count===16?'V'+pad(i*2+1)+' + V'+pad(i*2+2):'Q'+pad((i>>1)+1)+' + K'+pad((i>>1)+1)
      lines.push(pair+'  ·  '+(out?'Output width '+arch().Hn:'128 × 128 per memory'))
      if(op==='Gates')value='V'+pad(i+1)+'  ·  α and β'
      const id='V'+pad(captured+1),measured=measuredGates
      if(!observed(i)&&(measured||blocks)){
        lines.push('No capture for this selection')
        add('recordedHead','Show '+n+pad(this.recordedIndex+1))
        return {value,lines}
      }
      if(blocks){
        const mode=op==='Query'?'State after write':!blocks.kept?'First captured state':op==='Key'?'Previous state × α':'State − previous state × α'
        lines.push(id+' only  ·  '+mode,op+' vector unreported')
        if(op==='Value'&&Number.isFinite(blocks.rounding))lines.push('Gray within Q8 rounding  ±'+blocks.rounding.toPrecision(3))
      }else if(measured)lines.push(id+' only  ·  α '+signed(s.alpha)+'  ·  β '+signed(s.beta))
      else lines.push('Gate values unreported')
      add('stateGrid',s.surface||s.surface32?id+' state':'Example state')
      if(measured){add('decay',id+' decay');add('writeGate',id+' write')}
    }
    return {value,lines}
  }}
}

// Show the memory on the axis the projection uses. A section through the
// matrix is observable even when the input vector itself was never stored.
// The recorded layout is [value, key]. One column spans all values.
const columnSection=op=>op==='Key'||op==='Value'
function memorySection(g,w,h,op,blocks,label,hit){
  const col=columnSection(op),id='V'+pad((slice().head??0)+1)
  const grid=(op==='Key'?blocks.kept:op==='Value'?blocks.change:null)??blocks.now
  const y=h*.72,size=Math.min(h-y,w*.28),dx=size/32,a=size+18
  // Start on the column with the most visible change, once. Never chase
  // a new maximum while the visitor watches or selects another column.
  if(op==='Value'&&blocks.change&&scopeState.section==null){
    const energy=new Float64Array(32)
    for(let k=0;k<grid.length;k++)energy[k%32]+=grid[k]**2
    if(energy.some(Boolean))scopeState.section=energy.indexOf(Math.max(...energy))
  }
  const limit=op==='Value'?blocks.rounding:undefined
  const peak=Math.max(1e-9,limit||0,...grid.map(Math.abs)),section=scopeState.section??16
  for(let i=0;i<1024;i++){
    const v=grid[i]
    const quiet=Math.abs(v)<=limit
    g.fillStyle=quiet?IVORY:v<0?PINK:GREEN
    g.globalAlpha=quiet?.1+.16*Math.abs(v)/peak:.09+.91*Math.sqrt(Math.abs(v)/peak)
    g.fillRect((i%32)*dx,y+(i>>5)*dx,dx,dx)
  }
  g.globalAlpha=1;g.fillStyle=IVORY
  g.fillRect(col?section*dx:0,y+(col?0:section*dx),col?dx:size,col?size:dx)
  const mode=!blocks.kept?'STATE':op==='Key'?'RETAINED':op==='Value'?(blocks.allWithin?'WITHIN Q8':'EST. CHANGE'):'AFTER WRITE'
  label(id+' · '+mode,a,y+6,IVORY,'left',10)
  label((col?'COL ':'ROW ')+section,w,y+6,SOFT,'right',10)
  const step=(w-a)/32,mid=y+size*.56
  for(let j=0;j<32;j++){
    const x=j*dx,v=grid[col?j*32+section:section*32+j],b=v/peak*(size-21)*.5
    g.fillStyle=Math.abs(v)<=limit?SOFT:b<0?PINK:GREEN;g.fillRect(a+step*j,mid,step-1,-b)
    hit(col?x:0,y+(col?0:x),col?x+dx:size,y+(col?size:x+dx),{section:j})
  }
  g.fillStyle=SOFT;g.fillRect(a,mid,w-a,.6)
  hit(a,y,w,y+size,{action:'stateGrid'})
}

// The same coordinate in both panels uses one scale. The row profile
// compares prior height (outline) with the retained height (fill).
function drawRetention(g,w,h,f){
  const {small,label,hit,sel,t}=flowPlot(g,w,h,f),{prior,kept}=f.blocks
  const row=sel>>5,col=sel%32,gap=small?32:64
  const size=Math.min((w-gap)/2,h*.62),dx=size/32,base=(w-size*2-gap)/2
  const peak=Math.max(1e-9,...prior.map(Math.abs)),top=(h*.68-size)/2+10
  const right=base+size+gap
  for(const [grid,x,title] of [[prior,base,'PRIOR'],[kept,right,'RETAINED']]){
    label(title,x,top-13)
    for(let i=0;i<1024;i++){
      const v=grid[i],a=x+i%32*dx,b=top+(i>>5)*dx
      g.fillStyle=v<0?PINK:GREEN
      g.globalAlpha=.08+.92*Math.sqrt(Math.abs(v)/peak)
      g.fillRect(a,b,dx*.92,dx*.92)
    }
    g.globalAlpha=1
    g.strokeStyle=IVORY
    g.strokeRect(x+col*dx-1,top+row*dx-1,dx+2,dx+2)
    hit(x,top,x+size,top+size,{plane:true,x,top,dx})
  }
  const y=top+(row+.5)*dx
  filament(g,right-gap+2,y,right-2,y,GREEN,.8,1.3,t)
  label('× α',w/2,y-12,GREEN,'center')
  const a=h*.74,mid=(a+h)/2+6,step=(w-2*base)/32
  const rowPeak=Math.max(1e-9,...prior.slice(row*32,row*32+32).map(Math.abs))
  label('ROW '+row+'  /  COL '+col,base,a)
  label('α '+signed(gate('alpha')),w-base,a,GREEN,'right')
  for(let i=0;i<32;i++){
    const x=base+step*i,k=row*32+i,v=prior[k],scale=(h-mid-3)/rowPeak
    g.fillStyle=v<0?PINK:GREEN
    g.globalAlpha=i===col?1:.66
    g.fillRect(x,mid,step-2,-kept[k]*scale)
    g.strokeStyle=i===col?IVORY:SOFT
    g.strokeRect(x+.5,mid,step-3,-v*scale)
    hit(x,a+10,x+step,h,k)
  }
  g.globalAlpha=1;g.fillStyle=SOFT;g.fillRect(base,mid,w-2*base,.7)
}

// Adjacent captures share a 4 × 4 grid. Keep the underlying state for
// selection and history, even when plotting a derived quantity.
function focusMemory(f,title){
  f.focus=f.name=title
  f.title='V'+pad(head+1)+' · '+(f.block?'4 × 4 means':'128 × 128 state')
  if(f.measured)f.blocks=memoryBlocks()
  const key=title==='Decay α'?'alpha':title==='Write gate β'?'beta':null
  f.desc=key==='alpha'?'Multiply the previous state by α before writing. A value near one keeps most of the old memory.':
    key?'The key reads a prediction from decayed memory. β scales the error between that prediction and the incoming value before the write.':
    'Each row of the updated memory takes a dot product with the query. The 128 results form the readout. Query values are unreported.'
  if(f.measured){
    if(key&&f.blocks?.prior){
      if(key==='alpha'){
        f.custom=true;f.draw=drawRetention
        f.origin=provenance(true,'state')+' · calculated'
        f.desc+=' Compare the same block before and after decay. The outline marks its previous size.'
      }else{
        f.change=f.blocks.change
        f.origin=provenance(true,'state')+' · estimate'
        f.title='V'+pad(head+1)+' · Estimated write'
        f.desc+=' Subtract retained memory from the new state to estimate the write.'
        if(Number.isFinite(f.blocks.rounding))f.desc+=f.blocks.allWithin?' Every change fits within Q8 rounding error.':' Gray cells could be explained by rounding alone.'
      }
    }else if(key)f.desc+=' No prior sample here. The grid shows the state after the write.'
    else{
      f.readout=true
      f.title='V'+pad(head+1)+' · After write'
      f.desc+=f.block?' The band spans four output rows.':' The band marks one output row.'
    }
    if(key)f.profile=(p,w,h)=>{
      const peak=key==='alpha'?Math.max(.01,...rows.map(r=>{
        const a=r.slices?.[layer]
        return (a?.head??0)===head&&Number.isFinite(a?.alpha)?1-a.alpha:0
      })):1
      if(key==='alpha')ink(p,'MAX '+peak.toPrecision(3),w,10,{color:SOFT,size:10,align:'right'})
      ink(p,(key==='alpha'?'1−α · FORGOTTEN':'β · WRITE')+'   /   V'+pad(head+1)+' ACROSS STEPS',0,10,{color:SOFT,size:10})
      for(const [j,r] of rows.entries()){
        const a=r.slices?.[layer],v=a?.[key]
        if(!Number.isFinite(v)||(a.head??0)!==head)continue
        const b=(key==='alpha'?1-v:v)*(h-15)/peak,dx=w/rows.length
        p.fillStyle=selected()===r?IVORY:GREEN;p.globalAlpha=r===selected()?1:.53
        p.fillRect(j*dx,h-b,Math.max(1,dx-1),b)
      }
      p.globalAlpha=1
    }
  }
}

// DeepSeek 1214 wo_a projects each group separately. wo_b combines
// those outputs. Position weights are context, never projection values.
function outputField(){
  return {count:8,labels:['Group'],draw(g,w,h,f){
    const {small,label,hit,sel,t}=flowPlot(g,w,h,f)
    const gap=(h*(f.chart?.73:.92)-27)/8,x=w*.45,u=w*.78,mid=27+gap*4
    label('64 HEADS',0,9);label('8 GROUPS',x,9,IVORY,'center');label('OUTPUT',w,9,GREEN,'right')
    for(let i=0;i<8;i++){
      const on=sel===i,y=27+gap*(i+.5),col=on?GREEN:SOFT
      for(let j=0;j<8;j++){
        const a=y+(j-3.5)*gap*.103
        g.fillStyle=on?GREEN:'#58574e'
        g.fillRect(1,a,w*.05,Math.max(1,gap*.055))
        filament(g,w*.05,a,x-16,y+(j-3.5)*gap*.036,col,on?.9:.25,.9,on&&j===3?t*2:1)
      }
      g.fillStyle=on?GREEN:'#353631'
      roundRect(g,x-16,y-gap*.33,32,gap*.66,3)
      label(pad(i+1),x,y,on?INK:BODY,'center',small?10:12)
      const path=filament(g,x+16,y,u,mid,col,on?1:.33,on?2:1,on?t*2-1:1)
      f.paths.push([path,i])
      hit(0,y-gap*.5,x+16,y+gap*.5,i)
    }
    for(let k=-13;k<=13;k++)filament(g,u,mid,w-5,mid+k*gap*.16,GREEN,.72)
    junction(g,u,mid,small?10:15,IVORY,'Σ')
    label(arch().Hn,w,mid+2.7*gap,GREEN,'right',small?11:15)
    if(f.chart)witness(g,w,h*.8,h*.19,label,hit)
    else label('Projection values unreported',0,h-8)
  },read(i,add){
    instrumentTitle('Output projection')
    this.desc='Eight heads contribute 512 channels each. A separate projection compresses each group to 1,024 channels. A second projection combines all eight groups into one update.'
    if(this.chart)add('targets','Attention by position')
    else add('inside',isSparse()?'Sparse attention':'Sliding window')
    return {value:'Heads '+(i*8+1)+'–'+(i*8+8),lines:['Group '+(i+1)+'  ·  4,096 to 1,024','8,192 to '+arch().Hn+'  ·  Values unreported']}
  }}
}

// Depth 1 is the token being read. Empty capacity never stands in for
// measured attention, and a change of step moves the window with the input.
function windowField(title){
  const last=posOf(selected(),at)-(writes()?1:0),count=Math.max(1,Math.min(128,last+1)),P=promptLen()
  const text=p=>p<P?source.promptTokens?.[p]:rows[p-P]?.text
  const cache=arch().kv.filter(k=>k<=layer).at(-1)
  const sum=title==='Value sum',window=title==='Sliding window'
  return {count,labels:['Depth'],draw(g,w,h,f){
    const {small,label,hit,t,sel}=flowPlot(g,w,h,f),span=(w-2)/16,dy=(h*.6-28)/8
    label('WINDOW · 128',0,9);label(count+' ELIGIBLE',w,9,GREEN,'right')
    for(let i=0;i<128;i++){
      const k=127-i,x=1+(k%16)*span,y=29+(k>>4)*dy
      g.fillStyle=i===sel?IVORY:i<count?'#58784a':'#242421'
      roundRect(g,x,y,span-3,dy-3,Math.min(4,dy*.18))
      if(i<count){
        hit(x,y,x+span,y+dy,i)
        if(i===sel||!small&&dy>20)label(last-i,x+(span-3)/2,y+(dy-3)/2,i===sel?INK:IVORY,'center',10)
      }
    }
    const mid=h*.84,u=w*.72,port=w*.32
    const k=127-sel,px=(.5+k%16)*span,py=29+(1+(k>>4))*dy-3
    const token=showText(text(last-sel)??'—')
    if(window){
      // Magnify the actual neighborhood, keeping the input at the right edge.
      const n=Math.min(count,small?3:5),start=cap(sel-(n>>1),0,count-n),dx=w/n
      filament(g,px,py,(n-.5-sel+start)*dx,mid-16,IVORY,.8,1.4,t)
      for(let j=0;j<n;j++){
        const i=start+n-1-j
        g.fillStyle=i===sel?'#9ed57530':'#f4f5f010'
        roundRect(g,j*dx,mid-16,dx-3,32,5)
        label(showText(text(last-i)??'—'),dx*(j+.5),mid,i===sel?GREEN:BODY,'center',small?11:13,dx-9)
        hit(j*dx,mid-18,(j+1)*dx,mid+18,i)
      }
    }else if(sum){
      for(let j=0;j<16&&j<count;j++){
        const x=(15.5-j)*span
        filament(g,x,h*.6,x,h*.69,GREEN,.52)
        filament(g,x,h*.69,u,mid,GREEN,.27)
      }
      filament(g,px,py,px,h*.69,IVORY,.86,1.4,t*2)
      filament(g,px,h*.69,u,mid,IVORY,.86,1.4,t*2-1)
      junction(g,px,h*.69,small?7:10,IVORY,'×')
      junction(g,u,mid,small?10:16,GREEN,'Σ')
      label(token,0,mid,GREEN,'left',small?13:16,w*.32)
      label('Sum',w,mid,BODY,'right')
    }else{
      filament(g,px,py,port,mid,IVORY,1,1.6,t)
      junction(g,port,mid,small?10:16,IVORY,'K')
      label(token,0,mid,GREEN,'left',small?13:16,w*.26)
      filament(g,port+9,mid,u-9,mid,IVORY,.8)
      junction(g,(port+u)/2,mid,small?8:11,IVORY,'·')
      junction(g,u,mid,small?10:16,GREEN,'Q')
      label('Query',w,mid,BODY,'right')
    }
    label('Position '+(last-sel),0,h-7)
    label('Weights unreported',w,h-7,SOFT,'right')
  },read(i,add){
    instrumentTitle(title)
    this.desc=title==='Sliding window'?'Only the most recent 128 positions can take part. '+(i?'The selected token is '+i+(i===1?' place':' places')+' behind the input.':'The window ends at the current input.'):title==='Window read'?'The query scores the key at each eligible position. A softmax converts those scores to weights.':sum?'Each attention weight scales its value vector. The weighted values add up, then the output projection maps the result to '+arch().Hn+' channels.':''
    add('windowNext',window?'Window read':sum?'Output projection':'Value sum')
    if(cache!=null)add('windowCache','KV source L'+pad(cache+1))
    return {value:showText(text(last-i)??'Unreported'),lines:['Position '+(last-i)+'  ·  '+(last-i<P?'Prompt':'Generated'),'Eligible '+(last-count+1)+'–'+last+'  ·  Weights unreported']}
  }}
}

function distributionField(type){
  const att=type==='attention',r=selected(),t=att?beamTargets(layer):null
  const list=(att?t?.attn:r.probs)??[],count=Math.max(1,list.length)
  const weight=k=>att?list[k]?.w:list[k]?.p
  const label=k=>att?t.label(list[k].pos):list[k].text
  const focus=scopeState.meta.title
  const name=att&&focus?focus:att?'Attention by position':'Output token'
  return {custom:true,width:1,height:count,count,name,profile:null,labels:['Rank'],get:weight,label,list,draw:drawDistribution,
    origin:list.length?provenance(true,att?'attention':'probabilities'):'Unreported',
    read(i,add){
      txt('#context',(att?'L'+pad(layer+1)+'  /  ':'')+'Step '+r.seq+' · '+stepTitle())
      const entry=list[i],lines=[]
      if(att){
        this.desc='These are the strongest reported attention weights by token position. Each scales a value vector. A position can be visible to many heads.'+(sourceKind==='file'?' This capture averages across heads.':'')
        if(focus==='Value sum'||focus==='Output projection')this.desc=(focus==='Output projection'?'The output projection combines the head results into one '+arch().Hn+'-channel update. ':'')+'Each head adds up value vectors scaled by attention. These weights are averages across heads. The vectors themselves are unreported.'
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

// Without samples the inspector shows connectivity. Highlighted cells encode
// the selected path only. No activation magnitude or weight is inferred.
function describeProjection(f,row,col,lines,add){
  const type=f.plan,n=f.width.toLocaleString('en-US')
  if(type==='input'){
    f.desc='The router reads all '+n+' coordinates to score the experts. The selected experts and the shared expert each read that same vector for their gate and up projections.'
    lines.push('Input values unavailable for this step.')
    for(const name of ['Router','Gate','Up'])add(name.toLowerCase(),name)
    return 'Input '+col
  }
  const down=type==='down',input=down?'channel':'input'
  const out={down:'Output '+row,up:'Feature '+row,gate:'Gate '+row,router:'Expert E'+pad(row,3)}[type]
  f.desc={
    down:'Row '+row+' combines all '+n+' gated channels into one output coordinate. Column '+col+' carries channel '+col+' into that sum.',
    up:'Row '+row+' combines '+n+' inputs into a candidate feature. The matching gate scales it before the down projection.',
    gate:'Row '+row+' combines '+n+' inputs into a gate. SiLU turns the result into a scale for feature '+row+' of the up projection.',
    router:'Each row scores one expert from '+n+' inputs. The router uses these scores to choose which experts run.'
  }[type]
  const w=f.ffn&&scopeState.weight,owner=rank===SH()?'shared':route()[rank]
  const inputValue=down?slice().channels?.[owner]?.[col]:slice().inputVec?.[col]
  if(Number.isFinite(inputValue))lines.push((down?'Channel ':'Input ')+col+'  ·  '+signed(inputValue))
  const expert=e=>e==='shared'?'Shared':'E'+pad(e,3)
  const missing=w&&owner!=null&&!w.owners.has(owner)
  lines.push('W_'+type+'['+row+', '+col+'] × '+input+' '+col,
    missing?'No '+expert(owner)+' tile recorded here.':w?.example?'Diagram only. Weights stay fixed across steps.':'Weights unavailable for this step.')
  if(w?.example)add('recordedTile',expert(w.example.owner)+' tile · step '+w.example.row.seq)
  if(f.ffn)add('channel',(channels().measured?'Channel ':'Example channel ')+(down?col:row))
  add('example','Try a dot product')
  return out
}
// Cut through one row. The input can be measured even when all of
// the connecting weights are missing. Only the left axis can show data.
function drawProjection(g,w,h,f){
  const {plan,width:cols,height:rows}=f,{small,label,hit,sel,t}=flowPlot(g,w,h,f)
  const vector=plan==='input',r=Math.floor(sel/cols),c=sel%cols,down=plan==='down'
  const owner=rank===SH()?'shared':route()[rank],s=slice(),inputs=down?s.channels?.[owner]:s.inputVec
  const m=small?7:11,n=vector?3:small?5:7
  const left=cap(Math.floor(c/m)*m,0,cols-m),top=vector?0:cap(Math.floor(r/n)*n,0,rows-n)
  const a=.24*w,b=.48*w,u=w*.8,dy=(h-85)/m,gap=(h-85)/n,Y=(k,d)=>35+(k+.5)*d
  const mid=vector?h/2:Y(r-top,gap),peak=inputs?Math.max(1e-9,...Array.from(inputs,Math.abs)):1
  const out={gate:'GATE',up:'FEATURE',down:'OUTPUT',router:'EXPERT',input:'READ BY'}[plan]
  label(down?'CHANNELS':'INPUTS',0,10)
  if(!vector)label('W_'+plan+' [ '+r+' , '+c+' ]',b,10,GREEN,'center')
  label(out,w,10,SOFT,'right')
  // Context rows make a selectable fan. The selected row opens to
  // reveal the individual products that would enter its reduction.
  for(let k=0;k<n;k++){
    const y=Y(k,gap),j=top+k,on=!vector&&j===r
    if(!on){
      for(let l=0;l<m;l++){
        const v=vector&&left+l===c
        filament(g,a,Y(l,dy),u,y,v?GREEN:SOFT,v?.96:.115,v?1.6:.7,v?t:1)
      }
      junction(g,u,y,vector?4:2,vector?GREEN:SOFT)
    }
    const name=vector?['Router','Gate','Up'][k]:plan==='router'?'E'+pad(j,3):j
    label(name,w,y,on?GREEN:SOFT,'right',on?16:small?11:13,w*.16)
    hit(u-.075*w,y-gap*.48,w,y+gap*.48,vector?{projection:name.toLowerCase()}:j*cols+c)
  }
  for(let k=0;k<m;k++){
    const y=Y(k,dy),j=left+k,on=j===c,col=on?GREEN:SOFT
    if(Number.isFinite(inputs?.[j])){
      const v=inputs[j]/peak
      g.fillStyle=v<0?PINK:GREEN;g.fillRect(a-9,y+1,-(a-49)*Math.abs(v),3)
    }
    label(j,0,y,col,'left',on?16:small?11:13)
    if(!vector){
      filament(g,a,y,b,y,col,on?1:.48,on?2:1,on?t*2:1)
      filament(g,b,y,u,mid,col,on?1:.53,on?2:1,on?t*2-1:1)
      if(on)junction(g,b,y,Math.min(13,dy*.34),IVORY,'×')
      else{
        g.lineWidth=1;g.strokeStyle=SOFT
        g.beginPath();g.arc(b,y,3.5,0,2*pi);g.stroke()
      }
    }
    junction(g,a,y,on?5:2.5,col)
    hit(0,y-dy/2,vector?a+10:b+.07*w,y+dy/2,r*cols+j)
  }
  if(!vector)junction(g,u,mid,small?13:20,IVORY,'Σ')
  label((left)+'–'+(left+m-1)+' of '+cols.toLocaleString('en-US'),0,h-24)
  label(vector?'Same input':cols.toLocaleString('en-US')+' terms per row',w,h-24,GREEN,'right')
  label(inputs?'Signed inputs · weights unavailable':'Connectivity only',0,h-6,SOFT)
}
