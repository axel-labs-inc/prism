const coefficient=v=>Number.isFinite(v)?Math.abs(v)>0&&Math.abs(v)<.0001?v.toExponential(5):signed(v):'Unreported'
// 1214 computes attn_pre on the attention side but consumes it AFTER
// attention, with the four residuals that also feed the FFN mixer.
const hcView=t=>t==='qRead'||t==='hcPre'||t==='mixer'||t==='hcPost'
const hcTap=()=>/mixer\s*=\s*ffn_comb,\s*hcPre\s*=\s*attn_pre,\s*hcPost\s*=\s*ffn_post/.test(source.scope??'')
function streamField(type){
  if(type==='qRead')return {
    custom:true,name:'Gated stream mean',current:'L'+pad(layer+1)+' · Feed-forward',origin:'Architecture',
    width:1,height:4,count:4,labels:['Stream'],get:()=>undefined,read:true,gated:true,profile:null,draw:drawStreams,
    desc:'The layer keeps each updated stream and normalizes a copy. It gates each of the 2,048 channels separately, then averages the four gated copies for the router and experts. The gate values were not recorded.'}
  const read=type==='hcPre',values=slice()[type],tap=hcTap()
  const name=read?tap?'Feed-forward read':'Stream read':tap?'Feed-forward write':'Stream write'
  return {custom:true,name,current:'L'+pad(layer+1)+' · '+(tap?'Feed-forward':'Residual'),origin:values?provenance(true,read?'read':'write'):'Unreported',
    width:1,height:4,count:4,labels:['Stream'],get:i=>values?.[i],read,values,profile:null,draw:drawStreams,
    desc:read?(tap?'After attention, each stream gets a read weight. Multiply all four vectors by their weights and add them. The sum is normalized before it enters the feed-forward network.':
      'Each stream carries a residual vector. Scale each vector by its read weight and add the four results to form one input.'):
      'Each stream receives a scaled copy of the '+(tap?'feed-forward':'branch')+' update. Add it to the mixed residual for that destination. A scale above one amplifies the update.'}
}
// Follow a source or destination without inferring the other axis.
// A single cell only exists after an explicit choice or a cell deep link.
function hcAxes(ss){
  const {type,i,meta}=ss
  if(type==='mixer')return [meta.band==='column'?null:i>>2,meta.band==='row'?null:i%4]
  if(type==='hcPre'||type==='qRead')return [i,meta.to]
  if(type==='hcPost')return [meta.from,i]
  return meta.family==='incoming'?[i,null]:[meta.slot,null]
}
function followHC(action){
  const ss=scopeState,[from,to]=hcAxes(ss)
  const band=action!=='mixer'?null:to==null?'row':from==null?'column':null
  const i=action==='mixer'?(from??0)*4+(to??0):action==='hcPre'||action==='qRead'?from:to
  inspectPoint(action,i??0,{from,to,band},true)
  if(hcView(ss.type))scopeStack.pop()
  else if(ss.type==='part'&&scopeStack.at(-2)?.type===action)scopeStack.splice(-2,1)
}
function showHC(f,ss,add,lines){
  const {type,i,meta}=ss,read=type==='hcPre',mix=type==='mixer'
  const [a,b]=hcAxes(ss),row=a==null?'':'S'+(a+1),col=b==null?'':'S'+(b+1)
  txt('#context',f.current+'  /  Step '+selected().seq+' · '+stepTitle())
  const source=a!=null,dest=b!=null
  if(f.gated){
    lines.push('Gate[i, j] = sigmoid(logit[i, j])','Input[j] = Σ gate[i, j] × normalized[i, j] / 4','Each stream has a separate write scale for the expert update.')
    add('sourceStream','Incoming '+row)
    add('scores',slice().logits?'Router logits':'Router weights')
    return row+'  ·  2,048 gates'
  }
  if(!mix){
    lines.push((read?'hcPre':'hcPost')+'['+i+']  ·  '+arch().Hn.toLocaleString('en-US')+' channels per stream')
    lines.push(read?'Input before normalization = Σ hcPre[i] × stream[i]':'Output[j] = mixed[j] + hcPost[j] × Δ')
    if(!source||!dest)add('mixer',source?'Follow row '+row:'Trace column '+col)
    else add('mixer','Mix '+row+' into '+col)
    if(read&&dest)add('hcPost','Write '+col)
    if(!read&&source)add('hcPre','Read '+row)
    return (read?'Read ':'Write ')+'S'+(i+1)+'  '+coefficient(f.get(i))
  }
  const band=meta.band
  if(band)f.desc=source?'This row shows where '+row+' goes. Choose a cell in this row to see how much of this stream reaches that destination.':
    'This column shows what reaches '+col+'. Choose a cell in this column to see what one source contributes.'
  else f.desc=(a===b?'This weight keeps part of '+row+' in the same stream.':'This weight scales the part of '+row+' that crosses into '+col+'.')+
    ' Read down column '+(b+1)+' to see every input to '+col+'.'
  if(f.m){
    lines.push('Mixed[j] = Σ H[i, j] × stream[i]')
    if(ds())lines.push('20 Sinkhorn passes · columns normalized last')
    const sums=[]
    if(source)sums.push('Row '+(a+1)+' sum  '+f.rowSum(a).toFixed(5))
    if(dest)sums.push('Column '+(b+1)+' sum  '+f.colSum(b).toFixed(5))
    lines.push(sums.join('  ·  '))
    if(ds())lines.push('Max deviation  ·  rows '+f.rowWorst.toPrecision(2)+'  ·  columns '+f.colWorst.toExponential(1))
  }else f.desc+=' This recording omits the mixer weights.'
  if(ds()){
    if(source)add('hcPre','Read '+row)
    if(dest)add('hcPost','Write '+col)
  }else if(source)add('sourceStream','Stream '+(a+1))
  return band?(source?row+' into all streams':'All streams into '+col):
    'H['+(a+1)+', '+(b+1)+']  '+coefficient(f.get(i))
}
function drawStreams(g,w,h,f){
  const sel=scopeState.i,read=f.read,hits=f.hits=[],narrow=w<390
  f.paths=[]
  const inset=narrow?6:18,x0=inset,x1=w-inset,mid=h*.52,gap=Math.min(105,(h-66)/4)
  const end=read?x1-32:x0+32,span=narrow?Math.min(122,w*.46):134,x=read?x0+span:x1-span
  const peak=Math.max(1e-9,...Array.from(f.values??[],Math.abs))
  const scale=read?peak:Math.max(1.12,peak)
  ink(g,f.gated?'CHANNEL GATES':read?'READ WEIGHTS':'ONE UPDATE',x0,16,{size:11,color:SOFT})
  ink(g,f.gated?'MEAN':read?'WEIGHTED SUM':'WRITE SCALES',x1,16,{align:'right',size:11,color:SOFT})
  for(let k=0;k<4;k++){
    const y=mid+(k-1.5)*gap,active=sel===k,v=f.get(k),a=Number.isFinite(v)?Math.abs(v)/peak:0
    const left=read?x0:x1-span,right=left+span
    if(active){g.fillStyle='#f3f0ea0e';roundRect(g,left-6,y-gap*.39,span+12,gap*.78,10)}
    const color=active?IVORY:SOFT
    ink(g,'S'+(k+1),left+4,y+3,{color,weight:500,size:narrow?12:15})
    ink(g,f.gated?'× 2,048':coefficient(v),right-4,y+3,{align:'right',max:span-33,size:narrow?11:14,color:active?IVORY:BODY})
    g.fillStyle='#f3f0ea22'
    if(f.gated){
      const dx=(span-8)/12
      for(let i=0;i<12;i++)roundRect(g,left+4+i*dx,y+10,dx-2,4,1)
    }else roundRect(g,left+4,y+11,span-8,3,2)
    if(a){g.fillStyle=GREEN;roundRect(g,left+4,y+11,(span-8)*a*peak/scale,3,2)}
    if(!read){
      const tick=left+4+(span-8)/scale
      g.fillStyle=IVORY;g.fillRect(tick,y+9,1,7)
      if(!k&&gap>=46)ink(g,'1×',tick,y+26,{size:9,align:'center',color:SOFT})
    }
    const start=x+(read?13:-18),c=(start+end)/2
    if(!read){
      // Bring the column's mixed residual into the same addition as the scaled update.
      g.strokeStyle=SOFT;g.lineWidth=1;g.beginPath()
      g.moveTo(start-26,y-13);g.lineTo(start-9,y-13);g.quadraticCurveTo(start,y-13,start,y-6);g.stroke()
      g.beginPath();g.arc(start,y,6,0,2*pi);g.stroke()
      g.beginPath();g.moveTo(start-3,y);g.lineTo(start+3,y);g.moveTo(start,y-3);g.lineTo(start,y+3);g.stroke()
    }
    // Keep magnitude independent of selection. The well and arrow mark focus.
    const strength=Math.sqrt(a)
    g.strokeStyle=f.gated?active?IVORY:SOFT:GREEN;g.globalAlpha=f.gated?.72:.25+.68*strength;g.lineWidth=.75+4.25*strength
    if(!v)g.setLineDash([2,4])
    g.beginPath();g.moveTo(start,y);g.bezierCurveTo(c,y,c,mid,end,mid);g.stroke();g.setLineDash([])
    g.globalAlpha=1;g.fillStyle=color
    const t=read?.32:.68,u=1-t,px=start*u*u*u+3*t*u*c+end*t*t*t,py=y+(mid-y)*t*t*(3-2*t)
    if(active){
      const theta=Math.atan2(6*t*u*(mid-y),3*(end-start)*(u*u+t*t)/2)+(read?0:pi)
      g.save();g.translate(px,py);g.rotate(theta);g.beginPath();g.moveTo(5,0);g.lineTo(-4,4);g.lineTo(-4,-4);g.fill();g.restore()
    }
    hits.push([left-6,y-gap/2,right+6,y+gap/2,k])
    const path=new Path2D()
    path.moveTo(start,y);path.bezierCurveTo(c,y,c,mid,end,mid)
    f.paths.push([path,k])
    if(active&&(v||f.gated)&&!reduced&&!capture){
      // Trace this branch once on selection. A change of step alone never restarts it.
      const ss=scopeState
      if(ss.branch!==sel){ss.branch=sel;ss.depart=performance.now()}
      const elapsed=(performance.now()-ss.depart)/720
      if(elapsed<1){
        const t=read?elapsed:1-elapsed,u=1-t
        g.save();g.globalAlpha=Math.sin(pi*t)
        g.shadowColor=g.fillStyle=IVORY;g.shadowBlur=9
        g.beginPath();g.arc(start*u*u*u+3*t*u*c+end*t*t*t,y+(mid-y)*t*t*(3-2*t),3,0,2*pi);g.fill();g.restore()
        if(!ss.pulseFrame)ss.pulseFrame=requestAnimationFrame(()=>{
          ss.pulseFrame=0
          if(scopeState===ss&&renderedScope===ss)renderGrid()
        })
      }
    }
  }
  g.fillStyle='#201f1d';g.beginPath();g.arc(end,mid,23,0,2*pi);g.fill()
  ink(g,f.gated?'Σ/4':read?'Σ':'Δ',end,mid+6,{size:f.gated?16:20,align:'center'})
  ink(g,arch().Hn,end,mid+43,{align:'center',color:SOFT})
  if(!read)ink(g,'Mixed residual + scaled update',w/2,h-5,{size:11,color:BODY,align:'center',max:w})
}

function mixerField(){
  const m=slice().mixer
  const rowSum=r=>m[r*4]+m[r*4+1]+m[r*4+2]+m[r*4+3],colSum=c=>m[c]+m[4+c]+m[8+c]+m[12+c]
  let colWorst=0,rowWorst=0
  if(m)for(let k=0;k<4;k++){colWorst=Math.max(colWorst,Math.abs(colSum(k)-1));rowWorst=Math.max(rowWorst,Math.abs(rowSum(k)-1))}
  return {custom:true,name:ds()?'Sinkhorn stream mixer':'Stream mixer',current:'L'+pad(layer+1)+(hcTap()?' · Feed-forward':' · Residual'),
    width:4,height:4,count:16,labels:['From','To'],origin:m?provenance(true,'mixer'):'Shape only',
    m,rowSum,colSum,colWorst,rowWorst,get:k=>m?.[k],draw:drawMixer,profile:null}
}
function drawMixer(g,w,h,f){
  const {m,rowSum,colSum}=f,hits=f.hits=[],ss=scopeState,[row,col]=hcAxes(ss)
  const narrow=w<410,tight=h<260,S=Math.min(w-(tight?58:narrow?82:110),h-(tight?23:76)),cs=S/4
  const x0=(w-S)/2-(narrow?1:8),y0=(h-S)/2+(tight?9:6)
  const X=c=>x0+(c+.5)*cs,Y=r=>y0+(r+.5)*cs
  const font=cs<46?9:10
  if(!tight)ink(g,'DESTINATION',x0+S/2,y0-27,{align:'center',size:10,color:SOFT})
  if(!tight){g.save();g.translate(x0-32,y0+S/2);g.rotate(-pi/2)
  ink(g,'SOURCE',0,0,{align:'center',size:10,color:SOFT});g.restore()}
  g.fillStyle='#f3f0ea21'
  if(row!=null)roundRect(g,x0-23,y0+cs*row,S+24,cs,6)
  if(col!=null)roundRect(g,x0+cs*col,y0-20,cs,S+21,6)
  for(let k=0;k<4;k++){
    const x=X(k),y=Y(k)
    ink(g,'S'+(k+1),x,y0-7,{align:'center',size:11,color:k===col?IVORY:SOFT})
    ink(g,'S'+(k+1),x0-6,y+4,{align:'right',size:11,color:k===row?IVORY:SOFT})
    if(m&&!tight){
      ink(g,rowSum(k).toFixed(3),x0+S+5,y+4,{size:font,color:BODY})
      ink(g,colSum(k).toFixed(3),x,y0+S+16,{size:font,color:BODY,align:'center'})
    }
  }
  if(m&&!tight){
    ink(g,'Σ',x0+S+6,y0-7,{size:11,color:SOFT})
    ink(g,'Σ',x0-8,y0+S+16,{size:11,color:SOFT,align:'right'})
  }
  for(let k=0;k<16;k++){
    const r=k>>2,c=k&3,x=x0+c*cs,y=y0+r*cs,v=m?.[k]
    g.fillStyle=IVORY;g.globalAlpha=.05+.91*Math.sqrt(cap(v??0))
    roundRect(g,x+2,y+2,cs-4,cs-4,Math.min(7,cs/6));g.globalAlpha=1
    const text=!Number.isFinite(v)?'—':v>0&&v<.001?'<.001':v.toFixed(3)
    ink(g,cs<44?text.replace(/^0\./,'.'):text,X(c),Y(r)+4,{size:Math.min(15,Math.max(9,cs*.22)),max:cs-6,align:'center',color:v>.27?INK:IVORY})
    hits.push([x,y,x+cs,y+cs,k])
  }
  const cw=col==null?S:cs,rh=row==null?S:cs
  g.strokeStyle=IVORY;g.lineWidth=1.6
  g.beginPath();g.roundRect(x0+(col??0)*cs+1,y0+(row??0)*cs+1,cw-2,rh-2,7);g.stroke()
}

// The same post-attention vectors take two parallel paths. Keep this small
// map stable as the lens changes. Only the operation in focus lights up.
function hcDiagram(type){
  const el=$('#hcDiagram'),more=$('#hcMore'),hc=hcView(type)
  if(more.hidden===hc){
    more.hidden=!hc
    if(hc)more.append($('#axes'),$('#calc'))
    else{
      $('#coordBox').before($('#axes'))
      $('#experiment').before($('#calc'))
      more.open=false
    }
  }
  el.hidden=!hcTap()||!ds()||!hcView(type)
  if(el.hidden)return
  if(!el.firstChild){
    el.innerHTML='<svg viewBox="0 0 320 64" aria-hidden="true">'+
      '<g class="fork">'+many(4,k=>'<path d="M4 '+(26+k*4)+'H25"/>').join('')+
      '<path d="M25 32C39 32 36 16 55 16M25 32C39 32 36 48 55 48"/></g>'+
      '<g class="read"><text x="80" y="20">Read</text><path d="M105 16H131"/><text x="169" y="20">Experts</text><path d="M207 16C234 16 217 32 244 32"/></g>'+
      '<g class="mix"><text x="80" y="52">Mix</text><path d="M105 48H204C234 48 217 32 244 32"/></g>'+
      '<g class="write"><circle cx="254" cy="32" r="10"/><path d="M250 32H258M254 28V36"/><text x="293" y="36">Write</text></g></svg>'
  }
  el.dataset.path=type==='hcPre'?'read':type==='mixer'?'mix':'write'
}

// Carry each projected pick to its diagram coordinate. Reproject on return
// so a changed selection lands on its own mesh, even after resizing.
let hcFocus=null
const hcTitle=(type,i)=>type==='part'?'Incoming stream '+(i+1):type==='qRead'?'Gated stream '+(i+1):type==='mixer'?'Stream mixer':type==='hcPost'?'HC write':'HC stream '+(i+1)
function hcMarks(ss){
  if(!ss||!(hcView(ss.type)||ss.meta.family==='incoming')||!field?.hits||reduced||capture||ss!==renderedScope)return
  const box=$('#map').getBoundingClientRect()
  return {type:ss.type,focus:ss.meta.band?null:ss.i,marks:field.hits.filter(h=>Number.isInteger(h[4])).map(([a,b,c,d,k])=>
    [box.left+(a+c)/2,box.top+(b+d)/2,k,c-a,d-b])}
}
function unfoldHC(layout,reverse){
  if(!layout||view!==1||micro||transition||reduced||capture)return
  const {type,focus,marks}=layout,box=gl.getBoundingClientRect()
  for(const [x,y,k,w,h] of marks){
    const mesh=picks.find(m=>m.userData.slot===k&&m.userData.title===hcTitle(type,k))
    if(!mesh)continue
    const [u,v]=project(mesh.position.toArray()),active=k===focus
    const dot=document.createElement('i')
    dot.className='hcLandmark'
    dot.setAttribute('aria-hidden','true')
    document.body.append(dot)
    // Project the eight corners, including depth, into the current camera.
    const {x:sx,y:sy,z:sz}=mesh.scale
    const corners=many(8,n=>project(mesh.position.toArray().map((q,j)=>q+((n>>j&1)-.5)*[sx,sy,sz][j])))
    const extent=j=>Math.max(...corners.map(p=>p[j]))-Math.min(...corners.map(p=>p[j]))
    const point=(a,b,w,h,opacity)=>({transform:'translate3d('+a+'px,'+b+'px,0) scale('+w/56+','+h/56+')',opacity})
    const origin=point(u+box.left,v+box.top,extent(0),extent(1),active?1:.28)
    const inset=type==='part'?w*.3:0
    const target=point(x+inset/2,y,w-4-inset,type==='mixer'?h-4:h*.78,active?.76:.13)
    const frames=reverse?[target,origin]:[origin,target]
    const travel=dot.animate(frames,{duration:480,easing:'cubic-bezier(.22,.85,.22,1)',fill:'forwards'})
    travel.onfinish=()=>{
      const fade=dot.animate([{opacity:frames[1].opacity},{opacity:0}],{duration:reverse&&active?1250:180,fill:'forwards'})
      fade.onfinish=()=>dot.remove()
    }
  }
}
