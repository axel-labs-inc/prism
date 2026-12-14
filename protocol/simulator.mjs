// One deterministic, explicitly simulated stream for offline teaching, capture and transport QA.
import {qwenShape} from './validator.mjs'
const words='The| first| ray| of| light| crosses| the| valley| and| lands| on| a| ridge| of| snow|.|\n|<svg| viewBox|="|0| 0| 640| 480|">|\n|  <path| d|="|M|32| 320| L|192| 96| L|288| 224| L|400| 80| L|608| 320| Z|"| fill|="|#|9f|d2|7a|"/>|\n|</svg>|\n'.split('|')
const many=(n,f)=>Array.from({length:n},(_,i)=>f(i))
const bound=x=>Math.min(15,Math.max(0,Math.round(x)))
export function simTree(seq,n=12){
  const k=Math.min(3+Math.floor(seq/4)%2,n-2)
  const parents=many(n,i=>i<=k?i-1:[0,1,2,0,k-1,1,2,k-1,0,1,2,0][(i-k-1)%12]%k)
  return {parents,verdicts:parents.map((_,i)=>!i?'root':i<=k?'accepted':'pruned'),
    nodeText:parents.map((_,i)=>i<=k?words[(seq+i)%words.length]:[' in',' air',' sky',' by',' up',' fills',' a',' ridge',' by',' to','="',' as',' the',' of',' east',' a'][i])}
}
export function simRoute(seq,mode='qwen4',n=12,period=250000){
  let seed=seq*1009
  const rand=()=>((seed=Math.imul(1664525,seed)+1013904223>>>0)/4294967296)
  const routes=many(40,l=>{
    const taken=new Set()
    return many(8,j=>{
      const a=l*.26+j*.76+.26*Math.sin(seq*.19+j)
      const y=7.5+4*Math.sin(a)+1.3*Math.cos(l*.43+seq*.12)+(rand()-.5)*2.7
      const z=7.5+4.4*Math.cos(a)+(rand()-.5)*2.9
      let e=bound(y)*16+bound(z)
      if(rand()<.034)e=rand()*256|0
      while(taken.has(e))e=(e+1)%256
      taken.add(e)
      return e
    })
  })
  const weights=routes.map(()=>{let w=many(8,j=>.9/(j+1)+.11*rand()),sum=w.reduce((a,b)=>a+b);return w.sort((a,b)=>b-a).map(x=>+(x/sum).toFixed(5))})
  const probs=[.48+.17*rand(),.165,.092,.048,.018].map((p,i)=>({text:i?['',' to',' the',' a',' and'][i]:words[(seq+1)%words.length],p:+p.toFixed(5)}))
  const stats={tokS:+(1e6/period*(1+.12*Math.sin(seq*.44)+.07*Math.cos(seq*.95))).toFixed(2),acceptedLen:+(2.9+.55*Math.sin(seq*.29)).toFixed(2),roundMs:+(period/1000*(2.8+.2*rand())).toFixed(2),draftKV:0,
    gpuHits:seq*162,ramHits:seq*146,promotions:seq*12,swapBytes:0}
  return {seq,tUs:seq*period,token:seq,text:words[seq%words.length],id:1000+seq%words.length,spec:seq%4?'accepted':'target',
    vector:many(64,i=>+((.26+.66*rand())*Math.sin(i*.49+seq*.17)).toFixed(4)),probs,routes,weights,stats,...simTree(seq,n)}
}
export function simState(bucket){
  return {tiers:many(10240,i=>'GGRRN'[(Math.imul(i,97)^(i>>4)^bucket)%5]).join('')}
}
export function simSource(mode='qwen4'){
  return {...qwenShape,truth:'SIMULATED LIVE',mode,boot_id:'offline',hardware:'Synthetic optical demo',rev:'prism-sim-3'}
}
