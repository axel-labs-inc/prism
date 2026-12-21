// Run against the generated explorer with the same Chromium setup as navigation.mjs.
// Only the test page exposes screen positions. All selections use browser input.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const { PLAYWRIGHT_CORE, CHROME } = process.env
test('the object under the pointer keeps its operation, token and coordinate', {skip: !PLAYWRIGHT_CORE || !CHROME}, async t => {
  const { chromium } = createRequire(import.meta.url)(PLAYWRIGHT_CORE)
  const browser = await chromium.launch({ executablePath: CHROME })
  t.after(() => browser.close())
  const page = await browser.newPage({ viewport:{width:1512,height:940}, reducedMotion:'reduce' })
  page.setDefaultTimeout(8000)
  const errors = []
  page.on('pageerror',e=>errors.push(e.message))
  const html = readFileSync(new URL('../index.html',import.meta.url),'utf8').replace('window.__PRISM_READY=', `
    window.layerNumber=()=>layer+1
    window.sectionPoint=j=>{const [x,y,u,v]=field.hits.find(h=>h[4].section===j),b=$('#map').getBoundingClientRect();return [b.left+(x+u)/2,b.top+(y+v)/2]}
    window.settled=()=>!changed&&scopeState===renderedScope
    window.positionOf=({title,slot})=>{
      if(changed||scopeState)return
      const m=picks.find(m=>m.userData.title===title&&(slot==null||slot===m.userData.slot))
      if(!m)return
      const [x,y]=project(m.position.toArray()),b=gl.getBoundingClientRect()
      return [x+b.left,y+b.top]
    }
    window.__PRISM_READY=`)
  await page.route('**/*',r=>{
    const path=new URL(r.request().url()).pathname
    if(path==='/')return r.fulfill({contentType:'text/html',body:html})
    if(/^\/traces\/\w+\.json$/.test(path))return r.fulfill({path:fileURLToPath(new URL('..'+path,import.meta.url))})
    return r.fulfill({status:204})
  })
  const open=async q=>{
    await page.goto('http://localhost/?'+q)
    await page.evaluate(()=>window.__PRISM_READY)
  }
  const pick=async(title,slot)=>{
    const point=await page.waitForFunction(args=>window.positionOf(args),{title,slot})
    const [x,y]=await point.jsonValue()
    await page.mouse.move(x,y)
    await page.mouse.click(x,y)
    await page.waitForSelector('#scope:not([hidden])')
    await page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>r())))
  }
  const text=sel=>page.locator(sel).textContent()
  const settled=()=>page.waitForFunction(()=>window.settled())
  const act=async name=>{await page.click('[data-action="'+name+'"]');await settled()}
  const escape=async()=>{await page.keyboard.press('Escape');await settled()}
  const trace=JSON.parse(readFileSync(new URL('../traces/deepseek_v41.json',import.meta.url),'utf8'))
  const s=trace.steps[28].slices[9]
  await open('trace=deepseek&step=29&view=1&layer=10')
  await pick('Incoming stream 1',0)
  assert.equal(await text('#quantity'),'Incoming stream 1')
  assert.equal(await text('#proven'),'Architecture')
  assert.match(await text('#why'),/unreported/)
  await escape()
  for(const [name,slot,field,i,title] of [
    ['HC stream 1',0,'hcPre',0,'Feed-forward read'],
    ['HC write',2,'hcPost',2,'Feed-forward write'],
    ['Stream mixer',6,'mixer',6,'Sinkhorn stream mixer']
  ]){
    await pick(name,slot)
    assert.equal(await text('#quantity'),title)
    assert.equal(Number((await text('#value')).split(' ').at(-1)),s[field][i])
    assert.match(await text('#context'),/Step 29/)
    if(field!=='mixer'){
      await act('mixer')
      assert.equal(await text('#value'),field==='hcPre'?'S1 into all streams':'All streams into S3')
      assert.equal(await page.locator('[data-action="series"]').count(),0)
      await page.locator('#map').press(field==='hcPre'?'ArrowLeft':'ArrowDown')
      assert.match(await text('#value'),field==='hcPre'?/^H\[1, 4\]/:/^H\[1, 3\]/)
      await escape()
    }
  }
  await page.click('#hcMore summary')
  const from=page.locator('#rowIndex'), to=page.locator('#columnIndex')
  await from.fill('4');await from.blur()
  assert.equal(await to.inputValue(),'3')
  await to.fill('2');await to.blur()
  assert.equal(await from.inputValue(),'4')
  await act('hcPost')
  assert.match(await text('#value'),/^Write S2 /)
  await act('mixer')
  assert.match(await text('#value'),/^H\[4, 2\]/)
  await act('series')
  assert.equal(await text('#quantity'),'Across steps')
  await escape()
  assert.match(await text('#value'),/^H\[4, 2\]/)
  await escape()
  assert.equal(await page.isVisible('#scope'),false)
  await open('trace=deepseek&step=29&tour=1')
  const next=page.locator('#tourNext')
  await next.click()
  await settled()
  assert.match(await text('#context'),/Step 29/)
  await next.click()
  await settled()
  assert.equal(await page.locator('#tourDots button[aria-current=true]').getAttribute('data-i'),'2')
  assert.match(await text('#value'),/^H\[2, 3\]/)
  for(const key of ['ArrowUp','ArrowUp'])await page.locator('#map').press(key)
  assert.match(await text('#value'),/^H\[1, 3\]/)
  await page.locator('#map').press('ArrowRight')
  assert.equal(Number(await text('#tourFacts span:first-of-type')),s.mixer[3])
  await next.click()
  await settled()
  assert.match(await text('#value'),/^Write S4 /)
  assert.equal(Number(await text('#tourFacts span:first-of-type')),s.hcPost[3])
  await page.click('#tourBack')
  await settled()
  assert.match(await text('#value'),/^H\[1, 4\]/)
  assert.match(await text('#context'),/Step 29/)
  await page.setViewportSize({width:390,height:844})
  await page.waitForSelector('#field > #tour')
  const [plot,card,readout]=await Promise.all(['#map','#tour','#readout'].map(id=>page.locator(id).boundingBox()))
  assert.ok(plot.y+plot.height<=card.y&&card.y+card.height<=readout.y)
  await page.setViewportSize({width:320,height:568})
  await page.waitForFunction(()=>document.querySelector('#tourNext').getBoundingClientRect().bottom<=innerHeight)
  await page.click('#tourSkip')
  assert.match(await text('#value'),/^H\[1, 4\]/)
  await page.setViewportSize({width:1512,height:940})
  await open('trace=deepseek&step=29&layer=10&view=3')
  for(const [title,target,l] of [['Host RAM · Engram','Engram lookup','02'],['Shared KV cache','Shared KV','09'],['Neural model','Router scores','10']]){
    await pick(title)
    assert.equal(await text('#quantity'),target)
    assert.match(await text('#context'),new RegExp('L'+l+' '))
    assert.match(await text('#proven'),/Real GPU/)
    if(l==='02')await act('engram14')
    if(l==='09')await act('kvSource14')
    await escape()
    assert.equal(await page.evaluate(()=>window.layerNumber()),10)
    assert.equal(await page.isHidden('#scope'),true)
  }
  await open('trace=deepseek&step=29&view=1&layer=15&part=Incoming%20stream%204')
  await settled()
  await act('engram14')
  await act('engram1')
  await escape()
  assert.equal(await text('#quantity'),'Incoming stream 4')
  assert.match(await text('#context'),/L15/)
  await open('trace=deepseek&step=29&view=1&layer=10&micro=state&part=Sliding%20window')
  await settled()
  await page.press('#map','ArrowDown')
  for(const name of ['Window read','Value sum','Output projection']){
    await act('windowNext')
    assert.equal(await text('#quantity'),name)
  }
  assert.equal(await text('#value'),'Heads 1–8')
  await escape()
  assert.equal(await page.inputValue('#sample'),'2')
  await open('trace=microscope&step=31&view=1&layer=15')
  await pick('Incoming stream 2',1)
  await page.press('#map','ArrowDown')
  assert.equal(await text('#quantity'),'Incoming stream 3')
  await act('port1')
  assert.equal(await text('#quantity'),'Key projection')
  assert.match(await text('#calc'),/V01.*V02/)
  await page.press('#map','End')
  assert.match(await text('#calc'),/V31.*V32/)
  assert.equal(await text('#proven'),'Architecture')
  await act('recordedHead')
  assert.match(await text('#calc'),/V01.*V02/)
  await escape()
  assert.equal(await text('#quantity'),'Incoming stream 3')
  await act('qRead')
  assert.match(await text('#value'),/^S3/)
  await escape()
  await escape()
  await pick('Residual merge')
  assert.match(await text('#value'),/E119/)
  await act('scores')
  assert.match(await text('#value'),/E119/)
  await open('trace=microscope&step=20&layer=18&view=1')
  await pick('Gated stream 2',1)
  assert.equal(await text('#quantity'),'Gated stream mean')
  assert.equal(await text('#value'),'S2  ·  2,048 gates')
  assert.equal(await text('#proven'),'Architecture')
  assert.equal(await page.locator('[data-action="series"]').count(),0)
  await act('sourceStream')
  assert.equal(await text('#quantity'),'Incoming stream 2')
  await act('qRead')
  assert.equal(await text('#value'),'S2  ·  2,048 gates')
  await escape()
  // A column follows the change across values. Query follows a row across keys.
  for(const op of ['Value','Query']){
    await open('trace=microscope&step=41&layer=15&view=1&part='+op+'%20projection')
    await settled()
    await page.mouse.click(...await page.evaluate(()=>window.sectionPoint(7)))
    await act('stateGrid')
    assert.equal(await page.inputValue('#rowIndex'),op==='Query'?'7':'16')
    assert.equal(await page.inputValue('#columnIndex'),op==='Query'?'16':'7')
  }
  // The same Write chart must distinguish rounding from a resolved change.
  for(const step of [29,41]){
    await open('trace=microscope&layer=15&micro=state&step='+step)
    await pick('Write gate β')
    await settled()
    const colored=await page.locator('#map').evaluate(c=>{
      const {width:w,height:h}=c
      const data=c.getContext('2d').getImageData(w*.25,h*.25,w*.5,h*.5).data
      for(let k=0;k<data.length;k+=4)if(data[k+3]>100&&Math.abs(data[k]-data[k+1])>30)return true
      return false
    })
    assert.equal(colored,step===41)
  }
  await open('trace=microscope&step=29&layer=18&micro=state')
  for(const name of ['Decay α','Write gate β','Readout']){
    await pick(name)
    assert.equal(await text('#quantity'),name)
    assert.match(await text('#proven'),name==='Readout'?/Real GPU.*128×128/:name==='Decay α'?/Real GPU.*calculated/:/Real GPU.*estimate/)
    if(name==='Readout')assert.equal(await text('#value'),'Readout unreported')
    else{
      assert.match(await text('#value'),name==='Decay α'?/^α /:/^β /)
      assert.match(await text('#calc'),/Retained .*change ≈/)
      if(name==='Write gate β')assert.match(await text('#calc'),/Q8 rounding  ±/)
    }
    await act('stateGrid')
    assert.equal(await text('#quantity'),'Recurrent state')
    await escape()
    assert.equal(await text('#quantity'),name)
    await escape()
  }
  await open('trace=microscope&step=29&layer=20&micro=state')
  for(const name of ['Lightning Indexer','Context groups']){
    await pick(name)
    assert.match(await text('#proven'),/Real GPU scores/)
    assert.match(await text('#calc'),/0–511/)
    await escape()
  }
  for(const n of [1,8,9,16]){
    await pick('Query head '+n)
    assert.equal(await text('#value'),'KV head '+(n<=8?1:2))
    await escape()
  }
  // Slow the transport just enough to make the clicked frame deterministic.
  for(const [tr,l,step,title] of [['microscope',15,29,'Up'],['deepseek',1,31,'Down']]){
    await open('trace='+tr+'&step='+step+'&layer='+l+'&micro=expert')
    await page.click('#pace')
    await page.click('[data-rate=n1]')
    await page.keyboard.press('Escape')
    await page.click('#play')
    await pick(title+' projection')
    const ctx=await text('#context'),calc=await text('#calc')
    const held=ctx.match(/E\d{3}/)?.[0]
    assert.ok(held)
    assert.match(calc,/tile sum/)
    await page.waitForFunction(n=>document.querySelector('#proven').textContent.includes('Held step '+n),step)
    assert.ok((await text('#return')).includes(held))
    assert.equal(await text('#context'),ctx)
    assert.equal(await text('#calc'),calc)
    assert.equal(await page.getAttribute('#play','aria-pressed'),'true')
  }
  // A routed expert is not evidence that we captured its projection.
  await open('trace=deepseek&step=35&layer=1&micro=expert&slot=3')
  await pick('Down projection')
  assert.match(await text('#context'),/E106/)
  assert.equal(await text('#proven'),'Architecture')
  for(const [id,n] of [['rowIndex',78],['columnIndex',44]]){
    await page.fill('#'+id,String(n))
    await page.press('#'+id,'Tab')
  }
  assert.equal(await text('#value'),'Output 78')
  assert.match(await text('#calc'),/W_down\[78, 44\] × channel 44/)
  await page.press('#map','ArrowRight')
  assert.match(await text('#calc'),/W_down\[78, 45\]/)
  await act('example')
  assert.match(await text('#proven'),/Worked example/)
  await escape()
  assert.match(await text('#calc'),/W_down\[78, 45\]/)
  await act('recordedTile')
  assert.match(await text('#context'),/E094/)
  assert.match(await text('#proven'),/Real GPU.*Step 31/)
  await act('backDiagram')
  assert.match(await text('#calc'),/W_down\[78, 45\]/)
  assert.match(await text('#context'),/E106/)
  // Slot one has real tiles on occasional steps. Playback must never
  // switch the diagram to one of them and move the selected coordinate.
  await open('trace=deepseek&step=35&layer=1&micro=expert&tile=down')
  await settled()
  await page.fill('#rowIndex','78')
  await page.press('#rowIndex','Tab')
  await page.fill('#columnIndex','44')
  await page.press('#columnIndex','Tab')
  await page.click('#play')
  await page.waitForFunction(()=>document.querySelector('#context').textContent.includes('E213'))
  assert.match(await text('#calc'),/W_down\[78, 44\]/)
  await act('recordedTile')
  assert.match(await text('#context'),/E094/)
  assert.equal(await page.getAttribute('#play','aria-pressed'),'true')
  await escape()
  assert.match(await text('#calc'),/W_down\[78, 44\]/)
  await open('trace=deepseek&step=31&layer=1&micro=expert&tile=down')
  await settled()
  assert.match(await text('#proven'),/Real GPU.*Step 31/)
  assert.match(await text('#calc'),/tile sum/)
  // The controls, crosshair and arithmetic all name model coordinates.
  const tile=trace.steps[30].slices[0].tiles.find(t=>t.matrix==='down')
  for(const [key,r,c] of [['Home',0,0],['End',tile.rows-1,tile.cols-1]]){
    await page.press('#map',key)
    assert.equal(await page.inputValue('#rowIndex'),String(tile.row0+r))
    assert.equal(await page.inputValue('#columnIndex'),String(tile.col0+c))
  }
  await page.fill('#rowIndex','3916')
  await page.press('#rowIndex','Tab')
  await page.fill('#columnIndex','1791')
  await page.press('#columnIndex','Tab')
  assert.match(await text('#calc'),/W\[3916, 1791\]/)
  for(const l of [2,15]){
    await open('trace=deepseek&step=35&layer='+l+'&view=1')
    await pick('Engram lookup')
    assert.equal(await text('#value'),'Reported gate '+trace.steps[34].slices[l-1].engram.gate.toFixed(3))
    assert.match(await text('#why'),/four keys and one shared value/)
    assert.match(await text('#calc'),/Individual stream gates unavailable/)
    await escape()
    await pick('Engram gate · S3',2)
    assert.equal(await text('#proven'),'Recorded lookup + diagram')
    assert.equal(await text('#value'),'S3 + gate × value')
    await page.selectOption('#engramStream','')
    await settled()
    assert.equal(await text('#quantity'),'Engram lookup')
  }
  for(const resume of [false,true]){
    await open('trace=deepseek&step=35&layer=1&expert=106')
    if(resume)await page.click('#play')
    await act('bioplay')
    await escape()
    assert.equal(await page.getAttribute('#play','aria-pressed'),String(resume))
  }
  assert.deepEqual(errors,[])
})
