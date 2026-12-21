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
  for(const [title,action] of [['Neural model','scores'],['Host RAM · Engram','engram1'],['Shared KV cache','kvSource14']]){
    await pick(title)
    assert.equal(await text('#quantity'),title)
    await act(action)
    if(action==='engram1')await act('engram14')
    await escape()
    assert.equal(await text('#quantity'),title)
    assert.match(await text('#context'),/L10 /)
    await escape()
  }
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
  await open('trace=microscope&step=29&layer=18&micro=state')
  for(const name of ['Decay α','Write gate β','Readout']){
    await pick(name)
    assert.equal(await text('#quantity'),name)
    await act('stateGrid')
    assert.equal(await text('#quantity'),'Recurrent state')
    await escape()
    assert.equal(await text('#quantity'),name)
    await escape()
  }
  await open('trace=microscope&step=29&layer=20&micro=state')
  for(const n of [1,8,9,16]){
    await pick('Query head '+n)
    assert.equal(await text('#value'),'KV head '+(n<=8?1:2))
    await escape()
  }
  assert.deepEqual(errors,[])
})
