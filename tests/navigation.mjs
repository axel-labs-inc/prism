// Run after node build.mjs. Set PLAYWRIGHT_CORE to a local playwright-core
// installation and CHROME to a Chromium executable. No test API ships in Prism.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const { PLAYWRIGHT_CORE, CHROME } = process.env
test('3D navigation keeps the pointer, level and recording stable', {skip: !PLAYWRIGHT_CORE || !CHROME}, async t => {
  const { chromium } = createRequire(import.meta.url)(PLAYWRIGHT_CORE)
  const browser = await chromium.launch({ executablePath: CHROME })
  t.after(() => browser.close())
  const page = await browser.newPage({ viewport: { width: 1500, height: 930 }, reducedMotion: 'reduce' })
  page.setDefaultTimeout(8000)
  const errors = []
  page.on('pageerror', e => errors.push(e.message))
  // Read the real projection in the test page only. Use browser input for every change.
  const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8').replace('window.__PRISM_READY=', `
    window.cameraSample=()=>({yaw,tilt,panX,panY,zoom,verifyOpen,vcOpen,stageClock,
      view,layer,playing,at,ready:!changed&&!redraw,right:inset.r,plate27:project([plate(26),0,0]),
      lm:project([plate(39)+1.89,0,0]),
      channels:picks.filter(m=>m.userData.title==='SiLU(gate) ⊙ up').map(m=>project(m.position.toArray()))[0]})
    window.__PRISM_READY=`)
  await page.route('**/*', route => {
    const { pathname } = new URL(route.request().url())
    if (pathname === '/') return route.fulfill({ contentType:'text/html', body:html })
    if (/^\/traces\/\w+\.json$/.test(pathname)) return route.fulfill({ path:fileURLToPath(new URL('..'+pathname, import.meta.url)) })
    return route.fulfill({ status:204 })
  })
  const open = async query => {
    await page.goto('http://localhost/?'+query)
    await page.waitForFunction(() => window.__PRISM_READY)
    await page.waitForFunction(() => window.cameraSample().lm.every(Number.isFinite))
  }
  const sample = () => page.evaluate(() => window.cameraSample())
  const wheel = async (x,y,d) => { await page.mouse.move(x,y); await page.mouse.wheel(0,d) }
  await open('trace=deepseek4&step=210')
  await page.mouse.move(600,420)
  await page.mouse.down()
  await page.mouse.move(548,430)
  await page.keyboard.down('Shift')
  await page.mouse.move(598,490)
  await page.keyboard.up('Shift')
  await page.mouse.move(580,500)
  await page.mouse.up()
  await page.waitForFunction(() => cameraSample().panY === 60)
  const drag = await sample()
  assert.equal(drag.panX,50)
  assert.ok(Math.abs(drag.yaw-.30)<1e-6 && Math.abs(drag.tilt-.20)<1e-6)

  await page.click('[data-verify]')
  await page.waitForFunction(() => cameraSample().vcOpen === 1 && Math.abs(cameraSample().yaw-.2)<1e-6)
  const initial = await sample()
  await wheel(552,420,-350)
  await page.waitForFunction(() => cameraSample().zoom > 2)
  const close = await sample()
  for (const [i,px] of [552,420].entries()) {
    assert.ok(Math.abs(close.lm[i] - px - (initial.lm[i] - px)*close.zoom) < .01)
  }
  await wheel(552,420,-150)
  await page.waitForFunction(() => cameraSample().zoom > 3)
  assert.ok((await sample()).verifyOpen)
  await wheel(552,420,1600)
  await page.waitForFunction(() => cameraSample().zoom === .72)
  await wheel(552,420,120)
  await page.waitForFunction(() => !cameraSample().verifyOpen)
  await page.waitForTimeout(250)
  await wheel(552,420,1500)
  await page.waitForFunction(() => cameraSample().zoom < .6)
  const { lm:[x,y], stageClock } = await sample()
  await page.mouse.click(x,y)
  await page.waitForSelector('#scope[data-view="lens"]')
  await page.keyboard.press('Escape')
  await page.waitForSelector('body.run')
  assert.equal((await sample()).stageClock,stageClock)

  await open('trace=deepseek&layer=24&step=1&view=1&micro=expert')
  await page.waitForFunction(() => cameraSample().channels)
  const [u,v] = (await sample()).channels.map(Math.round)
  await wheel(u,v,-450)
  await page.waitForFunction(() => cameraSample().zoom > 2)
  await wheel(u,v,-650)
  await page.waitForFunction(() => cameraSample().zoom === 10)
  assert.ok(await page.isHidden('#scope'))
  await page.waitForTimeout(250)
  await wheel(u,v,-100)
  await page.waitForSelector('#scope:not([hidden])')
  assert.equal(await page.textContent('#quantity'),'SwiGLU channels')
  await open('trace=microscope&layer=27&step=20')
  const initialStep=(await sample()).at
  const toggle=page.locator('#panelToggle')
  await toggle.click()
  await page.waitForFunction(()=>cameraSample().right===0)
  assert.equal(await toggle.getAttribute('aria-expanded'),'false')
  assert.ok(await page.locator('aside').evaluate(el=>el.inert))
  assert.equal((await sample()).at,initialStep)
  await toggle.press('Space')
  await page.waitForFunction(()=>cameraSample().right>300)
  assert.equal((await sample()).playing,false)

  await page.click('#play')
  const token=await page.locator('.tag.input').boundingBox()
  await page.mouse.click(token.x+token.width/2,token.y+token.height/2)
  await page.waitForSelector('#scope[data-view="lookup"]')
  const advancing=async()=>{
    const {at,playing}=await sample()
    assert.ok(playing)
    await page.waitForFunction(i=>cameraSample().at!==i,at)
  }
  await advancing()
  await page.click('#axes [data-turn="1"]')
  await toggle.click()
  await advancing()
  await page.keyboard.press('Escape')
  await page.waitForFunction(()=>cameraSample().ready&&cameraSample().right===0&&document.querySelector('#scope').hidden)
  const [px,py]=(await sample()).plate27
  await wheel(px,py,-1150)
  await page.waitForFunction(()=>cameraSample().zoom===10)
  assert.equal((await sample()).view,0)
  await page.waitForSelector('#tip .cue:visible')
  assert.match(await page.textContent('#tip .cue'),/Scroll or click to open L27/)
  // Dispatch a continuous wheel burst in one task so a slow GPU cannot
  // accidentally insert the 200 ms break the old handler required.
  await page.evaluate(([x,y])=>{
    const roll=(deltaY,ctrlKey=false)=>document.querySelector('#gl').dispatchEvent(
      new WheelEvent('wheel',{clientX:x,clientY:y,deltaY,ctrlKey,cancelable:true}))
    roll(-10,true)
    for(let i=0;i<4;i++)roll(-32)
  },[px,py])
  await page.waitForFunction(()=>cameraSample().view===1)
  assert.equal((await sample()).layer,26)
  await advancing()
  await page.click('#play')
  await page.click('nav [data-view="0"]')
  assert.equal((await sample()).playing,false)
  assert.deepEqual(errors,[])
})
