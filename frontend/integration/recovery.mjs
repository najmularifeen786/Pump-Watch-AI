// Run from frontend/. Only processes started here are shut down.
import {spawn} from 'node:child_process'
import {once} from 'node:events'
import {createInterface} from 'node:readline'
import {resolve} from 'node:path'
import {createServer} from 'vite'
import {chromium, expect} from '@playwright/test'

const python = `
import socket, sys, threading, time, uvicorn
with socket.socket() as sock:
    sock.bind(("127.0.0.1",int(sys.argv[1])))
    server = uvicorn.Server(uvicorn.Config("backend.app.main:app",log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets":[sock]},daemon=True)
    thread.start()
    try:
        while thread.is_alive() and not server.started:
            time.sleep(.05)
        if not server.started:
            raise RuntimeError("Uvicorn did not start")
        print("READY",sock.getsockname()[1],flush=True)
        sys.stdin.readline()
    finally:
        server.should_exit=True
        thread.join(15)
        if thread.is_alive():
            raise RuntimeError("Shutdown timeout")
`
let proc, browser, vite, port=0
async function start(){
  proc=spawn(resolve('../.venv/Scripts/python.exe'),['-B','-c',python,String(port)],
    {cwd:resolve('..'),env:{...process.env,PYTHONPATH:resolve('../src')},
     stdio:['pipe','pipe','inherit'],windowsHide:true})
  const lines=createInterface({input:proc.stdout})
  const [line]=await Promise.race([once(lines,'line',{signal:AbortSignal.timeout(90000)}),
    once(proc,'exit').then(()=>['startup failed'])])
  lines.close()
  expect(line).toMatch(/^READY \d+$/)
  port=Number(line.split(' ')[1])
  console.log('Uvicorn ready',port)
}
async function stop(){
  if(!proc || proc.exitCode!==null) return
  const done=once(proc,'exit',{signal:AbortSignal.timeout(30000)})
  proc.stdin.end()
  const [code]=await done
  expect(code).toBe(0)
  proc=null
  console.log('Uvicorn stopped')
}
try {
  await start()
  process.env.API_BASE_URL='http://127.0.0.1:'+port+'/api/v1'
  vite=await createServer({server:{host:'127.0.0.1',port:0},logLevel:'silent'})
  await vite.listen()
  browser=await chromium.launch({channel:process.env.BROWSER_CHANNEL||'chrome'})
  const page=await browser.newPage()
  const errors=[]
  page.on('pageerror',e=>errors.push(e.message))
  await page.goto(vite.resolvedUrls.local[0])
  const online=()=>expect(page.locator('.health')).toHaveText('API online',{timeout:6000})
  await online()
  const doc=await page.evaluate(()=>performance.timeOrigin)
  await page.getByText('New assessment').click()
  await page.getByText('Load sample').click()
  const run=()=>page.getByText('Run assessment').click()
  await run()
  await expect(page.locator('.decision h2')).toHaveText('non functional')
  await expect(page.getByText(/No flag/)).toBeVisible()
  await page.getByText('Back to survey').click()
  await page.locator('#ward').fill('Restart probe')
  await stop()
  await run()
  await expect(page.getByText(/Cannot reach FastAPI/)).toBeVisible()
  await expect(page.locator('.health')).toHaveText('API offline')
  await expect(page.getByText('Run assessment')).toBeEnabled()
  console.log('Offline error visible, submit unlocked')
  await start()
  await expect(page.locator('#ward')).toHaveValue('Restart probe')
  await run()
  await expect(page.getByText(/ward: unseen value/)).toBeVisible()
  await online()
  expect(await page.evaluate(()=>performance.timeOrigin)).toEqual(doc)
  expect(errors).toEqual([])
  console.log('Same tab recovered with original draft and fresh OOD result')

  // Release two browser requests together. Neither response is mocked.
  const other=await browser.newPage()
  await other.goto(vite.resolvedUrls.local[0]+'#assessment')
  await other.getByText('Load sample').click()
  await other.getByText('Run assessment').click()
  const tabs=[page,other]
  let count=0, release
  const both=new Promise(resolve=>{release=resolve})
  for(const tab of tabs){
    await tab.route('**/explain',async route=>{
      if(++count===2) release()
      await both
      await route.continue()
    },{times:1})
  }
  const results=await Promise.all(tabs.map(async tab=>{
    const pending=tab.waitForResponse(r=>r.url().endsWith('/explain'))
    await tab.getByText('Explain prediction').click()
    return (await pending).status()
  }))
  expect([...results].sort()).toEqual([200,503])
  const retry=tabs[results.indexOf(503)]
  await expect(retry.getByRole('alert')).toContainText('busy')
  await expect(tabs[results.indexOf(200)].locator('.shap').first()).toBeVisible()
  await retry.getByText('Retry explain').click()
  await expect(retry.locator('.shap').first()).toBeVisible()
  console.log('Concurrent SHAP', results, 'busy tab recovered')
} finally {
  await browser?.close()
  await vite?.close()
  await stop()
}
