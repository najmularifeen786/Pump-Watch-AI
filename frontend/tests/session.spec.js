import {test,expect} from '@playwright/test'

test('rechecking health during model-info cannot strand Checking',async({page})=>{
  let release
  const paused = new Promise(resolve=>{release=resolve})
  await page.route('**/model-info',async route=>{await paused; await route.continue()},{times:1})
  await page.goto('/')
  await page.getByText('API online').click()
  release()
  await expect(page.getByText('XGBoost')).toBeVisible()
  await expect(page.locator('.health')).toHaveText('API online',{timeout:3000})
})

test('two complete inspections agree with live responses and stay isolated', async({page})=>{
  await page.setViewportSize({width:1440,height:980})
  const watch = name=>page.waitForResponse(r=>r.url().endsWith('/api/v1/'+name))
  const info=watch('model-info')
  await page.goto('/')
  const model=await (await info).json()
  await expect(page.locator('.metadata')).toContainText(model.algorithm)
  await expect(page.locator('.metadata')).toContainText(String(model.transformed_features))
  await expect(page.locator('.hero')).toBeVisible()
  let prior
  for(const repeat of [false,true]){
    await page.getByText('New assessment').click()
    if(!repeat) await page.getByText('Load sample').click()
    else {
      await page.getByLabel('Population unknown').check()
      await page.getByLabel('Permit unknown').check()
      await page.locator('#ward').fill('Novel ward')
      await page.locator('#water_quality').fill('unknown')
      await page.locator('#construction_year').fill('0')
    }
    const p=watch('predict'), r=watch('reliability')
    await page.getByText('Run assessment').click()
    const [pred,rel]=await Promise.all([p,r])
    const body=pred.request().postDataJSON()
    expect(Object.keys(body)).toHaveLength(23)
    expect(rel.request().postDataJSON()).toEqual(body)
    if(repeat) expect(body).toMatchObject({population:null,permit:null,water_quality:'unknown'})
    const d=await pred.json(), a=await rel.json()
    expect(a).toMatchObject(d)
    await expect(page.locator('.decision h2')).toHaveText(d.prediction)
    expect(Object.keys(d.probabilities)).toEqual(model.classes)
    const pct=v=>(100*v).toFixed(2)+'%'
    for(const [i,key] of model.classes.entries()){
      const row=page.locator('.bar').nth(i)
      await expect(row.locator('span')).toHaveText(key)
      await expect(row.locator('b')).toHaveText(pct(d.probabilities[key]))
    }
    await expect(page.locator('.shap')).toHaveCount(0)
    await expect(page.locator('dl').first().locator('dd')).toHaveText([
      pct(a.confidence),a.entropy.toFixed(4)+' nats',pct(a.margin),pct(a.decision_probability)])
    await expect(page.getByText(/cutoff is illustrative/)).toBeVisible()
    await expect(page.getByText(a.review?/Human review recommended/:/No review flag/)).toBeVisible()
    expect(a.ood_flag).toBe(repeat)
    for(const reason of a.ood_reasons) await expect(page.getByText(reason,{exact:true})).toBeVisible()
    if(repeat){
      expect(d.probabilities).not.toEqual(prior)
      expect(a.missing_fields).toEqual(expect.arrayContaining(['population','permit']))
      expect(a.missing_fields).not.toContain('water_quality')
    }
    prior=d.probabilities
    const x=watch('explain')
    await page.getByText('Explain prediction').click()
    const explanation=await x
    expect(explanation.request().postDataJSON()).toEqual(body)
    const e=await explanation.json()
    expect(e).toMatchObject(d)
    await expect(page.locator('.shap span')).toHaveText(e.contributions.map(c=>c.feature))
    const values=await page.locator('.shap b').allTextContents()
    e.contributions.forEach((c,i)=>expect(Number(values[i])).toBeCloseTo(c.value,4))
    await expect(page.locator('dl').last().locator('dd')).toHaveText([String(e.background_size),
      ...[e.empirical_base,e.contribution_sum,e.raw_margin].map(v=>v.toFixed(5))])
    await expect(page.getByText(/Maximum reconstruction error/)).toContainText(e.max_reconstruction_error.toExponential(2))
    await page.getByRole('link',{name:'Dashboard'}).click()
    await expect(page.locator('.hero')).toBeVisible()
  }
})
