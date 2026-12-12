// Reader journeys use a fresh context; no existing learner storage is read.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {chromium}=require(process.argv[2]||'playwright-core');
const base=process.env.PORTAL_TEST_URL||'http://127.0.0.1:18767/',out=process.env.PORTAL_QA_DIR||'/tmp/studyrl-reader-qa';
(async()=>{
 fs.mkdirSync(out,{recursive:true});const browser=await chromium.connectOverCDP(process.argv[3]||'http://127.0.0.1:9234');
 const context=await browser.newContext({viewport:{width:1440,height:1000},reducedMotion:'reduce',permissions:['clipboard-read','clipboard-write']});
 const page=await context.newPage(),checks=[],measurements=[],errors=[],failed=[],accessibility=[];
 page.on('pageerror',e=>errors.push(e.message));page.on('response',r=>{if(r.status()>=400)failed.push({status:r.status(),url:r.url()});});
 const go=async route=>{await page.goto(base+'#/'+route);await page.waitForSelector('#article,.lesson-project');await page.waitForFunction(()=>!document.querySelector('.loading'));assert.equal(await page.locator('.error-panel').count(),0);};
 const check=async(name,fn)=>{await fn();checks.push(name);console.log('PASS',name);};
 try{
  await check('substantive reading begins in the first viewport on desktop, tablet and phones',async()=>{
   for(const width of [320,390,768,1024,1440]){await page.setViewportSize({width,height:844});await go('lesson/09?view=lecture');const article=await page.locator('.article').boundingBox();assert.ok(article.y<560,width+'px: article at '+article.y);assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),true);assert.equal(await page.locator('.lesson-meta-panel').getAttribute('open'),null);assert.equal(await page.locator('.reader-settings').getAttribute('open'),null);measurements.push({width,articleY:article.y});await page.screenshot({path:path.join(out,'reader-'+width+'.png')});}
   const article=await page.locator('.article').boundingBox(),journey=await page.locator('.lesson-journey').boundingBox();assert.ok(journey.y>=article.y+article.height);assert.equal(await page.locator('.lesson-materials .tabbar a').count(),5);
  });
  await check('learning objectives keep list markers and short notation stays inline',async()=>{
   await page.setViewportSize({width:390,height:844});
   await go('lesson/09?view=lecture');
   await page.evaluate(()=>document.fonts.ready);
   const objectives=page.locator('.article ol').first();
   assert.equal(await objectives.evaluate(e=>getComputedStyle(e).listStyleType),'decimal');
   const pi=page.locator('.math.inline').filter({has:page.locator('annotation',{hasText:/^\\pi_\{/})}).first();
   assert.ok(await pi.count());
   assert.equal(await pi.evaluate(e=>e.scrollWidth<=e.clientWidth+1),true);
   assert.equal(await pi.getAttribute('tabindex'),null);
  });
  await check('all five materials remain available through an explicit native mobile selector',async()=>{
   await page.setViewportSize({width:390,height:844});await go('lesson/09?view=lecture');assert.equal(await page.locator('#lesson-material option').count(),5);assert.equal(await page.locator('#lesson-material').inputValue(),'lecture');assert.equal(await page.locator('.tabbar').isVisible(),false);
   await page.locator('#lesson-material').selectOption('workbook');await page.waitForSelector('.notebook-cell');assert.ok(page.url().includes('view=workbook'));assert.equal(await page.evaluate(()=>document.activeElement.id),'lesson-material');assert.equal(await page.locator('#lesson-material').inputValue(),'workbook');
   await page.locator('#lesson-material').selectOption('project');await page.waitForSelector('.lesson-project');assert.ok(await page.locator('.source-grid a').count()>0);assert.equal(await page.evaluate(()=>document.activeElement.id),'lesson-material');
  });
  await check('resources stay compact but expose prerequisite, PDF and complete bundle links',async()=>{
   await go('lesson/09?view=lecture');await page.locator('.lesson-meta-panel>summary').focus();await page.keyboard.press('Enter');assert.equal(await page.locator('.lesson-meta a[href*="lesson/07"]').isVisible(),true);assert.equal(await page.locator('.lesson-meta a[href*="asset/"]').isVisible(),true);assert.equal(await page.locator('.lesson-meta a[href*="downloads"]').isVisible(),true);assert.equal(await page.locator('.statistical-thread a').count(),1);
  });
  await check('section tools preserve clean heading names, keyboard bookmarking and exact links',async()=>{
   await page.setViewportSize({width:1440,height:1000});await go('lesson/09?view=guide');await page.waitForSelector('.mermaid svg');const heading=page.locator('.section-heading h2').first(),tools=page.locator('.section-actions').first();assert.ok(!/LinkSave|Save section|Copy section/.test(await heading.textContent()));
   await tools.locator('summary').focus();await page.keyboard.press('Enter');await page.keyboard.press('Tab');assert.equal(await page.locator(':focus').textContent(),'Copy section link');await page.keyboard.press('Tab');assert.equal(await page.locator(':focus').textContent(),'Save section');await page.keyboard.press('Enter');assert.equal(await tools.getAttribute('open'),null);assert.equal(await tools.locator('summary').evaluate(e=>e===document.activeElement),true);await tools.locator('summary').click();await tools.locator('button').first().click();const copied=await page.evaluate(()=>navigator.clipboard.readText());assert.ok(copied.includes('lesson/09?view=guide&section='));await page.goto(copied);await page.waitForSelector('#article');await page.waitForTimeout(120);assert.equal(await page.evaluate(()=>document.activeElement.id),new URLSearchParams(copied.split('?')[1]).get('section'));
  });
  await check('long equations show a visible overflow cue and support arrow-key reading',async()=>{
   await page.setViewportSize({width:390,height:844});await go('lesson/09?view=lecture');const block=page.locator('.equation-block[data-overflow="true"]').first();await block.waitFor();await block.scrollIntoViewIfNeeded();const equation=block.locator('.katex-display');assert.equal(await block.locator('.math-overflow-hint').isVisible(),true);assert.equal(await equation.getAttribute('tabindex'),'0');await equation.focus();const before=await equation.evaluate(e=>e.scrollLeft);await page.keyboard.press('ArrowRight');await page.waitForTimeout(180);assert.ok(await equation.evaluate(e=>e.scrollLeft)>before);assert.equal(await equation.evaluate(e=>e===document.activeElement),true);await page.screenshot({path:path.join(out,'math-overflow-mobile.png')});
   await page.setViewportSize({width:320,height:844});await go('lesson/09?view=lecture');await page.locator('.reader-settings>summary').click();await page.locator('[data-reading-size]').selectOption('130');await page.locator('.reader-settings>summary').click();assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),true);assert.ok(await page.locator('.equation-block[data-overflow="true"]').count()>0);
  });
  await check('notebook preview makes the local Jupyter handoff and reference provenance explicit',async()=>{
   await page.setViewportSize({width:390,height:844});await go('lesson/01?view=workbook');assert.match(await page.locator('.notebook-bridge').innerText(),/local Jupyter/);assert.equal(await page.locator('.notebook-bridge a[download][href$=".zip"]').isVisible(),true);assert.equal(await page.locator('.notebook-options').getAttribute('open'),null);assert.equal(await page.locator('.execution-receipt').getAttribute('open'),null);assert.match(await page.locator('.execution-receipt>summary').innerText(),/check your own implementation/);await page.locator('.execution-receipt>summary').click();assert.match(await page.locator('.execution-receipt').innerText(),/does not establish your implementation/);await page.locator('.execution-receipt>summary').click();await page.screenshot({path:path.join(out,'notebook-mobile.png')});
   const figure=page.locator('.notebook-result').last();await figure.scrollIntoViewIfNeeded();await figure.locator('img').evaluate(async e=>{await e.decode();});await page.screenshot({path:path.join(out,'notebook-result-mobile.png')});const enlarge=figure.locator('.figure-zoom');const zoom=await enlarge.count()?enlarge:figure.locator('xpath=following-sibling::button[contains(@class,"figure-zoom")]').first();await zoom.click();await page.waitForSelector('.figure-dialog[open]');await page.keyboard.press('Escape');await page.waitForSelector('.figure-dialog',{state:'detached'});assert.equal(await zoom.evaluate(e=>e===document.activeElement),true);
   await go('lesson/01?view=workbook&cell=1');await page.waitForTimeout(120);assert.equal(await page.evaluate(()=>document.activeElement.id),'cell-1');const cell=await page.locator('#cell-1').boundingBox();assert.ok(cell.y>=0&&cell.y<180);
  });
  await check('reading preferences and section backups survive the redesigned controls',async()=>{
   await page.setViewportSize({width:1440,height:1000});await go('lesson/09?view=guide');await page.locator('.reader-settings>summary').click();assert.equal(await page.locator('[data-reading-size]').inputValue(),'130');await page.locator('[data-reading-width]').selectOption('wide');await page.goto(base+'#/progress');await page.waitForSelector('.saved-item');assert.equal(await page.locator('.saved-item').count(),1);await page.locator('.saved-item a').click();await page.waitForSelector('#article');assert.equal(await page.locator('[data-reading-width]').inputValue(),'wide');
   if(page.locator('#main').ariaSnapshot)fs.writeFileSync(path.join(out,'reader-accessibility-tree.txt'),await page.locator('#main').ariaSnapshot());
  });
  if(process.argv[4])await check('reader controls, disclosures and long mathematics pass automated AA scans',async()=>{
   const Axe=require(process.argv[4]).default;for(const width of [320,390,768,1440])for(const route of ['lesson/09?view=lecture','lesson/01?view=workbook']){await page.setViewportSize({width,height:1000});await go(route);const result=await new Axe({page}).withTags(['wcag2a','wcag2aa','wcag21aa']).analyze();accessibility.push({width,route,violations:result.violations});}assert.equal(accessibility.reduce((n,r)=>n+r.violations.length,0),0);
  });
  assert.deepEqual(errors,[]);assert.deepEqual(failed,[]);
 }finally{fs.writeFileSync(path.join(out,'reader-results.json'),JSON.stringify({checks,measurements,errors,failed,accessibility},null,2));await context.close();await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
