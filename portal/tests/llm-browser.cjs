// Run with the same dedicated browser and local server as reader-browser.cjs.
const assert = require('node:assert/strict');
const {chromium} = require(process.argv[2] || 'playwright-core');
const base = process.env.PORTAL_TEST_URL || 'http://127.0.0.1:8767/';
(async () => {
  const browser = await chromium.connectOverCDP(process.argv[3] || 'http://127.0.0.1:9223');
  const context = await browser.newContext({viewport:{width:360,height:800}, hasTouch:true,
    permissions:['clipboard-read','clipboard-write']});
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  const fit = async () => assert.ok(await page.evaluate(() =>
    document.documentElement.scrollWidth <= innerWidth + 1), page.url());
  try {
    await page.goto(base+'#/home');
    await page.waitForSelector('.companion-cover');
    await page.locator('#menu-button').tap();
    const lab = page.getByRole('link', {name:'LLM training lab', exact:true});
    assert.equal(await lab.count(), 1, 'LLM lab is reachable from the mobile drawer');
    await lab.tap();
    await page.waitForSelector('.lab-path');
    assert.equal(await page.locator('#menu-button').getAttribute('aria-expanded'), 'false');
    assert.equal(await lab.getAttribute('aria-current'), 'page');
    await page.locator('#menu-button').tap();
    await lab.tap();
    assert.equal(await page.locator('#menu-button').getAttribute('aria-expanded'), 'false', 'Reselecting the current page closes the drawer');
    await page.locator('.lab-path a[href*="06-online"]').tap();
    await page.waitForSelector('.rollout');
    await page.getByRole('button', {name:'Sample 2, 16', exact:true}).tap();
    assert.match(await page.locator('.rollout output').innerText(), /1 − 0 = \+1/);
    await page.getByLabel('Reward format alone').check();
    assert.match(await page.locator('.rollout output').innerText(), /1 − 2\/3 = \+1\/3/);
    await page.getByRole('button', {name:'Sample 3, 36', exact:true}).tap();
    assert.match(await page.locator('.rollout output').innerText(), /wrong/);
    await page.getByLabel('Reward format alone').uncheck();
    assert.match(await page.locator('.rollout output').innerText(), /0 − 1\/3 = −1\/3/);
    for (const width of [320,375,768,1440]) {
      await page.setViewportSize({width,height:800});
      await fit();
      if (process.argv[4]) {
        const Axe = require(process.argv[4]).default;
        const scan = await new Axe({page}).withTags(['wcag2a','wcag2aa','wcag21aa']).analyze();
        assert.deepEqual(scan.violations.map(v => [v.id,v.nodes.map(n => n.target)]), []);
      }
    }
    await page.setViewportSize({width:320,height:760});
    const command = page.locator('#article pre').filter({hasText:'python -m llm_lab.rloo'}).first();
    await command.locator('.code-copy').tap();
    const copy = await page.evaluate(() => navigator.clipboard.readText());
    assert.match(copy, /python -m llm_lab.rloo .*--adapter runs\/sft/);
    assert.doesNotMatch(copy, /Copied|Copy$/);
    const jump = page.getByLabel('Jump to section', {exact:true});
    await jump.waitFor({state:'visible'});
    await jump.selectOption({index:2});
    await page.waitForFunction(() => document.activeElement.id === new URLSearchParams(location.hash.split('?')[1]).get('section'));
    assert.equal(await page.locator('.rollout [aria-pressed=true]').count(), 1);
    await page.getByRole('button', {name:'Next section',exact:true}).tap();
    assert.equal(await jump.evaluate(s => s.selectedIndex), 3);
    await page.getByRole('button', {name:'Previous section',exact:true}).tap();
    assert.equal(await jump.evaluate(s => s.selectedIndex), 2);
    await page.setViewportSize({width:768,height:1024});
    const last = (await jump.locator('option').count())-1;
    await jump.selectOption({index:last});
    await page.waitForFunction(() => document.activeElement.id === new URLSearchParams(location.hash.split('?')[1]).get('section'));
    assert.equal(await jump.evaluate(s => s.selectedIndex), last, 'Short final section can be reached on a tall screen');
    assert.ok(await page.getByRole('button',{name:'Next section',exact:true}).isDisabled());
    await page.setViewportSize({width:320,height:760});
    await page.getByRole('button',{name:'Back to lesson top'}).tap();
    await page.waitForFunction(() => scrollY < 5);
    await page.locator('.lab-path select').selectOption({label:'RTX 5090 setup'});
    await page.waitForURL(/llm-lab-nvidia/);
    await page.waitForSelector('.lab-path');
    await fit();
    const download = page.waitForEvent('download');
    await page.locator('.lab-path a[download]').tap();
    assert.equal((await download).suggestedFilename(),'week-20.zip');
    await page.goto(base+'#/lesson/20?view=guide');
    await page.waitForSelector('#article a[href*="06-online"]');
    await page.locator('#article h2').nth(3).scrollIntoViewIfNeeded();
    await jump.waitFor({state:'visible'});
    await page.goto(base+'#/home');
    await page.waitForSelector('.companion-cover');
    assert.equal(await jump.count(), 0);
    assert.deepEqual(errors, []);
    console.log('PASS mobile LLM lab, recorded rewards, section navigation, copying and download');
  } finally {
    await context.close();
    await browser.close();
  }
})().catch(e => {console.error(e); process.exitCode=1;});
