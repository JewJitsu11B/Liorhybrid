// Render poster_v2.html to poster_v2.png (1x) and poster_v2@2x.png (2x) with Playwright/Chromium.
// Also writes boxes.json: the rendered bounding box of every text line (for fit checks).
const { chromium } = require('playwright');
const path = require('path');
const fs = require('fs');
(async () => {
  const url = 'file://' + path.join(__dirname, 'poster_v2.html');
  const browser = await chromium.launch();
  for (const [dsf, out] of [[1, 'poster_v2.png'], [2, 'poster_v2@2x.png']]) {
    const page = await browser.newPage({ viewport: { width: 1320, height: 1967 }, deviceScaleFactor: dsf });
    await page.goto(url);
    await page.waitForFunction(() => window.__ready === true);
    await page.waitForTimeout(200);
    if (dsf === 1) {
      const boxes = await page.$$eval('.ln,.blk .it', els => els.map(e => {
        const r = e.getBoundingClientRect();
        return { patch: e.dataset.patch || e.parentElement.dataset.patch, text: e.textContent, x0: r.left, y0: r.top, x1: r.right, y1: r.bottom };
      }));
      fs.writeFileSync(path.join(__dirname, 'boxes.json'), JSON.stringify(boxes, null, 1));
    }
    await page.screenshot({ path: path.join(__dirname, out), clip: { x: 0, y: 0, width: 1320, height: 1967 } });
    await page.close();
  }
  await browser.close();
  console.log('rendered poster_v2.png and poster_v2@2x.png');
})();
