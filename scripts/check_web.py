"""Playwright smoke check of live predictions, explanation and mobile layout."""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

out = Path('runtime')
out.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, executable_path=os.getenv('BROWSER_PATH'))
    page = browser.new_page(viewport={'width': 1366, 'height': 820})
    page.set_default_timeout(6000)
    errors = []
    page.on("pageerror", lambda e: print(e))
    page.on('pageerror', lambda e: errors.append(str(e)))
    with page.expect_response('**/api/predict') as r:
        page.goto(os.getenv('BASE_URL', 'http://127.0.0.1:8007'))
    def verify(resp):
        prediction = resp.value.json()['probability']
        percent = f'{prediction * 100:.2f}%'.replace('.', ',')
        page.wait_for_function("v => document.querySelector('#value').textContent === v", arg=percent)
        return prediction
    first = verify(r)
    assert page.locator('select[name=Region_Code] option').count() == 53
    assert page.locator('select[name=Region_Code] option[value="777"]').count() == 0
    page.wait_for_function("document.querySelector('.rim').style.transform.includes('rotate')")
    before = page.locator('.rim').first.evaluate("e=>e.style.transform")
    page.wait_for_function("x=>document.querySelector('.rim').style.transform!==x",arg=before)
    assert page.locator('#light').evaluate("""e=>{
      const box=e.getBoundingClientRect(),car=e.parentElement.getBoundingClientRect();
      return Math.abs((box.x+box.width/2-car.x)/car.width-.099)<.001 &&
             Math.abs((box.y+box.height/2-car.y)/car.height-.5484)<.001;
    }""")
    page.screenshot(path=out/'web-desktop.png', full_page=True)
    with page.expect_response('**/api/predict') as r:
        page.locator('[name=Age]').fill('31')
    assert verify(r) != first
    page.locator('#tab-1').click()
    with page.expect_response('**/api/predict') as r:
        page.locator('[name=Previously_Insured]').last.click()
    insured = verify(r)
    with page.expect_response('**/api/explain') as details:
        page.locator('#why').click()
    assert details.value.json()['probability'] == insured
    page.locator('#factors i').first.wait_for()
    with page.expect_response('**/api/predict') as other:
        page.locator('#compare').click()
    assert other.value.json()['probability'] != insured
    page.locator('.comparison').wait_for()
    page.evaluate("Promise.all(document.querySelector('#reasons').getAnimations({subtree:true}).map(a=>a.finished))")
    page.screenshot(path=out/'web-explain.png')
    page.locator('#dismiss').click()
    page.locator('[name=Vehicle_Damage]').first.click()
    page.locator('#tab-2').click()
    premium = page.locator('[name=Annual_Premium]')
    assert page.locator('[name=Policy_Sales_Channel] option').count()==146
    for amount, trim in [(3000,'graphite'),(32000,'silver'),(59000,'blue'),(112284,'onyx'),(240000,'champagne')]:
        premium.fill(str(amount))
        assert page.locator('#auto').get_attribute('data-trim') == trim
    premium.fill('4000454')
    assert premium.get_attribute('aria-invalid') == 'true'
    assert page.locator('#value').inner_text() == '—'
    premium.fill('100000')
    assert 'отделка' in page.locator('#Annual_Premium-hint').inner_text()
    days=page.locator('[name=Vintage]')
    days.fill('364')
    assert days.get_attribute('aria-invalid')=='true'
    days.fill('261')
    slider=page.locator('input[type=range]').last
    assert slider.input_value()=='261'
    slider.press('ArrowRight')
    assert days.input_value()=='262'
    with page.expect_response('**/api/predict') as r:
        premium.fill('2630')
    verify(r)
    page.screenshot(path=out/'web-policy.png',full_page=True)
    page.locator('#about').click()
    page.locator('#motion').click()
    page.locator('#close').click()
    with page.expect_response('**/api/predict') as r:
        page.locator('[type=reset]').click()
    assert verify(r) == first
    for width in [320,390,768,850,851,960,1024,1440]:
        page.set_viewport_size({'width':width,'height':844})
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
        for index in (1,2,0):
            page.locator(f'#tab-{index}').click()
            assert page.locator(f'#panel-{index}').is_visible()
            assert page.locator('#profile').evaluate('e=>e.scrollWidth<=e.clientWidth+1'), (width,index)
        if width==390:
            page.screenshot(path=out/'web-mobile.png',full_page=True)
    assert not errors, errors
    print('OK',first,insured,details.value.json())
    browser.close()
