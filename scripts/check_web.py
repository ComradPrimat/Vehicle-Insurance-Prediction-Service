"""Run against the running service; requires dev extras and Chromium/Brave."""
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

url=os.environ.get('BASE_URL','http://127.0.0.1:8007')
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=os.environ.get('BROWSER_PATH','/usr/bin/brave-browser'),headless=True,args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1100,'height':1000})
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto(url)
    page.locator('#health').filter(has_text='готова').wait_for()
    with page.expect_response('**/api/predict') as response:
        page.get_by_role('button',name='Рассчитать Response').click()
    assert response.value.status==200
    prediction=response.value.json()
    assert 0<=prediction['probability']<=1
    page.locator('#result').filter(has_text='Вероятность отклика').wait_for()
    assert f"{prediction['probability']*100:.2f}%" in page.locator('#result').inner_text()
    page.locator('[name=Previously_Insured]').select_option('1')
    with page.expect_response('**/api/predict') as changed:
        page.get_by_role('button',name='Рассчитать Response').click()
    assert changed.value.status==200
    assert changed.value.json()['probability']!=prediction['probability']
    Path('runtime').mkdir(exist_ok=True)
    page.screenshot(path='runtime/web-desktop.png',full_page=True)
    page.set_viewport_size({'width':390,'height':844})
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth'), 'Horizontal overflow on mobile'
    page.screenshot(path='runtime/web-mobile.png',full_page=True)
    assert not errors,errors
    print({'web':'PASS','mobile':'PASS','js_errors':errors,'default_prediction':prediction,'changed_prediction':changed.value.json()})
    browser.close()
