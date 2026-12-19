"""Run with Playwright for Python and Google Chrome. Fresh contexts only."""
from playwright.sync_api import sync_playwright

BASE = "https://overlkd.com/hotrod/"
# Expose the lexical state only in this page in this test context.
LUNA = """
window.probe = () => {
  const out = {species: fishTypes.length, side: movementBounds(3.2,25)};
  Object.assign(player, {x:0, z:58, pitch:0, yaw:Math.PI});
  cast(.9);
  out.cast = [getHorizontalForward().z, bobber.position.z, phase];
  hookedFish = chooseFish();
  showBite();
  hookFish();
  out.hooked = phase;
  catchFish();
  saveGame();
  out.saved = loadSave().fish.length;
  openPanel('bag');
  const coins = save.coins;
  sellAll();
  saveGame();
  out.sold = [loadSave().fish.length, loadSave().coins - coins];
  const id = save.equip.bait;
  save.owned.bait[id] = 0;
  save.coins = 9999;
  renderShop();
  out.emptyDisabled = document.querySelector('[data-buy="bait:'+id+'"]').disabled;
  return out;
};
"""
HOTROD = """() => {
  const {player:q, fishing:f, fishSystem:s, game:g, world:w, ui, autosave} = __game;
  const r = {count:s.fishes.length, deck:w.pierDeckY, terrain:w.heightAt(0,-60)};
  q.vel.set(0,0,0);
  q.keys.KeyD = true;
  q.update(.03,true);
  r.right = q.vel.dot(q._right);
  q.keys.KeyD = false;
  f.hookedFish = s.fishes[0];
  f._hookSet(f.gearStats());
  r.hooked = f.state;
  f._catchFish(f.hookedFish.species);
  autosave();
  const read = () => JSON.parse(localStorage.getItem('fishingDaysSave_v1'));
  r.saved = read().inventory.length;
  const before = g.coins;
  ui.cb.onSellAll();
  autosave();
  r.sold = [read().inventory.length, read().coins - before];
  ui.openPanel('panelPause');
  return r;
}"""


def instrument(route):
    response = route.fetch()
    route.fulfill(response=response, body=response.text() + "\n" + LUNA)


def pause(page):
    cdp = page.context.new_cdp_session(page)
    for name in ('btnResume', 'btnSave', 'btnNewGame', 'btnHelp2'):
        result = cdp.send('Runtime.evaluate', {'expression': f"document.getElementById('{name}')"})
        listeners = cdp.send('DOMDebugger.getEventListeners', {'objectId': result['result']['objectId']})
        print(name, len(listeners['listeners']), 'direct listeners')
    clock = '[__game.world.time,__game.ui.panelOpen("panelPause")]'
    print('pause before', page.evaluate(clock))
    page.wait_for_timeout(650)
    print('pause after', page.evaluate(clock))


def crate(page):
    page.evaluate("""() => {
      const g = __frostRelay.game;
      g.player.pos.copy(g.interactables.find(x => x.kind === 'crate').pos);
    }""")
    page.keyboard.down('e')
    page.wait_for_timeout(700)
    page.keyboard.up('e')
    print('Frost Relay, HOTROD', page.evaluate("""() => {
      const g = __frostRelay.game;
      return {opened:g.interactables.find(x => x.kind === 'crate').ref.opened,
              target:g.currentInteract?.kind};
    }"""))


with sync_playwright() as pw:
    browser = pw.chromium.launch(channel='chrome', headless=True)
    for game in ('fishing-luna', 'fishing-hotrod', 'frost-hotrod'):
        page = browser.new_page(viewport=dict(width=1000, height=620))
        if game == 'fishing-luna':
            page.route(BASE + 'fishing-luna/game.js', instrument)
        page.goto(BASE + game + '/', wait_until='networkidle')
        page.locator('button:visible').first.click()
        page.wait_for_timeout(650)
        if game == 'frost-hotrod':
            crate(page)
        else:
            result = page.evaluate('probe()' if game == 'fishing-luna' else HOTROD)
            print(game, result)
            if result['saved'] != 1 or result['sold'][0] or result['sold'][1] <= 0:
                raise RuntimeError('Catch, save or sale failed')
            if game == 'fishing-hotrod':
                pause(page)
        page.close()
    browser.close()
