// Pre-fight intro card: KAIJU CLASH title -> split-screen name card with a VS slam -> FIGHT! sunburst.
// Pure DOM/CSS (styles in css/style.css under .intro). Tap anywhere (or call skip()) to cut it short.
// playIntro({ label, left: { name, sub }, right: { name, sub } }) -> { done: Promise, skip() }
export const INTRO_MS = 6300;

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);

function stars(n) {
  let h = '';
  for (let i = 0; i < n; i++) {
    const s = (Math.random() * 2.2 + 0.8).toFixed(1);
    h += `<i style="left:${(Math.random() * 100).toFixed(1)}%;top:${(Math.random() * 100).toFixed(1)}%;width:${s}px;height:${s}px;animation-delay:${(-Math.random() * 3).toFixed(2)}s"></i>`;
  }
  return h;
}

export function playIntro({ label = '', left = {}, right = {} } = {}) {
  const el = document.createElement('div');
  el.className = 'intro';
  const side = (f, cls) => `<div class="in-side ${cls}" style="--n:${Math.max(6, String(f.name || '').length)}">
      <div class="in-name">${esc(f.name)}</div><div class="in-sub">${esc(f.sub)}</div></div>`;
  el.innerHTML = `
    <div class="in-title"><div class="in-stars">${stars(70)}</div>
      <div class="in-zoom">KAIJU</div>
      <div class="in-logo"><b>KAIJU</b><b class="clash">CLASH</b><span>${esc(label)}</span></div>
    </div>
    <div class="in-flash"></div>
    <div class="in-vs">
      <div class="in-panel p0"><div class="in-stars">${stars(35)}</div></div>
      <div class="in-panel p1"><div class="in-stars">${stars(35)}</div></div>
      ${side(left, 's0')}${side(right, 's1')}
      <div class="in-vsword">VS</div>
    </div>
    <div class="in-fight"><div class="in-rays"></div><div class="in-fightword">FIGHT!</div></div>
    <div class="in-tap">tap to skip</div>`;
  document.body.appendChild(el);

  let finish, timer, ended = false;
  const done = new Promise((r) => (finish = r));
  const end = (fast) => {
    if (ended) return; ended = true;
    clearTimeout(timer);
    el.classList.add(fast ? 'out-fast' : 'out');
    setTimeout(() => el.remove(), fast ? 260 : 10);
    finish();
  };
  el.addEventListener('pointerdown', () => end(true));
  timer = setTimeout(() => end(false), INTRO_MS);
  return { done, skip: () => end(true) };
}
