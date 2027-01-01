(() => {
  const menu = document.getElementById('menu');
  const fly = document.getElementById('fly');
  const progress = document.getElementById('progress');
  const language = document.getElementById('lang');
  const alternate = language.getAttribute('href');
  const zh = document.documentElement.lang.startsWith('zh');
  const locale = zh ? 'zh' : 'en';
  const sections = [...document.querySelectorAll('main section[id]')];
  const chapters = [...fly.querySelectorAll('a')];
  const header = document.querySelector('header');
  try { localStorage.setItem('wl_lang', locale); } catch {}

  // Local Flask can also serve the report without a parent site.
  if (location.pathname.split('/').length === 2) {
    for (const link of document.querySelectorAll('[data-worldleap]')) {
      link.href = new URL(link.getAttribute('href'), 'https://worldleap-ai.github.io/Leap-OS-Preview/').href;
    }
  }

  function setMenu(open) {
    menu.setAttribute('aria-expanded', String(open));
    fly.hidden = !open;
  }
  menu.addEventListener('click', () => setMenu(fly.hidden));
  document.addEventListener('click', event => {
    if (!menu.contains(event.target)) setMenu(false);
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !fly.hidden) {
      setMenu(false);
      menu.focus();
    }
  });
  header.addEventListener('focusout', event => {
    if (!header.contains(event.relatedTarget)) setMenu(false);
  });

  function position() {
    const threshold = header.offsetHeight + Math.max(48, innerHeight * .12);
    let chapter = sections[0];
    for (const section of sections) {
      if (section.getBoundingClientRect().top <= threshold) chapter = section;
    }
    const range = Math.max(1, document.documentElement.scrollHeight - innerHeight);
    const fraction = Math.max(0, Math.min(1, scrollY / range));
    if (fraction > .998) chapter = sections[sections.length - 1];
    progress.style.transform = 'scaleX(' + fraction + ')';
    const target = document.getElementById(location.hash.slice(1));
    const anchor = target && Math.abs(target.getBoundingClientRect().top - header.offsetHeight) < Math.max(72, innerHeight * .2) ? target : chapter;
    language.href = alternate + (anchor === sections[0] ? '' : '#' + anchor.id);
    for (const link of chapters) {
      if (link.hash === '#' + chapter.id) link.setAttribute('aria-current','location');
      else link.removeAttribute('aria-current');
    }
  }
  let pending = false;
  function refresh(){
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { position(); pending = false; });
  }
  window.addEventListener('scroll', refresh, {passive:true});
  window.addEventListener('resize', refresh);
  window.addEventListener('hashchange', refresh);
  window.addEventListener('pageshow', refresh);
  language.addEventListener('click', position);
  position();
})();
