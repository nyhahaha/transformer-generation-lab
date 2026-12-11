const get = id => document.getElementById(id);
const tabs = [get('lesson-tab'), get('overview-tab')];
function showView(overview, focus = false) {
  tabs.forEach((tab, index) => {
    const selected = index === Number(overview);
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
  });
  get('lesson-panel').hidden = overview;
  get('overview-panel').hidden = !overview;
  document.querySelector('.workspace-scroll').scrollTop = 0;
  if (focus) tabs[Number(overview)].focus({ preventScroll: true });
  window.dispatchEvent(new Event('resize'));
}
tabs.forEach((tab, index) => {
  tab.addEventListener('click', () => showView(Boolean(index)));
  tab.addEventListener('keydown', event => {
    if (['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) {
      event.preventDefault();
      showView(event.key === 'End' || (event.key !== 'Home' && index === 0), true);
    }
  });
});
document.addEventListener('lab:show-lesson', () => showView(false));
const inspector = document.querySelector('.inspector');
const inspectorHome = inspector.parentElement;
get('settings-open').addEventListener('click', () => {
  get('settings-slot').append(inspector);
  get('settings-dialog').showModal();
});
get('settings-close').addEventListener('click', () => get('settings-dialog').close());
get('settings-dialog').addEventListener('close', () => inspectorHome.append(inspector));
window.addEventListener('resize', () => {
  if (innerWidth > 1000 && get('settings-dialog').open) get('settings-dialog').close();
});
get('sample-link').addEventListener('click', () => showView(false));
get('return-lesson').addEventListener('click', () => showView(false, true));
get('about-open').addEventListener('click', () => get('about-dialog').showModal());
get('about-close').addEventListener('click', () => get('about-dialog').close());
get('about-dialog').addEventListener('click', event => {
  if (event.target === get('about-dialog')) {
    const rect = event.target.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) event.target.close();
  }
});
document.addEventListener('keydown', event => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || document.querySelector('dialog[open]') || get('lesson-panel').hidden) return;
  if (event.target.closest('input,select,textarea,button,a,summary,[contenteditable="true"],[role="tablist"]')) return;
  if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
    event.preventDefault();
    get(event.key === 'ArrowRight' ? 'next' : 'previous').click();
  }
});
