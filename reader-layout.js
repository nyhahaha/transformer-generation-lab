// The central paper reaches the viewport edge; its sidebars keep their layout.
const panel=document.querySelector('.workspace-panel');
function fitReader(){
  const height=Math.max(1,window.innerHeight-panel.getBoundingClientRect().top);
  panel.style.setProperty('--reader-height',`${height}px`);
}
const observer=new ResizeObserver(fitReader);
for(const selector of ['.top','.workspace-heading','.experiment-toolbar','.model-bar','.workbench']){
  const element=document.querySelector(selector);if(element)observer.observe(element);
}
window.addEventListener('resize',fitReader);
window.addEventListener('pageshow',fitReader);
fitReader();
