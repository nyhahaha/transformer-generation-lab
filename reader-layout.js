// Collapse the surrounding chrome as the central paper becomes a full-height reader.
const panel=document.querySelector('.workspace-panel');
const scroller=panel.querySelector('.workspace-scroll');
const root=document.documentElement;
const projectBar=document.querySelector('.top');
const chrome=[...document.querySelectorAll('.workspace-heading,.experiment-toolbar,.model-bar')];
const reducedMotion=matchMedia('(prefers-reduced-motion: reduce)');
const content=document.createElement('div');
content.className='reader-motion-content';
content.append(...scroller.childNodes);scroller.append(content);
let baseTop=0,navHeight=0,appliedLift=0,progress=0,frame=0,lastTime=0,chromeHidden=false,measured=false;
let viewportHeight=innerHeight,viewportWidth=innerWidth;
const clamp=value=>Math.max(0,Math.min(1,value));

function paint(value){
  const eased=value*value*(3-2*value);
  appliedLift=Math.max(0,baseTop-navHeight)*eased;
  root.style.setProperty('--reader-panel-lift',`${appliedLift}px`);
  root.style.setProperty('--reader-chrome-lift',`${appliedLift}px`);
  root.style.setProperty('--reader-chrome-opacity',String(1-eased));
  root.style.setProperty('--reader-side-lift',`${Math.min(48,baseTop*.18)*eased}px`);
  panel.style.setProperty('--reader-height',`${Math.max(1,innerHeight-baseTop+appliedLift)}px`);
  const hidden=eased>.98;
  if(hidden!==chromeHidden){
    if(hidden&&chrome.some(element=>element.contains(document.activeElement)))scroller.focus({preventScroll:true});
    for(const element of chrome)element.inert=hidden;
    root.toggleAttribute('data-reader-focused',hidden);chromeHidden=hidden;
  }
}
function tick(time){
  frame=0;
  const target=reducedMotion.matches?0:clamp(scroller.scrollTop/Math.max(1,baseTop-navHeight));
  const dt=lastTime?Math.min(40,time-lastTime):16;lastTime=time;
  progress+=(target-progress)*(reducedMotion.matches?1:1-Math.exp(-dt/75));
  if(Math.abs(target-progress)<.0001)progress=target;
  paint(progress);
  if(progress!==target)frame=requestAnimationFrame(tick);else lastTime=0;
}
function update(){if(!frame)frame=requestAnimationFrame(tick)}
function fitReader(){
  const nextTop=Math.max(0,panel.getBoundingClientRect().top+appliedLift);
  const offset=measured?nextTop-baseTop:0,scroll=scroller.scrollTop;
  const resized=viewportHeight!==innerHeight||viewportWidth!==innerWidth,wasFocused=chromeHidden;
  baseTop=nextTop;measured=true;
  navHeight=Math.max(0,projectBar.getBoundingClientRect().bottom);
  root.style.setProperty('--reader-nav-height',`${navHeight}px`);
  viewportHeight=innerHeight;viewportWidth=innerWidth;
  paint(progress);
  if(scroll>0&&(resized||Math.abs(offset)>.01))scroller.scrollTop=Math.max(wasFocused?baseTop-navHeight:0,scroll+offset);
  update();
}
scroller.addEventListener('scroll',update,{passive:true});
reducedMotion.addEventListener('change',update);
const observer=new ResizeObserver(fitReader);
for(const selector of ['.top','.workspace-heading','.experiment-toolbar','.model-bar','.workbench']){
  const element=document.querySelector(selector);if(element)observer.observe(element);
}
window.addEventListener('resize',fitReader);
window.addEventListener('pageshow',fitReader);
fitReader();
