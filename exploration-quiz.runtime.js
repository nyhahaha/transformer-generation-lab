import {QWEN_QUIZZES} from './quiz-bank.js?v=0e4219da6dcb';
import {celebrate} from './quiz-effects.js?v=074ed36aff24';
const host=document.getElementById('exploration-quiz');
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let stage=-1,index=0,solved={};
try{const saved=JSON.parse(localStorage.getItem('qwen-exploration-quizzes-v1')||'{}');for(const [key,items] of Object.entries(saved))if(+key>=0&&+key<QWEN_QUIZZES.length&&Array.isArray(items))solved[key]=[...new Set(items.filter(i=>i===0||i===1))]}catch{}
const answers=()=>solved[stage]||[];
function draw(){
  const questions=QWEN_QUIZZES[stage],q=questions[index],done=answers().includes(index);
  host.innerHTML=`<div class="exploration-quiz-heading"><span>这一步，想明白了吗？</span><span>第 ${index+1} / ${questions.length} 题 · 已答对 ${answers().length} 题</span></div><h4 id="exploration-quiz-title">${esc(q.question)}</h4><div class="practice-options">${q.options.map((o,i)=>`<button type="button" data-qwen-answer="${i}" aria-pressed="${done&&i===q.answer}" class="${done&&i===q.answer?'correct':''}"><span>${String.fromCharCode(65+i)}</span>${esc(o)}</button>`).join('')}</div><div id="qwen-celebration" class="quiz-celebration" role="status" aria-live="polite" aria-atomic="true" hidden></div><p class="practice-feedback ${done?'good':''}" role="status">${done?'已理解。'+esc(q.reason):''}</p><div class="question-pagination"><button type="button" class="button quiet" data-qwen-question="-1" ${index===0?'disabled':''}>上一题</button><button type="button" class="button quiet" data-qwen-question="1" ${index===questions.length-1?'disabled':''}>下一题</button></div>`;
}
export function renderExplorationQuiz(nextStage){
  const content=document.getElementById('stage-content');
  let note=content.querySelector('.substep-explain');
  if(!note){
    let row=content.querySelector('.substep-body');
    if(!row){
      row=document.createElement('div');row.className='substep-body';
      const visual=document.createElement('div');visual.className='substep-anim subscene';
      visual.append(...content.childNodes);row.append(visual);content.append(row);
    }
    note=document.createElement('aside');note.className='substep-explain';row.append(note);
  }
  note.append(host);
  if(stage===nextStage)return;
  stage=nextStage;index=0;draw();
}
host.addEventListener('click',event=>{
  const page=event.target.closest('[data-qwen-question]');
  if(page){index=Math.max(0,Math.min(QWEN_QUIZZES[stage].length-1,index+Number(page.dataset.qwenQuestion)));draw();host.scrollIntoView({block:'nearest',behavior:'instant'});return}
  const button=event.target.closest('[data-qwen-answer]');if(!button)return;
  const q=QWEN_QUIZZES[stage][index];
  if(Number(button.dataset.qwenAnswer)===q.answer){
    solved[stage]=[...new Set([...answers(),index])];
    try{localStorage.setItem('qwen-exploration-quizzes-v1',JSON.stringify(solved))}catch{}
    draw();celebrate(document.getElementById('qwen-celebration'));
  }else{
    const cheer=document.getElementById('qwen-celebration');cheer.hidden=true;cheer.replaceChildren();
    button.classList.add('incorrect');button.setAttribute('aria-pressed','true');
    const feedback=host.querySelector('.practice-feedback');feedback.className='practice-feedback retry';feedback.textContent='再看一眼。'+q.reason;
  }
});
