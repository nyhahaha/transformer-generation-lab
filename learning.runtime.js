import {PROMPT, QUESTION_TOKENS, ANSWER_TOKENS, VOCAB, EMBEDDINGS, TRAINING, HIDDEN, createModel, contextVector, forward, sigmoid, gradients, train, generate, selectToken} from './learning-engine.js?v=dc6935eebf90';
import {LESSONS} from './learning-lessons.js?v=43c5d9030384';
import {INTRO_EXTRA} from './quiz-bank.js?v=0e4219da6dcb';
import {celebrate} from './quiz-effects.js?v=074ed36aff24';
const $=id=>document.getElementById(id);
const originalShell=document.body.dataset.shell==='original';
const esc=v=>String(v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const n=(x,d=3)=>Number(x).toFixed(d), pct=x=>`${(x*100).toFixed(1)}%`;
const baseline=createModel();train(baseline,6000);
let model=structuredClone(baseline), trainingModel=createModel();
let lesson=0, passed=new Set(), unlocked=0, pickedToken=0, selected={kind:'hidden',i:0};
let phase=0, overview=0, useActivation=true, temperature=1, showScores=false, prefix=[], history=[], stopped=false;
let trainingSteps=0, learningRate=1.5, lossHistory=[{step:0,loss:gradients(trainingModel).loss}], lastUpdate=null, reversed=false;
let view='experiment', explainMode='meaning';
let samplingMethod='greedy',samplingK=3,samplingP=.8,samplingSeed=42,inspectRound=-1,globalView=false;
let stopReason=null;
const progressKey='ai-learning-v1';
let quizIndex=0,quizSolved={},freeBrowse=false;
const quizQuestions=()=>[LESSONS[lesson],...INTRO_EXTRA[lesson]];
const quizDone=()=>quizSolved[lesson]||[];
function clearCelebration(){const box=$('quiz-celebration');box.hidden=true;box.replaceChildren()}
function celebrateAnswer(){celebrate($('quiz-celebration'))}
function updateUnlocks(){
  unlocked=0;
  while(passed.has(unlocked)&&unlocked<LESSONS.length-1)unlocked++;
}
function restoreProgress(saved){
  passed=new Set((Array.isArray(saved?.passed)?saved.passed:[]).filter(i=>Number.isInteger(i)&&i>=0&&i<LESSONS.length));
  freeBrowse=saved?.freeBrowse===true;
  quizSolved={};
  for(const [key,items] of Object.entries(saved?.quizSolved||Object.fromEntries([...passed].map(i=>[i,[0]])))){
    if(+key>=0&&+key<LESSONS.length&&Array.isArray(items))quizSolved[key]=[...new Set(items.filter(i=>Number.isInteger(i)&&i>=0&&i<3))];
  }
  updateUnlocks();
}
try{restoreProgress(JSON.parse(localStorage.getItem(progressKey)||'null'))}
catch{$('save-status').textContent='当前浏览器无法保存进度，本次仍可正常学习'}
function persist(message=''){
  try{
    localStorage.setItem(progressKey,JSON.stringify({passed:[...passed],quizSolved,freeBrowse}));
    $('save-status').textContent=message;
  }catch{$('save-status').textContent=message?message+' · 此次更改仅在当前页面保留':'本次进度仅在当前页面保留'}
}
const canVisitLesson=i=>Number.isInteger(i)&&i>=0&&i<LESSONS.length&&(freeBrowse||i<=unlocked);
const canAdvance=()=>canVisitLesson(lesson+1)&&(freeBrowse||passed.has(lesson));
function roundRecord(){return inspectRound>=0?history[inspectRound]:null}
function activeModel(){return roundRecord()?.model||(lesson===7?trainingModel:model)}
function shownPrefix(){return lesson===6&&inspectRound>=0?(history[inspectRound]?.prefixBefore||[]):prefix}
function trace(){if(roundRecord())return roundRecord().trace;const f=forward(activeModel(),lesson===6?shownPrefix():[],temperature,lesson===4?useActivation:true);f.chosen=selectToken(f.probs,{method:samplingMethod,k:samplingK,p:samplingP,seed:samplingSeed,round:lesson===6?shownPrefix().length:0});return f}
function chips(tokens, className=''){return tokens.map(t=>`<span class="text-token ${className}">${esc(t)}</span>`).join('')}
function renderNav(){
  $('lesson-nav').innerHTML=LESSONS.map((l,i)=>`${originalShell?({0:'<div class="stage-group">从零开始</div>',1:'<div class="stage-group">文字进入计算</div>',3:'<div class="stage-group">神经网络</div>',5:'<div class="stage-group">输出、学习与理解</div>'}[i]||''):''}<button type="button" class="${originalShell?'stage-nav-button':''}" data-lesson="${i}" ${canVisitLesson(i)?'':'disabled'} ${i===lesson?'aria-current="step"':''}><span class="nav-number">${passed.has(i)?'✓':String(i+1).padStart(2,'0')}</span><span>${l.short}</span>${canVisitLesson(i)?'':'<span class="lock-label">未解锁</span>'}</button>`).join('');
  $('course-progress-text').textContent=originalShell?`${String(lesson+1).padStart(2,'0')} / ${LESSONS.length}`:`已理解 ${passed.size} / ${LESSONS.length} 关`;
  $('course-progress').value=passed.size;
  $('previous-lesson').disabled=lesson===0;
  $('free-browse').checked=freeBrowse;
  const next=LESSONS[lesson+1];
  $('next-lesson').disabled=!canAdvance();
  $('next-lesson').textContent=next?(originalShell?'下一步':'下一关'):
    passed.has(lesson)?'课程已完成':freeBrowse?'最后一关':'完成本关练习';
  if(canAdvance())$('next-cue').textContent=next.short;
  else if(!next&&freeBrowse)$('next-cue').textContent='可回看任意一关或继续答题';
  else $('next-cue').textContent=passed.has(lesson)?'已完成输入到输出的全程':'完成本关 3 道小题，或开启自由浏览';
  if(originalShell){
    const canViewProbabilities=canVisitLesson(5);
    $('sample-link').textContent=canViewProbabilities?'查看候选概率 ↗':'第 6 关解锁候选概率';
    $('sample-link').setAttribute('aria-disabled',String(!canViewProbabilities));
  }
  const nav=$('lesson-nav'),active=nav.querySelector('[aria-current]');
  if(nav.scrollWidth>nav.clientWidth&&active)nav.scrollLeft=Math.max(0,active.offsetLeft-nav.clientWidth/2+active.clientWidth/2);
}
function renderQuiz(){
  clearCelebration();
  const questions=quizQuestions(),l=questions[quizIndex],done=quizDone().includes(quizIndex);$('quiz-title').textContent=l.question;
  $('quiz-count').textContent=`第 ${quizIndex+1} / ${questions.length} 题 · 已答对 ${quizDone().length} 题`;
  $('previous-question').disabled=quizIndex===0;$('next-question').disabled=quizIndex===questions.length-1;
  $('quiz-options').innerHTML=l.options.map((o,i)=>`<button type="button" data-answer="${i}" ${done&&i===l.answer?'class="correct" aria-pressed="true"':'aria-pressed="false"'}><span>${String.fromCharCode(65+i)}</span>${esc(o)}</button>`).join('');
  $('quiz-feedback').textContent=done?`已理解。${l.reason}`:'';
  $('quiz-feedback').className=done?'good':'';
}
function renderControls(){
  if(roundRecord()){
    $('experiment-controls').innerHTML=`<span class="control-caption">回看第 ${inspectRound+1} 轮 · 生成时的真实计算</span><button type="button" data-action="return-course">返回本关图解</button><button type="button" data-action="expand-network" class="expand-network">放大节点图</button>`;
    return;
  }
  const buttons=(items)=>items.map(([id,text])=>`<button type="button" data-action="${id}">${text}</button>`).join('');
  let html='';
  if(lesson===0)html=buttons([['tour','沿着路线走'],['show-ai','AI / 机器学习 / 神经网络']]);
  if(lesson===1||lesson===2)html=`<span class="control-caption">选择一个 token</span><div class="token-picks">${QUESTION_TOKENS.map((t,i)=>`<button type="button" data-token="${i}" aria-pressed="${pickedToken===i}">${t}</button>`).join('')}</div>`;
  if(lesson===3)html=`<label class="weight-control" for="weight-slider">输入坐标 1 → H1 的权重 <output id="weight-value">${n(model.w1[0][0],2)}</output><input id="weight-slider" type="range" min="${Math.min(-40,Math.floor(model.w1[0][0])-5)}" max="${Math.max(40,Math.ceil(model.w1[0][0])+5)}" step="0.1" value="${model.w1[0][0]}"></label>`;
  if(lesson===4)html=buttons([['forward-layer','往前传一层']])+`<button type="button" data-action="activation" aria-pressed="${useActivation}">非线性激活：${useActivation?'开启':'关闭'}</button><span id="phase-label">${['只看输入','隐藏层已算出','输出分数已算出','概率已算出'][phase]}</span>`;
  if(lesson===5)html=`<button type="button" data-action="scores">${showScores?'看概率':'看原始分数'}</button><label class="temperature-control" for="lesson-temperature">温度 <output id="lesson-temperature-value">${n(temperature,1)}</output><input id="lesson-temperature" type="range" min="0.3" max="2" step="0.1" value="${temperature}"></label>`;
  if(lesson===6)html=`<button class="generate-next" type="button" data-action="generate" ${stopped?'disabled':''}>${stopped?(stopReason==='limit'?'达到教学生成上限':'已遇到结束标记'):'生成下一个 token'}</button>`+buttons([['restart-generation','从原问题重新开始']])+`<span id="round-label">当前上下文：${4+prefix.length} 个 token</span>`;
  if(lesson===7)html=buttons([['reset-training','从随机参数开始'],['train-1','训练 1 步'],['train-100','训练 100 步'],['train-1000','训练 1000 步']])+`<label class="rate-control" for="learning-rate">学习率 <output id="learning-rate-value">${n(learningRate,1)}</output><input id="learning-rate" type="range" min="0.1" max="2" step="0.1" value="${learningRate}"></label>`;
  if(lesson===8)html=buttons([['swap','交换「你」和「叫」的顺序']]);
  if(lesson===9)html=`<div class="pipeline-picks">${['分词','向量','网络','概率','循环'].map((s,i)=>`<button type="button" data-summary="${i}" aria-pressed="${overview===i}">${s}</button>`).join('')}</div>`;
  if([3,4,6,7].includes(lesson)) html+='<button class="expand-network" type="button" data-action="expand-network">放大节点图</button>';
  $('experiment-controls').innerHTML=html;$('experiment-controls').title=LESSONS[lesson].action;
}
function network(f,{single=false,training=false}={}){
  const replaying=!!roundRecord(),layerPhase=replaying?3:lesson===4?phase:3;
  const mobile=matchMedia('(max-width:650px)').matches,W=mobile?360:600;
  const xs=mobile?[48,179,310]:[60,290,520];
  const inY=[85,165,245], hidY=single?[160]:[52,92,132,172,212,252], outY=[62,110,158,206,254];
  const scoreMode=!replaying&&lesson===5&&showScores;
  const incoming=(kind,i,k)=>selected.kind===kind&&selected.i===i&&(!single||kind==='hidden');
  const edges=[];
  const g=training?gradients(trainingModel).g:null;
  const current=activeModel();
  const drawEdge=(x1,y1,x2,y2,w,highlight,label)=>`<path class="net-edge ${highlight?'selected-edge':''} ${training?'gradient-edge':''}" d="M${x1+22} ${y1}C${x1+75} ${y1} ${x2-75} ${y2} ${x2-22} ${y2}" stroke="${w>=0?'#608674':'#bb7865'}" stroke-width="${Math.min(4,.7+Math.abs(w)*.16)}" opacity="${highlight?.9:.17}"><title>${esc(label)}：${n(training?w/30:w,5)}</title></path>`;
  for(let j=0;j<(single?1:HIDDEN);j++)for(let i=0;i<3;i++)edges.push(drawEdge(xs[0],inY[i],xs[1],hidY[j],training?g.w1[j][i]*30:current.w1[j][i],incoming('hidden',j),`输入 ${i+1} 到 H${j+1} 的${training?'梯度':'权重'}`));
  if(!single)for(let k=0;k<5;k++)for(let j=0;j<HIDDEN;j++)edges.push(drawEdge(xs[1],hidY[j],xs[2],outY[k],training?g.w2[k][j]*30:current.w2[k][j],incoming('output',k),`H${j+1} 到 ${ANSWER_TOKENS[k]} 的${training?'梯度':'权重'}`));
  const node=(kind,i,x,y,value,label,visible=true)=>{
    const selectedNode=selected.kind===kind&&selected.i===i;
    const picked=kind==='output'&&f.chosen===i;
    const shown=kind==='output'&&!scoreMode&&layerPhase>=3?(value>0&&value<.001?'<0.1%':pct(value)):n(value,2);
    return `<g class="network-node ${selectedNode?'is-selected':''} ${picked?'is-picked':''} ${visible?'':'not-reached'}" role="button" tabindex="0" data-node="${kind}-${i}" aria-label="${esc(label)}，${visible?n(value):'尚未展开'}，点击查看计算"><title>${esc(label)}：${n(value)}</title><circle cx="${x}" cy="${y}" r="${kind==='hidden'?19:23}"/><text class="node-name" x="${x}" y="${y-5}" text-anchor="middle">${esc(label==='<结束>'?'结束':label)}</text><text class="node-value" x="${x}" y="${y+10}" text-anchor="middle">${visible?esc(shown):'?'}</text></g>`;
  };
  const nodes=f.x.map((v,i)=>node('input',i,xs[0],inY[i],v,`x${i+1}`));
  for(let j=0;j<(single?1:HIDDEN);j++)nodes.push(node('hidden',j,xs[1],hidY[j],f.h[j],`H${j+1}`,layerPhase>=1));
  if(!single)for(let k=0;k<5;k++)nodes.push(node('output',k,xs[2],outY[k],scoreMode||layerPhase<3?f.logits[k]:f.probs[k],ANSWER_TOKENS[k],layerPhase>=2));
  return `<div class="diagram-head"><span>${single?'放大 H1 节点':training?'梯度从误差向前面各层传递':'点任意节点，查看数值从哪里来'}</span><span>绿正 / 红负 · 显示值已取近似</span></div><svg class="network-diagram ${single?'single-neuron':''}" viewBox="0 0 ${single?xs[1]+85:W} 300" role="group" aria-label="神经网络节点与层的交互图"><text class="layer-label" x="${xs[0]}" y="19" text-anchor="middle">输入 · 3 个坐标</text><text class="layer-label" x="${xs[1]}" y="19" text-anchor="middle">${single?'一个隐藏节点':'隐藏层 · 6 个节点'}</text>${single?'':`<text class="layer-label" x="${xs[2]}" y="19" text-anchor="middle">输出 · 5 个候选</text>`}<g>${edges.join('')}</g>${nodes.join('')}<text class="layer-caption" x="${xs[0]}" y="293" text-anchor="middle">上下文向量</text><text class="layer-caption" x="${xs[1]}" y="293" text-anchor="middle">${!roundRecord()&&lesson===4&&!useActivation?'直接传递 z':'激活值 h'}</text>${single?'':`<text class="layer-caption" x="${xs[2]}" y="293" text-anchor="middle">${scoreMode||layerPhase<3?'原始分数':'预测概率'}</text>`}</svg><div class="diagram-legend"><span><i class="positive-line"></i>${training?'正梯度':'正权重'}</span><span><i class="negative-line"></i>${training?'负梯度':'负权重'}</span><span>${training?'线宽是缩放后的梯度绝对值，非信号倒流':'线的粗细表示权重绝对值，不是概率'}</span></div>`;
}
function contextStrip(){return `<div class="context-strip"><small>${inspectRound>=0?'查看第 '+(inspectRound+1)+' 轮输入，按当前参数重新计算':'本轮实际上下文'}</small><div>${chips(QUESTION_TOKENS)}${chips(shownPrefix(),'reply-token')}</div></div>`}
function activationPlot(f){
  if(!useActivation)return '<div class="activation-note"><p>激活已经关闭：h = z，直接把加权和传给下一层，没有经过弯曲的映射。</p></div>';
  return `<div class="activation-note"><svg viewBox="0 0 210 85" aria-label="Sigmoid 曲线和 H1 的当前数值" role="img"><path d="M10 72H200M105 5V76" stroke="#d6cbb2"/><path d="${Array.from({length:81},(_,i)=>`${i?'L':'M'}${10+i*2.3} ${72-sigmoid((i-40)/8)*64}`).join(' ')}" stroke="#739279" stroke-width="2" fill="none"/><circle cx="${10+(Math.max(-5,Math.min(5,f.z[0]))+5)/10*184}" cy="${72-sigmoid(f.z[0])*64}" r="4" fill="#a95c45"/></svg><p>H1：z = ${n(f.z[0])}，Sigmoid(z) = ${n(f.h[0])}。隐藏节点的数值不是最终答案的概率。</p></div>`;
}
function tokenScene(){
  const token=QUESTION_TOKENS[pickedToken],bytes=[...new TextEncoder().encode(token)];
  return `<div class="tokenization-visual"><div class="source-question">${PROMPT}</div><div class="cut-tokens">${QUESTION_TOKENS.map((t,i)=>`<button type="button" data-token="${i}" aria-pressed="${i===pickedToken}"><span>${t}</span><small>小词表 ID ${i}</small></button>`).join('')}</div><div class="token-anatomy"><span>选中的单位<strong>${token}</strong></span><span>词表索引<strong>${pickedToken}</strong></span><span>UTF-8 字节<strong class="bytes">${bytes.map(v=>v.toString(16).toUpperCase().padStart(2,'0')).join(' ')}</strong></span></div><p class="scene-note">6 个汉字 ≠ 4 个 token ≠ 18 个字节。它们是在描述同一段文字的不同层面。</p></div>`;
}
function embeddingScene(f){return `<div class="embedding-scene"><table class="embedding-table"><caption>固定教学嵌入表 · 点击一行</caption><thead><tr><th>Token</th><th>坐标 1</th><th>坐标 2</th><th>坐标 3</th></tr></thead><tbody>${QUESTION_TOKENS.map((t,i)=>`<tr class="${i===pickedToken?'highlight-row':''}"><th><button type="button" data-token="${i}" aria-pressed="${i===pickedToken}">${t} <small>ID ${i}</small></button></th>${EMBEDDINGS[i].map(v=>`<td>${n(v,1)}</td>`).join('')}</tr>`).join('')}</tbody><tfoot><tr><th>按列平均</th>${f.x.map(v=>`<td>${n(v)}</td>`).join('')}</tr></tfoot></table><div class="vector-ribbon"><span>网络接收到的数值</span>${f.x.map((v,i)=>`<span class="vector-chip"><small>x${i+1}</small>${n(v)}</span>`).join('')}</div><p class="scene-note">这里的平均操作只是教学用的汇总方式，不是 Transformer 的注意力计算。</p></div>`}
function probabilityScene(f){return `<div class="candidate-chart"><div class="chart-heading"><span>同一轮的 5 个候选</span><span>${showScores?'原始分数可以是负数':'概率之和 = '+n(f.probs.reduce((a,b)=>a+b,0),3)}</span></div>${ANSWER_TOKENS.map((t,k)=>`<button class="candidate-row ${k===f.chosen?'chosen':''}" type="button" data-node="output-${k}"><strong>${esc(t)}</strong><span class="candidate-track"><i style="width:${showScores?Math.max(2,(f.logits[k]-Math.min(...f.logits)+.2)/(Math.max(...f.logits)-Math.min(...f.logits)+.2)*100):f.probs[k]*100}%"></i></span><b>${showScores?n(f.logits[k]):pct(f.probs[k])}</b>${k===f.chosen?`<small>${samplingMethod==='greedy'?'贪心选择':'采样选择'}</small>`:'<small></small>'}</button>`).join('')}<p class="scene-note">贪心只选最大的那个。条形显示的是计算结果，不是在统计真实世界中有多少个正确答案。</p></div>`}
function trainingScene(f){
  const loss=gradients(trainingModel).loss,last=lossHistory.at(-1),max=Math.max(.1,...lossHistory.map(p=>p.loss));
  const line=lossHistory.map((p,i)=>`${35+(p.step/Math.max(1,last.step))*510},${135-p.loss/max*110}`).join(' ');
  return `<div class="training-stats"><span>训练步数<strong>${trainingSteps}</strong></span><span>平均损失<strong>${n(loss,4)}</strong></span><span>首轮预测「我」<strong>${pct(f.probs[0])}</strong></span></div><svg class="loss-chart" viewBox="0 0 580 165" role="img" aria-label="真实训练损失随训练步数变化"><path d="M35 15v125h510" fill="none" stroke="#d0c7b1"/><polyline points="${line}" fill="none" stroke="#9a5946" stroke-width="2.5"/><circle cx="${35+(last.step/Math.max(1,last.step))*510}" cy="${135-last.loss/max*110}" r="3" fill="#9a5946"/><text x="8" y="20">损失</text><text x="35" y="159">0</text><text x="500" y="159">${last.step} 步</text></svg><details class="training-samples"><summary>模型实际学习的 5 条样本</summary><table><thead><tr><th>已经有的上下文</th><th>期望下一个 token</th></tr></thead><tbody>${TRAINING.map(s=>`<tr><td>${PROMPT}${s.prefix.join('')}</td><td>${esc(ANSWER_TOKENS[s.y])}</td></tr>`).join('')}</tbody></table></details>${network(f,{training:true})}`;
}
function roundScene(record){
  const tokens=[...QUESTION_TOKENS,...record.prefixBefore],f=record.trace;
  const ended=record.token==='<结束>',after=record.prefixBefore.concat(ended?[]:[record.token]);
  return `<div class="round-scene" data-round="${inspectRound}"><p class="round-scene-title">第 ${inspectRound+1} 轮 · 输入怎样变成下一个 token</p><div class="context-strip"><small>① 本轮输入：原问题 + 此前生成的内容</small><div>${chips(QUESTION_TOKENS)}${chips(record.prefixBefore,'reply-token')}</div></div><div class="vector-ribbon"><span>② ${tokens.length} 个 token 的向量按列平均</span>${f.x.map((x,i)=>`<span class="vector-chip"><small>x${i+1}</small>${n(x)}</span>`).join('')}</div><details class="connection-breakdown"><summary>展开本轮各 token 的向量与平均计算</summary><table><thead><tr><th>Token</th><th>坐标 1</th><th>坐标 2</th><th>坐标 3</th></tr></thead><tbody>${tokens.map(t=>`<tr><th>${esc(t)}</th>${EMBEDDINGS[VOCAB.indexOf(t)].map(x=>`<td>${n(x,1)}</td>`).join('')}</tr>`).join('')}</tbody></table><p class="math-line">${[0,1,2].map(d=>`x${d+1} = (${tokens.map(t=>n(EMBEDDINGS[VOCAB.indexOf(t)][d],1)).join(' + ')}) ÷ ${tokens.length} = ${n(f.x[d])}`).join('<br>')}</p></details><p class="scene-note">③ 三个坐标进入隐藏层：每个节点先乘权重、求和、加偏置，再经过 Sigmoid。隐藏值继续进入输出层，得到分数，再用 Softmax 转成概率。点击节点查看本轮的实际计算。</p>${network(f)}<div class="round-output"><small>④ 按 ${esc(record.method)} 策略选出的 token · 温度 ${n(record.temperature,1)}</small><strong>${esc(ended?'〈结束〉':record.token)}</strong><span>本轮模型概率 ${pct(record.prob)}</span><p>${ended?'结束标记不拼进正文，生成到此停止。':`追加后回答「${esc(after.join(''))}」。下一轮会把新增 token 一起作为输入，重新计算整个网络。`}</p></div></div>`;
}
function renderScene(){
  const f=trace();let html='';
  if(roundRecord())html=roundScene(roundRecord());
  else{
  if(lesson===0){
    const labels=['输入文本','转成数值','经过网络','得到回答'];
    const facts=['问题是我们要处理的数据。','数值表示使文字能参与计算。','已学到的参数决定数字怎样相互影响。',`教学模型逐轮生成：${generate(baseline).tokens.join('')}`];
    html=`<div class="overview-path">${labels.map((l,i)=>`<button type="button" data-tour="${i}" class="${i===overview%4?'active':''}"><small>${i+1}</small><strong>${l}</strong><span>${i===0?PROMPT:i===3?'我是小知。':i===1?'[0.350, 0.375, 0.200]':'3 个输入 → 6 个隐藏节点 → 5 个候选'}</span></button>`).join('')}</div><p class="tour-fact">${facts[overview%4]}</p><div class="ai-nesting"><button type="button" data-concept="ai">人工智能 <span>让机器完成通常需要智能的任务</span><span class="nested ml">机器学习 <small>从数据中调整模型</small><span class="nested nn">神经网络 <small>由带参数的节点与层组成</small></span></span></button></div>`;
  }
  if(lesson===1)html=tokenScene();
  if(lesson===2)html=embeddingScene(f);
  if(lesson===3)html=network(f,{single:true});
  if(lesson===4)html=network(f)+activationPlot(f);
  if(lesson===5)html=probabilityScene(f);
  if(lesson===6)html=`${contextStrip()}<div class="reply-display"><small>已经生成的回答</small><strong>${esc(prefix.join(''))||'还没有生成'}</strong><span>${stopped?(stopReason==='limit'?'达到教学上限，尚未遇到结束标记':'已选中结束标记，停止'):`下一轮待预测第 ${prefix.length+1} 个 token`}</span></div><div class="generation-history">${history.map((h,i)=>`<span><small>第 ${i+1} 轮</small><strong>${esc(h.token)}</strong><small>${pct(h.prob)}</small></span>`).join('')}</div>${network(f)}${stopped?'':`<p class="scene-note">图中现在显示的是追加后，下一轮的计算。每一轮上下文都在变化。</p>`}`;
  if(lesson===7)html=trainingScene(f);
  if(lesson===8)html=`<div class="order-comparison"><section><small>原序列</small><div>${chips(QUESTION_TOKENS)}</div><code>[${contextVector().map(v=>n(v)).join(', ')}]</code></section><section><small>${reversed?'交换后的序列':'点击上方按钮，交换前两个 token'}</small><div>${chips(reversed?['叫','你','什么','名字']:QUESTION_TOKENS)}</div><code>[${contextVector().map(v=>n(v)).join(', ')}]</code></section></div><div class="limit-notice"><strong>句子顺序变了，平均值却没变。</strong><p>这个输入表示没有保留语序，后面的网络就收不到这部分信息。这说明为什么语言模型需要更合适的结构，而不是只堆更多节点。</p></div><p class="scene-note">本课只演示一条问答；在这 5 个训练上下文上答对，不是通用语言能力的证据。</p>`;
  if(lesson===9){const summaries=['分词把文字变成模型处理的单位，ID 用来索引。','嵌入将 ID 对应到向量，让 token 进入数值计算。','参数、层、激活决定表示怎样被组合与变换。','输出分数转成候选概率，按策略选一个 token。','把刚选出的 token 追加到上下文，重新计算，直到停止。'];html=`<div class="summary-path">${['文字','Token ID','向量','网络计算','候选概率','一个 token','接回上下文'].map((s,i)=>`<span class="${i===overview+1?'focus':''}">${s}</span>`).join('')}</div><p class="tour-fact">${summaries[overview%5]}</p><table class="comparison-table"><thead><tr><th>对照</th><th>本课教学模型</th><th>真实 Qwen 实验</th></tr></thead><tbody><tr><th>文本表示</th><td>固定小词表、3 维向量、简单平均</td><td>自己的 BPE 分词器、896 维表示、位置机制</td></tr><tr><th>核心计算</th><td>6 个隐藏节点，Sigmoid</td><td>24 层解码器，注意力与 SwiGLU 等</td></tr><tr><th>候选范围</th><td>5 个教学 token</td><td>模型的全词表</td></tr><tr><th>共同的循环</th><td colspan="2">根据当前上下文预测下一 token，选择、追加，再计算</td></tr></tbody></table>`;}
  }
  $('lesson-scene').innerHTML=html;
  if(originalShell&&lesson===0){const nesting=$('lesson-scene').querySelector('.ai-nesting');if(nesting){const details=document.createElement('details');details.className='concept-details';const summary=document.createElement('summary');summary.textContent='打开 AI、机器学习、神经网络的关系';nesting.replaceWith(details);details.append(summary,nesting)}}
  renderDetail(f);
  if(originalShell)renderOriginalShell();
  if($('network-dialog').open)renderNetworkDialog();
}
function renderNetworkDialog(){
  $('network-dialog-scene').innerHTML=network(trace(),{single:!roundRecord()&&lesson===3,training:!roundRecord()&&lesson===7})+(!roundRecord()&&lesson===4?activationPlot(trace()):'');
  $('network-dialog-detail').innerHTML=$('calculation-detail').innerHTML;
  $('network-dialog-tip').textContent=!roundRecord()&&lesson===7?'图中连线显示当前梯度：绿色为正，红色为负。下面给出最后一次参数更新的实际计算。':'点一个节点，下面会显示它的实际计算和含义。绿色连线是正权重，红色连线是负权重。';
}
function renderDetail(f){
  const current=activeModel();let title='',formula='',meaning='',breakdown='';
  if(!roundRecord()&&lesson===0){title='先记住两件事';formula='训练：用例子调整参数。推理：用已有参数处理输入。';meaning='本课先使用已训练的参数拆开推理过程，再让你从随机参数开始，亲手观察训练。'}
  else if(!roundRecord()&&lesson===1){title=`「${QUESTION_TOKENS[pickedToken]}」的 ID = ${pickedToken}`;formula=`查词表：${QUESTION_TOKENS[pickedToken]} → ${pickedToken}`;meaning='这是索引操作，还没有在计算“这个词有多重要”。'}
  else if(!roundRecord()&&lesson===2){title='把平均值算清楚';formula=`x₁ = (${QUESTION_TOKENS.map((_,i)=>n(EMBEDDINGS[i][0],1)).join(' + ')}) ÷ 4 = ${n(f.x[0])}`;meaning=`选中的「${QUESTION_TOKENS[pickedToken]}」贡献一行向量；三个平均值一起进入下一层。这里没有额外附加一个“词义分数”。`}
  else if(!roundRecord()&&lesson===7){title='最后一步，参数具体怎样改';if(lastUpdate){formula=`w = ${n(lastUpdate.before,5)} − ${n(lastUpdate.rate,1)} × (${n(lastUpdate.gradient,5)}) = ${n(lastUpdate.after,5)}`;meaning='这是 x₁ → H1 这条连线最后一次更新的实际数值。误差经链式求导，告诉它怎样微调；图里显示当前梯度。'}else{formula=`初始平均损失 = ${n(gradients(trainingModel).loss,4)}`;meaning='先看随机参数的预测，再点击训练。图上的输出不是预设答案，损失曲线也不是装饰动画。'}}
  else if(!roundRecord()&&lesson===8){title='表示方法决定保留哪些信息';formula='平均(a, b, c, d) = 平均(b, a, c, d)';meaning='顺序信息在汇总时已丢失。这是表示的限制，不能靠把这次输出的概率调高来补回。'}
  else if(!roundRecord()&&lesson===9){title=passed.has(9)?'你已走完从输入到输出的路径':'用自己的话连起来';formula='输入 → token → 向量 → 带参数的计算 → 下一 token → 追加并循环';meaning='计算的每一处都有明确作用。能够复述这些作用，比背住一个网络名称更接近理解。'}
  else if(selected.kind==='input') {title=`输入坐标 x${selected.i+1}`;formula=`x${selected.i+1} = ${n(f.x[selected.i],5)}`;meaning='这是当前上下文各 token 嵌入在同一列的平均值。它是网络收到的数据，不是参数，也不是输出的置信度。'}
  else if(selected.kind==='hidden'){
    const j=!roundRecord()&&lesson===3?0:selected.i;title=`隐藏节点 H${j+1}：${!roundRecord()&&lesson===4&&!useActivation?'激活已关闭，直接传递加权和':'乘、加，再激活'}`;
    formula=`z = ${f.x.map((x,i)=>`(${n(x)} × ${n(current.w1[j][i])})`).join(' + ')} + (${n(current.b1[j])}) = ${n(f.z[j])}；h = ${!roundRecord()&&lesson===4&&!useActivation?'z':'1 / (1 + exp(−z))'} = ${n(f.h[j])}`;
    meaning='三个乘积分别对应三条输入连线，最后一项是偏置。这个节点给下一层提供一个新的数值组合，不能把它直接命名为“理解了名字”。';
    breakdown=`<details class="connection-breakdown"><summary>展开每条连线的实际贡献</summary><table><thead><tr><th>来自哪里</th><th>输入</th><th>权重</th><th>乘积</th></tr></thead><tbody>${f.x.map((x,i)=>`<tr><th>x${i+1}</th><td>${n(x,4)}</td><td>${n(current.w1[j][i],4)}</td><td>${n(x*current.w1[j][i],4)}</td></tr>`).join('')}<tr><th>偏置</th><td colspan="3">${n(current.b1[j],4)}</td></tr></tbody></table></details>`;
  }else{
    const k=selected.i;title=`候选「${ANSWER_TOKENS[k]}」的分数与概率`;
    formula=`分数 = Σ(隐藏值 × 对应权重) + 偏置 = ${n(f.logits[k])}；概率 = exp((分数 − 最大分数) ÷ T) ÷ 所有候选的指数和 = ${pct(f.probs[k])}`;
    meaning=`这是候选「${ANSWER_TOKENS[k]}」在本轮的相对预测倾向。它接收全部 ${HIDDEN} 个隐藏节点的输出；概率不是事实核验。`;
    breakdown=`<details class="connection-breakdown"><summary>展开全部 ${HIDDEN} 条输入连线的贡献</summary><table><thead><tr><th>来自哪里</th><th>激活值</th><th>权重</th><th>乘积</th></tr></thead><tbody>${f.h.map((h,j)=>`<tr><th>H${j+1}</th><td>${n(h,4)}</td><td>${n(current.w2[k][j],4)}</td><td>${n(h*current.w2[k][j],4)}</td></tr>`).join('')}<tr><th>偏置</th><td colspan="3">${n(current.b2[k],4)}</td></tr></tbody></table></details>`;
  }
  $('calculation-detail').innerHTML=`<h3>${esc(title)}</h3><p class="math-line">${esc(formula)}</p><p>${esc(meaning)}</p>${breakdown}`;
}
function go(i){
  if(!canVisitLesson(i))return;
  quizIndex=0;
  lesson=i;selected={kind:'hidden',i:0};phase=0;overview=0;useActivation=true;temperature=1;showScores=false;view='experiment';explainMode='meaning';inspectRound=-1;
  if(originalShell)showOriginalView(false);
  const l=LESSONS[i];$('lesson-overline').textContent=`第 ${i+1} / ${LESSONS.length} 关 · ${l.tag}`;$('lesson-title').textContent=l.title;$('lesson-intro').textContent=l.intro;
  $('action-cue').textContent=l.action;$('see-copy').textContent=l.see;$('mean-copy').textContent=l.mean;$('boundary-copy').textContent=l.boundary;$('boundary-details').open=false;
  if($('selected-calculation'))$('selected-calculation').open=false;
  $('lesson-main').dataset.currentLesson=i;renderControls();renderScene();renderQuiz();renderNav();applyView();applyExplain();
  $('experiment-panel').scrollTop=0;$('explain-panel').scrollTop=0;
  if(originalShell)document.querySelector('.workspace-scroll').scrollTop=0;
}
function applyView(focus=false){
  if(originalShell)return;
  document.body.dataset.view=view;
  for(const kind of ['experiment','explain']){const tab=$(kind+'-tab');tab.setAttribute('aria-selected',String(view===kind));tab.tabIndex=view===kind?0:-1;if(focus&&view===kind)tab.focus()}
}
function applyExplain(){
  $('meaning-view').hidden=explainMode!=='meaning';if($('reality-view'))$('reality-view').hidden=explainMode!=='reality';$('quiz-view').hidden=false;$('to-quiz').hidden=explainMode==='quiz';
  for(const mode of ['meaning','reality','quiz']){if(!$(mode+'-tab'))continue;$(mode+'-tab').setAttribute('aria-pressed',String(explainMode===mode))}
}
function trainSteps(count){
  for(let i=0;i<count;i++){
    const {g}=gradients(trainingModel),before=trainingModel.w1[0][0];train(trainingModel,1,learningRate);trainingSteps++;
    lastUpdate={before,gradient:g.w1[0][0],after:trainingModel.w1[0][0],rate:learningRate};
    if(trainingSteps%20===0||i===count-1)lossHistory.push({step:trainingSteps,loss:gradients(trainingModel).loss});
  }
  if(lossHistory.length>400)lossHistory=[lossHistory[0],...lossHistory.slice(-399)];renderScene();
}
document.addEventListener('click',event=>{
  const el=event.target.closest('[data-lesson],[data-answer],[data-action],[data-token],[data-node],[data-tour],[data-summary],[data-concept]');if(!el)return;
  if(el.dataset.lesson!==undefined){go(+el.dataset.lesson);return}
  if(el.dataset.answer!==undefined){
    const answer=+el.dataset.answer,l=quizQuestions()[quizIndex];
    if(answer===l.answer){quizSolved[lesson]=[...new Set([...quizDone(),quizIndex])];if(quizDone().length===quizQuestions().length){passed.add(lesson);updateUnlocks()}persist();renderQuiz();renderNav();celebrateAnswer()}
    else{clearCelebration();$('quiz-feedback').textContent=`再看一眼。${l.reason}`;$('quiz-feedback').className='retry';el.classList.add('incorrect');el.setAttribute('aria-pressed','true')}
    return;
  }
  if(el.dataset.node){const [kind,i]=el.dataset.node.split('-');selected={kind,i:+i};if($('selected-calculation')&&!el.closest('#overview-panel')&&!el.closest('#network-dialog'))$('selected-calculation').open=true;renderScene();return}
  if(el.dataset.token!==undefined){pickedToken=+el.dataset.token;renderControls();renderScene();return}
  if(el.dataset.tour!==undefined){overview=+el.dataset.tour;renderScene();return}
  if(el.dataset.summary!==undefined){overview=+el.dataset.summary;renderControls();renderScene();return}
  if(el.dataset.concept!==undefined){$('calculation-detail').innerHTML='<h3>范围之间是包含关系</h3><p>神经网络属于机器学习方法，机器学习属于 AI 的一部分。AI 还有其他方法；也不是所有机器学习模型都采用神经网络。</p>';return}
  const action=el.dataset.action;
  if(action==='return-course'){inspectRound=-1;renderControls();renderScene();return}
  if(action==='expand-network'){renderNetworkDialog();$('network-dialog').showModal();return}
  if(action==='tour')overview=(overview+1)%4;
  if(action==='show-ai'){const details=document.querySelector('.concept-details');if(details)details.open=!details.open;else document.querySelector('.ai-nesting')?.classList.toggle('emphasized');return}
  if(action==='forward-layer')phase=(phase+1)%4;
  if(action==='activation')useActivation=!useActivation;
  if(action==='scores')showScores=!showScores;
  if(action==='swap')reversed=!reversed;
  if(action==='generate'&&!stopped){
    if(prefix.length>=12){stopped=true;$('action-cue').textContent='已到达 12 个 token 的安全上限。手动改参数后可能无法正确结束，可以恢复演示参数再试。'}
    else{emitLearningToken()}
  }
  if(action==='restart-generation'){prefix=[];history=[];stopped=false;inspectRound=-1;stopReason=null}
  if(action==='reset-training'){trainingModel=createModel();trainingSteps=0;lossHistory=[{step:0,loss:gradients(trainingModel).loss}];lastUpdate=null}
  if(action?.startsWith('train-')){trainSteps(+action.split('-')[1]);return}
  renderControls();renderScene();
});
document.addEventListener('keydown',event=>{
  const node=event.target.closest('.network-node');if(node&&['Enter',' '].includes(event.key)){event.preventDefault();const inDialog=!!node.closest('#network-dialog');const [kind,i]=node.dataset.node.split('-');selected={kind,i:+i};renderScene();(inDialog?$('network-dialog'):document).querySelector(`[data-node="${kind}-${i}"]`)?.focus()}
});
document.addEventListener('input',event=>{
  if(event.target.id==='weight-slider'){model.w1[0][0]=+event.target.value;$('weight-value').textContent=n(model.w1[0][0],2);renderScene()}
  if(event.target.id==='lesson-temperature'){temperature=+event.target.value;$('lesson-temperature-value').textContent=n(temperature,1);renderScene()}
  if(event.target.id==='learning-rate'){learningRate=+event.target.value;$('learning-rate-value').textContent=n(learningRate,1)}
});
$('previous-lesson').addEventListener('click',()=>go(lesson-1));
$('next-lesson').addEventListener('click',()=>{if(canAdvance())go(lesson+1)});
$('free-browse').addEventListener('change',event=>{
  freeBrowse=event.target.checked;
  persist();
  if(canVisitLesson(lesson))renderNav();
  else go(unlocked);
});
$('reset-quiz').addEventListener('click',()=>$('reset-quiz-dialog').showModal());
$('reset-quiz-form').addEventListener('submit',event=>{
  if(event.submitter?.value!=='reset')return;
  passed.clear();
  quizSolved={};
  quizIndex=0;
  updateUnlocks();
  persist('入门课程的答题记录已重置');
  if(canVisitLesson(lesson)){
    renderNav();
    renderQuiz();
  }else go(unlocked);
});
window.addEventListener('storage',event=>{
  if(event.storageArea!==localStorage||(event.key!==progressKey&&event.key!==null))return;
  try{restoreProgress(JSON.parse(event.newValue||'null'))}catch{return}
  if(canVisitLesson(lesson)){
    renderNav();
    renderQuiz();
  }else go(unlocked);
});
for(const [id,delta] of [['previous-question',-1],['next-question',1]])$(id).addEventListener('click',()=>{quizIndex=Math.max(0,Math.min(quizQuestions().length-1,quizIndex+delta));renderQuiz();$('quiz-view').scrollIntoView({block:'nearest',behavior:'instant'})});
$('reset-view').addEventListener('click',()=>{model=structuredClone(baseline);prefix=[];history=[];stopped=false;stopReason=null;inspectRound=-1;useActivation=true;temperature=1;samplingMethod='greedy';selected={kind:'hidden',i:0};if(lesson===7){trainingModel=createModel();trainingSteps=0;lossHistory=[{step:0,loss:gradients(trainingModel).loss}];lastUpdate=null}renderControls();renderScene();$('action-cue').textContent=LESSONS[lesson].action});
for(const v of ['experiment','explain']){
  if(!$(v+'-tab'))continue;
  $(v+'-tab').addEventListener('click',()=>{view=v;applyView()});
  $(v+'-tab').addEventListener('keydown',e=>{if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){e.preventDefault();view=e.key==='Home'?'experiment':e.key==='End'?'explain':view==='experiment'?'explain':'experiment';applyView(true)}});
}
$('about-open').addEventListener('click',()=>$('course-about').showModal());$('about-close').addEventListener('click',()=>$('course-about').close());
$('network-dialog-close').addEventListener('click',()=>$('network-dialog').close());
for(const mode of ['meaning','reality','quiz']){
  if(!$(mode+'-tab'))continue;
  $(mode+'-tab').addEventListener('click',()=>{explainMode=mode;applyExplain()});
  $(mode+'-tab').addEventListener('keydown',event=>{if(['ArrowLeft','ArrowRight','Home','End'].includes(event.key)){event.preventDefault();const modes=['meaning','reality','quiz'].filter(m=>$(m+'-tab'));const i=modes.indexOf(explainMode);explainMode=event.key==='Home'?modes[0]:event.key==='End'?modes.at(-1):modes[(i+(event.key==='ArrowRight'?1:modes.length-1))%modes.length];applyExplain();$(explainMode+'-tab').focus()}});
}
$('to-quiz').addEventListener('click',()=>{explainMode='quiz';applyExplain();$('quiz-tab').focus()});
let mobile=matchMedia('(max-width:650px)').matches;window.addEventListener('resize',()=>{const next=matchMedia('(max-width:650px)').matches;if(next!==mobile){mobile=next;renderScene()}});
function emitLearningToken(){
  if(stopped)return;
  if(prefix.length>=12){stopped=true;stopReason='limit';return}
  inspectRound=-1;
  const f=forward(model,prefix,temperature);
  const chosen=selectToken(f.probs,{method:samplingMethod,k:samplingK,p:samplingP,seed:samplingSeed,round:prefix.length});
  f.chosen=chosen;
  const token=ANSWER_TOKENS[chosen];history.push({token,prob:f.probs[chosen],prefixBefore:[...prefix],model:structuredClone(model),trace:structuredClone(f),temperature,method:samplingMethod});
  if(token==='<结束>'){stopped=true;stopReason='eos'}else prefix.push(token);
  if(prefix.length>=12&&!stopped){stopped=true;stopReason='limit'}
}
function showOriginalView(isOverview){
  if(globalView!==isOverview)document.querySelector('.workspace-scroll').scrollTop=0;
  globalView=isOverview;
  $('lesson-panel').hidden=isOverview;$('overview-panel').hidden=!isOverview;
  for(const [id,selected] of [['lesson-tab',!isOverview],['overview-tab',isOverview]]){$(id).setAttribute('aria-selected',String(selected));$(id).tabIndex=selected?0:-1}
}
function renderOriginalShell(){
  $('prompt-count').textContent=`正文 ${QUESTION_TOKENS.length} 个 token`;
  document.querySelectorAll('#stage-input-context [data-token]').forEach(el=>el.setAttribute('aria-pressed',String(+el.dataset.token===pickedToken)));
  $('temperature').value=temperature;$('temperature-value').textContent=n(temperature,1);
  $('method').value=samplingMethod;$('method-settings').hidden=samplingMethod==='greedy';
  const t=$('threshold'),topK=samplingMethod==='top-k';
  t.min=topK?1:.05;t.max=topK?5:1;t.step=topK?1:.01;t.value=topK?samplingK:samplingP;
  $('threshold-label').textContent=topK?'保留候选数 k':'累计概率 p';$('threshold-value').textContent=topK?samplingK:n(samplingP,2);
  if(document.activeElement!==$('seed'))$('seed').value=samplingSeed;
  const enabled=!stopped;
  $('generate').disabled=$('run').disabled=!enabled;
  $('generate').title=stopped?'点击右侧“重新生成”开始新一轮回答':'根据当前参数和策略生成下一个 token';
  $('restart-console').hidden=!history.length;
  $('generation-count').textContent=`${prefix.length} 个 token`;
  $('decoded-reply').hidden=prefix.length===0;$('decoded-reply').textContent=prefix.join('');
  $('generated').innerHTML=history.length?history.map((h,i)=>`<button type="button" class="generated-token ${h.token==='<结束>'?'eos':''} ${inspectRound===i?'is-selected':''}" data-replay="${i}">${esc(h.token)}</button>`).join(''):'<span class="placeholder"><span class="waiting-doodle" aria-hidden="true">✧</span>下一份回答，还在礼物盒里</span>';
  $('round').innerHTML=history.map((h,i)=>`<option value="${i}">第 ${i+1} 轮 · 输出 ${esc(h.token)}</option>`).join('')+`<option value="-1">${!history.length?'尚无记录 · 请先生成':stopped?'当前结果':`第 ${history.length+1} 轮 · 待生成`}</option>`;
  $('round').value=inspectRound;$('round').disabled=!history.length;
  $('round-hint').hidden=history.length>0;
  const record=history[inspectRound],latest=history.at(-1),detail=$('round-detail');
  detail.hidden=!history.length;
  if(record){
    detail.innerHTML=`<span>第 ${inspectRound+1} 轮输入</span><p>${esc(PROMPT+record.prefixBefore.join(''))}</p><span>本轮输出</span><p>${esc(record.token==='<结束>'?'〈结束〉：回答到此停止':record.token)} · 生成时概率 ${pct(record.prob)}</p>`;
  }else if(latest){
    detail.innerHTML=`<span>${stopped?'生成已结束':'下一轮输入'}</span><p>${esc(PROMPT+prefix.join(''))}</p><span>${stopped?(stopReason==='eos'?'已生成结束标记，共 '+history.length+' 轮。':'已达到 12 个 token 的教学生成上限。'):'已有 '+history.length+' 轮记录，可在上方逐轮查看。'}</span>`;
  }
  if(lesson===5)$('see-copy').textContent=LESSONS[5].see.replace('本课用贪心策略，选择最大的一个。',samplingMethod==='greedy'?'本课默认贪心策略，选择最大的一个。':`顶部现已切换到 ${samplingMethod}：先保留候选范围，再根据保留项的相对概率采样。`);
  const currentPhase=phase;phase=3;$('course-network-overview').innerHTML=network(trace());phase=currentPhase;
  $('overview-calculation-detail').innerHTML=$('calculation-detail').innerHTML;
}
function setupOriginalShell(){
  $('load-model').addEventListener('click',()=>location.assign('./transformer.html'));
  for(const [id,isOverview] of [['lesson-tab',false],['overview-tab',true]]){
    $(id).addEventListener('click',()=>{showOriginalView(isOverview);renderOriginalShell()});
    $(id).addEventListener('keydown',e=>{if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){e.preventDefault();showOriginalView(e.key==='End'||e.key!=='Home'&&!globalView);$(globalView?'overview-tab':'lesson-tab').focus();renderOriginalShell()}});
  }
  $('return-lesson').addEventListener('click',()=>showOriginalView(false));
  $('generate').addEventListener('click',()=>{emitLearningToken();renderControls();renderScene()});
  $('run').addEventListener('click',()=>{for(let i=0;i<13&&!stopped;i++)emitLearningToken();renderControls();renderScene()});
  $('restart-console').addEventListener('click',()=>{prefix=[];history=[];stopped=false;stopReason=null;inspectRound=-1;renderControls();renderScene()});
  $('temperature').addEventListener('input',e=>{temperature=+e.target.value;renderControls();renderScene()});
  $('method').addEventListener('change',e=>{samplingMethod=e.target.value;renderScene()});
  $('threshold').addEventListener('input',e=>{if(samplingMethod==='top-k')samplingK=+e.target.value;else samplingP=+e.target.value;renderScene()});
  $('seed').addEventListener('change',e=>{samplingSeed=Math.max(0,Math.min(4294967295,Math.trunc(+e.target.value||0)));renderScene()});
  $('sample-link').addEventListener('click',e=>{e.preventDefault();go(5)});
  const replay=i=>{if(i!==-1&&(!Number.isInteger(i)||!history[i]))return;inspectRound=i;selected={kind:'hidden',i:0};if(i>=0)showOriginalView(false);renderControls();renderScene();document.querySelector('.workspace-scroll').scrollTop=0};
  $('round').addEventListener('change',e=>replay(+e.target.value));
  $('generated').addEventListener('click',e=>{const b=e.target.closest('[data-replay]');if(b)replay(+b.dataset.replay)});
  const inspector=document.querySelector('.inspector'),home=inspector.parentElement;
  $('settings-open').addEventListener('click',()=>{$('settings-slot').append(inspector);$('settings-dialog').showModal()});
  $('settings-close').addEventListener('click',()=>$('settings-dialog').close());
  $('settings-dialog').addEventListener('close',()=>home.append(inspector));
  window.addEventListener('resize',()=>{if(innerWidth>1000&&$('settings-dialog').open)$('settings-dialog').close()});
}
if(originalShell)setupOriginalShell();
go(unlocked);
