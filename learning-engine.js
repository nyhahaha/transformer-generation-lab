// A small, inspectable next-token model. All displayed values use this code.
export const PROMPT = '你叫什么名字';
export const QUESTION_TOKENS = ['你', '叫', '什么', '名字'];
export const ANSWER_TOKENS = ['我', '是', '小知', '。', '<结束>'];
export const VOCAB = [...QUESTION_TOKENS, ...ANSWER_TOKENS];
export const EMBEDDINGS = [
  [.2, .4, -.1], [.6, -.2, .3], [-.3, .8, .5], [.9, .5, .1],
  [1, -.8, .5], [-.5, 1.2, .8], [.4, -.6, 1.6], [-1.2, .2, -.4], [0, 0, 0],
];
export const HIDDEN = 6;
export const sigmoid = x => 1 / (1 + Math.exp(-Math.max(-700, Math.min(700, x))));
export function softmax(logits, temperature = 1) {
  const peak = Math.max(...logits);
  const exps = logits.map(x => Math.exp((x - peak) / temperature));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map(x => x / total);
}
export function contextVector(prefix = []) {
  const ids = [...QUESTION_TOKENS, ...prefix].map(t => VOCAB.indexOf(t));
  return [0, 1, 2].map(d => ids.reduce((sum, id) => sum + EMBEDDINGS[id][d], 0) / ids.length);
}
export function createModel(seed = 29) {
  let n = seed;
  const rand = () => { n = (Math.imul(n, 1664525) + 1013904223) >>> 0; return n / 4294967296 - .5; };
  return {
    w1: Array.from({length:HIDDEN}, () => Array.from({length:3}, () => rand() * 2)),
    b1: Array.from({length:HIDDEN}, () => rand() * .2),
    w2: Array.from({length:5}, () => Array.from({length:HIDDEN}, () => rand() * 2)),
    b2: Array.from({length:5}, () => rand() * .2),
  };
}
export function forward(model, prefix = [], temperature = 1, activation = true) {
  const x = contextVector(prefix);
  const z = model.w1.map((w, j) => w.reduce((s, a, i) => s + a * x[i], model.b1[j]));
  const h = activation ? z.map(sigmoid) : [...z];
  const logits = model.w2.map((w, k) => w.reduce((s, a, j) => s + a * h[j], model.b2[k]));
  const probs = softmax(logits, temperature);
  const chosen = probs.indexOf(Math.max(...probs));
  return {x,z,h,logits,probs,chosen};
}
export const TRAINING = ANSWER_TOKENS.map((_, y) => ({prefix:ANSWER_TOKENS.slice(0,y), y}));
export function gradients(model) {
  const g = {w1:model.w1.map(r=>r.map(()=>0)), b1:model.b1.map(()=>0), w2:model.w2.map(r=>r.map(()=>0)), b2:model.b2.map(()=>0)};
  let loss = 0;
  for (const {prefix,y} of TRAINING) {
    const f = forward(model,prefix);
    loss -= Math.log(Math.max(f.probs[y],1e-15)) / TRAINING.length;
    const dz2 = f.probs.map((p,k)=>(p-Number(k===y))/TRAINING.length);
    const dz1 = f.h.map((h,j)=>model.w2.reduce((s,w,k)=>s+w[j]*dz2[k],0)*h*(1-h));
    dz2.forEach((d,k)=>{g.b2[k]+=d;f.h.forEach((h,j)=>g.w2[k][j]+=d*h)});
    dz1.forEach((d,j)=>{g.b1[j]+=d;f.x.forEach((x,i)=>g.w1[j][i]+=d*x)});
  }
  return {loss, g};
}
export function train(model, epochs = 1, rate = 1.5) {
  for (let t=0;t<epochs;t++) {
    const {g} = gradients(model);
    for (const key of ['w1','w2']) model[key].forEach((r,i)=>r.forEach((_,j)=>r[j]-=rate*g[key][i][j]));
    for (const key of ['b1','b2']) model[key].forEach((_,i)=>model[key][i]-=rate*g[key][i]);
  }
  return gradients(model).loss;
}
export function generate(model, limit = 12) {
  const tokens=[];
  for(let i=0;i<limit;i++) {
    const f=forward(model,tokens), token=ANSWER_TOKENS[f.chosen];
    if(token==='<结束>') return {tokens, stopped:true};
    tokens.push(token);
  }
  return {tokens,stopped:false};
}
export function selectToken(probs,{method='greedy',k=3,p=.8,seed=42,round=0}={}) {
  const ranked=probs.map((prob,id)=>({id,prob})).sort((a,b)=>b.prob-a.prob);
  let kept=ranked;
  if(method==='greedy')kept=ranked.slice(0,1);
  else if(method==='top-k')kept=ranked.slice(0,Math.max(1,Math.min(probs.length,Math.trunc(k))));
  else if(method==='top-p'){
    kept=[];let mass=0;
    for(const row of ranked){kept.push(row);mass+=row.prob;if(mass>=p)break}
  }
  let r=seed>>>0;for(let i=0;i<=round;i++)r=(Math.imul(r,1664525)+1013904223)>>>0;
  const mass=kept.reduce((s,row)=>s+row.prob,0);let u=r/4294967296*mass;
  for(const row of kept){u-=row.prob;if(u<0)return row.id}
  return kept.at(-1).id;
}
