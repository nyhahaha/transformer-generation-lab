import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createModel,forward,gradients,train,generate,softmax,contextVector,selectToken} from '../learning-engine.js';
test('softmax stays normalized even for large scores',()=>{
  const p=softmax([10000,10001,9999]);assert.ok(p.every(Number.isFinite));
  assert.ok(Math.abs(p.reduce((a,b)=>a+b,0)-1)<1e-12);
});
test('the shown input is the mean of the displayed token embeddings',()=>{
  const x=contextVector();assert.deepEqual(x.map(n=>+n.toFixed(6)),[.35,.375,.2]);
  assert.notDeepEqual(contextVector(['我']),x);
});
test('backpropagation agrees with numerical derivatives for every parameter',()=>{
  const model=createModel(),{g}=gradients(model),eps=1e-5;
  for(const key of ['w1','w2','b1','b2']) {
    const matrix=key.startsWith('w');
    const rows=matrix?model[key]:[model[key]], expected=matrix?g[key]:[g[key]];
    rows.forEach((r,i)=>r.forEach((v,j)=>{
      r[j]=v+eps;const high=gradients(model).loss;
      r[j]=v-eps;const low=gradients(model).loss;r[j]=v;
      assert.ok(Math.abs((high-low)/(2*eps)-expected[i][j])<1e-7,`${key} ${i} ${j}`);
    }));
  }
});
test('training lowers loss and learns the full answer, including stop',()=>{
  const m=createModel(),before=gradients(m).loss,after=train(m,6000);
  assert.ok(after<before*.05,`loss ${before} -> ${after}`);
  const reply=generate(m);assert.equal(reply.tokens.join(''),'我是小知。');assert.equal(reply.stopped,true);
  for(let i=0;i<5;i++)assert.equal(forward(m,['我','是','小知','。'].slice(0,i)).chosen,i);
});
test('sampling honors greedy, top-k and top-p candidate bounds reproducibly',()=>{
  const p=[.1,.4,.2,.25,.05];assert.equal(selectToken(p),1);
  for(let seed=0;seed<100;seed++){
    assert.equal(selectToken(p,{method:'top-k',k:1,seed}),1);
    assert.equal(selectToken(p,{method:'top-p',p:.35,seed}),1);
    const a=selectToken(p,{method:'top-k',k:2,seed,round:3});assert.ok([1,3].includes(a));
    assert.equal(a,selectToken(p,{method:'top-k',k:2,seed,round:3}));
  }
});
