import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { evaluate, estimate, parseCSV, prepare, ranking, train } from '../web/dist/engine.mjs';

test('ties carry half credit and a constant ranking has AP equal to prevalence', () => {
  const result = evaluate('constant',[0,0,1,0],[.25,.25,.25,.25]);
  assert.equal(result.auc,.5);
  assert.equal(result.ap,.25);
  assert.equal(result.brier,.1875);
  assert.equal(result.f1,0);
  assert.equal(evaluate('perfect',[1,0],[1,0]).auc,1);
  assert.throws(()=>evaluate('bad',[1,0],[NaN,0]));
});

test('reject duplicate headers, blank customer information and invalid scenarios', () => {
  assert.throws(()=>parseCSV('id,customerID\na,b'));
  assert.throws(()=>prepare(parseCSV('id;tenure\na;bad')),/no usable/);
  assert.throws(()=>estimate([],110,1,2,3));
  assert.equal(estimate([{risk:.4}],100,10,100,25).net,0);
  assert.equal(estimate([{risk:.1}],100,20,100,10).net,-19);
});

test('browser training holds out customers and evaluates both models', () => {
  const csv = ['id,tenure,Churn', ...Array.from({length:120},(_,i)=>[i,i%17,i%3===0?1:0].join(','))].join('\n');
  const model = train(prepare(parseCSV(csv),{label:'Churn'}));
  assert.equal(new Set(model.test).size,24);
  assert.equal(model.metrics.length,2);
  assert.ok(model.metrics.every(m=>m.prevalence===1/3 && Number.isFinite(m.brier)));
});

test('reproduce exported IBM winner from the original held-out customers', () => {
  const read = name => readFileSync(new URL('../web/dist/data/ibm.'+name,import.meta.url),'utf8');
  const model = {...JSON.parse(read('json')),exported:true};
  const rows = ranking(prepare(parseCSV(read('csv')),{label:'Churn'}),model,model.test);
  const result = evaluate(model.winner,rows.map(r=>r.actual),rows.map(r=>r.risk));
  assert.deepEqual(result.matrix,model.metrics.find(m=>m.name===model.winner).matrix);
  const baseline = result.prevalence * (1 - result.prevalence);
  assert.ok(result.brier < baseline);
  for (let i=0; i<4; i++) {
    const group = rows.filter(r => Math.min(3, Math.floor(r.risk * 4)) === i);
    const mean = key => group.reduce((s,r) => s+r[key],0)/group.length;
    console.log('Risk band', i, group.length, mean('risk'), mean('actual'));
  }
  console.log(result);
});

test('unfamiliar headers cannot supply common post-outcome fields', () => {
  const data = prepare(parseCSV('Visits,CancellationReason,ChurnScore,HasExited,FinalStatus\n4,price,99,1,closed'));
  assert.deepEqual(data.schema.map(s=>s.name), ['Visits']);
  assert.throws(()=>estimate([{risk:-.1},{risk:.7}],100,1,100,20), RangeError);
  assert.throws(()=>estimate([{risk:.4}],100,1,100,20,null,[0]), RangeError);
});

test('spreadsheet exports handle BOM, quoted delimiters and incomplete rows', () => {
  const file = parseCSV('\uFEFFcustomerID;tenure\r\n"shop;1";12\r\n"shop""2";3');
  assert.deepEqual(prepare(file).ids,['shop;1','shop"2']);
  assert.throws(()=>parseCSV('id,tenure\na,1\nb'),/different number/);
  assert.throws(()=>prepare(parseCSV('id,tenure\na,1\na,2')),/unique/);
});
