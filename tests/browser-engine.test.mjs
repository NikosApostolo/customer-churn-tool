import test from 'node:test';
import assert from 'node:assert/strict';
import {estimate, parseCSV, prepare} from '../web/dist/engine.mjs';

test('budget is a comparison and break-even uses expected retained value', () => {
  const ranked = [{risk: 0.8}, {risk: 0.2}];
  const result = estimate(ranked, 50, 20, 100, 25, 10);
  assert.equal(result.net, 0);
  assert.equal(result.breakEven, 25);
  assert.equal(result.overBudget, true);
  assert.equal(estimate(ranked, 0, 20, 100, 25, 10).breakEven, null);
});

test('inferred schema excludes outcome-related camelCase fields', () => {
  const rows = Array.from({length: 120}, (_, i) => [i % 7, i % 2, i % 2].join(','));
  const file = parseCSV(['usage,churnScore,Churn', ...rows].join('\n'));
  assert.deepEqual(prepare(file, {label: 'Churn'}).schema.map(f => f.name), ['usage']);
});
