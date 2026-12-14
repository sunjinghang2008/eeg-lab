const assert=require('assert');const {simulate}=require('../writing_batch.cjs');
const data=[0,1,2,3].map(c=>({commands:[c],confidence:[1]}));
const empty=Object.create(null),helpful=Object.assign(Object.create(null),{'':['the '],'the ':['fox']});
const baseline=simulate(data,'the fox',empty,'stable',0,0);
const aided=simulate(data,'the fox',helpful,'stable',0,0);
assert(baseline.completed&&aided.completed);assert.equal(aided.attempts,4);assert(aided.attempts<baseline.attempts);
const rejected=simulate(data,'a',empty,'stable',1.1,0,5);assert(!rejected.completed);assert.equal(rejected.attempts,5);
assert.deepEqual(simulate(data,'the fox',empty,'insert',0,0),baseline);
console.log('Batch replay: oracle completion, candidate gain, caps and keyboard equivalence PASS');
