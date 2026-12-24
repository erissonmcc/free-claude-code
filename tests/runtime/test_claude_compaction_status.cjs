const {test} = require('node:test');
const assert = require('node:assert/strict');
const {compactionStatusTracker} = require('../../src/free_claude_code/runtime/claude_compaction_status.cjs');
test('SDK compacting status starts a single temporary indicator', () => {
 const accept=compactionStatusTracker();
 assert.deepEqual(accept({type:'system',subtype:'status',status:'compacting'}), {type:'sdk_compaction',compacting:true});
 assert.equal(accept({type:'system',subtype:'status',status:'compacting'}),null);
 assert.equal(accept({type:'assistant',message:{content:[]}}),null);
 assert.deepEqual(accept({type:'system',subtype:'status',status:'requesting'}),{type:'sdk_compaction',compacting:false});
 assert.equal(accept({type:'system',subtype:'compact_boundary'}),null);
});
test('compaction boundary and idle status also stop compaction',()=>{
 const accept=compactionStatusTracker();
 accept({type:'system',subtype:'status',status:'compacting'});
 assert.deepEqual(accept({type:'system',subtype:'compact_boundary'}),{type:'sdk_compaction',compacting:false});
 accept({type:'system',subtype:'status',status:'compacting'});
 assert.deepEqual(accept({type:'system',subtype:'status',status:null}),{type:'sdk_compaction',compacting:false});
});
test('ordinary statuses and unrelated events do not claim a compaction',()=>{
 const accept=compactionStatusTracker();
 for(const message of [{type:'system',subtype:'status',status:'requesting'},
 {type:'system',subtype:'compact_boundary'}, {type:'tool_use_summary',summary:'ok'}]){
   assert.equal(accept(message),null);
 }
});
