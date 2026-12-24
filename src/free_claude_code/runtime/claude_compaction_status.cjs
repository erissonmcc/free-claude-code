'use strict';

/** The Agent SDK reports compaction independently from chat messages.
 * Status messages start/end the operation; compact_boundary confirms the end.
 * Emit only transitions, never fake progress based on token counts.
 */
function compactionStatusTracker() {
  let compacting = false;
  return message => {
    if (!message || message.type !== 'system') return null;
    if (message.subtype === 'status') {
      if (message.status === 'compacting') {
        if (compacting) return null;
        compacting = true;
        return {type: 'sdk_compaction', compacting: true};
      }
      if (compacting && (message.status === 'requesting' || message.status === null)) {
        compacting = false;
        return {type: 'sdk_compaction', compacting: false};
      }
    } else if (message.subtype === 'compact_boundary' && compacting) {
      compacting = false;
      return {type: 'sdk_compaction', compacting: false};
    }
    return null;
  };
}
module.exports = {compactionStatusTracker};
