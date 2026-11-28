// Match recorded profile IDs only. Family/alias names must never inherit results.
export function trainingRunsForProfile(study, id) {
  return (study?.runs || []).filter(run => run.profile_id === id);
}

export function selectTrainingRuns(study, {tokenizer = '', basis = 'all', sort = 'bpb'} = {}) {
  const selected = (study?.runs || []).filter(run => (!tokenizer || run.profile_id === tokenizer) &&
    (basis === 'all' || run.scoring_basis === basis));
  const key = {bpb:'final_finewiki_macro_bpb', bytes:'scoring_bytes_per_second', tokens:'scored_tokens',
    learning_score_human:'learning_score_human', learning_score_code:'learning_score_code',
    learning_score_avg:'learning_score_avg'}[sort];
  // The UI renders scoring bases as separate tables, so NFC never ranks among original-byte results.
  return selected.sort((a,b) => a.scoring_basis.localeCompare(b.scoring_basis) ||
    (key ? compareMetric(a[key],b[key],sort==='bpb') : a.tokenizer.localeCompare(b.tokenizer)) ||
    a.version.localeCompare(b.version));
}

function compareMetric(a,b,ascending) {
  const validA=typeof a==='number'&&Number.isFinite(a),validB=typeof b==='number'&&Number.isFinite(b);
  if(!validA||!validB)return validA?-1:validB?1:0;
  return (a-b)*(ascending?1:-1);
}
