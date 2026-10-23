// Match recorded profile IDs only. Family/alias names must never inherit results.
export function trainingRunsForProfile(study, id) {
  return (study?.runs || []).filter(run => run.profile_id === id);
}

export function selectTrainingRuns(study, {tokenizer = '', basis = 'all', sort = 'bpb'} = {}) {
  const selected = (study?.runs || []).filter(run => (!tokenizer || run.profile_id === tokenizer) &&
    (basis === 'all' || run.scoring_basis === basis));
  const key = {bpb:'final_finewiki_macro_bpb', bytes:'scoring_bytes_per_second', tokens:'scored_tokens'}[sort];
  // The UI renders scoring bases as separate tables, so NFC never ranks among original-byte results.
  return selected.sort((a,b) => a.scoring_basis.localeCompare(b.scoring_basis) ||
    (key ? (a[key] - b[key]) * (sort === 'bpb' ? 1 : -1) : a.tokenizer.localeCompare(b.tokenizer)) ||
    a.version.localeCompare(b.version));
}
