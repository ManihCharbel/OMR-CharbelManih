"""Select completed Zeus experiments using validation and retain all comparisons."""
import csv,json
from pathlib import Path
import paths
from metrics import save,sha
from evaluate_notes import reference_events


def main():
    names=['arabic_adaptation_002','visual_adaptation_003','visual_targets_004']
    runs={name:json.loads((paths.BASE/'runs'/name/'metadata.json').read_text()) for name in names}
    def criterion(name):
        v=runs[name]['validation'];return (v['microtonal_pitch_recall'],v['complete_note_f1'],-v['note_error_rate'])
    selected=max(names,key=criterion);m=runs[selected]
    baseline=json.loads((paths.BASE/'runs/native_baseline_001/metadata.json').read_text())
    data=json.loads((paths.BASE/'runs'/selected/'data_manifest.json').read_text());training=[r for r in data if r['split']=='train']
    notes=[e for r in training for e in reference_events(r['reference_path'])]
    phases={name:dict(updates=v['training']['updates'],selected_update=v['selection']['best_step'],validation=v['validation'],legacy_test=v['test'],source_synthetic_test=v['source_synthetic_test'],metadata_sha256=sha(paths.BASE/'runs'/name/'metadata.json')) for name,v in runs.items()}
    summary=dict(model='Zeus solo26 ayce-2026-08-03',method='Residual CNN + BiLSTM encoder + Bahdanau attention LSTM decoder, visual LMX',selected_run=selected,selected_checkpoint=f'zeus/runs/{selected}/pilot/best.pt',selected_checkpoint_sha256=m['checkpoint_sha256'],full_data_updates_attempted=sum(v['training']['updates'] for v in runs.values()),selected_lineage_full_data_updates=m['selection']['best_step'],discarded_gate_updates=sum(v['overfit']['updates'] for v in runs.values()),discarded_timing_updates=10,new_labelled_images=0,training_examples=len(training),training_pitched_events=len(notes),training_fractional_events=sum(e[2].denominator!=1 for e in notes),quarantined_training_pairs=16,validation_examples=8,legacy_test_examples=10,source_synthetic_test_examples=16,native_baseline=baseline['results'],after_training=dict(legacy_test=m['test'],source_synthetic_test=m['source_synthetic_test'],validation=m['validation'],synthetic_training=m['synthetic_train']),phases=phases,selection='Compare validation micro-pitch recall, F1 and lower NER under fixed F1 floor; never use test scores to select.',data_quality='21 visual/semantic accidental-carry disagreements in existing corpus. Native-preserving visual arm quarantines16training cases only; fixed heldout references stay unchanged.',documentation='zeus/README.md',sources='zeus/research_sources.json',error_analysis='zeus/runs/arabic_error_analysis.json',tests='zeus/runs/contract_tests.txt',limits=['Tests reused exploratory, not pristine benchmarks.','Composition-level independence and upstream pretraining overlap unresolved.','Reference and authored synthetic accuracy is not raw-book transcription accuracy.','High fractional recall coexists with false fractional predictions; report precision and duration too.'],publication='local only')
    save(paths.BASE/'experiment_summary.json',summary)
    rows=[]
    for stage,metrics in [('native',baseline['results']['main_test'])]+[(n,runs[n]['test']) for n in names]:
        rows.append(dict(stage=stage,test='legacy',complete_correct=metrics['C'],reference=metrics['N'],complete_recall=metrics['complete_note_recall'],f1=metrics['complete_note_f1'],micro_correct=metrics['microtonal_pitch_correct'],micro_reference=metrics['microtonal_reference'],micro_recall=metrics['microtonal_pitch_recall'],micro_complete=metrics['microtonal_complete_correct'],micro_precision=metrics['microtonal_pitch_precision'],false_fractional=metrics['false_fractional_on_ordinary']))
    for stage,metrics in [('native',baseline['results']['source_synthetic_test'])]+[(n,runs[n]['source_synthetic_test']) for n in names]:
        rows.append(dict(stage=stage,test='source_synthetic',complete_correct=metrics['C'],reference=metrics['N'],complete_recall=metrics['complete_note_recall'],f1=metrics['complete_note_f1'],micro_correct=metrics['microtonal_pitch_correct'],micro_reference=metrics['microtonal_reference'],micro_recall=metrics['microtonal_pitch_recall'],micro_complete=metrics['microtonal_complete_correct'],micro_precision=metrics['microtonal_pitch_precision'],false_fractional=metrics['false_fractional_on_ordinary']))
    with (paths.BASE/'runs/before_after.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    memory_path=paths.ROOT/'EXPERIMENT_MEMORY.json';memory=json.loads(memory_path.read_text());memory.pop('new_model_in_progress',None);memory['Zeus']=summary
    memory['findings'] += ['Zeus native baseline184/248 complete and0/12fractional; independently verified34/34native TF/PyTorch sequences.','22000Zeus full-data updates attempted across3arms; semantic-suffix arms rejected by validation. Visual-format arm selected5500updates from native weights,138training examples after16training-onlyquarantines.','Selected Zeus: legacy194/248complete,11/12fractional pitch,8/12fractional pitch+duration; source-synthetic229/384complete,54/64fractional pitch,45/64fractional complete.','Zeus overpredicts fractionals:13ordinary legacy notes and54ordinary synthetic notes; fractional pitch precision11/24and54/115. Nine legacy false fractionals have explicit wrongly predicted glyphs, four carry from earlier signs. None of13matches the recorded source visual ambiguities.','Zeus failure on one legacy fractional pitch is C5+1/2duration1/12 decoded as D5natural1/8; three other correctly pitched fractionals have wrong duration.','Visual-format+training-quarantine arm outperformed semantic-suffix arms; changes are bundled, so this does not isolate format, quarantine or architecture as the cause.']
    memory['reports'].append('zeus/README.md')
    memory['findings']=list(dict.fromkeys(memory['findings']));memory['reports']=list(dict.fromkeys(memory['reports']))
    memory_path.write_text(json.dumps(memory,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ('selected_checkpoint','selected_lineage_full_data_updates','full_data_updates_attempted','training_examples','training_pitched_events','training_fractional_events')},indent=2))


if __name__=='__main__':main()
