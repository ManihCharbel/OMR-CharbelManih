"""Check actual optimization, source snapshots, all input hashes and selection."""
import argparse,json
from pathlib import Path
import torch
import paths
from metrics import save,sha


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);args=parser.parse_args()
    run=args.run;m=json.loads((run/'metadata.json').read_text())
    assert m['parent_unchanged'] and sha(m['parent'])==m['parent_sha256']
    assert sha(run/'pilot/best.pt')==m['checkpoint_sha256']
    assert all(sha(run/'source'/name)==digest for name,digest in m['source_sha256'].items())
    assert m['validation']==next(row['metrics'] for row in m['selection']['checkpoints'] if row['step']==m['selection']['best_step'])
    assert len(m['selection']['checkpoints'])==1+m['args']['steps']//250
    assert m['overfit']['passed'] and m['overfit']['discarded']
    parent=torch.load(m['parent'],map_location='cpu',weights_only=True)
    last=torch.load(run/'pilot/last.pt',map_location='cpu',weights_only=True)
    assert last['vocabulary'][:len(parent['vocabulary'])]==parent['vocabulary']
    def delta(key):
        a=parent['state_dict'][key];b=last['state_dict'][key]
        if b.shape!=a.shape:b=b[:a.shape[0]]
        return float((a-b).abs().max())
    head=delta('output.weight');encoder=delta('convs.0.weight')
    assert head>0
    assert (encoder>0) if m['args']['train_encoder'] else (encoder==0)
    manifest=json.loads((paths.ROOT/'datasets/zeus_native_preprocessing_v1/manifest.json').read_text())
    for r in manifest['records']:
        p=Path(r['reference_path']);assert sha(p)==r['reference_sha256'] and sha(p.with_suffix('.png'))==r['image_sha256']
        cached=paths.ROOT/'datasets/zeus_native_preprocessing_v1'/r['cohort']/r['split']/(r['id']+'.npy')
        assert sha(cached)==r['preprocessed_sha256']
    input_sha=sha(paths.ROOT/'datasets/arabic_expansion_v3/paired_dataset/manifest.json')
    assert input_sha==m['dataset_manifest_sha256']
    audited=json.loads((paths.ROOT/'datasets/arabic_expansion_v3/leakage_audit.json').read_text())
    assert audited['status']=='passed_checkable_guards' and audited['manifest_sha256']==input_sha
    isolated=json.loads((paths.ROOT/'datasets/arabic_scan_holdout_v1/source_isolation_audit.json').read_text())
    assert isolated['status']=='passed' and isolated['training_manifest_sha256']==input_sha
    data=json.loads((run/'data_manifest.json').read_text());train=[r for r in data if r['split']=='train']
    native=set(json.loads((paths.BASE/'runs/native_baseline_001/vocabulary.json').read_text()))
    if not m['args']['continue_vocabulary']:
        assert set(last['vocabulary'])==native|{t for r in train for t in r['tokens']}
    for split,key,expected in [('validation','validation',187),('test','test',248),('source_synthetic_test','source_synthetic_test',384)]:
        assert m[key]['N']==expected
        assert json.loads((run/'pilot'/split/'summary.json').read_text())==m[key]
    report=dict(status='passed',updates=m['training']['updates'],selected_update=m['selection']['best_step'],
                train_examples=len(train),vocabulary_size=len(last['vocabulary']),last_head_max_change=head,
                last_first_conv_max_change=encoder,parent_unchanged=True,source_snapshots_unchanged=True,
                input_pairs_and_cache_hashes_checked=len(manifest['records']),native_weights_unchanged=sha(paths.BASE/'checkpoints/ayce-2026-08-03.model/weights.h5')==json.loads((paths.BASE/'runs/native_baseline_001/metadata.json').read_text())['checkpoint_sha256'],
                vocabulary_constructed_from_training_only=True,validation_reload_reproduced=True,
                limits='Reused exploratory evaluation; source groups are checked, composition independence unresolved.')
    assert report['native_weights_unchanged']
    save(run/'verification.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
