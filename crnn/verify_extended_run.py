"""Verify actual weight updates, fixed evaluation inputs and exact event export."""
import argparse
import json
from pathlib import Path
import torch
from metrics import sha, save
from musicxml import export


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run
    meta = json.loads((run/'metadata.json').read_text())
    parent = torch.load(meta['parent'], map_location='cpu', weights_only=True)
    last = torch.load(run/'pilot/last.pt', map_location='cpu', weights_only=True)
    selected = torch.load(run/'pilot/best.pt', map_location='cpu', weights_only=True)
    assert selected['vocabulary'] == parent['vocabulary'] == last['vocabulary']
    assert selected['blank'] == parent['blank'] == last['blank']
    changes = {key: float((last['state_dict'][key]-value).abs().max())
               for key,value in parent['state_dict'].items() if value.is_floating_point()}
    assert changes['head.weight'] > 0
    assert changes['cnn.0.0.weight'] > 0
    assert sha(meta['parent']) == meta['parent_sha256']
    assert sha(run/'pilot/best.pt') == meta['checkpoint_sha256']
    expected = next(row['metrics'] for row in meta['selection']['checkpoints'] if row['step']==meta['selection']['best_step'])
    assert meta['validation'] == expected
    assert len(meta['selection']['checkpoints']) == 1+meta['args']['steps']//250
    assert meta['overfit']['passed'] and meta['training']['updates'] == meta['args']['steps']
    datasets = [(Path(meta['args']['dataset']),Path(meta['args']['preprocessed']))]
    datasets.append((Path(meta['args']['fresh_test']),Path(meta['args']['fresh_preprocessed'])))
    audit = json.loads(Path(meta['args']['audit']).read_text())
    fresh_audit = json.loads(Path(meta['args']['fresh_audit']).read_text())
    references = {key:row['reference_sha256'] for key,row in audit['records'].items()}
    references.update({row['id']:row['reference_sha256'] for row in fresh_audit['fresh_records']})
    checked = 0
    for dataset, cache in datasets:
        manifest = json.loads((cache/'manifest.json').read_text())
        assert manifest['dataset_manifest_sha256'] == sha(dataset/'manifest.json')
        for row in manifest['records']:
            # Preprocessor records identify exact original pairs and cached views.
            xml = dataset/row['split']/(row['id']+'.musicxml')
            assert sha(xml) == references[row['id']]
            assert sha(xml.with_suffix('.png')) == row['image_sha256']
            assert sha(cache/row['split']/(row['id']+'.npy')) == row['preprocessed_sha256']
            checked += 1
    exports = []
    export_dir = run/'prediction_exports'
    export_dir.mkdir(exist_ok=True)
    for split in ('validation','test','fresh_test'):
        for path in sorted((run/'pilot'/split).glob('*.json')):
            if path.name == 'summary.json':
                continue
            result = json.loads(path.read_text())
            assert not result['parse_error']
            xml = export_dir/(split+'_'+path.stem+'.musicxml')
            exports.append(dict(id=path.stem, split=split, **export(result['tokens'],xml)))
    report = dict(status='passed', training_updates=meta['training']['updates'],
                  selected_step=meta['selection']['best_step'],
                  parent_unchanged=True, vocabulary_unchanged=True,
                  last_head_max_change=changes['head.weight'], last_cnn_max_change=changes['cnn.0.0.weight'],
                  selected_validation_reproduced=True, input_pairs_and_caches_hash_checked=checked,
                  exact_pitched_event_exports=exports,
                  limitations='Reused exploratory tests; source isolation is not proven composition independence.')
    save(run/'verification.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='exact_pitched_event_exports'},indent=2))


if __name__ == '__main__':
    main()
