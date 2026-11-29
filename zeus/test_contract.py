from fractions import Fraction as F
from pathlib import Path
import json
import pytest
import paths
from codec import encode,decode
from evaluate_notes import reference_events
from metrics import score


def test_all_existing_pairs_have_exact_decomposed_roundtrip(tmp_path):
    count=0
    for release in ('arabic_expansion_v3','arabic_scan_holdout_v1'):
        for source in (paths.ROOT/'datasets'/release/'paired_dataset').glob('*/*.musicxml'):
            tokens,warnings=encode(source);tree,decoded_warnings=decode(tokens,True)
            output=tmp_path/'roundtrip.musicxml';tree.write(output)
            assert reference_events(source)==reference_events(output),source
            assert not warnings and not decoded_warnings
            count+=1
    assert count==188


def test_fractional_semantics_do_not_silently_carry_into_explicit_natural(tmp_path):
    tokens='measure key:fifths:0 time beats:3 beat-type:4 clef:G2 C4 quarter slash-flat alter:-11of25 C4 quarter alter:-11of25 C4 quarter alter:0of1'.split()
    tree,_=decode(tokens,True);out=tmp_path/'prediction.musicxml';tree.write(out)
    assert [e[2] for e in reference_events(out)]==[F(-11,25),F(-11,25),F(0)]


def test_native_vocabulary_cannot_represent_fractional_accidentals():
    tokens=json.loads((paths.BASE/'runs/native_baseline_001/vocabulary.json').read_text())
    assert 'slash-flat' not in tokens and 'quarter-sharp' not in tokens
    assert not any(t.startswith('alter:') for t in tokens)


def test_conflicting_semantic_alterations_are_rejected():
    with pytest.raises(ValueError,match='Conflicting semantic alterations'):
        decode('measure C4 quarter alter:0of1 alter:1of2'.split(),True)


def test_recovery_drops_ambiguous_note_without_inventing_its_pitch(tmp_path):
    tokens='measure C4 quarter alter:0of1 D4 quarter alter:0of1 alter:1of2 E4 quarter alter:0of1'.split()
    tree,warnings=decode(tokens,True,recover_conflicts=True)
    out=tmp_path/'partial.musicxml';tree.write(out)
    assert [event[0] for event in reference_events(out)]==['C','E']
    assert 'Dropped ambiguous note' in warnings


def test_failed_prediction_keeps_all_reference_events_in_denominator(tmp_path):
    source=next((paths.ROOT/'datasets/arabic_expansion_v3/paired_dataset/test').glob('*.musicxml'))
    metrics=score([dict(id='bad',split='test',reference_path=str(source),image_sha256='fixture',tokens=['broken'],prediction_path=str(tmp_path/'missing.musicxml'),error='deliberate failure')],tmp_path/'score')
    assert metrics['N']==len(reference_events(source)) and metrics['C']==0
    assert metrics['parse_failures']==1 and metrics['D']==metrics['N']


def test_training_vocabulary_uses_only_training_tokens():
    initial=set(json.loads((paths.BASE/'runs/native_baseline_001/vocabulary.json').read_text()))
    train={t for p in (paths.ROOT/'datasets/arabic_expansion_v3/paired_dataset/train').glob('*.musicxml') for t in encode(p)[0]}
    assert {'slash-flat','quarter-sharp','alter:-11of25','alter:1of2'} <= train
    # The original rows are stable; the only appended rows are the fixed training union.
    learned=json.loads((paths.BASE/'runs/arabic_adaptation_002/vocabulary.json').read_text())
    assert set(learned)==initial|train


def test_visual_training_view_quarantines_only_train_and_preserves_exact_labels(tmp_path):
    base=paths.ROOT/'datasets/zeus_visual_lmx_v1'
    manifest=json.loads((base/'manifest.json').read_text())
    quarantine=json.loads((base/'quarantine.json').read_text())
    assert len(manifest['records'])==138 and len(quarantine['records'])==16
    accepted={r['id'] for r in manifest['records']}
    excluded={r['id'] for r in quarantine['records']}
    assert not accepted&excluded
    assert all(r['split']=='train' for r in quarantine['records']+manifest['records'])
    heldout={p.stem for p in (paths.ROOT/'datasets/arabic_expansion_v3/paired_dataset').glob('*/*.musicxml') if p.parent.name!='train'}
    assert not (accepted|excluded)&heldout
    for row in manifest['records']:
        target=(base/'train'/(row['id']+'.lmx')).read_text().split()
        assert not any(t.startswith('alter:') for t in target)
        tree,warnings=decode(target,True)
        out=tmp_path/'visual.musicxml';tree.write(out)
        assert not warnings
        assert reference_events(out)==reference_events(row['reference_path'])
