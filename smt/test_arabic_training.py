import json
from fractions import Fraction as F
from pathlib import Path
import pytest
from arabic_encoding import BASE, decode_ar, decode_tokens, expanded_vocabulary, note_token, target_tokens
from evaluate_notes import reference_events


@pytest.mark.parametrize('alter', [F('-0.44'), F('-0.5'), F('0.5'), F('1.5'), F(0), F(-1)])
@pytest.mark.parametrize('duration', [F(0), F(1, 4), F(3, 4), F(2, 3), F(8)])
def test_exact_event_roundtrip(alter, duration):
    event = ('B', 4, alter, duration)
    assert decode_tokens([note_token(event)]) == [event]


def test_malformed_ar_rejected():
    with pytest.raises(ValueError):
        decode_ar('AR_N_B4_A-11of0_Q1of2')


def test_all_original_references_roundtrip():
    files = sorted((BASE / 'data/staff_dataset').glob('*/*.musicxml'))
    assert len(files) == 44
    for path in files:
        assert decode_tokens(target_tokens(path)) == reference_events(path)


def test_ids_preserved_and_training_only_expansion():
    old = json.loads((BASE / 'checkpoint_config.json').read_text())['w2i']
    targets = [target_tokens(p) for p in (BASE / 'data/staff_dataset/train').glob('*.musicxml')]
    new = expanded_vocabulary(old, targets)
    assert all(new[k] == v for k, v in old.items())
    assert len(new) > len(old)


def test_original_saved_token_predictions_unchanged():
    from evaluate_notes import kern_events
    for path in (BASE / 'reports/baseline').glob('*/*.tokens.json'):
        assert decode_tokens(json.loads(path.read_text())) == kern_events(path.with_name(path.name.replace('.tokens.json', '.krn')))
