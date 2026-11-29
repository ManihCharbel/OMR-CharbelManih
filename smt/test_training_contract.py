from types import SimpleNamespace
import torch
from train_arabic import resize, teacher_loss, normalize_staff


def test_resize_preserves_old_parameters_and_config():
    model = SimpleNamespace(
        decoder=SimpleNamespace(embedding=torch.nn.Embedding(3, 4),
                                out_layer=torch.nn.Conv1d(4, 3, 1)),
        config=SimpleNamespace())
    emb = model.decoder.embedding.weight.detach().clone()
    weight = model.decoder.out_layer.weight.detach().clone()
    bias = model.decoder.out_layer.bias.detach().clone()
    vocabulary = {'<pad>': 0, '4c': 1, '<eos>': 2, 'AR_N_B4_A-11of25_Q1of2': 3}
    assert resize(model, vocabulary) == 3
    assert torch.equal(emb, model.decoder.embedding.weight[:3])
    assert torch.equal(weight, model.decoder.out_layer.weight[:3])
    assert torch.equal(bias, model.decoder.out_layer.bias[:3])
    assert model.i2w['3'] == 'AR_N_B4_A-11of25_Q1of2'
    assert model.config.out_categories == 4
    # An actual new input/output event must receive both embedding and head gradients.
    output = model.decoder.out_layer(model.decoder.embedding(torch.tensor([[3]])).transpose(1, 2))
    torch.nn.functional.cross_entropy(output, torch.tensor([[3]])).backward()
    assert model.decoder.embedding.weight.grad[3].norm() > 0
    assert model.decoder.out_layer.weight.grad[3].norm() > 0


def test_teacher_forcing_predicts_next_token_once():
    seen = []
    def forward(features, ids):
        seen.append(ids.tolist())
        logits = torch.full((1, 5, 3), -20.)
        for position, next_id in enumerate([2, 3, 4]):
            logits[0, next_id, position] = 20.
        return SimpleNamespace(logits=logits)
    model = SimpleNamespace(forward_decoder=forward, padding_token=0)
    row = dict(features=None, ids=torch.tensor([[1, 2, 3, 4]]))
    assert teacher_loss(model, row) < 1e-6
    assert seen == [[[1, 2, 3]]]


def test_geometry_matches_historical_baseline():
    import json
    from PIL import Image
    from arabic_encoding import BASE
    for path in (BASE/'reports/baseline').glob('*/*.run.json'):
        name = path.name.replace('.run.json', '')
        saved = json.loads(path.read_text())['preprocessing']
        image = Image.open(BASE/'data/staff_dataset/test'/f'{name}.png').convert('L')
        normalized, actual = normalize_staff(image, 256)
        assert normalized.size == tuple(saved['canvas_size'])
        for key in actual:
            assert actual[key] == saved[key]


def test_microtonal_weight_increases_cost_of_missed_fractional_event():
    def forward(features, ids):
        logits = torch.full((1, 5, 2), -10.)
        logits[0, 2, 0] = 10.  # correct ordinary event
        logits[0, 2, 1] = 10.  # wrong: fractional event should be class 3
        return SimpleNamespace(logits=logits)
    model = SimpleNamespace(forward_decoder=forward, padding_token=0)
    row = dict(features=None, ids=torch.tensor([[1, 2, 3]]),
               tokens=['<bos>', '4c', 'AR_N_B4_A-11of25_Q1of2'])
    assert teacher_loss(model, row, ar_weight=4) > teacher_loss(model, row, ar_weight=1)
