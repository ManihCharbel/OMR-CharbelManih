"""Adapt the archived page-omr checkpoint to V4's single-staff image pairs."""

from PIL import Image
import torch
from torch.nn import functional as F


class PageOMR:
    kind = 'page_omr'

    def __init__(self, root):
        import os
        import sys
        os.environ.setdefault('HF_HOME', str(root / '.model-cache/huggingface'))
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        sys.path.insert(0, str(root / 'third_party/page-omr/src'))
        sys.path.insert(0, str(root / 'smt'))
        sys.path.append(str(root / '.venv-page-omr/lib/python3.12/site-packages'))
        from omr.image_processing.simple import SimpleImageProcessor
        from arabic_encoding import target_tokens, decode_tokens
        self.targets = target_tokens
        self.decode_tokens = decode_tokens
        self.processor = SimpleImageProcessor(target_height=112, target_width=672)
        self.root = root

    def load(self, path):
        from omr.utils.hub import load_from_hub
        native = self.root / '.model-cache/page-omr/7288d08f80ea652f0368b2ec8bfea0ca87dbdcb6'
        model, tokenizer, _, _ = load_from_hub(str(native), device='cuda')
        if path.is_dir():
            model.load_state_dict(torch.load(path/'omr_model.pt', map_location='cpu', weights_only=True), strict=True)
        else:
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            self.expand(model, tokenizer, [checkpoint['additions']])
            model.decoder.load_state_dict(checkpoint['decoder'], strict=True)
        model.encoder.requires_grad_(False)
        return model, tokenizer, None

    def decode(self, prediction, native):
        text = prediction
        # Preserve the history's original notation converter for standard kern.
        if '**ekern_1.0' not in text and 'AR_N_' not in text:
            from omr.evaluation.converters import kern_to_musicxml
            from evaluate_notes import reference_events
            import io
            xml, error = kern_to_musicxml(text)
            if xml is None:
                raise ValueError(error)
            return reference_events(io.BytesIO(xml.encode() if isinstance(xml, str) else xml))
        return self.decode_tokens([text], require_header=True)

    def expand(self, model, tokenizer, targets):
        from tokenizers import AddedToken
        old_size = tokenizer.vocab_size
        candidates = sorted({t for seq in targets for t in seq if t.startswith('AR_N_') or t == '**ekern_1.0'})
        additions = [t for t in candidates if tokenizer._tokenizer.token_to_id(t) is None]
        tokenizer._tokenizer.add_tokens([AddedToken(t, normalized=False) for t in additions])
        vocabulary_size = tokenizer.vocab_size
        decoder = model.decoder
        original = decoder.token_embedding.weight
        embedding = torch.nn.Embedding(vocabulary_size, original.shape[1], device='cuda')
        with torch.no_grad():
            embedding.weight[:old_size].copy_(original)
            embedding.weight[old_size:].normal_(std=.02)
        decoder.token_embedding = embedding
        decoder.lm_head = torch.nn.Linear(original.shape[1], vocabulary_size, bias=False, device='cuda')
        decoder.lm_head.weight = embedding.weight
        decoder._vocab_size = model._vocab_size = vocabulary_size
        model.v4_additions = additions
        for sequence in targets:
            if sequence and sequence[0] != '**ekern_1.0':
                continue
            text = ''.join(sequence).replace('<b>', '\n')
            ids = tokenizer.encode(text)
            if tokenizer.unk_token_id in ids or tokenizer.decode(ids) != text:
                raise ValueError(f'Page-omr target does not roundtrip: {text[:160]!r}')
        return tokenizer

    def checkpoint(self, model, vocabulary, path):
        torch.save(dict(decoder=model.decoder.state_dict(), additions=model.v4_additions), path)

    def rows(self, split, labels=False):
        from book_loader_v4 import BookDataset
        from book_pipeline_v4 import OUT, sha
        from evaluate_notes import reference_events
        rows = BookDataset(split, allow_test=split == 'test').records
        for row in rows:
            xml, png = OUT/row['reference'], OUT/row['image']
            assert sha(xml)==row['reference_sha256'] and sha(png)==row['image_sha256']
            row['events'] = reference_events(xml)
            if labels:
                row['labels'] = self.targets(xml)
            with Image.open(png) as image:
                row['image_tensor'] = self.processor(image)['pixel_values'][0].half()
        return rows

    def batches(self, rows, size, shuffle=False):
        import random
        order = list(rows)
        if shuffle:
            random.shuffle(order)
        return [order[i:i+size] for i in range(0, len(order), size)]

    @torch.no_grad()
    def features(self, model, rows):
        if all('page_features' in row for row in rows):
            return torch.stack([row['page_features'] for row in rows]).cuda()
        model.encoder.eval()
        inputs = torch.stack([row['image_tensor'] for row in rows]).cuda().float()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            memory = model.encode(inputs).to(torch.bfloat16)
        for row, item in zip(rows, memory.cpu()):
            row['page_features'] = item
        return memory

    def predict(self, model, vocabulary, batch, blank):
        memory = self.features(model, batch)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            ids = model.decoder.generate(memory, max_length=320, sos_token_id=vocabulary.sos_token_id,
                                         eos_token_id=vocabulary.eos_token_id, min_new_tokens=0)
        sequences = ids.tolist()
        return [vocabulary.decode(seq) for seq in sequences], [vocabulary.eos_token_id in seq for seq in sequences]

    def loss(self, model, vocabulary, rows):
        targets = [torch.tensor(vocabulary.encode(''.join(r['labels']).replace('<b>', '\n'))) for r in rows]
        ids = torch.nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=-100).cuda()
        memory = self.features(model, rows)
        logits = model.decoder(input_ids=ids[:, :-1].clamp_min(0), encoder_hidden_states=memory)['logits']
        return F.cross_entropy(logits.float().transpose(1, 2), ids[:, 1:])
