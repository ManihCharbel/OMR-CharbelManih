"""Train and compare the three existing OMR architectures on frozen Book V4."""
import argparse
from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import random
from xml.etree import ElementTree as ET
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from book_loader_v4 import BookDataset
from book_pipeline_v4 import OUT, ROOT, sha
from evaluate_notes import compare, reference_events

PAGE_NATIVE = '.model-cache/page-omr/7288d08f80ea652f0368b2ec8bfea0ca87dbdcb6'
PARENTS = {
    'page_omr': (PAGE_NATIVE, PAGE_NATIVE),
    'smt': ('smt/checkpoints/original', 'smt/runs/gpu_arabic_expansion_002/pilot/best'),
    'crnn': ('crnn/checkpoints/pretrained_torch.pt', 'crnn/runs/rare_class_sampling_008/pilot/best.pt'),
    'zeus': ('zeus/checkpoints/pretrained_torch.pt', 'zeus/runs/visual_targets_004/pilot/best.pt'),
}


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str) + '\n')
    temporary.replace(path)


class Experiment:
    def __init__(self, kind):
        self.kind = kind
        sys.path.insert(0, str(ROOT / kind))
        if kind == 'smt':
            import train_arabic as api
            self.targets = api.target_tokens
            self.decode = lambda tokens, native: api.decode_tokens(tokens, require_header=True)
        elif kind == 'crnn':
            import train as api
            self.targets = api.targets
            self.decode = lambda tokens, native: api.decode(tokens)
        else:
            import train as api
            from codec import decode
            def read_lmx(tokens, native):
                tree, _ = decode(tokens, fractional=not native, recover_conflicts=False)
                return reference_events(io.BytesIO(ET.tostring(tree.getroot())))
            self.decode = read_lmx
        self.api = api

    def load(self, path):
        if self.kind == 'smt':
            model, _ = self.api.load_model(path, 'cuda')
            return model, model.w2i, None
        model, metadata = self.api.load(path)
        if self.kind == 'crnn':
            return model, metadata['vocabulary'], metadata['blank']
        return model, metadata, None

    def expand(self, model, vocabulary, targets):
        if self.kind == 'smt':
            vocabulary = self.api.expanded_vocabulary(vocabulary, targets)
            self.api.resize(model, vocabulary)
            return vocabulary
        flat = {token for row in targets for token in row}
        if self.kind == 'crnn':
            vocabulary, _, _ = self.api.expand(model, {'vocabulary': vocabulary, 'blank': self.blank}, flat)
            return vocabulary
        return self.api.extend(model, vocabulary, flat)

    def checkpoint(self, model, vocabulary, path):
        if self.kind == 'smt':
            model.save_pretrained(path)
        elif self.kind == 'crnn':
            self.api.checkpoint(model, vocabulary, self.blank, path)
        else:
            self.api.store(model, vocabulary, path)

    def rows(self, split, labels=False):
        items = BookDataset(split, allow_test=split == 'test').records
        if self.kind == 'crnn':
            sys.path.append(str(ROOT / '.venv-crnn/lib/python3.12/site-packages'))
            import cv2
        for row in items:
            xml, png = OUT / row['reference'], OUT / row['image']
            assert sha(xml) == row['reference_sha256'] and sha(png) == row['image_sha256']
            row['events'] = reference_events(xml)
            if labels:
                row['labels'] = row['tokens'] if self.kind == 'zeus' else self.targets(xml)
            if self.kind == 'zeus':
                a = np.load(OUT / row['cache'])[:, :, 0]
            else:
                with Image.open(png) as image:
                    image = image.convert('L')
                    if self.kind == 'smt':
                        try:
                            image, _ = self.api.normalize_staff(image, 256)
                        except ValueError:
                            width = round(image.width * 128 / image.height)
                            staff = image.resize((width, 128), Image.Resampling.BILINEAR)
                            image = Image.new('L', (width, 256), 255)
                            image.paste(staff, (0, 50))
                            row['geometry_fallback'] = True
                        if image.width > 2048:
                            image = image.resize((2048, 256), Image.Resampling.BILINEAR)
                        a = np.asarray(image, dtype=np.float32) / 255
                    else:
                        width = int(128 * image.width / image.height)
                        a = (255 - cv2.resize(np.asarray(image), (width, 128))).astype(np.float32) / 255
            row['image_tensor'] = torch.from_numpy(np.ascontiguousarray(a)).to(torch.float16)
        return items

    def batches(self, rows, size, shuffle=False):
        buckets = defaultdict(list)
        order = list(rows)
        if shuffle:
            random.shuffle(order)
        for row in order:
            width = row['image_tensor'].shape[-1]
            buckets[(width + 63) // 64].append(row)
        batches = [bucket[i:i+size] for bucket in buckets.values() for i in range(0, len(bucket), size)]
        if shuffle:
            random.shuffle(batches)
        return batches

    def images(self, rows):
        width = max(r['image_tensor'].shape[-1] for r in rows)
        width = ((width + 63) // 64) * 64
        white = 0 if self.kind == 'crnn' else 1
        return torch.stack([F.pad(r['image_tensor'], (0, width-r['image_tensor'].shape[-1]), value=white) for r in rows])[:, None].cuda().float()

    def predict(self, model, vocabulary, batch, blank):
        x = self.images(batch)
        if self.kind == 'crnn':
            from model import greedy
            logits = model(x)
            return [greedy(logits[:, i:i+1], vocabulary, blank) for i in range(len(batch))], [True] * len(batch)
        is_smt = self.kind == 'smt'
        bos, eos = (vocabulary['<bos>'], vocabulary['<eos>']) if is_smt else (0, 0)
        inverse = {i: t for t, i in vocabulary.items()} if is_smt else vocabulary
        ids = torch.full((len(batch), 1), bos, device='cuda', dtype=torch.long)
        ended = torch.zeros(len(batch), dtype=torch.bool, device='cuda')
        sequences = []
        if is_smt:
            from smt_incremental_v4 import IncrementalSMT
            memory = model.forward_encoder(x)
            decoder = IncrementalSMT(model, memory, 192)
            if not getattr(model, '_incremental_verified', False):
                probe = torch.tensor([[bos, vocabulary['<b>'], eos]] * len(batch), device='cuda')
                for step in range(probe.shape[1]):
                    fast = decoder.logits(probe[:, step], step)
                    slow = model.forward_decoder(memory, probe[:, :step+1]).logits[:, :, -1]
                    torch.testing.assert_close(fast, slow, atol=.015, rtol=.012)
                model._incremental_verified = True
        else:
            memory = model.encode(x)
            projected = model.attention_encoder(memory)
            h = memory.new_zeros(len(batch), 192)
            c = h.clone()
        for position in range(192 if is_smt else 260):
            if is_smt:
                token = decoder.logits(ids[:, -1], position).argmax(1)
                ids = token[:, None]
            else:
                logits, h, c = model.step(ids[:, -1], h, c, memory, projected)
                token = logits.argmax(-1)
                ids = token[:, None]
            sequences.append(token)
            ended |= token == eos
            if bool(ended.all()):
                break
        output = []
        for sequence in torch.stack(sequences, dim=1).tolist():
            output.append([inverse[i] for i in sequence[:sequence.index(eos) if eos in sequence else len(sequence)]])
        return output, ended.tolist()

    def loss(self, model, vocabulary, rows):
        images = self.images(rows)
        lookup = vocabulary if self.kind == 'smt' else self.lookup
        ids = [[lookup[t] for t in r['labels']] for r in rows]
        if self.kind == 'crnn':
            logits = model(images).float().log_softmax(-1)
            lengths = [len(r) for r in ids]
            assert all(len(r) + sum(a == b for a, b in zip(r, r[1:])) <= logits.shape[0] for r in ids)
            return F.ctc_loss(logits, torch.tensor(sum(ids, []), device='cuda'), [logits.shape[0]]*len(rows), lengths, blank=self.blank)
        bos, eos = (lookup['<bos>'], lookup['<eos>']) if self.kind == 'smt' else (0, 0)
        sequences = [torch.tensor([bos] + seq + [eos]) for seq in ids]
        sequence = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=-100).cuda()
        inp, target = sequence[:, :-1].clamp_min(0), sequence[:, 1:]
        if self.kind == 'smt':
            with torch.no_grad():
                memory = model.forward_encoder(images)
            logits = model.forward_decoder(memory, inp).logits
        else:
            logits = model.teacher(model.encode(images), inp).transpose(1, 2)
        losses = F.cross_entropy(logits.float(), target, reduction='none')
        weights = (target != -100).float()
        for i, row in enumerate(rows):
            for j, token in enumerate(row['labels']):
                if token.startswith('AR_N_') or token in ('slash-flat', 'quarter-sharp'):
                    weights[i, j] = 2
        return (losses*weights).sum() / weights.sum()


def summarize(rows):
    total = Counter()
    for row in rows:
        total.update({key: value for key, value in row['counts'].items() if isinstance(value, int)})
    n, m, c = (total[k] for k in ('N', 'M', 'C'))
    micro = total['microtonal_reference']
    return dict(total, examples=len(rows), overall=c/n, f1=2*c/(n+m),
                arabic_pitch=total['microtonal_pitch_correct']/micro,
                arabic_complete=total['microtonal_complete_correct']/micro,
                arabic_precision=total['microtonal_pitch_correct']/max(1, total['predicted_fractional']),
                parse_failures=sum(row['error'] is not None for row in rows))


@torch.inference_mode()
def evaluate(exp, model, vocabulary, rows, blank, path, native=False):
    model.eval()
    results = []
    for batch in exp.batches(rows, 16):
        predictions, ended = exp.predict(model, vocabulary, batch, blank)
        for row, tokens, eos in zip(batch, predictions, ended):
            error, events = None, []
            try:
                if not eos:
                    raise ValueError('No EOS at fixed decoding cap')
                events = exp.decode(tokens, native)
            except (ValueError, AssertionError, IndexError, KeyError, TypeError, AttributeError) as exc:
                error = f'{type(exc).__name__}: {exc}'
            counts, alignment = compare(row['events'], events)
            counts['predicted_fractional'] = sum(p[2].denominator != 1 for p in events)
            results.append(dict(id=row['id'], spread=row['source_spread'], tokens=tokens,
                                counts=counts, alignment=alignment, error=error))
    summary = {'all': summarize(results)}
    fresh = [row for row in results if row['spread'] in (52, 78)]
    if fresh and path.name.startswith('test'):
        summary['previously_unbenchmarked_spreads_52_78'] = summarize(fresh)
    write(path, dict(summary=summary, examples=results))
    print(path.name, summary, flush=True)
    return summary['all']


def rank(metrics):
    return metrics['f1'], metrics['arabic_complete'], metrics['arabic_precision']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=PARENTS)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    random.seed(53)
    torch.manual_seed(53)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    if args.model == 'page_omr':
        from page_omr_book_v4 import PageOMR
        exp = PageOMR(ROOT)
        run = ROOT / 'artifacts/page_omr/runs' / args.run
    else:
        exp = Experiment(args.model)
        run = ROOT / args.model / 'runs' / args.run
    run.mkdir(parents=True, exist_ok=False)
    native, parent = [ROOT / p for p in PARENTS[args.model]]
    def identity(path):
        return {str(f.name): sha(f) for f in sorted(path.glob('*')) if f.is_file()} if path.is_dir() else sha(path)
    metadata = dict(args=vars(args), native=str(native), parent=str(parent),
                    native_identity=identity(native), parent_identity=identity(parent),
                    gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), seed=53,
                    corpus_sha256=sha(OUT/'paired_dataset/manifest.json'),
                    split_plan_sha256=sha(OUT/'source_family_split.json'),
                    selection='Full V4 validation decoded complete-note F1, then Arabic exact note recall, then Arabic pitch precision. Parent eligible.',
                    history=[], attempted_updates=0, selected_epoch=0, status='started')
    write(run/'metadata.json', metadata)
    for source in [Path(__file__), ROOT/'common/evaluate_notes.py', Path(__file__).with_name('smt_incremental_v4.py')]:
        (run/source.name).write_bytes(source.read_bytes())
    training = exp.rows('train', labels=True)
    validation = exp.rows('validation')
    write(run/'input_manifest.json', {split: [dict(id=r['id'], image_sha256=r['image_sha256'], reference_sha256=r['reference_sha256'], family=r['source_family'], geometry_fallback=r.get('geometry_fallback',False)) for r in rows] for split,rows in [('train',training),('validation',validation)]})
    native_model, native_vocab, native_blank = exp.load(native)
    metadata['validation_native'] = evaluate(exp, native_model, native_vocab, validation, native_blank, run/'validation_native.json', native=True)
    write(run/'metadata.json', metadata)
    if native == parent:
        model, vocabulary, exp.blank = native_model, native_vocab, native_blank
        base = metadata['validation_native']
    else:
        model, vocabulary, exp.blank = exp.load(parent)
        base = evaluate(exp, model, vocabulary, validation, exp.blank, run/'validation_parent.json')
    del native_model
    best = rank(base)
    vocabulary = exp.expand(model, vocabulary, [r['labels'] for r in training])
    if args.model == 'smt':
        model.encoder.requires_grad_(False)
    elif args.model != 'page_omr':
        exp.lookup = {token: i for i, token in enumerate(vocabulary)}
    lr = {'smt': 0.00016, 'crnn': 0.00020, 'zeus': 0.00015, 'page_omr': 0.00009}[args.model]
    backbone, head = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (backbone if name.startswith(('cnn.', 'convs.', 'bns.', 'encoder_rnns.')) else head).append(parameter)
    optimizer = torch.optim.AdamW([{'params': head, 'lr': lr}, {'params': backbone, 'lr': lr*.2}])
    if args.model == 'page_omr':
        vocabulary._tokenizer.save(str(run/'vocabulary.json'))
        vocab_size = vocabulary.vocab_size
    else:
        write(run/'vocabulary.json', vocabulary)
        vocab_size = len(vocabulary)
    metadata.update(lr=lr, train_examples=len(training), validation_examples=len(validation), validation_parent=base,
                    vocab_size=vocab_size, smt_encoder_frozen=args.model=='smt')
    start = time.monotonic()
    checkpoint_name = 'best' if args.model == 'smt' else 'best.pt'
    for epoch in range(1, args.epochs+1):
        model.train()
        if args.model == 'smt':
            model.encoder.eval()
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.eval()
        accumulated = 0.
        count = 0
        for batch in exp.batches(training, args.batch_size, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.model in ('smt','page_omr')):
                loss = exp.loss(model, vocabulary, batch)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f'Nonfinite loss in epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            metadata['attempted_updates'] += 1
            count += len(batch)
            accumulated += float(loss.detach())*len(batch)
            if metadata['attempted_updates'] % 100 == 0:
                print('train',epoch,metadata['attempted_updates'],count,round(accumulated/count,4),flush=True)
        assert count == len(training)
        score = evaluate(exp, model, vocabulary, validation, exp.blank, run/f'validation_epoch_{epoch}.json')
        metadata['history'].append(dict(epoch=epoch, updates=metadata['attempted_updates'], train_examples=count, mean_loss=accumulated/count, validation=score))
        if rank(score) > best:
            best = rank(score)
            metadata.update(selected_epoch=epoch, selected_updates=metadata['attempted_updates'])
            exp.checkpoint(model, vocabulary, run/checkpoint_name)
        exp.checkpoint(model, vocabulary, run/('last' if args.model=='smt' else 'last.pt'))
        torch.save(optimizer.state_dict(), run/'optimizer.pt')
        metadata['training_seconds'] = time.monotonic()-start
        write(run/'metadata.json', metadata)
    selected = run/checkpoint_name if metadata['selected_epoch'] else parent
    metadata.update(status='selection_frozen', selected_checkpoint=str(selected), selected_identity=identity(selected))
    write(run/'metadata.json', metadata)
    del model, optimizer
    torch.cuda.empty_cache()
    test = exp.rows('test')
    for label, path in [('native', native), ('parent', parent), ('selected', selected)]:
        if label == 'parent' and path == native:
            (run/'test_parent.json').hardlink_to(run/'test_native.json')
            continue
        model, vocab, blank = exp.load(path)
        evaluate(exp, model, vocab, test, blank, run/f'test_{label}.json', native=label=='native')
        del model
    assert identity(parent)==metadata['parent_identity'] and identity(native)==metadata['native_identity']
    metadata['test_results'] = {label: json.loads((run/f'test_{label}.json').read_text())['summary'] for label in ('native','parent','selected')}
    metadata['status']='complete'
    write(run/'metadata.json', metadata)


if __name__ == '__main__':
    main()
