"""Local CTC adaptation for the A0 session. Run python -m lipread.pilot."""
import json
import random
import re
from pathlib import Path

import jiwer
import numpy as np
import torch
import lipread
from bus import bus_text
from lipread.adapt import crops, norm, sentence_clips
from lipread.model import cpu_tick_reader, load_face_adapter
from lipflow.train_vsr import _targets

ROOT = 'recordings/one_channel'
OUT = Path('checkpoints/a0_session01')


def split(rows):
    # Hold out singleton sentences so prefixed variants stay together.
    def key(r):
        return norm(re.sub(r'^(Please remember what I said\. |Yesterday I heard this: )', '', r['prompt']))
    keys = [key(r) for r in rows]
    ids = [r['id'] for r in rows if keys.count(key(r)) == 1]
    random.Random(43).shuffle(ids)
    return {r['id']: ('dev' if r['id'] in ids[:15] else 'test' if r['id'] in ids[15:30] else 'train')
            for r in rows}


def main():
    torch.manual_seed(43)
    torch.set_num_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    data = []
    for r in sentence_clips(['session_01'], ROOT):
        a = crops(r, str(Path(lipread.LIPFLOW_MODELS)/'face_landmarker.task'),
                  (640, 480), ROOT, 'tmp/pilot01')
        coverage = float(a.any(axis=(1, 2)).mean())
        if coverage < .9:
            print('Excluded', r['id'], coverage)
            continue
        data.append(dict(id=r['id'], prompt=r['prompt'], coverage=coverage,
                         path=Path('tmp/pilot01') / (r['id']+'_640x480.npy')))
    parts = split(data)
    (OUT/'split.json').write_text(json.dumps(parts, indent=2))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.46)
    reader = cpu_tick_reader()
    model = reader.model.requires_grad_(False)
    model.encoder.to(device)
    model.ctc.to(device)
    from torch.utils.checkpoint import checkpoint
    for layer in model.encoder.encoders:
        def bounded(*args, original=layer.forward):
            if torch.is_grad_enabled():
                return checkpoint(original, *args, use_reentrant=False)
            return original(*args)
        layer.forward = bounded
    params = {k:p.requires_grad_() for k,p in model.named_parameters()
              if k.startswith('encoder.encoders.0.norm')}
    opt = torch.optim.AdamW(params.values(), lr=.0003, weight_decay=0)
    print(device, len(data), 'min coverage', min(r['coverage'] for r in data))

    def forward(r):
        from lipflow.vsr import _MEAN, _STD
        raw = torch.from_numpy(np.load(r['path'], mmap_mode='c'))[:, 4:92, 4:92]
        x = raw.to(device, torch.float32).div_(255).sub_(_MEAN).div_(_STD)[None,None]
        h, _ = model.encoder(x, None)
        return model.ctc.ctc_lo(h)[0]

    @torch.no_grad()
    def score(part, tag):
        results = []
        for r in data:
            if parts[r['id']] != part:
                continue
            ids = forward(r).argmax(-1).unique_consecutive().tolist()
            hyp = norm(bus_text(''.join(reader.token_list[i] for i in ids if i)))
            results.append((r['id'], norm(r['prompt']), hyp))
        (OUT/f'{part}_{tag}.json').write_text(json.dumps(results, indent=2))
        _, refs, hyps = zip(*results)
        wer = jiwer.wer(list(refs), list(hyps))
        print(part, tag, 'WER', wer, 'exact', sum(a==b for a,b in zip(refs,hyps)))
        return wer

    best = score('dev', 0)
    baseline = score('test', 0)
    previous = OUT/'face_3.pth'
    start = 1
    if previous.exists():
        load_face_adapter(model, previous)
        start = 4
    train = [r for r in data if parts[r['id']] == 'train']
    chosen = None
    last = 0
    if start == 4:
        resumed = score('dev', 3)
        if resumed < best:
            best, chosen, last = resumed, previous, 3
    for epoch in range(start, 21):
        random.Random(43+epoch).shuffle(train)
        losses = []
        for r in train:
            opt.zero_grad(set_to_none=True)
            y = torch.tensor(_targets(reader, r['prompt']))
            lp = forward(r).log_softmax(-1).cpu()
            loss = torch.nn.functional.ctc_loss(lp, y, torch.tensor(len(lp)), torch.tensor(len(y)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
            del lp, loss
            if device == 'cuda':
                torch.cuda.empty_cache()
        print(epoch, 'mean loss', np.mean(losses))
        path = OUT/f'face_{epoch}.pth'
        torch.save({k:p.detach().cpu().clone() for k,p in params.items()}, path)
        wer = score('dev', epoch)
        if wer < best:
            best, chosen, last = wer, path, epoch
        if epoch - last >= 4:
            break
    if chosen:
        load_face_adapter(model, chosen)
        (OUT/'selected.txt').write_text(chosen.stem.split('_')[-1])
        print('selected', chosen, 'baseline', baseline, 'adapted', score('test','selected'))
    else:
        print('No validation improvement. Keep original.')


if __name__ == '__main__':
    main()
