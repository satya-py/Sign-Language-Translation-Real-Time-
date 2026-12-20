"""Single A0 Gaddy pilot. Run python -m svr.a0_pilot [--evaluate]."""
import hashlib
import json
import random
import sys
from pathlib import Path

import jiwer
import numpy as np
import torch
from svr.model import load_gaddy_checkpoint
from svr.preprocess import rig_unscaled, scale
from svr.text import BLANK, clean_text, ids_to_text, text_to_ids

ROOT = Path('recordings/one_channel/session_01')
LIP = Path('checkpoints/a0_session01')
OUT = Path('checkpoints/gaddy_a0')
BASE = Path('checkpoints/gaddy.pt')


def cost(lp, text):
    y = torch.tensor(text_to_ids(text), dtype=torch.long)
    return torch.nn.functional.ctc_loss(lp, y, torch.tensor(len(lp)), torch.tensor(len(y)),
                                        blank=BLANK, reduction='sum')


def main():
    torch.set_num_threads(3)
    torch.manual_seed(43)
    with BASE.open('rb') as f:
        digest = hashlib.md5()
        for chunk in iter(lambda: f.read(1048576), b''):
            digest.update(chunk)
    if digest.hexdigest() != '69044e39f01c290cb4b71bd8eac3d087':
        raise ValueError('Incomplete or incorrect Zenodo 7183877 weights')
    OUT.mkdir(exist_ok=True)
    parts = json.loads((LIP/'split.json').read_text())
    data = {}
    for line in (ROOT/'manifest.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['id'] in parts:
            data[row['id']] = (clean_text(row['prompt']), ROOT/row['emg'])
    assert set(parts) == set(data)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_gaddy_checkpoint(BASE, device).requires_grad_(False)
    config = OUT/'gain.json'
    if '--evaluate' in sys.argv:
        gain = json.loads(config.read_text())
    else:
        with torch.no_grad():
            def validation(g):
                losses = []
                for k, (ref,path) in data.items():
                    if parts[k] == 'dev':
                        x = torch.from_numpy(scale(g*rig_unscaled(np.load(path)))).to(device)
                        lp = model(x[None])[0].log_softmax(-1).cpu()
                        losses.append(cost(lp,ref).item()/len(ref))
                print('gain', g, 'dev loss', np.mean(losses))
                return np.mean(losses)
            gain = min([.25,1,4,16,64],key=validation)
            config.write_text(json.dumps(gain))
    print('Selected input gain', gain)
    head = model.w_out
    model.w_out = torch.nn.Identity()
    features = {}
    with torch.no_grad():
        for key, (_, path) in data.items():
            x = np.load(path)
            assert x.shape[1:] == (1,)
            inp = torch.from_numpy(scale(gain*rig_unscaled(x))).to(device)
            features[key] = model(inp[None])[0].cpu()
    print('Verified weights, extracted', len(features), 'clips on', device)
    head.cpu().requires_grad_(True)
    del model
    torch.cuda.empty_cache()

    @torch.no_grad()
    def score(part, name):
        rows = []
        for k in data:
            if parts[k] != part:
                continue
            seq = head(features[k]).argmax(-1).unique_consecutive().tolist()
            hyp = ids_to_text([i for i in seq if i != BLANK]).strip()
            rows.append((k, data[k][0], hyp))
        _, ref, hyp = zip(*rows)
        wer = jiwer.wer(list(ref), list(hyp))
        cer = jiwer.cer(list(ref), list(hyp))
        print(part, name, 'WER', round(wer,4), 'CER', round(cer,4), 'exact', sum(a==b for a,b in zip(ref,hyp)))
        (OUT/f'{part}_{name}.json').write_text(json.dumps(rows, indent=2))
        return cer, np.mean([cost(head(features[k]).log_softmax(-1),ref).item()/len(ref)
                             for k,ref,_ in rows])

    best = score('dev', 'original')
    score('test', 'original')
    ckpt = OUT/'best_head.pt'
    if '--evaluate' not in sys.argv:
        opt = torch.optim.AdamW(head.parameters(), lr=.0002)
        keys = [k for k in data if parts[k]=='train']
        last = 0
        torch.save(head.state_dict(), ckpt)
        for epoch in range(1,31):
            random.Random(epoch).shuffle(keys)
            for k in keys:
                opt.zero_grad(set_to_none=True)
                lp = head(features[k]).log_softmax(-1)
                loss = cost(lp, data[k][0])/len(data[k][0])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            cer = score('dev', epoch)
            if cer < best:
                best, last = cer, epoch
                torch.save(head.state_dict(), ckpt)
            if epoch-last >= 5:
                break
        print('Selected epoch', last)
    head.load_state_dict(torch.load(ckpt, weights_only=True))
    score('test','selected')
    with torch.no_grad():
        for part in ('dev','test'):
            def predictions(tag):
                return {k:clean_text(h) for k,_,h in json.loads((LIP/f'{part}_{tag}.json').read_text())}
            original = predictions(0)
            selected = LIP/'selected.txt'
            tuned = predictions('selected' if part=='test' else
                                (selected.read_text() if selected.exists() else 3))
            rows = []
            for k in tuned:
                assert parts[k] == part
                lp = head(features[k]).log_softmax(-1)
                pick = min([tuned[k], original[k]], key=lambda h:cost(lp,h).item())
                rows.append((k,data[k][0],pick))
            _, refs, guesses = zip(*rows)
            print(part,'EMG rerank WER',jiwer.wer(list(refs),list(guesses)))
            keys = list(tuned)
            control = []
            for shift in range(1,len(keys)):
                other = []
                for k,j in zip(keys,keys[shift:]+keys[:shift]):
                    lp = head(features[j]).log_softmax(-1)
                    other.append(min([tuned[k],original[k]],key=lambda h:cost(lp,h).item()))
                control.append(jiwer.wer(list(refs),other))
            print('mismatched EMG WER mean',np.mean(control),'range',min(control),max(control))
            (OUT/f'{part}_reranked.json').write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
