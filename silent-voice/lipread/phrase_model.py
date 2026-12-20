"""Inference for the local five-phrase pilot. No training or network calls."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F

import lipread
from lipread.crop import LiveCropper
from lipread.endpoint import Segmenter, END
from lipread.model import cpu_tick_reader
from lipread.source import ReplaySource
from lipread.run import fit
from svr.phrase_pilot import classifier, envelope, LABELS

MODELS = Path(lipread.ROOT)/'checkpoints/phrase_pilot'
FACE = str(Path(lipread.LIPFLOW_MODELS)/'face_landmarker.task')
MIN_SCORE = .70


def segmenter():
    return Segmenter(preroll_s=.5, still_s=.48, min_active_s=.24)


def emg_valid(raw, duration):
    return (raw is not None and raw.ndim == 2 and raw.shape[1] == 1
            and len(raw) >= 500 and abs(len(raw)/1000-duration) < .15
            and raw.std() >= .1 and ((raw<=2)|(raw>=1021)).mean() <= .01)


def top(probs, labels=LABELS):
    return labels[int(probs.argmax())], float(probs.max())


class Pilot:
    def __init__(self, directory=MODELS):
        torch.set_num_threads(3)
        self.reader = cpu_tick_reader()
        cfg = json.loads((directory/'results.json').read_text())
        self.weight = float(cfg['emg_weight'])
        self.labels = cfg['labels']
        if 'REST' not in self.labels or not 0 <= self.weight <= 1:
            raise ValueError('Incompatible pilot settings')
        self.models = {}
        for kind in ['video','emg']:
            ck = torch.load(directory/(kind+'.pt'), weights_only=True, map_location='cpu')
            if ck['labels'] != self.labels:
                raise ValueError('Incorrect label order')
            net = classifier(kind, ck['mu'].shape[1], len(self.labels))
            net.load_state_dict(ck['weights'])
            self.models[kind] = net.eval(), ck['mu'], ck['std']

    def score(self, kind, x):
        model, mu, std = self.models[kind]
        return model((x-mu)/std)[0].softmax(0)

    @torch.inference_mode()
    def predict(self, crops, raw=None):
        if len(crops)<15 or np.mean([c.face_ok for c in crops])<.9:
            raise ValueError('Keep your face visible and try again.')
        a = np.stack([c.roi96 for c in crops])
        h,_ = self.reader.model.encoder(self.reader.to_tensor(a)[None],None)
        video = self.score('video', F.adaptive_avg_pool1d(h.transpose(1,2),4).flatten(1))
        combined = video
        emg = None
        if emg_valid(raw,crops[-1].t-crops[0].t):
            emg = self.score('emg',envelope(raw)[None])
            combined = video*(1-self.weight)+emg*self.weight
        return tuple(top(x,self.labels) if x is not None else None for x in (video,emg,combined))


def message(result):
    label,score = result[2]
    return label if label != 'REST' and score >= MIN_SCORE else None


def replay():
    root = Path(lipread.ROOT)/'recordings/a0_pilot/session_03'
    pilot = Pilot()
    rows = [json.loads(s) for s in (root/'manifest.jsonl').read_text().splitlines()]
    total = sensor = accepted = automatic = 0
    elapsed = []
    for row in rows:
        src = ReplaySource(row['id'],realtime=False,root=str(root))
        tracker = LiveCropper(FACE)
        try:
            clip = [c for f in src.frames() for c in tracker.push(fit(f,(640,480)))]
            clip.extend(tracker.flush())
        finally:
            tracker.close()
            src.close()
        raw = np.load(root/row['emg'])
        ref = row['prompt'] or 'REST'
        start = perf_counter()
        result = pilot.predict(clip,raw)
        elapsed.append(perf_counter()-start)
        assert pilot.predict(clip)[1] is None
        total += result[0][0] == ref
        sensor += result[1] is not None and result[1][0] == ref
        accepted += (message(result) or 'REST') == ref
        seg = segmenter()
        events = [event for c in clip for event in seg.push(c)] + seg.flush()
        found = [message(pilot.predict(s.crops)) for kind,s in events if kind==END and len(s.crops)>=15]
        found = [f for f in found if f]
        automatic += found == ([ref] if ref!='REST' else [])
        print(row['id'],ref,result,'auto',found,flush=True)
    print('clips, camera, A0, chat, automatic, median CPU seconds', len(rows),total,sensor,accepted,automatic,np.median(elapsed))


if __name__=='__main__':
    replay()
