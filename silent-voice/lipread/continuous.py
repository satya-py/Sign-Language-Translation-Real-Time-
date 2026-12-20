"""Continuous, open-vocabulary visual captions. One face, no audio."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import traceback


class DemoReader:
    """Frozen visual encoder with the existing single-speaker phrase head."""
    def __init__(self, cpu=False, emit=lambda *args: None):
        import torch
        from pathlib import Path
        from lipread.model import cpu_tick_reader
        self.reader = cpu_tick_reader()
        self.head = torch.load(Path(__file__).resolve().parents[1]/'checkpoints/phrases20/video.pt',
                               weights_only=True, map_location='cpu')
        self.emit = emit
        self.device = 'cpu' if cpu or not torch.cuda.is_available() else 'cuda'

    def decode(self, rois, final):
        import torch
        import torch.nn.functional as F
        import numpy as np
        if not final:
            return [], False
        with torch.inference_mode():
            x = self.reader.to_tensor(np.stack(rois))[None]
            try:
                encoder = self.reader.model.encoder.to(self.device)
                h = encoder(x.to(self.device), None)[0].cpu()
            except RuntimeError:
                if self.device == 'cpu':
                    raise
                traceback.print_exc()
                self.__init__(cpu=True, emit=self.emit)
                self.emit('reader', '20 phrases  ·  CPU fallback')
                return self.decode(rois, final)
            pooled = F.adaptive_avg_pool1d(h.transpose(1,2),4).flatten(1)
            head = self.head
            scores = F.linear((pooled-head['mu'])/head['std'], **head['weights'])[0].softmax(0)
            label = head['labels'][scores.argmax().item()]
            return label.split(), label=='REST' or scores.max().item()<.85


class KaggleReader:
    """Use the same decoder and vocabulary as the single-speaker notebook."""
    def __init__(self, cpu=False, emit=lambda *args: None):
        import torch
        import lipread
        from inspect import signature
        from pathlib import Path
        from lipflow.vsr import LipReader
        from lipread.model import load_face_adapter
        self.device = 'cpu'
        path = Path(lipread.ROOT)/'checkpoints/kaggle_solo/lip_candidate.pt'
        # A fresh upstream LipFlow installation may lack the local mmap option.
        opts = {'low_memory': True} if 'low_memory' in signature(LipReader).parameters else {}
        self.reader = LipReader(device=self.device, beam_size=5, use_lm=True, personal=False, **opts)
        count = load_face_adapter(self.reader.model, path)
        if count != 39:
            raise ValueError('Expected the single-speaker Kaggle adapter with 39 tensors.')
        self.emit = emit
        self.try_gpu = not cpu and torch.cuda.is_available()

    def decode(self, rois, final):
        import numpy as np
        import torch
        frames = np.stack(rois)
        if self.try_gpu:
            try:
                if self.device == 'cpu':
                    self.reader.model.encoder.to('cuda')
                    self.reader.enc_device = torch.device('cuda')
                    self.device = 'cuda'
                enc = self.reader.encode(frames)
                self.emit('reader', 'Kaggle  ·  GPU encoder + CPU beam')
            except RuntimeError:
                traceback.print_exc()
                # Reload clean CPU tensors even after a partial CUDA transfer.
                self.__init__(cpu=True, emit=self.emit)
                self.emit('reader', 'Kaggle  ·  CPU fallback')
                enc = self.reader.encode(frames)
        else:
            enc = self.reader.encode(frames)
        greedy = self.reader.greedy(enc).split()
        if not final or not greedy:
            return greedy, not greedy
        words = self.reader.beam_search(enc).split()
        # A language model can complete noise into plausible sentences.
        from difflib import SequenceMatcher
        match = SequenceMatcher(None, greedy, words, autojunk=False).ratio()
        weak = match < .4 or (len(words)==1 and words[0].lower() not in
                              {'hello','yes','no','help','thanks','please','water','stop','okay'})
        return words, weak


def speech_motion(crops):
    """Require several distinct movements, not one change held in a rolling window."""
    import numpy as np
    from lipread.endpoint import lip_features
    features = [lip_features(c) for c in crops]
    if len(features)<15 or any(f is None for f in features[3:-3]):
        return False
    a = np.array([f for f in features if f is not None])
    smooth = np.median(np.stack([a[:-2],a[1:-1],a[2:]]),axis=0)
    changes = np.abs(smooth[2:]-smooth[:-2]) @ np.array([1,.5,.5])
    moving = np.flatnonzero(changes>.022)
    return (len(moving)>=7 and moving[-1]-moving[0]>=10 and
            np.ptp(smooth[:,0])>.035 and changes.sum()>.38)


def fragment(words):
    # Avoid committing isolated connectors and repetitive filler. Keep short
    # meaningful responses such as "yes", "no", "help" and "thank you".
    return bool(words) and all(w.lower() in {'and','the','a','an','i','to','of','uh','um'} for w in words)


def focus_bounds(width, x):
    """Horizontal limits in mirrored preview coordinates."""
    size=round(width*.55)
    left=max(0,min(width-size,round(width*x-size/2)))
    return left,left+size


def stream(frames, model, emit, stop, commands, replay=False, gate=None, drafts=False, focus=None):
    from lipread.endpoint import Segmenter
    from lipread.model import FrontendCache
    demo=isinstance(model,DemoReader)
    seg=Segmenter(preroll_s=.4,still_s=.52 if demo else .76,min_active_s=.32,cap_s=5,carry_s=.8)
    finals=deque()
    cache=FrontendCache()
    pending=None
    active=True
    epoch=0
    tick=0
    previous=None
    overlap=False
    last=0
    emit('state','ready')

    def decode(rois,memo,final):
        if not rois:
            return [],False
        if isinstance(model,(KaggleReader,DemoReader)):
            return model.decode(rois,final)
        reading=model.read(rois,cache=memo)
        import numpy as np
        ids=reading.topk_ids[:,0]
        peaks=(ids!=0)&(ids!=np.r_[-1,ids[:-1]])
        weak=not peaks.any() or np.exp(reading.topk_logp[peaks,0]).mean()<.55
        return reading.greedy.split(),weak

    def pump(wait=False):
        nonlocal pending,previous
        if pending:
            fut,version,final,carry,continued,decision=pending
            if not wait and not fut.done():
                return
            words,weak=fut.result()
            pending=None
            if version==epoch:
                if final and decision:
                    emit('decision',decision)
                if continued and previous:
                    for n in range(min(len(words),len(previous),6),0,-1):
                        if words[:n]==previous[-n:]:
                            words=words[n:]
                            break
                if final:
                    if weak or fragment(words):
                        words=[]
                        emit('notice','Unclear fragment skipped. Please repeat.')
                    previous=words if carry else None
                if final or words:
                    emit('caption',' '.join(words).capitalize(),final)
        if finals:
            submit(*finals.popleft())

    def submit(rois,memo,final,carry,continued,decision=None):
        nonlocal pending
        pending=(executor.submit(decode,rois,memo,final),epoch,final,carry,continued,decision)

    with ThreadPoolExecutor(max_workers=1) as executor:
        for c in frames:
            if stop.is_set():
                return
            if gate:
                gate.poll()
            while not commands.empty():
                cmd=commands.get_nowait()
                if isinstance(cmd,tuple) and cmd[0]=='focus' and focus:
                    focus(cmd[1])
                    emit('caption','',True)
                if cmd=='input' and gate:
                    gate.toggle()
                    emit('caption','',True)
                if cmd=='pause':
                    active=not active
                epoch+=1
                seg.reset()
                finals.clear()
                previous=None
                overlap=False
                emit('state','ready' if active else 'paused')
            pump()
            emit('face',c.face_ok)
            emit('motion',c.mouth_open if c.face_ok else 0)
            if not active:
                continue
            if last and c.t-last>.5:
                seg.reset()
                overlap=False
                emit('caption','',True)
                emit('state','ready')
            last=c.t
            for kind,s in seg.push(c):
                if kind=='start':
                    cache=FrontendCache()
                    tick=len(s.crops)
                    emit('state','recording')
                else:
                    if speech_motion(s.crops):
                        if len(finals)>=4:
                            finals.popleft()
                            emit('notice','Reader fell behind. A section was skipped.')
                        decision=None
                        rois=[x.roi96 for x in (s.crops[:-5] if demo and kind=='end' else s.crops)]
                        if gate and gate.enabled:
                            rest=gate.check(s.crops)
                            if rest is None:
                                decision='A0 unavailable for this caption · Camera only'
                            elif rest>=.90:
                                decision=f'A0 rest {rest:.0%} · Caption withheld'
                                rois=[]
                            else:
                                decision=f'A0 rest {rest:.0%} · Caption allowed'
                        finals.append((rois,cache,True,kind=='cap',overlap,decision))
                        pump()
                    else:
                        emit('caption','',True)
                    overlap=kind=='cap'
                    emit('state','ready')
            s=seg.segment
            if drafts and s and len(s.crops)-tick>=25 and not pending and not finals:
                tick=len(s.crops)
                submit([x.roi96 for x in s.crops],cache,False,False,overlap)
            if replay and pending:
                pump(True)
        if replay:
            for _,s in seg.flush():
                if speech_motion(s.crops):
                    finals.append(([x.roi96 for x in s.crops],cache,True,False,overlap))
            while pending or finals:
                pump(True)


def run(args,cmds,events,preview,stop):
    cap=tracker=gate=None
    def emit(*ev):
        events.put(ev)
    try:
        import cv2
        import torch
        from lipread.model import LiveModel
        from lipread.phrase_model import FACE,LiveCropper
        from lipread.run import fit
        from lipread.source import Resampler
        from lipread.types import Frame
        torch.set_num_threads(3)
        from lipread.a0_gate import Gate
        gate=Gate(emit,args.port)
        if args.emg or args.port:
            gate.toggle()
        if getattr(args,'demo20',False):
            model=DemoReader(cpu=args.cpu,emit=emit)
            emit('reader','20 phrases  ·  '+model.device.upper())
        elif getattr(args,'kaggle',False):
            model=KaggleReader(cpu=getattr(args,'cpu',False),emit=emit)
            emit('reader','Kaggle  ·  Beam 5  ·  '+('GPU pending' if model.try_gpu else 'CPU'))
        else:
            model=LiveModel(device='cpu',warmup=(4,),face_adapter=getattr(args,'adapter',None))
        tracker=LiveCropper(FACE)
        cap=cv2.VideoCapture(args.camera)
        cap.set(3,640)
        cap.set(4,480)
        center=None if isinstance(model,DemoReader) else .5
        def bounds(width):
            return (0,width) if center is None else focus_bounds(width,center)
        def focus(x):
            nonlocal center,tracker
            center=x
            tracker.close()
            tracker=LiveCropper(FACE)
        def frames():
            rs=Resampler(max_repeat=2)
            last=0
            while not stop.is_set():
                ok,img=cap.read()
                if not ok:
                    raise RuntimeError('Camera unavailable. Close other camera apps and reopen.')
                t=perf_counter()
                width=img.shape[1]
                left,right=bounds(width)
                if t-last>.075:
                    view=cv2.flip(img,1)
                    cv2.rectangle(view,(left,2),(right-1,img.shape[0]-3),(203,229,121),2)
                    preview.append(cv2.cvtColor(view,cv2.COLOR_BGR2RGB))
                    last=t
                if center is None:
                    region=cv2.resize(img,(480,360))
                    for _ in range(rs.push(t)):
                        yield from tracker.push(Frame(t,region))
                    continue
                region=img[:,width-right:width-left].copy()
                for _ in range(rs.push(t)):
                    if (left,right)!=bounds(width):
                        break
                    yield from tracker.push(fit(Frame(t,region),(640,480)))
        stream(frames(),model,emit,stop,cmds,gate=gate,drafts=getattr(args,'drafts',False),focus=focus)
    except Exception as exc:
        traceback.print_exc()
        emit('error',str(exc))
    finally:
        if gate is not None:
            gate.close()
        if cap is not None:
            cap.release()
        if tracker is not None:
            tracker.close()
