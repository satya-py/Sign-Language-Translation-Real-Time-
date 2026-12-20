"""Optional A0 rest check for open-vocabulary captions."""
from pathlib import Path
import threading
from time import perf_counter
import torch
from svr.phrase_pilot import classifier, envelope
from lipread.phrase_model import emg_valid


class Gate:
    def __init__(self, emit, port=None):
        self.emit=emit
        self.port=port
        self.enabled=False
        self.net=None
        self.tick=0
        self.error=None

    def load(self):
        ck=torch.load(Path(__file__).resolve().parents[1]/'checkpoints/phrases20/emg.pt',
                      map_location='cpu',weights_only=True)
        self.net=classifier('emg',1,len(ck['labels']))
        self.net.load_state_dict(ck['weights'])
        self.net.eval()
        self.index=ck['labels'].index('REST')
        self.mu,self.std=ck['mu'],ck['std']

    @torch.inference_mode()
    def rest(self,raw):
        return self.net((envelope(raw)[None]-self.mu)/self.std).softmax(1)[0,self.index].item()

    def close(self):
        if self.enabled:
            self.done.set()
            self.thread.join(timeout=.25)
        self.enabled=False

    def fallback(self,why):
        self.close()
        self.emit('input',False)
        self.emit('sensor',why+'  /  Lip reading only')

    def toggle(self):
        if self.enabled:
            self.fallback('A0 off')
            return
        try:
            import psutil
            from recorder.record import EmgBuffer,find_port
            battery=psutil.sensors_battery()
            if not battery or battery.power_plugged:
                self.fallback('Battery required')
                return
            port=self.port or find_port()
            if self.net is None:
                self.load()
            self.buf=EmgBuffer(keep_s=30,channels=1)
            self.done=threading.Event()
            self.error=None
            self.name=port
            self.tick=0
            self.thread=threading.Thread(target=self.read,args=(self.done,self.buf,port),daemon=True)
            self.thread.start()
            self.enabled=True
            self.emit('input',True)
            self.emit('decision','Waiting for A0')
        except (Exception,SystemExit) as exc:
            print(exc)
            self.fallback('Check Uno connection')

    def read(self,done,buf,port):
        from rig.reader import frames
        stats={}
        seen=0
        try:
            for chunk in frames(port,stats,channels=1,stop=done):
                dropped=stats.get('dropped',0)
                buf.push(chunk,perf_counter(),dropped-seen)
                seen=dropped
        except Exception as exc:
            if not done.is_set():
                self.error=str(exc)

    def poll(self):
        now=perf_counter()
        if not self.enabled or now-self.tick<.5:
            return
        self.tick=now
        import psutil
        battery=psutil.sensors_battery()
        if not battery or battery.power_plugged:
            self.fallback('Battery required')
        elif self.error:
            print(self.error)
            self.fallback('A0 disconnected')
        elif self.buf.last_arrival and now-self.buf.last_arrival<.5:
            level,clip=self.buf.levels()
            status=f'A0 level {level[0]:.1f}' if clip[0]<=.01 else 'A0 clipping'
            self.emit('sensor',self.name+'  /  '+status)
        else:
            self.emit('sensor',self.name+'  /  Waiting for A0')

    def check(self,crops):
        if not self.enabled:
            return None
        a,b=crops[0].t,crops[-1].t
        try:
            raw,ts=self.buf.slice(a,b,wait_s=.04)
            if emg_valid(raw,b-a) and abs(ts[0]-a)<.08 and abs(ts[-1]-b)<.08:
                return self.rest(raw)
        except (ArithmeticError,ValueError,IndexError):
            pass
        return None
