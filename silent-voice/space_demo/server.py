"""Single-presenter private Space. Only the fixed HTML page is served."""
import json
import os
import time
import threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import torch
import lipread
from lipread.continuous import DemoReader, speech_motion
from lipread.crop import LiveCropper
from lipread.endpoint import Segmenter
from lipread.types import Frame


class Presenter:
    def __init__(self):
        torch.set_num_threads(2)
        self.model = DemoReader()
        self.tracker = None
        self.last = 0
        self.owner = None

    def reset(self):
        if self.tracker:
            self.tracker.close()
        self.tracker = self.owner = None
        self.seg = Segmenter(preroll_s=.4, still_s=.52, min_active_s=.32, cap_s=5, carry_s=.8)
        self.t = 0

    def process(self, owner, data):
        if time.monotonic()-self.last>8:
            self.reset()
        if self.owner and owner!=self.owner:
            return {'error':'Another camera is active. Retry in 10 seconds.'}
        if not data:
            self.reset()
            return {}
        if not self.tracker:
            self.tracker = LiveCropper(str(Path(lipread.LIPFLOW_MODELS)/'face_landmarker.task'))
            self.owner = owner
        self.last = time.monotonic()
        labels = []
        pos = 0
        for _ in range(12):
            size = int.from_bytes(data[pos:pos+4],'big')
            pos += 4
            if not 0<size<=150000 or pos+size>len(data):
                raise ValueError()
            img = cv2.imdecode(np.frombuffer(data[pos:pos+size],np.uint8),cv2.IMREAD_COLOR)
            if img is None or img.shape[:2]!=(360,480):
                raise ValueError()
            pos += size
            self.t += .04
            for crop in self.tracker.push(Frame(self.t,img)):
                for kind,s in self.seg.push(crop):
                    if kind!='start' and speech_motion(s.crops):
                        frames = s.crops[:-5] if kind=='end' else s.crops
                        words,weak = self.model.decode([c.roi96 for c in frames],True)
                        if not weak:
                            labels.append(' '.join(words))
            if pos==len(data):
                break
        if pos!=len(data):
            raise ValueError()
        return dict(labels=labels, status='Face the camera' if not crop.face_ok else
                    ('Reading lips' if self.seg.segment else 'Ready'))


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, mime='application/json'):
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.split('?')[0]!='/':
            return self.send_error(404)
        page = Path(__file__).with_name('index.html').read_text(encoding='utf8')
        self.reply(page.replace('PHRASE_LIST',' • '.join(p for p in app.model.head['labels']
                                                           if p!='REST')).encode(),'text/html; charset=utf-8')

    def do_POST(self):
        owner = self.headers.get('X-Camera','')
        if self.path!='/frames' or len(owner)!=36:
            return self.send_error(400)
        try:
            size = int(self.headers.get('Content-Length','-1'))
            if not 0<=size<=1800000:
                return self.send_error(413)
            data = self.rfile.read(size)
            with lock:
                result = app.process(owner,data)
        except (ValueError,cv2.error):
            return self.send_error(400)
        self.reply(json.dumps(result).encode())

    def log_message(self,*args):
        pass


if __name__=='__main__':
    app = Presenter()
    app.reset()
    lock = threading.Lock()
    server = ThreadingHTTPServer((os.getenv('BIND','127.0.0.1'),7860),Handler)
    server.timeout=1
    print('Ready on port 7860',flush=True)
    while True:
        server.handle_request()
        with lock:
            if app.owner and time.monotonic()-app.last>8:
                app.reset()
