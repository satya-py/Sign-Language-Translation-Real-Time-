"""Local five-phrase chat. Space starts and stops one attempt."""
import argparse
import queue
import random
import threading
import time
import tkinter as tk
from tkinter import messagebox
import traceback
from concurrent.futures import ThreadPoolExecutor

BG = '#eff3f7'
INK = '#10253a'
ACCENT = '#00695c'
MUTED = '#53667b'


def camera(args, cmds, events, preview, stop):
    cap = tracker = None
    def emit(*event):
        events.put(event)
    try:
        import cv2
        from lipread.phrase_model import Pilot, FACE, LiveCropper, segmenter, message
        from lipread.run import fit
        from lipread.source import Resampler
        from lipread.types import Frame
        import psutil
        wide = hasattr(args,'directory')
        pilot = Pilot(args.directory) if wide else Pilot()
        emit('weight',pilot.weight)
        tracker = LiveCropper(FACE)
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            raise RuntimeError('Camera unavailable. Close Meet and other camera apps, then reopen.')
        cap.set(3,640)
        cap.set(4,480)
        buf = sensor = None
        if args.emg or args.port:
            from recorder.record import SerialEmg, EmgBuffer, find_port
            battery = psutil.sensors_battery()
            if not battery or battery.power_plugged:
                raise RuntimeError('A0 disabled. Battery operation could not be confirmed.')
            try:
                port = args.port or find_port()
                buf = EmgBuffer(channels=1)
                sensor = SerialEmg(port,buf)
                sensor.start()
                emit('sensor',port+'   ·   Connecting')
            except SystemExit:
                emit('sensor','Uno missing   ·   Camera only')
        def infer(clip,signal):
            x = None
            if signal is not None:
                a,b = clip[0].t,clip[-1].t
                try:
                    raw,ts = signal.slice(a,b,wait_s=.12)
                    if len(ts) and abs(ts[0]-a)<.08 and abs(ts[-1]-b)<.08:
                        x = raw
                except (ValueError,ArithmeticError):
                    pass
            result = pilot.predict(clip,x)
            return result,message(result)

        rs = Resampler(max_repeat=2)
        seg = segmenter()
        prev = tick = last = 0
        manual = pending = None
        auto = False
        ready = False
        with ThreadPoolExecutor(max_workers=1) as work:
            while not stop.is_set():
                ok,img = cap.read()
                t = time.perf_counter()
                if not ok:
                    raise RuntimeError('Camera stopped. Close other camera apps and reopen.')
                if t-prev>.075:
                    prev=t
                    small=cv2.flip(img,1) if wide else cv2.resize(cv2.flip(img,1),(420,315))
                    preview.append(cv2.cvtColor(small,cv2.COLOR_BGR2RGB))
                if sensor and t-tick>.5:
                    tick=t
                    battery=psutil.sensors_battery()
                    if not battery or battery.power_plugged:
                        raise RuntimeError('A0 stopped. Battery operation could not be confirmed.')
                    if sensor.error:
                        emit('sensor','A0 disconnected   ·   Camera only')
                        sensor=buf=None
                    elif buf.last_arrival and t-buf.last_arrival<.4:
                        level,cliprate=buf.levels()
                        emit('sensor',f'{port}   ·   A0 level {level[0]:.1f}' if cliprate[0]<=.01 else 'A0 clipping   ·   Check signal')
                    else:
                        emit('sensor',port+'   ·   Waiting for A0')
                if pending is not None and pending.done():
                    try:
                        result,text=pending.result()
                        emit('result',result,text)
                    except ValueError as exc:
                        emit('notice',str(exc))
                    pending=None
                    seg.reset()
                    emit('state','ready')
                while not cmds.empty():
                    action=cmds.get_nowait()
                    if pending is not None or not ready:
                        continue
                    if action=='mode' and manual is None:
                        auto=not auto
                        seg.reset()
                        emit('mode',auto)
                        emit('state','ready')
                    elif action=='toggle' and not auto:
                        if manual is None:
                            manual=[]
                            tracker.flush()
                            rs=Resampler(max_repeat=2)
                            emit('state','recording')
                        else:
                            if len(manual)>=15:
                                pending=work.submit(infer,manual,buf)
                                emit('state','busy')
                            else:
                                emit('notice','Too short. Try a complete phrase.')
                                emit('state','ready')
                            manual=None
                if last and t-last>.45:
                    manual=None
                    seg.reset()
                    if not pending:
                        emit('notice','Camera paused. Please try again.')
                        emit('state','ready')
                last=t
                for _ in range(rs.push(t)):
                    for c in tracker.push(fit(Frame(t,img),(640,480))):
                        if not ready:
                            ready=True
                            emit('state','ready')
                        emit('face',c.face_ok)
                        if wide:
                            emit('motion',c.mouth_open if c.face_ok else 0)
                        if pending is not None:
                            continue
                        if manual is not None:
                            manual.append(c)
                            if len(manual)>=200:
                                pending=work.submit(infer,manual,buf)
                                manual=None
                                emit('state','busy')
                        elif auto:
                            for kind,s in seg.push(c):
                                if kind=='start':
                                    emit('state','recording')
                                elif kind=='cap':
                                    seg.reset()
                                    emit('state','ready')
                                    emit('notice','Pause between phrases.')
                                    break
                                elif kind=='end':
                                    if len(s.crops)>=15:
                                        pending=work.submit(infer,list(s.crops),buf)
                                        emit('state','busy')
                                    else:
                                        emit('state','ready')
    except Exception as e:
        traceback.print_exc()
        emit('error',str(e))
    finally:
        if cap is not None:
            cap.release()
        if tracker is not None:
            tracker.close()


def show(args, test=False):
    from collections import deque
    from PIL import Image,ImageTk
    root=tk.Tk()
    root.title('Silent Voice   /   Phrase chat')
    root.configure(bg=BG)
    root.geometry('940x655')
    root.minsize(880,620)
    if test:
        root.withdraw()
    elif args.emg or args.port:
        if not messagebox.askokcancel('A0 input','Use the same battery-only setup as the recorder. Confirm the laptop charger and wall-powered accessories are disconnected.'):
            root.destroy()
            return
    cmds,events,preview,stop=queue.Queue(),queue.Queue(),deque(maxlen=1),threading.Event()
    def label(parent,text,size=11,color=INK,bold=False,**kw):
        return tk.Label(parent,text=text,bg=parent['bg'],fg=color,font=('Segoe UI',size,'bold' if bold else 'normal'),anchor='w',**kw)
    def button(parent,text,fn):
        return tk.Button(parent,text=text,command=fn,relief='flat',bg='#dbe6ee',fg=INK,
                         activebackground='#b7dcd6',font=('Segoe UI',10,'bold'),bd=0,padx=12,pady=8,takefocus=False)
    header=tk.Frame(root,bg=BG)
    header.pack(fill='x',padx=22,pady=12)
    label(header,'Silent Voice',20,bold=True).pack(side='left')
    label(header,'FIVE PHRASES    /    LOCAL ONLY',10,ACCENT,True).pack(side='right')
    body=tk.Frame(root,bg=BG)
    body.pack(fill='both',expand=True,padx=20,pady=(0,14))
    left=tk.Frame(body,bg='white',padx=12,pady=10)
    left.pack(side='left',fill='y')
    right=tk.Frame(body,bg='white',padx=16,pady=12)
    right.pack(side='right',fill='both',expand=True,padx=(14,0))
    canvas=tk.Canvas(left,width=420,height=315,highlightthickness=0,bg=INK)
    canvas.pack()
    canvas.create_text(210,156,text='Loading camera and model...',fill='white',font=('Segoe UI',12))
    image=canvas.create_image(0,0,anchor='nw')
    face=label(left,'Starting...',10,MUTED)
    face.pack(fill='x',pady=3)
    state=label(left,'Loading model',14,ACCENT,True)
    state.pack(fill='x')
    controls=tk.Frame(left,bg='white')
    controls.pack(fill='x',pady=8)
    capture=button(controls,'Start phrase   [Space]',lambda:cmds.put('toggle'))
    capture.configure(bg=ACCENT,fg='white',disabledforeground='#c8dcd9',state='disabled')
    capture.pack(side='left',expand=True,fill='x')
    mode=button(controls,'Auto off',lambda:cmds.put('mode'))
    mode.configure(state='disabled')
    mode.pack(side='right',padx=(8,0))
    hint=label(left,'Wait for Ready. Press Space before and after mouthing\none phrase. Leave half a second at each end.',10,MUTED)
    hint.pack(fill='x')
    sensor=label(left,'A0 off   ·   Camera only',10,MUTED)
    sensor.pack(fill='x',pady=5)
    label(right,'Chat',16,bold=True).pack(fill='x')
    label(right,'Hello    /    Good morning    /    I need water\nPlease call my mother    /    Thank you',11,MUTED).pack(fill='x',pady=8)
    target=label(right,'',11,ACCENT,True)
    target.pack(fill='x')
    history=tk.Text(right,wrap='word',bg='#f2f6fa',fg=INK,relief='flat',font=('Segoe UI',14),
                    height=5,width=30,state='disabled',padx=12,pady=10)
    history.pack(fill='both',expand=True)
    history.tag_configure('stamp',foreground=MUTED,font=('Segoe UI',9))
    def clear():
        history.configure(state='normal')
        history.delete('1.0','end')
        history.configure(state='disabled')
    actions=tk.Frame(right,bg='white')
    actions.pack(fill='x',pady=6)
    button(actions,'Clear chat',clear).pack(side='right')
    label(actions,'Model scores',11,bold=True).pack(side='left')
    lines=[]
    for title in ['Camera','A0','Output']:
        row=tk.Frame(right,bg='white')
        row.pack(fill='x',pady=2)
        label(row,title,10,MUTED,width=8).pack(side='left')
        item=label(row,'—',11,ACCENT if title=='Output' else INK,True)
        item.pack(side='left')
        lines.append(item)
    weights=label(right,'',10,MUTED)
    weights.pack(fill='x',pady=(6,0))
    notice=label(right,'Scores are estimates. Use the listed phrases only.',10,MUTED,wraplength=360)
    notice.pack(fill='x',pady=3)
    auto=False
    trials=[]
    hits=attempts=0
    def guide():
        nonlocal hits,attempts
        if trials:
            trials.clear()
            target.configure(text='')
            guided.configure(text='Test 10')
            mode.configure(state='normal')
            return
        hits=attempts=0
        for _ in range(2):
            batch=['Hello','Good morning','I need water','Please call my mother','Thank you']
            random.shuffle(batch)
            trials.extend(batch)
        target.configure(text='1 / 10    Mouth: '+trials[0])
        mode.configure(state='disabled')
        guided.configure(text='End test')
    guided=button(actions,'Test 10',guide)
    guided.configure(state='disabled')
    guided.pack(side='right',padx=6)
    def poll():
        nonlocal auto,hits,attempts
        if preview:
            photo=ImageTk.PhotoImage(Image.fromarray(preview.pop()))
            canvas.itemconfigure(image,image=photo)
            canvas.photo=photo
        while not events.empty():
            tag,*v=events.get_nowait()
            a=v[0]
            if tag=='weight':
                weights.configure(text=f'Output   ·   Camera {1-a:.0%}    A0 {a:.0%} when available')
            elif tag=='face':
                face.configure(text='Face in view' if a else 'Face missing   ·   Look at the camera')
            elif tag=='sensor':
                sensor.configure(text=a)
            elif tag=='mode':
                auto=a
                mode.configure(text='Auto on' if auto else 'Auto off')
                hint.configure(text='Mouth one phrase, then pause. Wait for Ready\nbefore the next phrase.' if auto else 'Press Space before and after mouthing a phrase.\nLeave half a second at each end.')
            elif tag=='state':
                state.configure(text={'ready':'Ready','busy':'Reading phrase...','recording':'Capturing phrase'}[a])
                capture.configure(text='Automatic' if auto else ('Finish   [Space]' if a=='recording' else 'Start phrase   [Space]'),
                                  state='disabled' if auto or a=='busy' else 'normal')
                mode.configure(state='normal' if not trials and (a=='ready' or auto and a=='recording') else 'disabled')
                guided.configure(state='normal' if a=='ready' and not auto else 'disabled')
            elif tag=='notice':
                notice.configure(text=a)
            elif tag=='result':
                for line,value in zip(lines,a):
                    line.configure(text=f'{value[0]}    {value[1]:.1%}' if value else 'Unavailable')
                text=v[1]
                if trials:
                    attempts+=1
                    hits+=int(text==trials.pop(0))
                    if trials:
                        target.configure(text=f'{attempts+1} / 10    Mouth: {trials[0]}    ({hits}/{attempts} correct)')
                    else:
                        target.configure(text=f'Test complete    {hits} / 10 correct')
                        guided.configure(text='Test 10')
                if text:
                    history.configure(state='normal')
                    history.insert('end',time.strftime('%H:%M:%S')+'\n','stamp')
                    history.insert('end',text+'\n\n')
                    history.see('end')
                    history.configure(state='disabled')
                notice.configure(text='Added to chat' if text else ('Rest detected' if a[2][0]=='REST' else 'Low score. Please repeat.'))
            elif tag=='error':
                state.configure(text='Stopped')
                notice.configure(text=a,fg='#9f2d29')
                capture.configure(state='disabled')
                mode.configure(state='disabled')
        if not test:
            root.after(32,poll)
    def close():
        stop.set()
        root.destroy()
    root.protocol('WM_DELETE_WINDOW',close)
    root.bind('<Escape>',lambda e:close())
    root.bind('<space>',lambda e:(capture.invoke(),'break')[1])
    if test:
        events.put(('state','ready'))
        events.put(('result',[('Hello',.95),None,('Hello',.95)],'Hello'))
        poll()
        assert 'Hello' in history.get('1.0','end')
        guided.invoke()
        assert len(trials)==10
        for i in range(10):
            events.put(('result',[(trials[0],.92),None,(trials[0],.92)],trials[0] if i else None))
            events.put(('state','ready'))
            poll()
        assert '9 / 10 correct' in target.cget('text')
        clear()
        assert not history.get('1.0','end').strip()
        close()
        return
    thread=threading.Thread(target=camera,args=(args,cmds,events,preview,stop),daemon=True)
    thread.start()
    poll()
    root.mainloop()
    thread.join(timeout=3)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--emg',action='store_true')
    parser.add_argument('--port')
    show(parser.parse_args())
