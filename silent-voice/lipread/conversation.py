"""Side-by-side local caption display for the A0 20-phrase model."""
import argparse
from collections import deque
import json
from pathlib import Path
import queue
import random
import threading
import time
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
from lipread.phrase_chat import camera

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT/'checkpoints/phrases20'
WHITE, PAPER, INK, SOFT = '#ffffff','#f3f6fb','#12203c','#54627d'
DARK, TEAL, BLUE = '#101e34','#79e5cb','#254fd2'


def label(parent,text,size=11,color=INK,bold=False,**opts):
    return tk.Label(parent,text=text,font=('Segoe UI',size,'bold' if bold else 'normal'),
                    fg=color,bg=parent['bg'],anchor='w',justify='left',**opts)


def button(parent,text,command,primary=False):
    return tk.Button(parent,text=text,command=command,bg=BLUE if primary else '#e6ecfa',
                     fg=WHITE if primary else INK,relief='flat',bd=0,padx=12,pady=9,
                     activebackground='#c6d6ff',disabledforeground='#8996b5',
                     font=('Segoe UI',10,'bold'),takefocus=False,cursor='hand2')


class View:
    def __init__(self,root,labels,continuous=False):
        self.continuous=continuous
        self.draft=False
        self.has_final=False
        self.root=root
        self.labels=labels
        self.cmd=queue.Queue()
        self.events=queue.Queue()
        self.frames=deque(maxlen=1)
        self.stop=threading.Event()
        self.motion=deque([0]*88,maxlen=88)
        self.trials=[]
        self.correct=0
        self.auto=False
        self.count=0
        root.title('Silent Voice   /   Live conversation')
        root.geometry('1130x700')
        root.minsize(940,610)
        root.configure(bg=WHITE)
        head=tk.Frame(root,bg=WHITE,padx=24,pady=12)
        head.pack(fill='x')
        label(head,'Silent Voice',19,INK,True).pack(side='left')
        label(head,'   /   Live conversation',12,SOFT).pack(side='left')
        if continuous:
            self.use_emg=False
            self.input_button=button(head,'Switch to lip reading + EMG',self.switch_input)
            self.input_button.pack(side='right')
            self.input_button.configure(state='disabled')
            self.input_name=label(head,'Lip reading only    ',11,BLUE,True)
            self.input_name.pack(side='right')
        if not continuous or labels:
            button(head,'20 phrases',self.list_phrases).pack(side='right')
        label(head,'LOCAL ONLY     ',9,SOFT,True).pack(side='right')
        body=tk.Frame(root,bg=PAPER)
        body.pack(fill='both',expand=True)
        left=tk.Frame(body,bg=PAPER,padx=24,pady=18)
        left.place(x=0,y=0,relwidth=.55,relheight=1)
        right=tk.Frame(body,bg=DARK,padx=16,pady=14)
        right.place(relx=.55,y=0,relwidth=.45,relheight=1)
        bar=tk.Frame(left,bg=PAPER)
        bar.pack(fill='x')
        self.counter=label(bar,'Conversation',14,INK,True)
        self.counter.pack(side='left')
        button(bar,'Clear',self.clear).pack(side='right')
        self.test=button(bar,'Test 20',self.guide)
        self.test.pack(side='right',padx=7)
        self.target=label(left,'',11,BLUE,True)
        self.target.pack(fill='x',pady=4)
        self.history=tk.Text(left,wrap='word',bg=PAPER,fg=SOFT,bd=0,highlightthickness=0,
                             font=('Segoe UI',14),height=1,width=10,state='disabled')
        self.history.pack(fill='both',expand=True)
        self.history.tag_configure('time',foreground='#617192',font=('Segoe UI',9,'bold'),spacing1=8)
        self.history.tag_configure('line',spacing3=6)
        card=tk.Frame(left,bg='#e1eaff',padx=18,pady=14)
        card.pack(fill='x',pady=(8,12))
        self.when=label(card,'LATEST CAPTION',9,BLUE,True)
        self.when.pack(fill='x')
        self.caption=label(card,'Your words appear here',26,INK,True,wraplength=405)
        self.caption.pack(fill='x',pady=6)
        card.bind('<Configure>',lambda e:self.caption.configure(wraplength=max(280,e.width-42)))
        self.info=label(left,'Loading the local model…',10,SOFT,wraplength=435)
        self.info.pack(fill='x',pady=5)
        controls=tk.Frame(left,bg=PAPER)
        controls.pack(fill='x')
        self.start=button(controls,'Start phrase    [Space]',lambda:self.cmd.put('toggle'),True)
        self.start.pack(side='left',fill='x',expand=True)
        self.mode=button(controls,'Auto off',lambda:self.cmd.put('mode'))
        self.mode.pack(side='right',padx=(8,0))
        self.hint=label(left,'Press Space before and after silently mouthing a phrase.',10,SOFT,wraplength=430)
        self.hint.pack(fill='x',pady=(7,0))
        top=tk.Frame(right,bg=DARK)
        top.pack(fill='x',pady=(0,10))
        self.status=label(top,'Starting',13,TEAL,True)
        self.status.pack(side='left')
        self.face=label(top,'Camera',10,WHITE)
        self.face.pack(side='right')
        self.canvas=tk.Canvas(right,bg='#081324',bd=0,highlightthickness=0,width=1,height=1)
        self.canvas.pack(fill='both',expand=True)
        self.image=self.canvas.create_image(0,0,anchor='center')
        self.sensor=label(right,'A0 off     /     Camera only',10,TEAL)
        self.sensor.pack(fill='x',pady=(9,2))
        self.graph=tk.Canvas(right,bg=DARK,height=38,bd=0,highlightthickness=0)
        self.graph.pack(fill='x')
        label(right,'LIP OPENING     /     LIVE',8,'#99acc9',True).pack(fill='x',pady=(0,6))
        self.scores=[]
        for name in ('Camera','A0','Output'):
            row=tk.Frame(right,bg=DARK)
            row.pack(fill='x')
            label(row,name,10,'#adbed8',width=8).pack(side='left')
            val=label(row,'—',10,TEAL if name=='Output' else WHITE,True)
            val.pack(side='left')
            self.scores.append(val)
        self.mix=label(right,'',9,'#adbed8')
        self.mix.pack(fill='x',pady=(6,0))
        if continuous:
            self.test.pack_forget()
            self.mode.pack_forget()
            self.start.configure(command=lambda:self.cmd.put('pause'))
            self.hint.configure(text='Click your face in the preview. Keep only your face inside the green box.')
            self.canvas.bind('<Button-1>',self.focus_speaker)
            self.mix.configure(text='Camera only   /   No microphone')
            for line in self.scores:
                line.master.pack_forget()
        else:
            root.bind('<space>',lambda e:(self.start.invoke(),'break')[1])
        self.state('loading')
        root.bind('<Escape>',lambda e:self.close())
        root.protocol('WM_DELETE_WINDOW',self.close)

    def focus_speaker(self,event):
        if not hasattr(self,'photo'):
            return
        x=.5+(event.x-self.canvas.winfo_width()/2)/self.photo.width()
        y=.5+(event.y-self.canvas.winfo_height()/2)/self.photo.height()
        if 0<=x<=1 and 0<=y<=1:
            self.cmd.put(('focus',x))

    def switch_input(self):
        if not self.use_emg and not messagebox.askokcancel('A0 input','Confirm the laptop is running on battery with the charger and wall-powered accessories disconnected.'):
            return
        self.input_button.configure(state='disabled')
        self.cmd.put('input')

    def close(self):
        self.stop.set()
        self.root.destroy()

    def list_phrases(self):
        win=tk.Toplevel(self.root)
        win.title('Supported phrases')
        win.configure(bg=WHITE,padx=18,pady=15)
        for i,s in enumerate(self.labels):
            label(win,f'{i+1:02}    {s}',12).grid(row=i%10,column=i//10,padx=12,pady=5,sticky='w')

    def clear(self):
        if self.continuous:
            self.cmd.put('clear')
            self.draft=False
            self.has_final=False
        self.count=0
        self.history.configure(state='normal')
        self.history.delete('1.0','end')
        self.history.configure(state='disabled')
        self.caption.configure(text='Your words appear here')
        self.counter.configure(text='Conversation')
        self.when.configure(text='LATEST CAPTION')
        for line in self.scores:
            line.configure(text='—')

    def guide(self):
        if self.trials:
            self.trials.clear()
            self.target.configure(text='')
        else:
            self.correct=0
            self.trials=random.sample(self.labels,len(self.labels))
            self.target.configure(text='1 / 20    Mouth “'+self.trials[0]+'”')
        self.state('ready')

    def state(self,s):
        if self.continuous:
            self.input_button.configure(state='disabled' if s in ('loading','error') else 'normal')
            self.status.configure(text=dict(loading='Loading',ready='Watching for speech',
                                            recording='Reading lips',paused='Captions paused',error='Stopped')[s])
            self.start.configure(text='Resume captions' if s=='paused' else 'Pause captions',
                                 state='disabled' if s in ('loading','error') else 'normal')
            if s=='paused' and self.draft:
                self.live_text('',True)
            if s=='ready':
                self.info.configure(text='Automatic lip reading • Check the words before relying on them.')
            return
        ready=s=='ready'
        self.status.configure(text=dict(loading='Loading',ready='Ready',busy='Reading…',
                                        recording='Capturing',error='Stopped')[s])
        self.test.configure(text='End test' if self.trials else 'Test 20',state='normal' if ready and not self.auto else 'disabled')
        self.start.configure(text='Automatic' if self.auto else ('Finish    [Space]' if s=='recording' else 'Start phrase    [Space]'),
                             state='normal' if not self.auto and s in ('recording','ready') else 'disabled')
        self.mode.configure(text='Auto on' if self.auto else 'Auto off',
                            state='normal' if not self.trials and (ready or self.auto and s=='recording') else 'disabled')

    def live_text(self,text,final):
        if not text and not self.draft:
            return
        if self.has_final:
            self.history.configure(state='normal')
            self.history.insert('end',self.when['text']+'\n','time')
            self.history.insert('end',self.caption['text']+'\n','line')
            self.history.see('end')
            self.history.configure(state='disabled')
        self.draft=not final
        self.has_final=bool(final and text)
        self.caption.configure(text=text or '…',font=('Segoe UI',18 if len(text)>42 else 24,'bold'))
        self.when.configure(text='DRAFT   /   Reading lips' if not final else time.strftime('%H:%M:%S'))
        if final and text:
            self.info.configure(text='Check the caption before relying on it.')
            self.count+=1
            self.counter.configure(text=f'Conversation   ·   {self.count}')
        if not text:
            self.when.configure(text='No clear caption')

    def result(self,values,text):
        for line,val in zip(self.scores,values):
            line.configure(text=f'{val[0]}    {val[1]:.1%}' if val else 'Unavailable')
        if self.trials:
            self.correct+=int(text==self.trials.pop(0))
            n=20-len(self.trials)
            self.target.configure(text=f'{n+1} / 20    Mouth “{self.trials[0]}”   ·   {self.correct}/{n}' if self.trials else f'Test complete    {self.correct} / 20 correct')
        if not text:
            self.info.configure(text='Rest detected' if values[2][0]=='REST' else 'Low score. Try again.')
            return
        if self.count:
            self.history.configure(state='normal')
            self.history.insert('end',self.when['text']+'\n','time')
            self.history.insert('end',self.caption['text']+'\n','line')
            self.history.see('end')
            self.history.configure(state='disabled')
        self.count+=1
        self.counter.configure(text=f'Conversation   ·   {self.count}')
        self.caption.configure(text=text)
        self.when.configure(text=time.strftime('%H:%M:%S')+f'     /     Model score {values[2][1]:.1%}')
        self.info.configure(text='Recognized from the 20 saved phrases. Check the caption.')

    def poll(self):
        if self.frames:
            im=Image.fromarray(self.frames.pop())
            w,h=self.canvas.winfo_width(),self.canvas.winfo_height()
            ratio=min(w/im.width,h/im.height)
            self.photo=ImageTk.PhotoImage(im.resize((max(1,int(im.width*ratio)),max(1,int(im.height*ratio)))))
            self.canvas.coords(self.image,w//2,h//2)
            self.canvas.itemconfigure(self.image,image=self.photo)
        redraw=False
        while not self.events.empty():
            tag,a,*extra=self.events.get_nowait()
            if tag=='state': self.state(a)
            elif tag=='reader': self.target.configure(text=a+'   /   Check captions for errors')
            elif tag=='caption': self.live_text(a,extra[0])
            elif tag=='uncertain':
                self.when.configure(text=self.when['text']+'    /    Uncertain • please verify')
            elif tag=='result': self.result(a,extra[0])
            elif tag=='input':
                self.use_emg=a
                self.input_name.configure(text='Lip reading + EMG    ' if a else 'Lip reading only    ')
                self.input_button.configure(text='Switch to lip reading only' if a else 'Switch to lip reading + EMG')
                self.mix.configure(text='EMG checks for rest' if a else 'Camera only   /   No microphone')
            elif tag=='decision': self.mix.configure(text=a)
            elif tag=='sensor': self.sensor.configure(text=a)
            elif tag=='face': self.face.configure(text='Face in view' if a else 'Look at the camera')
            elif tag=='motion':
                self.motion.append(a)
                redraw=True
            elif tag=='weight':
                self.mix.configure(text=f'Camera {1-a:.0%}   /   A0 {a:.0%} when available')
                self.info.configure(text='Use one of the 20 phrases. Pause between attempts.')
            elif tag=='mode':
                self.auto=a
                self.hint.configure(text='Pause after each phrase. Wait for Ready.' if a else 'Press Space before and after silently mouthing a phrase.')
            elif tag=='notice': self.info.configure(text=a)
            elif tag=='error':
                self.state('error')
                self.info.configure(text=a,fg='#a0263a')
        if redraw:
            self.graph.delete('all')
            dx=self.graph.winfo_width()/len(self.motion)
            for i,v in enumerate(self.motion):
                size=min(17,1+v*33)
                self.graph.create_line(i*dx,19-size,i*dx,19+size,width=2,fill=TEAL)
        self.root.after(40,self.poll)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--emg',action='store_true')
    parser.add_argument('--port')
    reader=parser.add_mutually_exclusive_group()
    reader.add_argument('--personal',action='store_true')
    reader.add_argument('--demo20',action='store_true')
    reader.add_argument('--kaggle',action='store_true',help='Single-speaker adapter and beam search')
    parser.add_argument('--continuous',action='store_true')
    parser.add_argument('--cpu',action='store_true',help='Force CPU for the Kaggle reader')
    parser.add_argument('--drafts',action='store_true',help='Show changing partial captions during continuous speech')
    args=parser.parse_args()
    if args.kaggle or args.demo20:
        args.continuous=True
    args.directory=MODELS
    labels=[] if args.continuous and not args.demo20 else json.loads((MODELS/'results.json').read_text())['labels']
    worker=camera
    if args.continuous:
        from lipread.continuous import run as worker
        if args.personal:
            args.adapter=str(ROOT/'checkpoints/a0_session01/face_6.pth')
    root=tk.Tk()
    if args.emg or args.port:
        if not messagebox.askokcancel('A0 input','Confirm the laptop is on battery with the charger and wall-powered accessories disconnected.'):
            root.destroy()
            return
    app=View(root,[s for s in labels if s!='REST'],args.continuous)
    thread=threading.Thread(target=worker,args=(args,app.cmd,app.events,app.frames,app.stop),daemon=True)
    thread.start()
    app.poll()
    root.mainloop()
    thread.join(timeout=3)


if __name__=='__main__':
    main()
