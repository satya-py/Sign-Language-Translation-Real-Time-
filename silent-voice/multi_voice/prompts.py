import json,random,re
from pathlib import Path

def generate():
    rng=random.Random(8421)
    pools={}
    def add(category,lines):
        pools[category]=lines.strip().split('|')
    add('Health',"""Please bring my glasses|I have a sore throat|My back hurts today|My ankle is swollen|I have a dry cough|My head feels heavy|The pain started last night|I feel better today|My eyes are watering|I need to sit down|Please contact the nurse|My appointment is tomorrow|I feel dizzy when I stand|The doctor is on the way|I need a wheelchair|There is a clinic nearby|My hand feels numb|I have an allergy|Please bring the first aid kit|I need my hearing aid|My stomach hurts after meals|My knee hurts when I walk|I am waiting for the test results|Please write down the instructions|My shoulder is stiff|The pharmacy is closed|I need a ride to the hospital|I cannot find my prescription|My vision is blurry|I need to rest for a while|The pain is getting worse|I feel cold even indoors|Please call my family|I have trouble sleeping|I need help right away|I feel weak this morning|My ears are ringing|I cut my finger|There is smoke in the hallway|The exit is on the left|Please stay nearby|Someone needs help outside|I need to see a dentist|Please check the address again|My feet hurt after walking|I have a rash on my arm|The waiting room is full|Please tell the doctor I am here|The lift is out of order|I need a quiet place|Please send someone upstairs|There is a problem with the door|My leg feels much better|The nurse called back|I need a glass of juice|I am feeling much stronger""")
    add('Needs',"""Please open the window|I need a warm blanket|Please bring me some tea|I would like a little rice|I need a clean towel|I want to go outside|Please close the curtains|I am ready for breakfast|Please turn down the music|I need a bigger chair|I would like some fruit|Please pass the salt|I want to wash my hands|Please help me find my shoes|I need my phone charger|I am looking for my keys|Please switch on the fan|I need a new notebook|Please bring my blue jacket|I would like some more soup|I want to take a break|Please leave the light on|I need to use the lift|I prefer a seat near the window|Please move the table closer|I need a pen and paper|I am ready to leave|I need to change my clothes|Please help me with this bag|I am hungry again|Please bring me a spoon|I want to listen to music|Please put my phone here|I need to check my messages|I want to visit my sister|Please help me book a ticket|I need a little more time|I prefer cold water|I would like a smaller portion|I want to read the newspaper|Please bring the remote control|I need a pair of socks|Please keep the door open|I want to walk in the garden|I need to speak to my friend|I want to sit near the front|Please pack my lunch|I need my medicine box|I would like a fresh pillow|Please turn off the television|I want to call home|I need a ride back|Please put my bag down|I want to charge my phone|Please bring me some bread|I would like a cup of coffee""")
    add('Time',"""The meeting starts at nine|I will return in ten minutes|The bus leaves at noon|The store closes at six|I have two tickets|We need three chairs|It is half past five|Please wait for fifteen minutes|I will call on Friday|We can meet next Monday|I arrived at eight this morning|Our train is twenty minutes late|The show starts at seven|My birthday is in June|The exam is next week|We stayed for four days|There are twelve people here|I need five more minutes|The first bus leaves at dawn|We have one hour left|I will arrive before midnight|The next class is on Tuesday|There are six steps outside|My room is on the second floor|I worked for eight hours|The trip takes two days|It is almost eleven|We can leave after lunch""")
    add('Questions',"""Can you hear me clearly?|Where is the nearest exit?|When will you come back?|Are you free this evening?|How much does this cost?|What time is the next bus?|Can you show me the way?|Who is coming with us?|Did you get my message?|Is this seat taken?|Where did you put the keys?|Can we talk later?|Would you like some tea?|Do you need any help?|Have you seen my glasses?|What happened this morning?|Can you repeat that slowly?|Are we going the right way?|Where is the reception desk?|Can I borrow your pen?|Do you understand me?|Is the shop still open?|Can you wait outside?|What would you like to eat?|Did you sleep well?|How was your journey?|Where should we meet?|Can you open the door?|Is anyone sitting here?|Are you ready to go?|Where can I buy a ticket?|Will it rain today?|Can we take a short break?|Do you know the address?|Is there a lift nearby?|Who called me yesterday?|Can you write that down?|Where is my phone?|How long will it take?|Do you have a minute?|Can you see the screen?|What is your name?|Is the food ready?|Are you feeling better?|Did you finish your work?|Where do you live?|Can I come in?|Is the train on time?|How can I reach you?|Can you speak more slowly?|What day is it today?|Where are the others?|Can you bring my bag?|Which way should I turn?|Are you coming tomorrow?|Is there a problem?""")
    key=lambda s:re.sub('[^a-z]','',s.lower())
    old={key(json.loads(line)['prompt'] or '') for mf in Path('recordings').glob('*/session_*/manifest.jsonl') for line in mf.read_text().splitlines()}
    seen=set()
    for cat,lines in pools.items():
        assert len(lines)==(28 if cat=='Time' else 56)
        for s in lines:assert key(s) not in seen;s and seen.add(key(s))
    extra=[]
    for f in sorted(Path('docs/recording').glob('session*.txt')):
        for line in f.read_text().splitlines():
            s=line.split('\t')[-1].strip()
            if 3<=len(s.split())<=11 and len(s)<=64 and s.isascii() and not re.search(r'\d|Yesterday I heard|remember what',s) and key(s) not in seen:
                extra.append(s)
                seen.add(key(s))
    rng.shuffle(extra)
    pools['Evaluation']=[s for s in extra if key(s) not in old][:150]
    assert len(pools['Evaluation'])==150
    extra=[s for s in extra if s not in pools['Evaluation']]
    pools['Daily']=sorted(extra,key=len)[:84]
    pools['General']=[s for s in extra if s not in pools['Daily']][:70]
    lengths={'Daily':(48,12,8,2),'General':(40,10,7,2),'Time':(16,4,3,1),
             'Health':(32,8,6,1),'Questions':(32,8,5,1),'Needs':(32,8,5,1),'Evaluation':(0,50,0,8)}
    for v in pools.values():rng.shuffle(v)
    plan={}
    for sp in range(1,4):
        pilot=[];other=[];held=[]
        for cat,(n,m,a,b) in lengths.items():
            shared=pools[cat][:n]
            unique=pools[cat][n+(sp-1)*m:n+sp*m]
            assert len(unique)==m
            def entries(lines,role):return [dict(prompt=x,category=cat,role=role) for x in lines]
            pilot+=entries(shared[:a],'shared')+entries(unique[:b],'evaluation' if cat=='Evaluation' else 'unique')
            other+=entries(shared[a:],'shared')
            (held if cat=='Evaluation' else other).extend(entries(unique[b:],'evaluation' if cat=='Evaluation' else 'unique'))
        rng.shuffle(other)
        for session,items in enumerate([pilot,other[:104]+held[:21],other[104:]+held[21:]],1):
            rng.shuffle(items)
            assert len(items)==(50 if session==1 else 125)
            for i,r in enumerate(items):r['id']=f'm{sp}s{session}_{i+1:03}'
            for j in reversed(range(3 if session==1 else 6)):
                items.insert(j*21+rng.randint(4,12),dict(id=f'm{sp}s{session}_rest_{j+1:02}',category='Rest',prompt='',role='rest',cue='Relax your face for three seconds'))
            plan[f'speaker_0{sp}/session_0{session}']=items
    return plan

if __name__=='__main__':
    Path('multi_voice/plan.json').write_text(json.dumps(generate(),indent=1))
