"""Rank exchanges from one chat archive. No benchmark metadata, answers or reference sessions."""
from pathlib import Path
import re, time, math, zlib, json, functools
from collections import defaultdict,Counter
import numpy as np
BASE=Path(__file__).resolve().parent
# A small stop list removes common instruction words, without removing negation or numbers.
STOP=set("""a an the of for in how i me we it that and if was too from after be all have my mine our can had is what why which where when were who whom did this to with while during do are am as he she said him her an up off than some on or at by many much does before them these there they those out but each about at so tell might just will would has having such give make really only into any there between looking through look been trying find help going wanted you your like please could think first last most their back got get go old take following let could should us these those previously previous past long ago over time recently current recently total also remember remind usually earlier month months week weeks year years day days often ever last more since currently originally latest soon now times different session question conversation chats answer talking me start end several mentioned using next suggest want know""".split())
DATE=re.compile(r'^\[Session Date: ([^\]]+)\]\n')
WORD=re.compile('[a-z0-9]+')
TO_ASSISTANT=re.compile(r"\byou(?:'ve| had| have| were| once| previously| originally| just)?\s+(?:\w+\s+)?(?:gave|give|told|said|suggested|provided|wrote|generated|recommended|created|explained|described|shared|listed|included|replied|responded|calculated|made|mentioned|helped|came up|called|used|advised|drew|outlined|answered|designed)|\byour (?:first|last|earlier|recommendation|suggestion|previous|answer|response|advice|list|code)\b|\b(?:previous|our last|earlier|prior) (?:conversation|response|discussion|chat)\b", re.I)
@functools.lru_cache(maxsize=120000)
def stem(w):
    if len(w)<4 or w.isdigit():return w
    if w.endswith('ies') and len(w)>4:return w[:-3]+'y'
    if w.endswith('s')and not w.endswith(('ss','us','is','ous')):w=w[:-1]
    if w.endswith('ing')and len(w)>5:w=w[:-3]
    elif w.endswith('ed')and len(w)>4:w=w[:-2]
    if len(w)>3 and w[-1]==w[-2] and w[-1] in 'tnpgmr':w=w[:-1]
    if len(w)>4 and w.endswith('e'):w=w[:-1]
    return w
@functools.lru_cache(maxsize=1)
def vectors():
    terms=(BASE/'terms.txt').read_text().splitlines()
    return terms,{w:i for i,w in enumerate(terms)},np.load(BASE/'terms.npy',mmap_mode='r')
def matchers(q):
    words=[w for w in WORD.findall(q.lower()) if w not in STOP and (len(w)>=2 or w.isdigit())]
    if not words:words=WORD.findall(q.lower())
    orig=list(dict.fromkeys(words))[:48]
    nearby=defaultdict(dict)
    terms,ids,v=vectors()
    relevant=[w for w in orig if w in ids][:28]
    if relevant:
        similarities=v@v[[ids[w]for w in relevant]].T
        for j,w in enumerate(relevant):
            root=stem(w)
            row=similarities[:,j]
            for i in np.argpartition(-row,70)[:70]:
                score=float(row[i])
                if score<.43 or terms[i]in STOP:continue
                s=stem(terms[i])
                if s!=root:nearby[s][root]=max(nearby[s].get(root,0),min(.66,(score-.35)*1.15))
    keys=list(dict.fromkeys(stem(w)for w in orig))
    for k in keys:nearby[k][k]=1.
    return keys,dict(nearby)
def rank(history,question):
    q=question.split('\nQuestion: ')[-1]
    ask=bool(TO_ASSISTANT.search(q) or re.search(r"\b(?:we (?:talked|discussed)|you could remind me|you previously|did you |you recommended|you(?:'d| have) told)\b",q,re.I))
    keys,nearby=matchers(q)
    terms=set(keys)
    n=len(history);df=Counter()
    sessions=[]; rows=[]; per=defaultdict(list);prev=-1
    counts=Counter()
    for i,m in enumerate(history):
        s=m['content'];user=m['role']=='user'
        match=DATE.match(s)
        if match or not sessions:
            sessions.append(match[1]if match else '');prev=-1
            if match:s=s[match.end():]
        sid=len(sessions)-1
        # A word is counted at most once per turn. Semantic neighbors are capped per query term.
        ws=WORD.findall(s.lower());relev={stem(w)for w in set(ws) if w not in STOP and (len(w)>1 or w.isdigit())}
        matches={}; exact=terms.intersection(relev)
        for r in relev.intersection(nearby):
            for k,v in nearby[r].items():
                if v>matches.get(k,0):matches[k]=v
        df.update(exact)
        row=dict(i=i,sid=sid,date=sessions[sid],user=user,role=m['role'].capitalize(),s=s,length=len(ws),exact=exact,match=matches,prev=prev)
        if user:prev=i
        rows.append(row);per[sid].append(i)
    wt={w:1+min(5.0,math.log((1+n)/(1+df[w]))) for w in keys}
    # Rare singletons count, but several pieces of corroboration should outrank one common term.
    for r in rows:
        hits=r['match'];ex=r['exact']
        sem=sum(wt[w]*v for w,v in hits.items() if v<1.)
        lexical=sum(wt[w]for w in sorted(ex))
        raw=(lexical+sem*.84)*(1+.14*min(4,len(ex)))
        size=58 if r['user'] else 270
        r['direct']=raw/(.79+.21*min(6,r['length']/size)**.68)
        r['base']=r['direct']*(1 if r['user'] else (.95 if ask else .45))
    for sid,idx in per.items():
        top=sorted((rows[i]['base'] for i in idx),reverse=True)[:3]
        topic=top[0]+.4*sum(top[1:])
        for j,i in enumerate(idx):
            r=rows[i]
            left=rows[idx[j-1]]['base'] if j else 0
            right=rows[idx[j+1]]['base'] if j+1<len(idx) else 0
            if r['user']:
                paired=right if j+1<len(idx) and not rows[idx[j+1]]['user'] else 0
                r['score']=r['base']+.23*topic+.45*paired+.12*left
                if re.search(r"\b(i|my|we|our|me)\b",r['s'],re.I):r['score']*=1.08
            else:
                r['score']=r['base']+(.32 if ask else .12)*topic+(.90 if ask else .41)*left+.08*right
    return rows,ask,wt,nearby
def choose(rows,ask,wt,nearby,enc,budget):
    """Pack intact dated messages first. Keep replies attached for questions about the assistant."""
    selected={}
    count=Counter();seen=Counter();used=0; seen_text=set()
    ordered=sorted(rows,key=lambda x:(-x['score'],x['i']))
    # Preserve session dates even if the opening turn was not selected.
    def excerpt(r,cap):
        body=r['s'];ts=enc.encode_ordinary(body)
        if len(ts)<=cap:return body
        score=-1;best=0
        for pos in range(0,len(ts),max(48,cap//3)):
            begin=min(pos,len(ts)-cap)
            chunks=enc.decode(ts[begin:begin+cap])
            val=sum(wt[x]*weight for term in set(stem(w)for w in WORD.findall(chunks.lower())) if term in nearby for x,weight in nearby[term].items())
            if val>score:best=begin;score=val
            if begin+cap==len(ts):break
        return ('… 'if best else '')+enc.decode(ts[best:best+cap])+(' …'if best+cap<len(ts) else '')
    def add(r,until,cap,minimum=58):
        nonlocal used
        i=r['i'];sid=r['sid']
        if i in selected or r['s']in seen_text:return False
        room=until-used
        if room<minimum:return False
        prefix=('[Session Date: '+r['date']+']\n' if r['date']and not count[sid] else '')+r['role']+': '
        overhead=len(enc.encode_ordinary(prefix))+4
        if room<overhead+24:return False
        t=excerpt(r,min(cap,room-overhead-4))
        cost=overhead+len(enc.encode_ordinary(t))
        if cost>room:return False
        selected[i]=t;used+=cost;seen_text.add(r['s']);count[sid]+=1;seen.update(r['exact'])
        return True
    def fill(user,until,cap,paired=False):
        candidates=[r for r in ordered if r['user']==user and r['i']not in selected and r['score']>0][:210]
        while candidates and until-used>=58:
            def value(r):
                diversity=1+.23*sum(1 for k in r['exact'] if not seen[k])/max(1,len(r['exact']))
                return r['score']*diversity/(1+.115*count[r['sid']])
            r=max(candidates,key=value);candidates.remove(r)
            if paired and r['prev']>=0 and until-used>202:
                add(rows[r['prev']],until-114,150)
            add(r,until,cap)
    if ask:
        fill(False,int(budget*.85),680 if budget<2500 else 1400,True)
        fill(True,budget,235)
    else:
        fill(True,int(budget*.82),196 if budget<2500 else 360)
        fill(False,budget,290 if budget<2500 else 730)
    fill(True,budget,245)
    text=[];last=None;weights=[]
    for i,s in sorted(selected.items()):
        r=rows[i]
        if r['sid']!=last:
            if r['date']:text.append('[Session Date: '+r['date']+']');weights.append(r['score'])
            last=r['sid']
        text.append(r['role']+': '+s);weights.append(r['score'])
    answer='\n'.join(text)
    size=len(enc.encode_ordinary(answer))
    assert size<=budget
    return dict(text=answer,tokens=size,segments=[(len(enc.encode_ordinary(line+"\n")),sc) for line,sc in zip(text,weights,strict=True)],turns=len(selected),sessions=len(count),user=sum(rows[i]['user']for i in selected),indices=sorted(selected))
def pack(history):
    """One retained UTF-8 archive with no persistent postings, ranked when a question arrives."""
    return zlib.compress(json.dumps(history,ensure_ascii=False,separators=(',',':')).encode(),1)
def query(archive,question,enc,budgets):
    t=time.perf_counter();c=time.process_time()
    history=json.loads(zlib.decompress(archive))
    ranked=rank(history,question)
    dt=time.perf_counter()-t;cpu=time.process_time()-c
    out={}
    for name,cap in budgets.items():
        t=time.perf_counter();c=time.process_time()
        res=choose(*ranked,enc,cap)
        res.update(rank_s=dt,rank_cpu_s=cpu,pack_s=time.perf_counter()-t,pack_cpu_s=time.process_time()-c,mode='reply' if ranked[1] else 'personal')
        out[name]=res
    return out

