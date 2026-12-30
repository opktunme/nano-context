"""Build selected prompts with a caller-supplied source and tokenizer."""
import base64, hashlib, json, math, time, zlib
from pathlib import Path
import rank

def tokenizer(path):
    import tiktoken
    meta=json.loads(Path(path).read_bytes())
    raw={base64.b64decode(t['token_bytes']):t['rank']+1000 for t in meta['vocab']}
    return tiktoken.Encoding(name='nano',pat_str=meta['config']['pattern'],mergeable_ranks=raw,special_tokens={})

def digest(b):
    return hashlib.sha256(b).hexdigest()

def encode(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':')).encode()

def render(history):
    return '\n'.join(m['role'].capitalize()+': '+m['content'] for m in history)

R=28409856
PAGE=64*5280
def caps(n):
    # Linear interpolation across the frozen selector's four tested caps.
    u=[(131072,9500),(262144,23500),(524288,47000),(1000000,95000)]
    if n<u[0][0]:return int(n*9500/131072)
    for (x,a),(y,b) in zip(u,u[1:]):
        if n<=y:return a+int((n-x)*(b-a)/(y-x))
    return 95000
def packed_size(sel):
    # Verified against the execution logs later. Initial single user turn overhead was +15 in all 800 prior cases.
    n=sel['estimate']+15;pages=(n+63)//64
    cutoff=max(0,sel['estimate']//64-2)
    high=min(pages,512,1+min(max(0,cutoff-1),math.ceil(cutoff*.25))+pages-max(1,cutoff))
    return 64*(3744*pages+1536*high)+433568+131584
def one(text):return [dict(role='user',content=text)]
def build(row,src,enc):
    def count(s):
        return len(enc.encode_ordinary(s))
    k=row['id']
    pre=src['pre'];post=src['post']
    tm=time.perf_counter()
    if 'doc'in src:
        doc=src['doc'];tokens=enc.encode_ordinary(doc)
        history=[dict(role='user',content=enc.decode(tokens[j:j+320]))for j in range(0,len(tokens),320)]
        stock=one(pre+doc+post)
        # Preserve a round-trippable original even across split UTF-8 sequences.
        archive=zlib.compress(doc.encode(),1)
    elif row['suite']=='mr':
        history=src['history'];stock=history+one(post)
        archive=rank.pack(history)
        pre='Archived conversation in chronological order.\n';post='\n\n'+post
    else:
        history=src['history'];archive=rank.pack(history)
        stock=one(pre+render(history)+post)
    build_s=time.perf_counter()-tm
    t=time.perf_counter()
    if 'doc'in src:
        tokens=enc.encode_ordinary(zlib.decompress(archive).decode())
        history=[dict(role='user',content=enc.decode(tokens[j:j+320]))for j in range(0,len(tokens),320)]
    else:history=json.loads(zlib.decompress(archive))
    ranked=rank.rank(history,src['q'])
    rank_s=time.perf_counter()-t
    card={'stock':stock}
    info=dict(row,archive_bytes=len(archive),archive_s=build_s,history_parts=len(history),hashes={'stock':digest(encode(stock))})
    fixed=count(pre)+count(post)
    def select(label,cap):
        start=time.perf_counter()
        v=rank.choose(*ranked,enc,cap)
        text=pre+v['text']+post
        n=count(text)
        pos=count(pre);w=[0.]*math.ceil((n+192)/64)
        for c,sc in v['segments']:
            for j in range(pos//64,min(len(w),(pos+c-1)//64+1)):w[j]+=sc*(min(pos+c,64*j+64)-max(pos,64*j))
            pos+=c
        priority=sorted(range(len(w)),key=lambda i:(-w[i],i))
        info[label]=dict(estimate=n,limit=cap,rank_s=rank_s,pack_s=time.perf_counter()-start,turns=v['turns'],priority=priority)
        msg=one(text)
        card[label]=dict(msg=msg,estimate=n,priority=priority)
        info['hashes'][label]=digest(encode(msg))
        assert n<=95400,(k,label,n,cap)
        return n
    wide=select('wide',min(caps(row['n']),95300-fixed))
    # Equal prompt bytes. Leave unused room when no more candidates qualify.
    eq=packed_size(info['wide'])//PAGE*64
    eqn=select('equal',max(0,eq-15-fixed-4))
    assert eqn+15<=eq,(k,eq,eqn,fixed)
    info['equal']['max_tokens_in']=eq
    # Always-fit baseline at the longest bin only. 256 token source margin and a full reply reserve.
    if row['bin']==1000000:
        bound=(((R+max(0,(row['n']-256)//64)*PAGE)//10-R-len(archive))//PAGE)*64-8192
        n=select('reserve',min(95300-fixed,bound-15-fixed-4))
        assert n+15<=bound
        info['reserve']['max_tokens_in']=bound
    return card,info
