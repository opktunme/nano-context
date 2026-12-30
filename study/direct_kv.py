"""Single request paged attention for the Nano 256-wide MQA layers.

Writes go from the projections to a persistent compressed pool. DSA still
returns physical token ids. Load only the selected tiles inside QK and PV.
No decoded K/V tensor exists outside the attention program.
"""
import json, math, os, hashlib
from pathlib import Path
import torch, triton, triton.language as tl

MAX=104448
HIGH=32768
# fp8 control reserves every slot at 512 B. Report configured capacity separately.
CAP=MAX*512 if os.getenv('NANO_ALLOW_FULL_FP8','1')=='1' else MAX*320+HIGH*192
HOME=Path(os.getenv('NANO_POLICY_DIR',str(Path(__file__).resolve().parent)))
SPLITS=8

def schedule(doc):
    cutoff=max(0,doc['estimate']//64-2)
    priority=[p for p in doc['priority'] if 0<p<cutoff]
    hot={0,*priority[:math.ceil(cutoff*.25)]}
    policy=doc.get('policy','direct')
    high=HIGH
    if policy=='fp8':
        if CAP<MAX*512: raise ValueError('full fp8 requires enlarged pool')
        high=MAX;hot=set();cutoff=0
    elif policy=='cold':
        hot=set();cutoff=MAX//64
    elif policy in ('shuffle','recent','uniform'):
        # Keep both anchors and the exact number of protected interior pages.
        # Break ties deterministically across Python and hardware versions.
        interior=range(1,cutoff)
        k=len(hot)-1
        if policy=='shuffle':
            import hashlib
            seed=int(doc['seed'])
            chosen=sorted(interior,key=lambda j:hashlib.sha256(f'{seed}/{j}'.encode()).digest())[:k]
        elif policy=='recent':
            chosen=range(cutoff-k,cutoff)
        else:
            chosen=[1+(2*j+1)*len(interior)//(2*k) for j in range(k)]
        hot={0,*chosen}
        assert len(hot)==k+1
    elif policy!='direct':
        raise ValueError('unknown packed policy')
    addr=[];off=0;hi=0
    for i in range(MAX//64):
        exact=(i in hot or i>=cutoff) and hi<high
        addr.append(off+int(exact))
        off+=64*(512 if exact else 320)
        hi+=64*exact
    assert off<=CAP
    return addr,sorted(hot),cutoff

@triton.jit
def _put(K,V,P,H,Sc,Pages,Map,Pos,Slots,Log,N,SK,SV,Floor,NS:tl.constexpr,MAXLEN:tl.constexpr):
    i=tl.program_id(0)
    pos=tl.load(Pos+i).to(tl.int32)
    slot=tl.load(Slots+i).to(tl.int32)
    if (pos<0) | (pos>=MAXLEN) | (slot<0) | (slot>=NS):
        tl.atomic_add(Log,1)
        return
    base=tl.load(Pages+pos//64)
    hot=base&1
    tag=base+(pos%64)*tl.where(hot==1,512,320)
    a=tag&-2
    tl.store(Map+slot,tag)
    col=tl.arange(0,256)
    for part in tl.static_range(2):
        if part==0:
            x=tl.load(K+i*SK+col).to(tl.float32)
        else:
            x=tl.load(V+i*SV+col).to(tl.float32)
        z=tl.reshape(x,(2,128))
        mx=tl.maximum(tl.max(tl.abs(z),1),Floor)
        bits=((mx/448.).to(tl.uint32,bitcast=True)+0x007fffff)&0x7f800000
        scale=bits.to(tl.float32,bitcast=True)
        tl.store(Sc+slot*4+2*part+tl.arange(0,2),scale)
        inv=tl.where(scale>0.,1./scale,0.)
        raw=tl.reshape(tl.clamp(z*inv[:,None],-448.,448.),(256,)).to(tl.float8e4nv)
        if hot==1:
            tl.store(P+a+part*256+col,raw.to(tl.uint8,bitcast=True))
        else:
            y=tl.reshape(raw.to(tl.float32),(8,32))
            low=tl.min(y,1)
            step=(tl.max(y,1)-low)*(1./15.)
            norm=(y-low[:,None])/tl.where(step>0.,step,1.)[:,None]
            digits=tl.maximum(0,tl.minimum(15,(norm+0.5).to(tl.int32)))
            even,odd=tl.split(tl.reshape(digits,(128,2)))
            tl.store(P+a+part*160+tl.arange(0,128),even|(odd<<4))
            tl.store(H+a//2+part*80+64+tl.arange(0,8),low)
            tl.store(H+a//2+part*80+72+tl.arange(0,8),step)
    if i==0:
        tl.atomic_add(Log+1,N)
        tl.atomic_add(Log+2,1)
        tl.atomic_max(Log+4,tl.load(Pos+N-1).to(tl.int32)+1)

@triton.jit
def _read128(P,H,A,hot,cold,PART:tl.constexpr,HALF:tl.constexpr):
    j=tl.arange(0,128)+HALF*128
    # Never fetch the high-precision stride for a cold row or vice versa.
    full=tl.load(P+A[:,None]+PART*256+j[None,:],mask=hot[:,None],other=0)
    b=tl.load(P+A[:,None]+PART*160+(j//2)[None,:],mask=cold[:,None],other=0).to(tl.int32)
    digit=(b>>((j&1)*4)[None,:])&15
    ptr=H+(A//2)[:,None]+PART*80+(j//32)[None,:]
    lo=tl.load(ptr+64,mask=cold[:,None],other=0.).to(tl.float32)
    step=tl.load(ptr+72,mask=cold[:,None],other=0.).to(tl.float32)
    recon=tl.clamp(digit.to(tl.float32)*step+lo,-448.,448.).to(tl.float8e4nv)
    raw=tl.where(hot[:,None],full,recon.to(tl.uint8,bitcast=True))
    return raw.to(tl.uint8).to(tl.float8e4nv,bitcast=True)

@triton.jit
def _attn(Q,P,H,Sc,Map,Ids,Lens,Out,Log,Sq,Sh,Si,Factor,
          NS:tl.constexpr,HEADS:tl.constexpr,WIDTH:tl.constexpr,
          BH:tl.constexpr,BN:tl.constexpr,S:tl.constexpr):
    row=tl.program_id(0)
    group=tl.program_id(1)
    split=tl.program_id(2)
    h=group*BH+tl.arange(0,BH)
    d=tl.arange(0,128)
    ok=h<HEADS
    qptr=Q+row*Sq+h[:,None]*Sh+d[None,:]
    q0=(tl.load(qptr,mask=ok[:,None],other=0.).to(tl.float32)*Factor).to(Q.dtype.element_ty)
    q1=(tl.load(qptr+128,mask=ok[:,None],other=0.).to(tl.float32)*Factor).to(Q.dtype.element_ty)
    length=tl.maximum(0,tl.minimum(tl.load(Lens+row).to(tl.int32),WIDTH))
    span:tl.constexpr=((WIDTH+BN*S-1)//(BN*S))*BN
    start=span*split
    end=tl.minimum(length,start+span)
    peak=tl.full((BH,),-float('inf'),tl.float32)
    den=tl.full((BH,),0.,tl.float32)
    y0=tl.full((BH,128),0.,tl.float32)
    y1=tl.full((BH,128),0.,tl.float32)
    # Sample the final causal row. Total row counts cover every launch.
    if (row==0)&(group==0)&(split==0):
        tl.atomic_add(Log+3,tl.num_programs(0))
    for n in range(start,end,BN):
        ix=n+tl.arange(0,BN)
        slot=tl.load(Ids+row*Si+ix,mask=ix<end,other=-1).to(tl.int32)
        mask=(slot>=0)&(slot<NS)&(ix<end)
        tag=tl.load(Map+slot,mask=mask,other=-1)
        good=mask&(tag>=0)
        a=tl.where(good,tag&-2,0)
        hot=good&((tag&1)!=0)
        cold=good&((tag&1)==0)
        if (row==tl.num_programs(0)-1)&(group==0):
            nh=tl.sum(hot.to(tl.int32),0)
            nc=tl.sum(cold.to(tl.int32),0)
            tl.atomic_add(Log+5,nh)
            tl.atomic_add(Log+6,nc)
            # Same sample as existing counters. Distinguish split from unsplit reads.
            mixed=((nh>0)&(nc>0)).to(tl.int32)
            if S==1:
                tl.atomic_add(Log+7,mixed)
            else:
                tl.atomic_add(Log+8,mixed)
            tl.atomic_add(Log,tl.sum((mask&(tag<0)).to(tl.int32),0))
        scal=tl.load(Sc+slot[:,None]*4+tl.arange(0,4)[None,:],mask=good[:,None],other=0.)
        sc02,sc13=tl.split(tl.reshape(scal,(BN,2,2)))
        sk0,sv0=tl.split(sc02)
        sk1,sv1=tl.split(sc13)
        k0=_read128(P,H,a,hot,cold,0,0).to(Q.dtype.element_ty)
        k1=_read128(P,H,a,hot,cold,0,1).to(Q.dtype.element_ty)
        score=tl.dot(q0,tl.trans(k0))*sk0[None,:]+tl.dot(q1,tl.trans(k1))*sk1[None,:]
        keep=ok[:,None]&good[None,:]
        score=tl.where(keep,score,-float('inf'))
        new=tl.maximum(peak,tl.max(score,1))
        adj=tl.where(new==-float('inf'),0.,new)
        old=tl.exp2(peak-adj)
        p=tl.where(keep,tl.exp2(score-adj[:,None]),0.)
        den=den*old+tl.sum(p,1)
        peak=new
        v0=_read128(P,H,a,hot,cold,1,0).to(Q.dtype.element_ty)
        y0=y0*old[:,None]+tl.dot((p*sv0[None,:]).to(Q.dtype.element_ty),v0)
        v1=_read128(P,H,a,hot,cold,1,1).to(Q.dtype.element_ty)
        y1=y1*old[:,None]+tl.dot((p*sv1[None,:]).to(Q.dtype.element_ty),v1)
    safe=tl.where(den>0.,den,1.)
    if S==1:
        base=Out+(row*HEADS+h)*256
    else:
        base=Out+((row*HEADS+h)*S+split)*257
        tl.store(base+256,peak+tl.log2(safe),mask=ok)
    tl.store(base[:,None]+d[None,:],y0/safe[:,None],mask=ok[:,None])
    tl.store(base[:,None]+128+d[None,:],y1/safe[:,None],mask=ok[:,None])

@triton.jit
def _merge(Mid,Out,S:tl.constexpr):
    h=tl.program_id(0)
    s=tl.arange(0,S)
    d=tl.arange(0,64)+64*tl.program_id(1)
    base=Mid+(h*S+s)*257
    l=tl.load(base+256)
    high=tl.max(l,0)
    w=tl.exp2(l-tl.where(high==-float('inf'),0.,high))
    total=tl.sum(w,0)
    v=tl.load(base[:,None]+d[None,:])
    tl.store(Out+h*256+d,tl.sum(v*w[:,None],0)/tl.where(total>0,total,1.))

def write(k,v,slots,pos,data,sc,pages,mapping,log,floor):
    n=slots.numel()
    if not n:return
    k=k.reshape(-1,256);v=v.reshape(-1,256)
    assert k.shape==v.shape==(n,256) and k.stride(1)==v.stride(1)==1
    assert pos.numel()==n and pos.is_contiguous() and slots.is_contiguous()
    assert sc.is_contiguous() and sc.shape==(mapping.numel(),4)
    _put[(n,)](k,v,data,data.view(torch.float16),sc,pages,mapping,pos,slots,log,n,k.stride(0),v.stride(0),
        float(floor)*448.,mapping.numel(),MAX,num_warps=2)

def read(q,ids,lengths,data,sc,mapping,log,sm_scale,split=True):
    n,h,d=q.shape
    assert d==256 and q.stride(-1)==1 and q.dtype in (torch.float16,torch.bfloat16)
    ids=ids.reshape(n,-1)
    assert ids.stride(-1)==1 and lengths.numel()==n
    width=ids.shape[1]
    s=SPLITS if n==1 and split else 1
    out=torch.empty((n,h,256),device=q.device,dtype=q.dtype)
    tmp=torch.empty((h,s,257),device=q.device,dtype=torch.float32) if s>1 else out
    _attn[(n,triton.cdiv(h,16),s)](q,data,data.view(torch.float16),sc,mapping,ids,lengths.contiguous(),tmp,log,
        q.stride(0),q.stride(1),ids.stride(0),float(sm_scale)*math.log2(math.e),mapping.numel(),h,width,16,32,s,
        num_warps=4,num_stages=1)
    if s>1:_merge[(h,4)](tmp,out,s,num_warps=2)
    return out


class Direct:
    def __init__(self,pool):
        buf=pool.full_kv_pool
        k,v=buf.k_buffer,buf.v_buffer
        assert len(k)==len(v)==8 and len({x.data_ptr()for x in k+v})==2
        placeholder=sum(x.untyped_storage().nbytes()for x in (k[0],v[0]))
        self.dev=k[0].device
        n=k[0].shape[0]
        self.scales=pool.kv_scales
        assert n>=MAX and self.scales.shape==(8,n,4) and placeholder==512 and k[0].stride(0)==0
        self.data=torch.zeros((8,CAP),device=self.dev,dtype=torch.uint8)
        self.pages=torch.tensor(schedule(dict(estimate=8200,priority=list(range(136))))[0],device=self.dev,dtype=torch.int32)
        self.mapping=torch.full((n,),-1,dtype=torch.int32,device=self.dev)
        self.log=torch.zeros((8,9),dtype=torch.int32,device=self.dev)
        self.key=None
        self.layout=dict(slots=n,scratch=0,packed_capacity=self.data.nbytes,placeholder=placeholder,
          routing=self.pages.nbytes+self.mapping.nbytes+self.log.nbytes+placeholder,index=pool.index_k_packed.nbytes,
          scale=self.scales.nbytes,shared_layers=8,shape=list(k[0].shape))
    def switch(self):
        f=HOME/'priority.json'
        if not f.is_file():return
        obj=json.loads(f.read_bytes())
        if obj['key']==self.key:return
        if self.key is not None:
            rows=self.log.cpu().tolist()
            print('FUSION_COUNTS',json.dumps(dict(key=self.key,counts=[r[:7] for r in rows],
                  mixed=[r[7:] for r in rows])),flush=True)
        pages,hot,cutoff=schedule(obj)
        self.mapping.fill_(-1)
        self.pages.copy_(torch.tensor(pages,device=self.dev,dtype=torch.int32))
        self.log.zero_()
        self.key=obj['key']
        print('FUSION_REQUEST',json.dumps(dict(key=self.key,hot=hot,cutoff=cutoff,estimate=obj['estimate'],
              policy=obj.get('policy','direct'),seed=obj.get('seed',0),
              tags_sha256=hashlib.sha256(bytes(t&1 for t in pages)).hexdigest())),flush=True)
    def store(self,layer,fb,k,v,floor):
        if layer==0 and fb.out_cache_loc.numel()>1 and not torch.cuda.is_current_stream_capturing():
            self.switch()
        write(k,v,fb.out_cache_loc,fb.positions,self.data[layer],self.scales[layer],self.pages,self.mapping,self.log[layer],floor)
    def attend(self,layer,q,ids,lens,scale):
        if 'split' not in self.layout:
            self.layout.update(split=SPLITS*257*q.shape[1]*4,heads=q.shape[1])
            print('FUSION_LAYOUT',json.dumps(self.layout),flush=True)
        assert q.shape[1]==self.layout['heads']
        return read(q,ids,lens,self.data[layer],self.scales[layer],self.mapping,self.log[layer],scale)

