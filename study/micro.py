"""Single-layer test. Only this independent reference process materializes a full FP8 layer."""
from direct_kv import *
import statistics
def test():
    from sglang.srt.layers.mistral5_kernels import sparse_mqa_prefill_triton
    torch.manual_seed(121)
    dev='cuda'
    cap=106560
    origin,_,_=schedule(dict(estimate=93000,priority=list(range(1560))))
    pages=torch.tensor(origin,dtype=torch.int32,device=dev)
    slots=torch.randperm(cap,device=dev)[:93000].contiguous()
    n=slots.numel()
    pos=torch.arange(n,device=dev)
    dat=torch.zeros(CAP,device=dev,dtype=torch.uint8)
    sc=torch.zeros((cap,4),device=dev)
    mapping=torch.full((cap,),-1,device=dev,dtype=torch.int32)
    log=torch.zeros(9,device=dev,dtype=torch.int32)
    x=torch.randn((n,2,256),device=dev,dtype=torch.bfloat16)
    write(x[:,0],x[:,1],slots,pos,dat,sc,pages,mapping,log,2**-20)
    tag=mapping[slots].long()
    base=tag&-2
    hot=tag.bool() & ((tag&1)>0)
    kv=torch.zeros(2,cap,256,dtype=torch.uint8,device=dev)
    for p in (0,1):
        kv[p,slots[hot]]=dat[base[hot,None]+256*p+torch.arange(256,device=dev)]
        r=base[~hot]+160*p
        code=dat[r[:,None]+torch.arange(128,device=dev)]
        digits=torch.stack([code&15,code>>4],-1).reshape(-1,8,32).float()
        a,b=dat.view(torch.float16)[r[:,None]//2+64+torch.arange(16,device=dev)].float().chunk(2,1)
        kv[p,slots[~hot]]=(digits*b[:,:,None]+a[:,:,None]).clamp(-448,448).to(torch.float8_e4m3fn).view(torch.uint8).flatten(1)
    k,v=kv.view(torch.float8_e4m3fn)
    def bench(fn):
        for _ in range(8):out=fn()
        torch.cuda.synchronize()
        start=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
        s=f=0
        samples=[]
        for _ in range(9):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            for i in range(32):fn()
            b.record();b.synchronize()
            samples.append(a.elapsed_time(b)/32*1000)
        return dict(us=statistics.median(samples),peak_extra=torch.cuda.max_memory_allocated()-start,output_bytes=out.nbytes)
    for rows in (1,32,256,2048):
        q=torch.randn(rows,16,256,dtype=torch.bfloat16,device=dev)
        mask=torch.randint(0,n,(rows,2048),device=dev)
        ids=slots[mask].int()
        lengths=torch.full((rows,),2048,dtype=torch.int32,device=dev)
        def native():
            return sparse_mqa_prefill_triton(q,k,v,ids,sm_scale=0.0625,topk_length=lengths,kv_scales=sc)
        def direct():
            return read(q,ids,lengths,dat,sc,mapping,log,0.0625)
        a,b=native().float(),direct().float()
        err=float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(a))
        assert err<.02,err
        print('MICRO',json.dumps(dict(rows=rows,direct=bench(direct),native=bench(native),relative_error=err)),flush=True)
if __name__=='__main__':test()

