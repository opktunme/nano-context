"""CPU reference tests for kv.comp. These exercise the formulas without dispatching Vulkan."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np

# Positive finite E4M3FN codes in ascending numeric order. Sign occupies bit 7.
GRID = np.array([n/512 if n<8 else (1+(n%8)/8)*2**(n//8-7) for n in range(127)],np.float32)

def nearest(x):
    x = np.asarray(x,dtype=np.float32)
    mag = np.minimum(np.abs(x),448)
    hi = np.searchsorted(GRID, mag)
    lo = np.maximum(hi - 1, 0)
    up = GRID[hi]-mag
    down = mag-GRID[lo]
    return np.where((up < down) | ((up == down)&(hi%2==0)),hi,lo).astype(np.uint8) | (np.signbit(x).astype(np.uint8)<<7)

def ref_float(u):
    return np.copysign(GRID[u&127],np.where(u&128,np.float32(-1),np.float32(1)))

def shader_pack(x):
    a = np.minimum(np.abs(x),448)
    bits = a.view(np.uint32)
    rne = bits + 0x7ffff + ((bits >> 20)&1)
    return (np.where(a<1/64, np.rint(a*512), (rne >> 20).astype(np.int64)-960).astype(np.uint8)
            | ((x.view(np.uint32)>>24)&128).astype(np.uint8))

def shader_round(x):
    x = np.clip(x,-448,448)
    step = np.maximum(np.abs(x).view(np.uint32)&0x7f800000,0x3c800000)-0x01800000
    return np.rint(x*(0x7f000000-step).view(np.float32))*step.view(np.float32)

def shader_unpack(word):
    code = ((word[...,None] >> np.array([0,8,16,24],np.uint32))&255)
    mag = code & 127
    norm = ((mag+960)<<20).view(np.float32)
    val = np.where(mag<8,mag.astype(np.float32)/512,norm)
    return (val.view(np.uint32) | ((code&128)<<24)).view(np.float32)

def reference(x,hot):
    # Independent, unpaged decoder using numerical nearest-grid search.
    groups = x.reshape(-1,4,128)
    maxima = np.max(np.abs(groups),axis=-1,keepdims=True)
    sc = np.zeros_like(maxima)
    np.exp2(np.ceil(np.log2(maxima/448,where=maxima>0,out=np.zeros_like(maxima))),out=sc,where=maxima>0)
    raw = np.divide(groups,sc,where=sc!=0,out=np.zeros_like(groups))
    raw = ref_float(nearest(raw))
    cold = raw[~hot].reshape(-1,16,32)
    low = cold.min(-1,keepdims=True)
    step = (cold.max(-1,keepdims=True)-low)*np.float32(1/15)
    digits = np.clip(np.floor((cold-low)/np.where(step>0,step,1)+.5),0,15)
    y = low.astype(np.float16).astype(np.float32) + digits*step.astype(np.float16).astype(np.float32)
    raw[~hot] = ref_float(nearest(y)).reshape(-1,4,128)
    return (raw*sc).reshape(-1,2,256),sc.reshape(-1,4)

def wire(x,hot):
    # Mirror 64-lane writes and reads with a page table. K/V are per-layer.
    pos = np.arange(len(x))
    flag = hot[::64]
    assert np.array_equal(hot,flag[pos//64])
    lengths = np.where(flag,512,320)*64
    pages = (np.cumsum(lengths)-lengths) | flag
    buf = np.full(lengths.sum()//4,0xabcdef01,dtype=np.uint32)
    page = pages[pos//64]
    addr = (page>>2)+(pos%64)*np.where(page&1,128,80)
    x = x.reshape(-1,4,64,2)
    mx = np.abs(x).max(axis=(2,3))
    scales = ((mx/448).view(np.uint32)+0x7fffff)&0x7f800000
    scales = scales.view(np.float32)
    norm = np.divide(x,scales[:,:,None,None],out=np.zeros_like(x),where=scales[:,:,None,None]!=0)
    for b in range(4):
        encoded = shader_pack(norm[hot,b]).reshape(-1,32,4)
        dest = addr[hot,None]+b*32+np.arange(32)
        buf[dest] = encoded.copy().view(np.uint32)[...,0]
        y = shader_round(norm[~hot,b]).reshape(-1,4,32)
        low = y.min(-1)
        step = (y.max(-1)-low)*np.float32(1/15)
        code = np.clip((y-low[...,None])/np.where(step[...,None]>0,step[...,None],1)+.5,0,15).astype(np.uint8)
        pairs = code[...,0::2] | (code[...,1::2]<<4)
        base = addr[~hot,None] + (b>>1)*40
        buf[base+(b&1)*16+np.arange(16)] = pairs.reshape(-1,64).copy().view(np.uint32)
        meta = base+(b&1)*2+np.arange(2)
        buf[meta+32] = low.astype(np.float16).view(np.uint32)
        buf[meta+36] = step.astype(np.float16).view(np.uint32)
    decoded = np.empty((len(x),2,64,4),np.float32)
    lane = np.arange(64)
    group = lane//8
    for part in range(2):
        decoded[hot,part] = shader_unpack(buf[addr[hot,None]+part*64+lane])
        base = addr[~hot,None]+part*40
        word = buf[base+lane//2] >> (16*(lane%2))
        digit = ((word[...,None] >> np.array([0,4,8,12])) & 15).astype(np.float32)
        def metadata(start):
            return buf[base+start+group//2].copy().view(np.float16).reshape(-1,64,2)[:,lane,group&1].astype(np.float32)
        decoded[~hot,part] = shader_round(digit*metadata(36)[...,None]+metadata(32)[...,None])
    return (decoded*scales[:,np.arange(2)[:,None]*2+lane//32,None]).reshape(-1,2,256),scales

def partial(q,kv,indices):
    y = np.zeros_like(q)
    den = np.zeros(len(q),np.float32)
    peak = np.full(len(q),-np.finfo(np.float32).max,np.float32)
    for i in indices:
        if i>=len(kv):continue
        k,v = kv[i]
        score = (q*k).sum(-1)*np.float32(np.log2(np.e)/16)
        nxt = np.maximum(peak,score)
        keep = np.exp2(peak-nxt)
        add = np.exp2(score-nxt)
        y = y*keep[:,None] + add[:,None]*v
        den = den*keep + add
        peak = nxt
    return peak,den,y

def online(q,kv,indices,splits=0):
    if splits==0:
        _,den,y=partial(q,kv,indices)
    else:
        # Fixed stride in words, including the 4-word header per partial.
        scratch=np.full((16*32*260),np.nan,np.float32)
        view=scratch.reshape(16,32,260)
        width=(len(indices)+splits-1)//splits
        for i in range(splits):
            peak,den,y=partial(q,kv,indices[i*width:(i+1)*width])
            view[:,i,0]=peak
            view[:,i,1]=den
            view[:,i,4:]=y
        peak=view[:,:splits,0]
        mass=view[:,:splits,1]
        weights=np.where(mass>0,np.exp2(peak-peak.max(1,keepdims=True)),0)
        den=np.sum(weights*mass,axis=1)
        y=np.sum(weights[:,:,None]*view[:,:splits,4:],axis=1)
    return y/np.where(den>0,den,1)[:,None]

def main():
    rng = np.random.default_rng(4920)
    mid = (GRID[1:]+GRID[:-1])/2
    edges = np.concatenate((GRID,mid,np.nextafter(mid,-np.inf),np.nextafter(mid,np.inf)))
    x = np.concatenate((edges,-edges,rng.uniform(-600,600,200000).astype(np.float32)))
    assert np.array_equal(shader_pack(x),nearest(x))
    assert np.array_equal(shader_round(x),ref_float(nearest(x)))
    print('E4M3 grid, ties and random finite cases:',len(x))
    q = rng.standard_normal((16,256),dtype=np.float32)
    for n in (1,63,64,65,2048,2049):
        kv=rng.standard_normal((n,2,256),dtype=np.float32)
        kv[0] = 0.
        if n>1:
            kv[1,0,:128] = 8.
            kv[1,1,:32] = -11.
            kv[1,1,128:] *= np.float32(.001)
        if n>64:kv[64,0,128:] = 0.
        ids = np.arange(n) if n<=2048 else rng.choice(n,2048,replace=False)
        if n>2048:ids[17]=0xffffffff
        for hot in [np.arange(n)//64%2==0,np.arange(n)//64%2!=0]:
            expected,sc = reference(kv,hot)
            actual,sc2 = wire(kv,hot)
            np.testing.assert_array_equal(sc,sc2)
            np.testing.assert_array_equal(expected,actual)
            keep = ids[ids<n]
            score = q.astype(np.float64) @ expected[keep,0].T / 16
            a = np.exp(score-score.max(-1,keepdims=True))
            ref = (a/a.sum(-1,keepdims=True)) @ expected[keep,1]
            for splits in (0,1,3,8,17,32):
                out = online(q,actual,ids,splits)
                np.testing.assert_allclose(out,ref,atol=3e-5,rtol=5e-5)
        print('positions',n,'page layouts, scales, online attention passed')
    for splits in (0,1,3,8,17,32):
        assert not np.any(online(q,actual,[0xffffffff],splits))
    print('CPU model checks only. Vulkan dispatch is separate.')
if __name__=='__main__':main()
