"""NumPy reference for ix.comp. Does no GPU work.

Run python -B ix_check.py once to validate every pack and prepare ix_x.bin.
Optional GPU reference check at pos=16: ix_gpu0_q.bin contains the final 516
floats, ix_gpu0_k.bin 17 cache rows, ix_gpu0_s.bin 17 final float logits.
Use the 0..7 attention ordinal, not the model layer number, in each filename.
"""
import ix_pack as pack
import numpy as np
from pathlib import Path
import json

D=Path(__file__).resolve().parent
N=17
LAYERS=(5,12,21,30,39,48,57,64)
def probes():
    g=np.random.default_rng(122913)
    x=g.standard_normal((N,3072),dtype='<f4')
    x[0,:]=0.
    x[1,:]=.5
    x[2,:]=0.; x[2,0]=32.
    x[3,:]=np.tile(np.array([-1.,1.],'<f4'),1536)
    x[4,:]*=.03125
    x[5,:]*=8.
    return x

# Construct E4M3 levels mathematically. Round nearest using their midpoints, rather
# than the shader's bit masks and exponent adjustment. Reserve 0x7f for NaN.
POS=np.array([i/512 if i<8 else (1+(i%8)/8)*2**(i//8-7) for i in range(127)],dtype='<f4')
MID=(POS[:-1]+POS[1:])*.5
def f8_to_float(code):
    code=np.asarray(code,dtype='u1')
    assert (code&127).max()<=126
    return np.where(code<128,POS[code&127],-POS[code&127])
def f8_code(x):
    a=np.abs(x)
    assert np.isfinite(a).all()
    idx=np.searchsorted(MID,a)
    tie=(a==MID[np.minimum(idx,125)]) & ((idx&1)!=0)
    return (idx+tie+128*np.signbit(x)).astype('u1')
def bf(x):
    m,e=np.frexp(np.asarray(x,dtype='<f4'))
    return np.ldexp(np.rint(m*256),e-8)
def quant(x):
    # Last dimension is a block, e.g. 32 activations, or all 128 elements of a head.
    peak=np.maximum(np.max(np.abs(x),axis=-1,keepdims=True),1e-10)
    scale=np.exp2(np.ceil(np.log2(peak.astype('f8')/448))).astype('<f4')
    return f8_code(x/scale),scale
def ln(x,w,bias):
    d=x-x.mean(axis=-1,keepdims=True)
    return bf(d/np.sqrt(np.mean(d*d,axis=-1,keepdims=True)+1e-6)*w+bias)

def parameters(ix):
    name=f'layers.{LAYERS[ix]}.attention.indexer.'
    def get(s,shape):return pack.frombf(pack.tensor(name+s,shape))
    query=get('wq_b.weight',(512,3072)).reshape(512,96,32)
    scales=pack.tensor(name+'wq_b.qscale_weight',(512,96),'F32')[:,:,None]
    coded=f8_code(query/scales)
    # The reference uses original checkpoint weights and a separate quantization path.
    q=(f8_to_float(coded)*scales).reshape(512,3072)
    wk=get('wk.weight',(128,3072))
    gates=get('weights_proj.weight',(4,3072))
    nw=get('q_input_norm.weight',(3072,))
    nb=get('q_input_norm.bias',(3072,))
    kw=get('k_norm.weight',(128,))
    kb=get('k_norm.bias',(128,))
    # Verify the byte stream actually passed to the shader reconstructs those tensors.
    raw=(D/f'ix_{ix}.bin').read_bytes()
    assert len(raw)==2445824
    qp=np.frombuffer(raw,'u1',1572864,0).reshape(512,96,32)
    sp=np.frombuffer(raw,'u1',49152,1572864).reshape(512,96,1).astype('i4')
    np.testing.assert_array_equal(qp,coded)
    np.testing.assert_array_equal(np.ldexp(f8_to_float(qp),sp-127).reshape(q.shape),q)
    bfw=pack.frombf(np.frombuffer(raw,'<u2',offset=1622016))
    np.testing.assert_array_equal(bfw,np.concatenate([m.ravel() for m in [wk,gates,nw,nb,kw,kb]]))
    return q,wk,gates,nw,nb,kw,kb

def score(q,key,k_scale):
    """q = 512 decoded FP8 components plus 4 signed, Q-scale-inclusive weights."""
    dots=key@q[:512].reshape(4,128).T
    return (np.maximum(dots,0)@q[512:516])*k_scale.ravel()

def reference(ix,x):
    wq,wk,wg,nw,nb,kw,kb=parameters(ix)
    x=bf(np.asarray(x,dtype='<f4').reshape(-1,3072))
    h,scale=quant(ln(x,nw,nb).reshape(-1,96,32))
    xq=(f8_to_float(h)*scale).reshape(-1,3072)
    qc,qs=quant(bf(xq@wq.T).reshape(-1,4,128))
    gate=bf(x@wg.T)*np.float32(1/np.sqrt(512.))*qs[:,:,0]
    kc,ks=quant(ln(bf(x@wk.T),kw,kb))
    q=np.concatenate((f8_to_float(qc).reshape(-1,512),gate),axis=1)
    s=score(q[-1],f8_to_float(kc),ks)
    return q,kc,ks,s

def metrics(ix,q,k,ks,expected):
    base=f'ix_gpu{ix}_'
    def data(s):return D/(base+s+'.bin')
    if not all(data(x).is_file()for x in ('k','q','s')):return {}
    qg=np.fromfile(data('q'),dtype='<f4',count=516)
    kg=np.fromfile(data('k'),dtype='u1',count=N*132).reshape(N,132)
    sg=np.fromfile(data('s'),dtype='<f4',count=N)
    assert qg.size==516 and sg.size==N
    assert np.isfinite(qg).all() and np.isfinite(sg).all()
    codes=kg[:,:128]
    scales=kg[:,128:].copy().view('<f4')
    assert np.isfinite(scales).all() and (scales>0).all()
    assert np.array_equal(qg[:512],f8_to_float(f8_code(qg[:512])))
    # Compare scoring separately to localize any upstream quantization boundary differences.
    sg_ref=score(qg,f8_to_float(codes),scales)
    def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-20))
    def maxerr(a,b):return float(np.max(np.abs(a-b)))
    return dict(q_mismatch=int(np.sum(qg[:512]!=q[-1,:512])),
                k_mismatch=int(np.sum(f8_to_float(codes)!=f8_to_float(k))),
                k_scale_mismatch=int(np.sum(scales!=ks)),
                gate_relative=rel(qg[512:],q[-1,512:]),
                score_relative=rel(sg,expected),score_max_abs=maxerr(sg,expected),
                score_from_gpu_components_relative=rel(sg,sg_ref),
                score_from_gpu_components_max_abs=maxerr(sg,sg_ref))

def main():
    assert D==Path.cwd().resolve()
    x=probes()
    pack.save('ix_x.bin',x.tobytes())
    # Test every E4M3FN midpoint, saturation and signed zero.
    vals=np.concatenate((POS,-POS,MID,-MID,[450.,-500.,0.,-0.])).astype('<f4')
    assert np.array_equal(pack.encode(vals),f8_code(vals))
    for ix,l in enumerate(LAYERS):
        q,k,ks,s=reference(ix,x)
        assert (q.shape,k.shape,ks.shape,s.shape)==((N,516),(N,128),(N,1),(N,))
        assert q.dtype==s.dtype==ks.dtype==np.dtype('<f4') and k.dtype==np.dtype('u1')
        assert np.isfinite(s).all() and np.ptp(s)>0
        observed=metrics(ix,q,k,ks,s)
        print('ix',ix,'layer',l,'CPU final score range',round(float(s.min()),5),round(float(s.max()),5),
              json.dumps(observed)if observed else '(no complete dump)',flush=True)

if __name__=='__main__':main()
