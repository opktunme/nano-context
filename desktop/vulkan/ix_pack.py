"""Extract the eight trained Nano DSA indexers, without loading the main checkpoint.
Set NANO_CHECKPOINT to the source directory, then run python -B ix_pack.py. Offsets in
ix.comp refer to little-endian words. Existing differing files are never replaced.
"""
from pathlib import Path
import json, hashlib, functools, os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[var]='1'
import numpy as np

D = Path(__file__).resolve().parent
def checkpoint_dir():
    raw = os.environ.get("NANO_CHECKPOINT")
    if not raw:
        raise SystemExit("Set NANO_CHECKPOINT to the consolidated checkpoint directory.")
    return Path(raw).expanduser().resolve(strict=True)

SRC = checkpoint_dir()
LAYERS = (5,12,21,30,39,48,57,64)
SIZE = 2445824

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def save(name,raw):
    path = D/name
    assert path.resolve().parent == D and name.startswith('ix_')
    if path.exists():
        assert path.read_bytes()==raw, 'Existing indexer differs at '+name
    else:
        with path.open('xb') as f:
            f.write(raw)

@functools.lru_cache(None)
def index():
    return json.loads((SRC/'consolidated.safetensors.index.json').read_bytes())['weight_map']

@functools.lru_cache(None)
def header(shard):
    assert shard.resolve().parent==SRC
    with shard.open('rb') as f:
        n=int.from_bytes(f.read(8),'little')
        assert 0<n<200000000
        return 8+n,json.loads(f.read(n))

def tensor(name,shape,dtype='BF16'):
    shard=SRC/index()[name]
    start,d=header(shard)
    t=d[name]
    assert t['dtype']==dtype and tuple(t['shape'])==tuple(shape)
    a,b=t['data_offsets']
    with shard.open('rb')as f:
        f.seek(start+a)
        data=f.read(b-a)
    assert len(data)==b-a
    return np.frombuffer(data,dtype='<u2'if dtype=='BF16'else'<f4').reshape(shape)

def frombf(b):
    return (b.astype('<u4') << 16).view('<f4')

def decode(code):
    c=np.asarray(code,dtype='u1').astype('<u4')
    m=c&127
    a=np.where(m<8,m.astype('<f4')*(2**-9),((m<<20)+(120<<23)).astype('<u4').view('<f4'))
    return np.where(c<128,a,-a).astype('<f4')

def encode(x):
    """Nearest E4M3FN, ties to even, with finite saturation at +/-448."""
    x=np.ascontiguousarray(x,dtype='<f4')
    assert np.isfinite(x).all()
    v=np.minimum(np.abs(x),np.float32(448))
    bits=v.view('<u4')
    normal=((bits+0x7ffff+((bits>>20)&1))>>20)-960
    small=np.rint(v*512).astype('<u4')
    mag=np.where(bits<0x3c800000,small,normal)
    assert np.max(mag)<=126
    return (mag|((x.view('<u4')>>24)&128)).astype('u1')

def verify_codes(x,codes):
    """Independent interval check against the mathematical E4M3FN codebook."""
    m=np.arange(127,dtype=np.int16)
    level=np.ldexp(np.where(m<8,m,8+(m%8)).astype('f4'),np.maximum(m//8,1)-10)
    np.testing.assert_array_equal(decode(m),level)
    mag=(codes & 127).astype('i4')
    assert not (mag>126).any()
    v=np.minimum(np.abs(x),448)
    lo=(level[mag]+level[np.maximum(mag-1,0)])*.5
    hi=(level[mag]+level[np.minimum(mag+1,126)])*.5
    assert ((lo<=v)&(v<=hi)).all()
    assert not (((v==lo)|(v==hi))&((mag&1)!=0)).any()
    assert np.array_equal(np.signbit(x),np.signbit(decode(codes)))

def pack(l):
    root=f'layers.{l}.attention.indexer.'
    w=frombf(tensor(root+'wq_b.weight',(512,3072)))
    s=tensor(root+'wq_b.qscale_weight',(512,96),'F32')
    assert (s>0).all() and np.isfinite(s).all()
    # All current Nano scales are exact powers of two.
    ue=(s.view('<u4')>>23).astype('u1')
    assert np.array_equal((ue.astype('<u4')<<23).view('<f4'),s)
    scaled=w.reshape(512,96,32)/s[:,:,None]
    q=encode(scaled)
    verify_codes(scaled,q)
    parts=[('WQ',q),('QS',ue)]
    for name,shape,tag in [
        ('wk.weight',(128,3072),'WK'),
        ('weights_proj.weight',(4,3072),'WG'),
        ('q_input_norm.weight',(3072,),'QN_W'),
        ('q_input_norm.bias',(3072,),'QN_B'),
        ('k_norm.weight',(128,),'KN_W'),
        ('k_norm.bias',(128,),'KN_B'),
    ]:
        w=tensor(root+name,shape)
        assert np.isfinite(frombf(w)).all()
        parts.append((tag,w))
    blob=bytearray()
    offsets={}
    for name,a in parts:
        assert len(blob)%4==0
        offsets[name]=len(blob)//4
        blob.extend(a.tobytes())
    assert len(blob)==SIZE
    return bytes(blob),offsets

def main():
    assert Path.cwd().resolve()==D
    cfg=json.loads((SRC/'params.json').read_bytes())
    assert cfg['dim']==3072
    d=cfg['dsa'];q=cfg['quantization']
    assert (d['topk'],d['head_dim'],d['n_heads'],d['rope_head_dim'],d['norm_eps'])==(2048,128,4,0,1e-6)
    assert d['fp8_indexer'] and not d.get('apply_hadamard',False)
    assert q['quantize_indexer_q_projection'] and q['qformat_weight']=='fp8_e4m3' and q['block_size_in']==32
    assert tuple(i for i,t in enumerate(d['sharing'].split(','))if t=='full')==LAYERS
    records=[]
    for i,l in enumerate(LAYERS):
        data,offsets=pack(l)
        if i==0:layout=offsets
        assert offsets==layout
        name=f'ix_{i}.bin'
        save(name,data)
        records.append(dict(layer=l,file=name,bytes=len(data),sha256=digest(data)))
        print(name,l,len(data),digest(data)[:14],flush=True)
    save('ix_layout.json',json.dumps(dict(word_offsets=layout,files=records),indent=2).encode())
    print('Word offsets',layout,'Total bytes',len(records)*SIZE)
if __name__=='__main__':main()
