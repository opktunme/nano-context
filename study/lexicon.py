"""Build a small read-only shared set of word vectors for query expansion."""
import gzip,re,hashlib,json
import numpy as np
from pathlib import Path
import sys
root=Path(__file__).resolve().parent
src=Path(sys.argv[1])
if hashlib.sha256(src.read_bytes()).hexdigest()!='4934d4708bf3d65f28fc984dbbfa18af9cbd2505d166a7258a1a957808559b43':
    raise ValueError('Unexpected vector file. See README.md for the original compressed input hash.')
words=[]; mat=[]
with gzip.open(src,'rt',encoding='utf8')as f:
 assert f.readline().split()==['400000','100']
 for line in f:
    s,v=line.rstrip().split(' ',1)
    if not re.fullmatch('[a-z]{3,}',s):continue
    z=np.fromstring(v,dtype=np.float32,sep=' ')
    if z.shape==(100,):
        words.append(s);mat.append(z)
    if len(mat)==80000:break
a=np.stack(mat)
a-=a.mean(axis=0,keepdims=True)
a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-9)
np.save(root/'terms.npy',a)
(root/'terms.txt').write_bytes('\n'.join(words).encode())
print(a.shape,a.nbytes,'glove hash',hashlib.sha256(src.read_bytes()).hexdigest())

