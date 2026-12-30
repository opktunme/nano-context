"""CPU verification of scheduling, offsets, tags and request records. No model imports."""
import ast,hashlib,io,contextlib,json,math,random,os
from pathlib import Path
from unittest.mock import MagicMock
from types import SimpleNamespace
BASE=Path(__file__).resolve().parent
MAX=104448
HIGH=32768
CAP=MAX*512
POLICIES=('direct','shuffle','recent','uniform','fp8','cold')
def extract(path=BASE/'direct_kv.py',cap=CAP):
    source=path.read_bytes()
    module=ast.parse(source)
    fn=next(node for node in module.body if isinstance(node,ast.FunctionDef)and node.name=='schedule')
    ns={'math':math,'MAX':MAX,'HIGH':HIGH,'CAP':cap}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns)
    return ns['schedule']
schedule=extract()
def tags(doc):
    return bytes(t&1 for t in schedule(doc)[0])
def sha(doc):
    return hashlib.sha256(tags(doc)).hexdigest()
def check(doc):
    addr,hot,cutoff=schedule(doc)
    policy=doc.get('policy','direct')
    end=0;high=0
    assert len(addr)==MAX//64
    for i,tag in enumerate(addr):
        assert (tag&-2)==end
        if policy=='fp8':want=1
        elif policy=='cold':want=0
        else:want=(i in hot or i>=cutoff) and high<HIGH
        assert (tag&1)==want
        end+=64*(512 if want else 320)
        high+=64*want
    assert end<=CAP
    if policy=='fp8':
        assert high==MAX and end==CAP
    elif policy=='cold':
        assert high==0 and end==MAX*320
    else:
        assert end<=MAX*320+HIGH*192
        assert 0 in hot
    return bytearray(t&1 for t in addr)
def sample(n,seed):
    order=list(range(math.ceil((n+192)/64)))
    random.Random(seed).shuffle(order)
    return {'key':'smoke','estimate':n,'priority':order,'seed':seed}
def check_placement(d):
    direct=check(d)
    j=max(0,d['estimate']//64-2)
    for p in POLICIES:
        doc=dict(d,policy=p)
        tags=check(doc)
        if p in ('fp8','cold'):continue
        assert tags[0]==direct[0]==1
        assert tags[j:]==direct[j:]
        assert sum(tags[:j])==sum(direct[:j])
        # With input estimate and protection cutoff held constant, all policies
        # use the same page counts past the beginning of the protected tail.
        for n in (0,512,2048,8192):
            stop=math.ceil((d['estimate']+n)/64)
            assert sum(tags[:stop])==sum(direct[:stop])
        if p=='shuffle':
            assert check(doc)==tags
            if j>32:
                assert check(dict(doc,seed=d['seed']+1))!=tags
def check_host():
    # Verify the actual switch method against a mock of device copies.
    path=BASE/'direct_kv.py'
    tree=ast.parse(path.read_bytes())
    cls=next(x for x in tree.body if isinstance(x,ast.ClassDef)and x.name=='Direct')
    class File:
        def __truediv__(self,n):assert n=='priority.json';return self
        def is_file(self):return True
        def read_bytes(self):return json.dumps(self.doc).encode()
    file=File()
    fake=SimpleNamespace(int32='int32',tensor=lambda x,**kw:x)
    ns=dict(HOME=file,torch=fake,schedule=schedule,json=json,hashlib=hashlib)
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(path),'exec'),ns)
    obj=ns['Direct'].__new__(ns['Direct'])
    obj.mapping=MagicMock();obj.pages=MagicMock();obj.log=MagicMock()
    obj.log.cpu.return_value.tolist.return_value=[list(range(9)) for _ in range(8)]
    obj.key='previous';obj.dev='mock'
    for p in POLICIES:
        file.doc=dict(sample(93183,87105),key=p,policy=p)
        buffer=io.StringIO()
        with contextlib.redirect_stdout(buffer):
            obj.switch();obj.switch()
        counts,report=buffer.getvalue().splitlines()
        c=json.loads(counts.removeprefix('FUSION_COUNTS '))
        r=json.loads(report.removeprefix('FUSION_REQUEST '))
        assert c['counts']==[list(range(7))]*8 and c['mixed']==[[7,8]]*8
        assert r['policy']==p and r['tags_sha256']==sha(file.doc) and r['key']==p
        obj.pages.copy_.assert_called_with(schedule(file.doc)[0])
def main():
    assert __debug__
    ncases=0
    for i,n in enumerate([1,63,64,127,128,192,256,319,320,4096,9406,9500,23500,47000,93183,95000,95400,104448]):
        for t in (0,1,2,3):
            d=sample(n,1944+i*4+t)
            check_placement(d);ncases+=1
    for p in ('garbage','fp8'):
        try:extract(cap=MAX*320+HIGH*192)(dict(sample(2048,3),policy=p))
        except ValueError:pass
        else:raise AssertionError('unsupported mode or allocation accepted')
    print(ncases,'simulated length/seed cases and six policies passed')
    check_host()
    print('Mock host schedule switches and telemetry passed')
if __name__=='__main__':main()
