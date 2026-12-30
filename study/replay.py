"""Check the exported tables without model access. Requires Python 3.10+ and numpy."""
from pathlib import Path
import hashlib,csv,math,json,sys
D=Path(__file__).resolve().parent
if __name__=='__main__':
    if not __debug__:raise ValueError('use standard Python with assertions enabled')
    checks = json.loads((D/'checksums.json').read_bytes())
    for f,v in checks.items():
        p=D/f
        assert p.resolve().is_relative_to(D) and hashlib.sha256(p.read_bytes()).hexdigest()==v,f
    print('Study checksums verified',len(checks))
    import scores
    def read(f):return scores.loadcsv(D/(f+'.csv'))
    def equal(a,b):
        if a is None:return b==''
        if isinstance(a,(int,float)):return math.isclose(float(a),float(b),abs_tol=0.000002)
        return str(a)==str(b)
    def verify(new,name):
        saved=read(name)
        assert len(saved)==len(new)
        for i,(x,y)in enumerate(zip(new,saved)):
            assert x.keys()==y.keys()
            for k,v in x.items():assert equal(v,y[k]),(name,i,k,v,y[k])
        print(name,'verified',len(saved))
    q=read('quality');m=scores.keyed(read('memory'))
    for r in q:
        for k in ['correct','qa7_fixed','exact','prefix','judge_strict','judge_unparsed','judge_blank','blank','length_stop','output_tokens']:
            r[k]=int(r[k]) if r[k] else None
        r['score']=float(r['score'])
    assert len(q)==6398 and scores.keyed(q).keys()==m.keys()
    assert len({r['cluster']for r in q if r['arm']=='stock'})==647
    sample=json.loads((D/'sample.json').read_bytes())
    stock={r['id']:r for r in q if r['arm']=='stock'}
    assert len(stock)==len(sample)==947 and len(set(d['id'] for d in sample))==947
    for d in sample:
        assert all(str(v)==stock[d['id']][k] for k,v in d.items()),d['id']
    verify(list(scores.summarize(q)),'score_summary')
    verify(list(scores.compare(q)),'score_pairs')
    for (k,a),v in m.items():
        for p in ('prompt','end'):
            x=lambda suffix:int(v[p+'_'+suffix])
            assert x('bytes')==28409856+sum(x(f)for f in ('kv_bytes','index','scales','archive','route','split'))
            assert x('fp8_pages')+x('packed_pages')==x('pages')
            assert x('kv_bytes')==64*8*(512*x('fp8_pages')+320*x('packed_pages'))
            assert x('pages')==(x('tokens')+63)//64
            assert x('index')==64*8*132*x('pages')
            assert x('scales')==64*8*16*x('pages')
            expected=int(v['input_tokens'])+(int(v['output_tokens']) if p=='end' else 0)
            assert x('tokens')==expected
        if v['suite']=='ctrl': continue
        ok=all(int(m[k,'stock'][p+'_bytes'])>=10*int(v[p+'_bytes'])for p in ['end','prompt'])
        if a!='stock':assert int(v['both_ge10'])==int(ok)
    jobs={}
    for k,a in m:jobs.setdefault(k,{'arms':[]})['arms'].append(a)
    verify(scores.joint(D,jobs),'joint')
    from memory_summary import summarize as summarize_memory
    verify(summarize_memory(list(m.values())),'memory_summary')
    from controls import recheck
    recheck(verify)
    print('Paired comparisons, endpoint accounting and secondary summaries verified.')
    print('Raw model outputs and hardware telemetry are outside this offline audit.')
