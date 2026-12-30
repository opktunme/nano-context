"""Paired analysis from the original grading pipeline, with input loading removed."""
import collections, csv, hashlib, json
import numpy as np

B = 10000
WIDE = {'direct','matched','rep2','rep3','shuffle','uniform','recent','fp8','cold'}

def sha(b):return hashlib.sha256(b).hexdigest()

def encode(obj):return json.dumps(obj,ensure_ascii=False,separators=(',',':')).encode()

def jobs(c):
    for k,r in sorted(c.items()):
        for arm in sorted(r['arms']):
            yield k,arm,arm+'--'+k

def sections(rows):
    bins=collections.defaultdict(list)
    for r in rows:
        bins[r['suite'],'all'].append(r)
        bins[r['suite'],str(r['bin'])].append(r)
    for (suite,b),y in sorted(bins.items(),key=lambda p:(p[0][0],0 if p[0][1]=='all' else int(p[0][1]))):
        yield suite,b,y

def percent(a,b):return round(100*a/b,6) if b else None

def count(y,key):return sum(x[key]for x in y)

def optional_pct(y,key):
    return percent(count(y,key),len(y)) if all(r[key] is not None for r in y) else None

def summarize(rows):
    for suite,b,grp in sections(rows):
        for a in sorted({r['arm']for r in grp}):
            y=[r for r in grp if r['arm']==a]
            z=len(y)
            yield dict(suite=suite,bin=b,arm=a,n=z,clusters=len({r['cluster']for r in y}),
                score_pct=percent(count(y,'score'),z),correct=count(y,'correct'),correct_pct=percent(count(y,'correct'),z),
                qa7_fixed_pct=optional_pct(y,'qa7_fixed'),exact_pct=optional_pct(y,'exact'),prefix_pct=optional_pct(y,'prefix'),
                judge_strict_pct=optional_pct(y,'judge_strict'),judge_unparsed=sum(r['judge_unparsed']or 0 for r in y)if suite=='lm'else None,
                judge_blank=sum(r['judge_blank']or 0 for r in y)if suite=='lm'else None,blank=count(y,'blank'),length_stop=count(y,'length_stop'))

def bootstrap(paired,draws):
    """Sample the same original question clusters on both sides. Return case-weighted ratios."""
    by=collections.defaultdict(lambda:[0,0.,0,0])
    for x,r in paired:
        assert x['cluster']==r['cluster']
        z=by[x['cluster']]
        z[0]+=1
        z[1]+=x['score']-r['score']
        z[2]+=x['correct']*r['correct']
        z[3]+=r['correct']
    ordered=sorted(by)
    # Identical cluster sets use identical resampling indices.
    seed=int(sha(encode(['paired-1229-v1',ordered]))[:16],16)
    n=len(ordered)
    if n<2:return n,None,None,None,None,0
    v=np.asarray([by[k]for k in ordered],dtype=np.float64)
    rng=np.random.default_rng(seed)
    blocks=[]
    for i in range(0,draws,512):
        idx=rng.integers(0,n,size=(min(512,draws-i),n))
        blocks.append(v[idx].sum(axis=1))
    total,delta,kept,denom=np.concatenate(blocks).T
    nonzero=denom>0
    def ci(a):
        if not len(a):return None,None
        return tuple(round(float(w),6)for w in np.quantile(100*a,[.025,.975]))
    low,high=ci(delta/total)
    left,right=ci(kept[nonzero]/denom[nonzero])
    return n,low,high,left,right,int(nonzero.sum())

def compare(rows,draws=B,joint_only=False):
    for suite,b,grp in sections(rows):
        ar=collections.defaultdict(dict)
        for x in grp:
            assert x['id'] not in ar[x['arm']]
            ar[x['arm']][x['id']]=x
        pairs={(a,'stock')for a in ar if a!='stock'}|{('direct',a)for a in ar if a!='direct'}
        pairs.update([('fp8','matched'),('cold','fp8'),('rep2','rep3')])
        for a,ref in sorted(pairs):
            if a not in ar or ref not in ar or joint_only and ref!='stock':continue
            ids=sorted(set(ar[a])&set(ar[ref]))
            if not ids:continue
            y=[(ar[a][i],ar[ref][i])for i in ids];n=len(y)
            ac=sum(x['correct']for x,r in y)
            rc=sum(r['correct']for x,r in y)
            kept=sum(x['correct']*r['correct']for x,r in y)
            delta=sum(x['score']-r['score']for x,r in y)
            clusters,low,high,left,right,valid=bootstrap(y,draws)
            same=sum(x['input_sha']==r['input_sha'] for x,r in y)
            if a in WIDE and ref in WIDE:assert same==n
            rc_clusters=len({r['cluster'] for x,r in y if r['correct']})
            lower=round(100*.025**(1/rc_clusters),6) if rc and kept==rc else None
            yield dict(suite=suite,bin=b,arm=a,reference=ref,n=n,clusters=clusters,
                arm_score_pct=percent(sum(x['score']for x,r in y),n),ref_score_pct=percent(sum(r['score']for x,r in y),n),
                delta_pp=percent(delta,n),delta_low_pp=low,delta_high_pp=high,
                arm_correct=ac,ref_correct=rc,ref_kept=kept,gains=ac-kept,losses=rc-kept,both_wrong=n-ac-rc+kept,
                retention_pct=percent(kept,rc),retention_low_pct=left,retention_high_pct=right,retention_draws=valid,
                ref_success_clusters=rc_clusters,all_kept_cluster_lower_pct=lower,
                same_input=same,same_answer=sum(x['answer_sha']==r['answer_sha'] for x,r in y),
                output_length_diff=sum(x['output_tokens']!=r['output_tokens']for x,r in y),
                score_gains=sum(x['score']>r['score']for x,r in y),score_losses=sum(x['score']<r['score']for x,r in y),
                bootstrap_draws=draws)

def loadcsv(path):
    with path.open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def keyed(rows):
    m={(r['id'],r['arm']):r for r in rows}
    assert len(rows)==len(m)
    return m

def joint(root,c,draws=B):
    q=keyed(loadcsv(root/'quality.csv'))
    m=keyed(loadcsv(root/'memory.csv'))
    assert set(q)==set(m)=={(k,arm)for k,arm,_ in jobs(c)}
    rows=[]
    for key,x in sorted(q.items()):
        k,arm=key
        v=m[key]
        for f in ['suite','group','cluster','bin','input_tokens','output_tokens']:
            assert x[f]==v[f],(key,f)
        if x['suite']=='ctrl':continue
        ref=m[k,'stock']
        tests=[int(ref[p+'_bytes'])>=10*int(v[p+'_bytes'])for p in ('prompt','end')]
        passed=int(all(tests))
        if arm!='stock':
            for f,value in zip(['prompt_ge10','end_ge10','both_ge10'],tests+[passed]):
                assert v[f].lower() in (['1','true'] if value else ['0','false']),(key,f)
        ok=int(x['correct'])
        # Only the test arm faces the 10x constraint. The stock reference defines the target cases.
        hit=ok if arm=='stock' else ok*passed
        rows.append(dict(id=k,arm=arm,suite=x['suite'],bin=x['bin'],cluster=x['cluster'],
                         input_sha=x['input_sha'],answer_sha=x['answer_sha'],output_tokens=x['output_tokens'],
                         score=float(hit),correct=hit,passed=passed,plain=ok))
    info=keyed(rows)
    out=[]
    for p in compare(rows,draws,joint_only=True):
        arm=p['arm']
        y=[r for r in rows if r['arm']==arm and r['suite']==p['suite'] and (p['bin']=='all'or r['bin']==p['bin'])]
        assert len(y)==p['n']
        fit=sum(r['passed']for r in y)
        fit_stock=sum(r['passed']*info[r['id'],'stock']['correct']for r in y)
        kept=sum(r['plain']*info[r['id'],'stock']['correct']for r in y)
        out.append(dict(suite=p['suite'],bin=p['bin'],arm=arm,n=len(y),clusters=p['clusters'],
            stock_correct=p['ref_correct'],arm_correct=count(y,'plain'),stock_kept=kept,
            memory_pass=fit,arm_right_and_pass=p['arm_correct'],stock_right_and_memory_pass=fit_stock,
            stock_kept_and_pass=p['ref_kept'],joint_pct=p['retention_pct'],
            joint_low_pct=p['retention_low_pct'],joint_high_pct=p['retention_high_pct'],
            joint_draws=p['retention_draws'],ref_success_clusters=p['ref_success_clusters'],
            all_kept_cluster_lower_pct=p['all_kept_cluster_lower_pct'],bootstrap_draws=draws))
    return out
