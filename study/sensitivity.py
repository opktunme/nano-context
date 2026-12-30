"""Post hoc checks. Never filter the primary scores. MRCR uses similarity and optional near-exact counts."""
from comparisons import values,table,read,med,groups,D
import statistics,collections
def run():
    q,m=values()
    E={r['id']:r for r in read('evidence.csv')}
    assert len(E)==286
    sr=[];er=[];loss=[];br=[]
    def avg(data):
        vals=[float(x)for x in data]
        return round(statistics.mean(vals)*100,4)if vals else ''
    def dd(k,a,ref):
        return float(q[k,a]['score'])-float(q[k,ref]['score'])
    def right(k,a):return int(q[k,a]['correct'])
    def no(k,a):return int(q[k,a]['blank'])
    def stop(k,a):return int(q[k,a]['length_stop'])
    for (s,b),keys in sorted(groups(q).items()):
        if s=='public':continue
        for a,ref in [('direct','stock'),('matched','stock'),('equal','stock'),('reserve','stock'),('direct','equal'),('direct','matched'),('direct','shuffle'),('direct','reserve')]:
            y=[k for k in keys if (k,a) in q and (k,ref) in q]
            if not y:continue
            ok=[k for k in y if not(no(k,a) or no(k,ref))]
            completed=[k for k in y if not(stop(k,a)or stop(k,ref))]
            sr.append(dict(suite=s,bin=b,arm=a,reference=ref,n=len(y),score_gap=avg(dd(k,a,ref)for k in y),
                kept=sum(right(k,a)*right(k,ref)for k in y),losses=sum(right(k,ref)*(1-right(k,a))for k in y),
                lost_through_limit=sum(right(k,ref)*(1-right(k,a))*stop(k,a)for k in y),
                arm_blank=sum(no(k,a)for k in y),reference_blank=sum(no(k,ref)for k in y),
                arm_limit=sum(stop(k,a)for k in y),reference_limit=sum(stop(k,ref)for k in y),
                both_visible=len(ok),visible_gap=avg(dd(k,a,ref)for k in ok),
                neither_at_limit=len(completed),uncapped_subset_gap=avg(dd(k,a,ref)for k in completed),
                # Worst and best possible score changes if all capped outcomes were uncertain.
                pessimistic_gap=avg((0 if stop(k,a) else float(q[k,a]['score']))-(1 if stop(k,ref) else float(q[k,ref]['score'])) for k in y),
                optimistic_gap=avg((1 if stop(k,a) else float(q[k,a]['score']))-(0 if stop(k,ref) else float(q[k,ref]['score'])) for k in y)))
        if s=='mr':
            for a in ['stock','direct','equal','matched','reserve','shuffle']:
                f=({'stock':'stock','equal':'equal','reserve':'reserve'}.get(a,'wide'))+'_full_exact'
                z=[k for k in keys if (k,a) in q]
                if not z:continue
                for present in ('all','0','1'):
                    subset=[k for k in z if present=='all' or E[k][f]==present]
                    if not subset:continue
                    er.append(dict(bin=b,arm=a,full_evidence=present,n=len(subset),target_present=sum(int(E[k][f])for k in subset),
                        near_exact=sum(right(k,a)for k in subset),exact=sum(int(q[k,a]['exact'])for k in subset),
                        mean_similarity=avg(q[k,a]['score']for k in subset),blank=sum(no(k,a)for k in subset),
                        length_stop=sum(stop(k,a)for k in subset),prefix=sum(int(q[k,a]['prefix'])for k in subset)))
        if b!='all':continue
        for k in keys:
            if right(k,'stock')and not right(k,'direct'):
                loss.append(dict(id=k,suite=s,bin=q[k,'direct']['bin'],group=q[k,'direct']['group'],blank=no(k,'direct'),length_stop=stop(k,'direct'),
                   matched_ok=right(k,'matched'),equal_ok=right(k,'equal'),shuffle_ok=right(k,'shuffle'),
                   evidence_present=E[k]['wide_full_exact']if k in E else '',input_tokens=m[k,'direct']['input_tokens'],
                   end_gain=m[k,'direct']['end_gain']))
        for c in sorted(set(q[k,'stock']['group']for k in keys)):
            y=[k for k in keys if q[k,'stock']['group']==c]
            br.append(dict(suite=s,group=c,n=len(y),clusters=len({q[k,'stock']['cluster']for k in y}),
                **{a:avg(q[k,a]['score']for k in y)for a in ('stock','direct','matched','equal','shuffle')},
                stock_right=sum(right(k,'stock')for k in y),kept=sum(right(k,'stock')*right(k,'direct')for k in y),
                stock_limit=sum(stop(k,'stock')for k in y),direct_limit=sum(stop(k,'direct')for k in y)))
    table('limits.csv',sr);table('evidence_results.csv',er);table('stock_losses.csv',loss);table('categories.csv',br)
    print('Limit comparisons',len(sr),'MRCR evidence rows',len(er),'losses',len(loss))
if __name__=='__main__':run()
