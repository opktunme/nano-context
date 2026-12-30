"""Descriptive fixed-prompt accounting and per-case controls, offline from exported CSVs."""
import csv,statistics as st,math,json,hashlib
from collections import defaultdict
from pathlib import Path
D=Path(__file__).resolve().parent
def read(f):
    with (D/f).open(encoding='utf-8-sig',newline='')as h:return list(csv.DictReader(h))
def table(f,data):
    with (D/f).open('w',encoding='utf-8',newline='')as h:
        w=csv.DictWriter(h,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader();w.writerows(data)
def med(it):return round(st.median(it),5)
def values():
    q={(x['id'],x['arm']):x for x in read('quality.csv')}
    mem={(x['id'],x['arm']):x for x in read('memory.csv')}
    assert q.keys()==mem.keys() and len(mem)==6398
    for k in mem:
        assert q[k]['input_tokens']==mem[k]['input_tokens']and q[k]['output_tokens']==mem[k]['output_tokens']
    return q,mem
def groups(q):
    misc=defaultdict(list)
    for (k,a),x in q.items():
        if a!='stock':continue
        for s in ('public',x['suite']):
            for b in ('all',x['bin']):misc[s,b].append(k)
    return misc
def build():
    q,m=values()
    size=lambda k,a,p='end':int(m[k,a][p+'_bytes'])
    fit=lambda k,a: int(m[k,a]['both_ge10'])
    yes=lambda k,a:int(q[k,a]['correct'])
    def native(k,p='end'):
        z=m[k,'direct']
        return 28409856+int(z[p+'_archive'])+int(z[p+'_pages'])*64*5280
    sums=[];trade=[];cuts=[]
    for (s,b),keys in sorted(groups(q).items()):
        keys=sorted(keys);n=len(keys)
        ds=[m[k,'direct']for k in keys]
        # The full-capacity stress test includes all reusable vectors and packed GPU pool
        # against stock's occupied-state denominator. It is not a peak-device ratio.
        pool=json.loads((D/'pool.json').read_bytes())
        def capacity(k,p):
            r=m[k,'direct']
            return pool['pool_total']+28409856+int(r[p+'_archive'])+int(r[p+'_route'])-pool['server']['routing']+32659703
        alt=[min(size(k,'stock',p)/capacity(k,p)for p in ('prompt','end'))for k in keys]
        def multi(k,a):
            return min(size(k,'stock',p)/size(k,a,p)for p in ('prompt','end'))
        for a in ['stock','direct','matched','equal','shuffle','reserve']:
            subset=[k for k in keys if (k,a)in q]
            if not subset:continue
            rows=[m[k,a]for k in subset]
            compliance=[multi(k,a) for k in subset]
            assert all((ratio>=10)==bool(fit(k,a))for k,ratio in zip(subset,compliance))
            # Resource comparisons can aggregate cases across task families. Scores stay separate.
            sums.append(dict(suite=s,bin=b,arm=a,n=len(rows),initial_tok=med(float(x['input_tokens'])for x in rows),
                source_min=min(int(x['source_tokens'])for x in rows),source_max=max(int(x['source_tokens'])for x in rows),
                end_MB=med(int(x['end_bytes'])/1e6 for x in rows),prompt_MB=med(int(x['prompt_bytes'])/1e6 for x in rows),
                kv_scales_MB=med((int(x['end_kv_bytes'])+int(x['end_scales']))/1e6 for x in rows),
                end_gain=med(float(x['end_gain'])for x in rows),mean_end_gain=round(st.mean(float(x['end_gain'])for x in rows),4),
                worst_end_gain=round(min(float(x['end_gain'])for x in rows),4),best_end_gain=round(max(float(x['end_gain'])for x in rows),4),
                n_fit=sum(u>=10 for u in compliance),n_input_fit=sum(int(x['prompt_ge10'])for x in rows),
                reply_s=med(float(x['reply_s'])for x in rows),first_s=med(float(x['first_s'])for x in rows),
                output_tok=med(int(x['output_tokens'])for x in rows),peak_GiB=round(max(float(x['peak_MiB'])for x in rows)/1024,3),
                total_board_Wh=round(sum(float(x['board_Wh'])for x in rows),3),
                total_reply_s=round(sum(float(x['reply_s'])for x in rows),3)))
            if a=='stock' or s=='public':continue
            for t in [5,8,9,10,11,12,13,15,20,25,50]:
                wins=[k for k in subset if yes(k,'stock')]
                ok=[k for k in subset if multi(k,a)>=t]
                cuts.append(dict(suite=s,bin=b,arm=a,n=len(subset),threshold=t,under_budget=len(ok),stock_right=len(wins),
                    kept_and_fit=sum(yes(k,a)*yes(k,'stock')for k in ok),right_and_fit=sum(yes(k,a)for k in ok),
                    score_under_budget_sum=round(sum(float(q[k,a]['score'])for k in ok),6)))
        trade.append(dict(suite=s,bin=b,n=n,matched_pass=sum(fit(k,'matched')for k in keys),
             direct_pass=sum(fit(k,'direct')for k in keys),native_same_length_pass=sum(all(size(k,'stock',p)>=10*native(k,p)for p in ['prompt','end'])for k in keys),
             prompt_packing=med(size(k,'matched','prompt')/size(k,'direct','prompt')for k in keys),
             same_length_end_packing=med(native(k)/size(k,'direct')for k in keys),
             actual_end_packing=med(size(k,'matched')/size(k,'direct')for k in keys),
             charged_capacity_pass=sum(x>=10 for x in alt),charged_capacity_median=med(alt),charged_capacity_min=round(min(alt),5),
             equal_fit=sum(int(m[k,'equal']['equal_fit'])for k in keys),
             eq_budget_used_pct=med(100*size(k,'equal','prompt')/size(k,'direct','prompt')for k in keys),
             mixed_prefill=sum(int(x['mixed_unsplit'])>0 for x in ds),mixed_decode=sum(int(x['mixed_split'])>0 for x in ds)))
    table('resources.csv',sums);table('packing.csv',trade);table('thresholds.csv',cuts)
    # Accuracy conditional on evidence availability is descriptive and not a causal comparison.
    print(len(sums),'resource rows',len(trade),'packing rows',len(cuts),'threshold rows')
if __name__=='__main__':build()
