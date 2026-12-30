"""Exploratory timing cut. No trimming by accuracy or dropping capped responses."""
import statistics as st
from comparisons import values,table,med,groups
q,m=values()
out=[]
for (suite,b),keys in sorted(groups(q).items()):
    if suite!='public':continue
    for a in ('direct','matched','equal','reserve'):
        for ref in ('stock','matched'):
            if ref==a:continue
            both=[(m[k,a],m[k,ref])for k in keys if (k,a)in m]
            if not both:continue
            def first(x):return float(x['first_s'])
            def ttft(x):return float(x['service_ttft_s'])
            def reply(x):return float(x['reply_s'])
            def tok(x):return int(x['output_tokens'])
            def tail(x):return float(x['service_s'])-ttft(x)
            def decode(x):return (tok(x)-1)/tail(x)
            def change(fn,xs=both):return med(fn(y)/fn(x)for x,y in xs) if xs else None
            long=[(x,y)for x,y in both if min(tok(x),tok(y))>=128 and min(tail(x),tail(y))>0]
            full=[(x,y)for x,y in long if min(tok(x),tok(y))==8192]
            visible=[(x,y)for x,y in both if all(v['service_visible_s'] and not int(q[v['id'],v['arm']]['blank'])for v in (x,y))]
            def vis(x):return float(x['cpu_rank_pack_s'])+float(x['service_visible_s'])
            same=sum(x['input_hash']==y['input_hash']for x,y in both)
            if ref=='matched' and a=='direct':assert same==len(both)
            out.append(dict(bin=b,arm=a,reference=ref,n=len(both),same_input=same,
                visible_n=len(visible),visible_s=med(vis(x)for x,y in visible)if visible else None,
                reference_visible_s=med(vis(y)for x,y in visible)if visible else None,
                paired_visible_speedup=change(vis,visible),
                paired_first_speedup=change(first),paired_service_first_speedup=change(ttft),
                paired_reply_speedup=change(reply),fraction_faster=sum(reply(x)<reply(y)for x,y in both)/len(both),
                total_reply_ratio=sum(reply(y) for x,y in both)/sum(reply(x) for x,y in both),
                long_n=len(long),median_tail_tps=med(decode(x)for x,y in long)if long else None,
                ref_median_tail_tps=med(decode(y)for x,y in long) if long else None,
                paired_tail_speedup=med(decode(x)/decode(y)for x,y in long)if long else None,
                same_limit_n=len(full),same_limit_tail_speedup=change(tail,full)))
table('timing.csv',out)