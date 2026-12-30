"""Cross-check paper tables and local links against the released observations."""
from pathlib import Path
from statistics import mean,median
import csv,re
D=Path(__file__).resolve().parents[1]
if not __debug__:raise RuntimeError('Run without -O')
def rows(f):
    with (D/f).open(encoding='utf8',newline='')as h:return list(csv.DictReader(h))
def keyed(f):
    return {(r["id"],r["arm"]):r for r in rows("study/"+f+".csv")}
m=keyed("memory")
q=keyed("quality")
assert len(m)==6398 and m.keys()==q.keys()
tex=(D/'paper/main.tex').read_text(encoding='utf8')
md=(D/'PAPER.md').read_text(encoding='utf8')
pairs=rows('study/score_pairs.csv')
arms=['stock','direct','matched','equal']
ids=sorted(i for i,a in q if a=='stock')
assert len(ids)==947 and len({q[i,'stock']['cluster']for i in ids})==647
def gain(i,t):
    return int(m[i,'stock'][t+'_bytes'])/int(m[i,'direct'][t+'_bytes'])
def mid(keys,a,c):
    return median(float(m[i,a][c])for i in keys)
def contains(text,stem):
    assert stem in text,stem
for b,label in zip(['131072','262144','524288','1000000','all'],['128K','256K','512K','1M','all']):
    keys=[i for i in ids if b=='all' or m[i,'stock']['bin']==b]
    for s in ('ba','mr','lb','lm'):
        case=[i for i in keys if q[i,'stock']['suite']==s]
        if not case:continue
        vals=[f'{100*mean(float(q[i,a]["score"])for i in case):.2f}'for a in arms]
        if b=='all':
            r=next(x for x in pairs if x['suite']==s and x['bin']==b and x['arm']=='direct' and x['reference']=='stock')
            dif=f'{float(r["delta_pp"]):+.2f} [{float(r["delta_low_pp"]):.2f}, {float(r["delta_high_pp"]):.2f}]'
            contains(md," | ".join(vals+[dif.replace("-","−")]))
        else:
            contains(tex," & ".join([label,str(len(case)),*vals]))
    if b=='all':continue
    sizes=[f'{mid(keys,a,"end_bytes")/1e6:,.1f}' for a in arms]
    n=sum(min(gain(i,'prompt'),gain(i,'end'))>=10 for i in keys)
    ratio=median(gain(i,'end')for i in keys)
    record=[label,str(len(keys)),*sizes]
    contains(tex," & ".join(record+['$'+f'{ratio:.2f}'+r'\times$',str(n)]))
    contains(md," | ".join(record+[f'{ratio:.2f}×',f'{n}/{len(keys)}']))
    if b=='1000000':
        full=[i for i in keys if int(m[i,'stock']['source_tokens'])>=1000000]
        assert len(full)==99 and sum(q[i,'stock']['suite']=='lm'for i in full)==98
        assert [f'{mid(full,a,"end_bytes")/1e6:,.1f}'for a in arms[:2]]==['5,359.1','422.2']
        assert sum(float(m[i,'direct']['reply_s'])<float(m[i,'stock']['reply_s']) for i in keys)==202
        for a in arms:
            stats=[mid(keys,a,c)for c in ('input_tokens','first_s','reply_s')]
            wh=sum(float(m[i,a]['board_Wh']) for i in keys)
            contains(tex,f'& {stats[0]:,.0f} & {stats[1]:.2f} & {stats[2]:.2f} & {wh:,.0f}')
for r in rows("desktop/summary.csv"):
    if r["mode"].startswith('Direct'):contains(tex,f'{float(r["median_tps"]):.2f}')
for n in ('memory','benchmarks','retention','desktop'):
    assert (D/'paper'/(n+'.pdf')).read_bytes().startswith(b'%PDF')
    assert (D/'figures'/(n+'.png')).read_bytes().startswith(b'\x89PNG')
for f in D.rglob("*.md"):
    for href in re.findall(r'\]\(([^)\s]+)\)',f.read_text(encoding='utf8')):
        part=href.split('#')[0]
        if part and not part.startswith(('http:','https:','mailto:')):
            target=(f.parent/part).resolve()
            assert target.is_relative_to(D)and target.exists(),(str(f),href)
print("Verified source groups, benchmark scores, timing, reported Direct rates, plot files and relative links.")
