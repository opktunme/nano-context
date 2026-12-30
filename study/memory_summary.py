"""Reconstruct the published summaries directly from memory.csv."""
from statistics import median
from collections import defaultdict

def summarize(rows):
    summary = []
    groups = defaultdict(list)
    for r in rows:
        r = dict(r,bin=int(r['bin']))
        groups[r['suite'],r['bin'],r['arm']].append(r)
    for (suite, length, arm), group in sorted(groups.items()):
        out = dict(suite=suite, bin=length, length=length, arm=arm, n=len(group))
        for name in ('source_tokens', 'input_tokens', 'output_tokens', 'first_s', 'reply_s', 'service_s',
                     'service_ttft_s', 'service_visible_s', 'board_Wh', 'peak_MiB', 'gpu_util_pct',
                     'cpu_rank_pack_s', 'archive_build_s', 'prompt_bytes', 'end_bytes', 'prompt_gain', 'end_gain',
                     'prompt_fp8_pages', 'end_fp8_pages', 'equal_slack_bytes', 'reserve_worst_gain'):
            values = [float(r[name]) for r in group if r[name] != '']
            out[name] = median(values) if values else None
            if name.endswith('_gain'):
                out[name+'_min'] = min(values, default=None)
        for name in ('server_verified', 'telemetry_verified', 'counts_verified', 'prompt_ge10', 'end_ge10',
                     'both_ge10', 'equal_fit', 'reserve_worst_fit', 'mixed_quota_match', 'same_gpu_as_direct'):
            values = [float(r[name]) for r in group if r[name] != '']
            out[name] = sum(values) if values else None
            out[name+'_n'] = len(values)
        out.update(service_sum_s=sum(float(r['service_s']) for r in group),
                   energy_sum_Wh=sum(float(r['board_Wh']) for r in group) if all(r['board_Wh'] != '' for r in group) else None,
                   peak_max_MiB=max((float(r['peak_MiB']) for r in group if r['peak_MiB'] != ''), default=None),
                   model_calls=len(group), calls_at_limit=sum(int(r['length_stops']) for r in group))
        summary.append(out)
    return summary
