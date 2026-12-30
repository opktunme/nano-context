"""Check the pinned SGLang source and optionally print a unified diff.
No package is imported or modified. Run with assertions enabled.
"""
import argparse, difflib, hashlib
from pathlib import Path
if not __debug__:
    raise RuntimeError("Run Python with assertions enabled")
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('srt',type=Path,help='SGLang srt source directory')
parser.add_argument('--diff',action='store_true',help='Print unified diff to stdout')
args=parser.parse_args()
root=args.srt
def load(rel,sha):
    p=root/rel
    assert hashlib.sha256(p.read_bytes()).hexdigest()==sha,p
    return p,p.read_text(encoding='utf-8')
def finish(p,s):
    compile(s,str(p),'exec')
    if args.diff:
        rel=p.relative_to(root).as_posix()
        old=p.read_text(encoding="utf-8")
        print("".join(difflib.unified_diff(old.splitlines(True),s.splitlines(True),fromfile="a/"+rel,tofile="b/"+rel)),end="")
def rep(s,a,b,count=1):
    assert s.count(a)==count,(a,s.count(a))
    return s.replace(a,b)
def between(s,a,b,new):
    assert s.count(a)==1,a
    j=s.index(a)+len(a)
    k=s.index(b,j)
    return s[:j]+new+s[k:]
p,m=load('mem_cache/memory_pool.py','5d2cd4bc00031bb4ef3defb07ae2625ed82e27becce56b248601e166e776ac42')
m=rep(m,'''                self._create_buffers_normal()
        self._kv_buffer_descs = self._build_kv_buffer_descs()''','''                assert self.layer_num==8 and self.head_num==1 and self.head_dim==256 and not self.use_hnd
                def metadata_only():
                    return [torch.zeros((1,1,256),dtype=self.store_dtype,device=self.device).expand(self.size+self.page_size,1,256)]*8
                self.k_buffer=metadata_only()
                self.v_buffer=metadata_only()
                self._kv_fused=None
        self._kv_buffer_descs = self._build_kv_buffer_descs()''')
p2,s=load('layers/attention/mistral5_dsa_backend.py','13c94cb290532e95e3dbd1cbdfe3b281f47eb21710d5f7201eb963a461a2833b')
s=rep(s,'        self._kv_pool = kv_pool','''        self._kv_pool = kv_pool
        assert self.is_fp8_kv
        from direct_kv import Direct
        if not hasattr(kv_pool,"_direct"):
            kv_pool._direct=Direct(kv_pool)
        self._direct=kv_pool._direct''')
s=between(s,'            if self.is_fp8_kv and seq_lens_list:\n','            dense_q_lens:','                pass  # never remap slots to a dequantized workspace\n')
s=between(s,'        elif self.is_fp8_kv and max_len > 0:\n','    def _build_dense_prefix_plan(','            self.extend_rows=self._extend_rows(forward_batch)\n\n')
s=rep(s,'''            fused_store_fp8_kv_block128(
                k,
                v,
                forward_batch.out_cache_loc,
                k_cache,
                v_cache,
                self.kv_scales[layer_idx],
                scale_floor=self.fp8_kv_scale_floor,
            )''','''            self._direct.store(layer_idx,forward_batch,k,v,self.fp8_kv_scale_floor)''',2)
s=between(s,'    def _dense_extend_fp8(\n','    def _store_kv_and_index(','''        self,q,layer,forward_batch,
    ):
        return self._direct_dense(q,layer,forward_batch)

''')
s=between(s,'    def _dense_extend_fp8_triton(\n','    def _store_kv_and_index(','''        self,q,layer,forward_batch,
    ):
        return self._direct_dense(q,layer,forward_batch)

''')
s=rep(s,'    def _sparse_attention(','''    def _direct_dense(self,q,layer,fb):
        n,h=q.shape[0],layer.tp_q_head_num
        if n==0:return q.new_empty((0,h*256))
        rows=self.extend_rows
        assert rows is not None and self.extend_max_len<=self.index_topk
        request_ids=fb.req_pool_indices[rows.requests].long()
        slots=self.req_to_token[request_ids,:self.extend_max_len].contiguous()
        out=self._direct.attend(self.full_layer_to_idx[layer.layer_id],q.reshape(n,h,256),slots,rows.context_lens,layer.scaling)
        return out.reshape(n,h*256)

    def _sparse_attention(''')
s=rep(s,'        use_trtllm_call = self._use_trtllm_sparse and not use_direct_fp8','''        assert ws_plan is None and self._dense_prefix_plan is None and use_direct_fp8
        use_trtllm_call = False''')
for spaces,sl,lens in [(24,'qs:qe','grp.clamped_seq_lens[s:e]'),(16,'start:end','clamped_seq_lens')]:
    prefix=' '*spaces
    old=prefix+'o = sparse_mqa_prefill_triton(\n'
    assert s.count(old.lstrip(' '))>=1
    start=s.index('\n'+old)+1
    end=s.index('\n'+prefix+')',start)+len(prefix)+2
    assert 'q['+sl+']' in s[start:end] and 'topk_length='+lens in s[start:end]
    s=s[:start]+prefix+f'o = self._direct.attend(layer_idx,q[{sl}],slots,{lens},layer.scaling)'+s[end:]
# Physical slots have no valid native K/V backing. Fail before any fallback read.
s=between(s,'        if ws_plan is not None:\n','        else:\n            attn_k, attn_v = k_cache, v_cache',
          '            raise RuntimeError("Direct refused FP8 restore workspace")\n')
s=between(s,'            if self._dense_prefix_plan is not None:\n','            kv_packed = self._kv_pool.get_index_k_packed_buffer(layer_id)',
          '                raise RuntimeError("Direct refused dense prefix fallback")\n\n')
assert 'gather_dequant_fp8_kv_block128(' not in s and 'self._run_dense_prefix_extend(' not in s
assert 'sparse_mqa_prefill_triton(' not in s and 'fused_store_fp8_kv_block128(' not in s
finish(p,m);finish(p2,s)
if not args.diff: print('Verified pinned files and result syntax')
