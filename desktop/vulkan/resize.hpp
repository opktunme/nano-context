// Model and host weights remain intact. Context and expert pools are rebuilt
// only at request boundaries. This permits a physical VRAM comparison.
void discard(R &r) {
   if(!r.buffer)return;
   for(auto& b:buffers)if(b.handle==r.buffer){
      check(!b.mapped&&r.offset==0,"invalid device allocation ownership");
      vram-=b.allocation_size;destroy_buffer(rt,b);r={};return;
   }
   throw std::runtime_error("missing owner");
}
void resize(U cap,string mask,U requested){
    check(cap&&cap%64==0&&cap<=1048576,"resize cap");
    check(!nativeShort&&mask!="original","use a separate original instance");
    auto resetPool=load_device<PFN_vkResetDescriptorPool>(rt.device,"vkResetDescriptorPool");
    VK_CHECK(resetPool(rt.device,res.descriptor_pool,0));sets.clear();
    for(auto &l:blocks){
       if(l.kind=='*'){discard(l.state);discard(l.kvScales);discard(l.ixKeys);discard(l.ixWeights);}
       if(l.moe){discard(l.gpu);l.picks={};}
    }
    for(auto r:{&sparse.pages,&sparse.scratch,&sparse.q,&sparse.scores,&sparse.hist,&sparse.ids,&sparse.temp})discard(*r);
    ctxCap=cap;maskName=mask;pinSlots=requested;sparse=Sparse{};
    sparse.init(*this);
    for(auto &l:blocks)if(l.kind=='*')sparse.layer(*this,l);
    check(budget>vram+512*MiB+11*28*store.rec,"insufficient VRAM");
    U width=U((budget-vram-512*MiB)/(28*store.rec))-1;
    if(requested){
       check(requested<=width&&requested>=10,"fixed slots beyond limit");
       width=requested;
    }
    check(width>=10&&width<512,"bad cache width");
    for(auto&l:blocks)if(l.moe){
       l.gpu=dev(L(width)*store.rec+4*256);
       l.picks={l.gpu.buffer,L(width)*store.rec,256};
       l.v=Cache(width);
    }
    store.vs=width;
    prefix.clear();memory.clear();anchor.clear();pos=last=0;
    prepare();
}
