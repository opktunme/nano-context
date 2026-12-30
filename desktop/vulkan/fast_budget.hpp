// Diagnostic only. Holds physical Vulkan allocations for the projected
// resident cache of a long prompt. Computation uses stock short MTP attention.
vector<R> pressure;
void resizeBudget(U width,L total,const int (&nominal)[28]){
    check(width>=40 && width<=90 && widthLimit==4 && store.layers==28 && store.hs==512 &&
          fast==7 && !option("LAB_BANKS",0) && !store.panelGPU.buffer,"unexpected Pyrolab profile");
    auto resetPool=load_device<PFN_vkResetDescriptorPool>(rt.device,"vkResetDescriptorPool");
    VK_CHECK(resetPool(rt.device,Device::res.descriptor_pool,0));sets.clear();
    auto discard=[&](R& r){
       for(auto& b:buffers)if(b.handle && b.handle==r.buffer){
          check(!b.mapped && !r.offset,"invalid GPU buffer");
          vram-=b.allocation_size;destroy_buffer(rt,b);r={};return;
       }
       throw std::runtime_error("missing GPU buffer");
    };
    for(auto& r:pressure)discard(r);
    pressure.clear();
    L active=0;
    for(auto& l:blocks){
       if(l.moe){discard(l.gpu);l.picks={};}
       if(l.kind=='*')active+=l.state.range;
    }
    check(active==33554432 && total>=active,"short cache mismatch");
    const L need=total-active+28*(width*store.rec+1024);
    check(availableVRAM(rt)>need+320*MiB,"desktop VRAM is busy");
    // Same XTLLM marginal policy, using signed targets below 55 slots.
    // Listing adapted for publication. Pass the upstream nominal allocation array.
    U sizes[28]{},borrowed=0;
    for(U i=0;i<28;i++){
       int target=int(width)+nominal[i]-103;
       sizes[i]=U(std::max(40,target));
       borrowed+=U(int(sizes[i])-target);
    }
    while(borrowed){
       auto ptr=std::max_element(sizes,sizes+28);
       check(*ptr>40,"cannot fit verifier");--*ptr;--borrowed;
    }
    auto fill=load_device<PFN_vkCmdFillBuffer>(rt.device,"vkCmdFillBuffer");
    auto touch=[&](R r){
       compute.wait(compute.submit([&](Cmd c){
          fill(c,r.buffer,r.offset,r.range,0u);transferBarrier(c);
       }));
    };
    for(L left=total-active;left;){
       L size=std::min<L>(256*MiB,left);pressure.push_back(dev(size));touch(pressure.back());left-=size;
    }
    U slots=0;
    for(auto& l:blocks)if(l.moe){
       U size=sizes[l.expert];slots+=size;
       l.gpu=dev(size*store.rec+1024);
       l.picks={l.gpu.buffer,size*store.rec,256};
       bool weigh=l.v.weigh;float retention=l.v.retention;
       l.v=Cache(size);l.v.weigh=weigh;l.v.retention=retention;
       touch(l.gpu);
    }
    store.vs=width;
    check(slots==width*28,"expert slot mismatch");
    auto spare=availableVRAM(rt);
    std::cout<<"@allocation width="<<width<<" slots="<<slots<<" expert="<<slots*store.rec
     <<" draft="<<s.vs<<" allocated="<<vram<<" spare="<<spare<<" context="<<total<<" active="<<active<<std::endl;
    check(spare>320*MiB,"desktop VRAM is busy after allocation");
}
