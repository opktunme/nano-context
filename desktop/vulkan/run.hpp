// Experimental long-context runtime. Inputs are pretokenized by prompts.py.
// Speculative decoding is off for all arms. One real forward pass per step.
struct Engine: M5{
 using M5::M5;
 U pos=0,last=0;
 vector<U> prefix;
 vector<unsigned char> memory;
 vector<U> anchor;
 U saved=0;
 U full=0;
 L timer=0;
 void prepare(){
    check(H==16&&D==3072&&fast==7&&store.layers==28&&store.hs==512,"requires the mapped Nano path");
    full=store.vs;
    // Touch every physical cache and expert page before timing, including slack.
    // This is allocation pressure, not an inference pass over synthetic history.
    auto fill=load_device<PFN_vkCmdFillBuffer>(rt.device,"vkCmdFillBuffer");
    for(auto&l:blocks)if(l.moe||l.kind=='*'){
       compute.wait(compute.submit([&](Cmd c){
          auto zero=[&](R r){if(r.buffer)fill(c,r.buffer,r.offset,r.range,0u);};
          if(l.moe)zero(l.gpu);
          if(l.kind=='*'){zero(l.ixKeys);zero(l.kvScales);zero(l.state);}
          transferBarrier(c);
       }));
    }
    L state=0;for(auto&l:blocks)if(l.kind=='M')state+=l.state.range+l.conv.range;
    const L free=availableVRAM(rt);
    std::cout<<"@config capacity="<<ctxCap<<" slots="<<full<<" allocated="<<vram<<" avail="<<free
      <<" budget="<<budget<<" host="<<host<<" expert_bytes="<<L(full)*store.rec*28
      <<" kv="<<sparse.bytes*8<<" kv_and_index="<<sparse.total<<" scratch="<<sparse.work<<" recurrent="<<state
      <<" reserved_slots="<<L(full)*28<<" rec="<<store.rec<<" device="<<rt.properties.deviceID<<std::endl;
    reset();scold(full);
    check(free>320*MiB,"device is too busy to measure");
 }
 void scold(U width){
    if(!width)width=full;
    check(width>=10&&width<=full,"invalid number of slots");
    for(auto& l:blocks)if(l.moe){
       l.v.owner.resize(width);
       upload(l.tags);
    }
    store.epoch=0;store.vs=width;
 }
 void saveRecurrent(bool writing){
    size_t size=0;for(auto&l:blocks)if(l.kind=='M')size+=l.state.range+l.conv.range;
    check(size<=stage->size,"recurrent snapshot too large");
    if(!writing){check(memory.size()==size,"no recurrent checkpoint");memcpy(stage->mapped,memory.data(),size);}
    compute.wait(compute.submit([&](Cmd c){
       VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
       b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT|VK_ACCESS_MEMORY_READ_BIT;
       b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
       auto fence=[&](){vkfn::CmdPipelineBarrier(c,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,0,1,&b,0,nullptr,0,nullptr);};
       fence();L at=0;
       for(auto&l:blocks)if(l.kind=='M')for(auto r:{l.state,l.conv}){
          VkBufferCopy f{r.offset,at,r.range},bck{at,r.offset,r.range};
          if(writing)vkfn::CmdCopyBuffer(c,r.buffer,stage->handle,1,&f);
          else vkfn::CmdCopyBuffer(c,stage->handle,r.buffer,1,&bck);
          at+=r.range;
       }
       fence();
    }));
    if(writing){memory.resize(size);memcpy(memory.data(),stage->mapped,size);anchor=prefix;saved=last;}
    else {pos=U(anchor.size());prefix=anchor;last=saved;}
 }
 void rewindAll(){reset();pos=last=0;prefix.clear();memory.clear();anchor.clear();scold(full);}
 U next(U token,Stats&st,bool get){
    check(pos<ctxCap&&token<V,"input outside model capacity");
    auto res=step(token,pos,st,get);prefix.push_back(token);pos++;
    if((pos%256)==0 && fs::exists("STOP"))throw std::runtime_error("stopped by STOP file");
    last=res;return res;
 }
 void meter(const char* phase,const Stats&st,double t,U token){
    double dt=(clockms()-t)/1000;
    check(st.all==L(st.count)*28*10 && st.hits<=st.all,"route count mismatch");
    std::cout<<"@"<<phase<<" pos="<<pos<<" count="<<st.count<<" seconds="<<std::setprecision(6)<<dt
       <<" tps="<<(st.count/std::max(0.000001,dt))<<" next="<<token<<" slots="<<store.vs
       <<" hit="<<100.*st.hits/std::max<L>(1,st.all)<<" moves="<<(st.all-st.hits)<<" h2d="<<st.bytes
       <<" cache="<<sparse.active(pos)<<" free="<<availableVRAM(rt)<<std::endl;
 }
 void ingest(const vector<U>& data,U end){
    check(end>pos&&end<=data.size()&&end<=ctxCap&&prefix.size()==pos&&
       std::equal(prefix.begin(),prefix.end(),data.begin()),"divergent or empty prefix");
    Stats st;auto start=clockms();
    for(;pos<end;){
       next(data[pos],st,pos+1==end);
       if(st.count%1024==0 || st.count==32 || st.count==256){
         meter("progress",st,start,last);
         check(availableRAM()>2*GiB,"low system RAM");
       }
    }
    meter("prefill",st,start,last);
 }
 void generate(U count){
    check(pos&&last<V&&count&&pos+count<=ctxCap,"generation range");
    vector<U> ys{last};Stats st;double start=clockms();
    while(ys.size()<count&&ys.back()!=eos())ys.push_back(next(ys.back(),st,true));
    meter("generate",st,start,last);
    std::cout<<"@tokens";for(U id:ys)std::cout<<" "<<id;std::cout<<std::endl;
 }
 void force(const vector<U>& tokens){
    check(pos+tokens.size()<=ctxCap,"force exceeds capacity");
    Stats st;double start=clockms();L digest=1,route=1;
    for(auto id:tokens){
       digest=digest*1000003+next(id,st,true);
       for(auto&l:blocks)if(l.moe){
          auto p=(U*)l.counter->mapped;
          for(U j=1;j<=10;j++)route=route*1000003+p[j];
       }
    }
    meter("fixed",st,start,last);
    std::cout<<"@trace predicted="<<digest<<" routes="<<route<<std::endl;
 }
 #include "resize.hpp"
 void serve(){
    std::cout<<"@ready"<<std::endl;
    string line;
    while(std::getline(std::cin,line)){
       std::istringstream in(line);string op,file;U n=0;
       in>>op;
       if(op=="prefix"){check(bool(in>>file>>n),"prefix file end");ingest(loadFile<U>(file),n);}
       else if(op=="resize"){U width;check(bool(in>>n>>file>>width),"resize cap mask width");resize(n,file,width);}
       else if(op=="save")saveRecurrent(true);
       else if(op=="restore")saveRecurrent(false);
       else if(op=="reset")rewindAll();
       else if(op=="cache"){check(bool(in>>n),"cache slots");scold(n);}
       else if(op=="generate"){check(bool(in>>n),"generate count");generate(n);}
       else if(op=="fixed"){check(bool(in>>file),"fixed file");force(loadFile<U>(file));}
       else if(op=="exit")break;
       else throw std::runtime_error("unknown operation");
       std::cout<<"@done"<<std::endl;
    }
 }
};