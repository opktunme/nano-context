// Included inside lab, after Device and Layer. One chronological request per model.
static U ctxCap=0,targetMiB=0,pinSlots=0;
static string maskName;
static bool nativeShort=false;
template<typename T>static vector<T> loadFile(const string& p){
    auto size=fs::file_size(p);
    check(size>0&&size%sizeof(T)==0&&size<=64*MiB,"invalid file "+p);
    vector<T> a(size/sizeof(T));
    std::ifstream f(p,std::ios::binary);check(bool(f.read((char*)a.data(),size)),"short file "+p);return a;
}
static void put(Device& d,R r,const void *ptr,L size){
    check(size<=r.range&&size<=d.stage->size,"upload too big");
    std::memcpy(d.stage->mapped,ptr,size);
    d.compute.wait(d.compute.submit([&](Cmd c){
        VkBufferCopy cp{0,r.offset,size};vkfn::CmdCopyBuffer(c,d.stage->handle,r.buffer,1,&cp);
        d.transferBarrier(c);
    }));
}
static void topk(Device& d,Cmd c,R logits,R hist,R selected,U count){
    U blocks=(count+511)/512;
    auto run=[&](const char* name,U pass=0,U x=1){
        d.run(c,name,{logits,hist,selected},{count,pass,blocks},x);
    };
    run("RAD0");
    for(U j=0;j<4;j++){run("RADH",j,blocks);run("RADD",j);}
    run("COUNT",0,blocks);run("PREFIX");run("EMIT",0,blocks);
}
struct Sparse{
  U layers=0;
  R pages{},scratch{},q{},scores{},hist{},ids{},temp{};
  vector<U> map;
  L bytes=0,total=0,work=0;
  void init(Device&d){
    check(ctxCap&&ctxCap<=1048576&&ctxCap%64==0,"capacity must be page aligned, <= 1048576");
    if(nativeShort){check(ctxCap<=2048,"original XTLLM limited to 2048");return;}
    vector<unsigned char> tags(ctxCap/64,1);
    if(maskName!="-"){tags=loadFile<unsigned char>(maskName);check(tags.size()==ctxCap/64,"wrong number of page tags");}
    for(U tag:tags){
        check(tag<=1,"invalid KV precision");
        map.push_back(U(bytes)|tag);bytes+=64*(tag?512:320);
    }
    L start=d.vram;
    pages=d.dev(map.size()*4);put(d,pages,map.data(),pages.range);
    scratch=d.dev(4096*4);q=d.dev(516*4);scores=d.dev(ctxCap*4);
    hist=d.dev(1040+((ctxCap+511)/512)*8);
    ids=d.dev(2048*4);temp=d.dev(16*32*260*4);
    work=d.vram-start;
  }
  void layer(Device&d,Layer&l){
    if(nativeShort){l.state=d.dev(ctxCap*2048);++layers;return;}
    string file="ix_"+to_string(layers)+".bin";
    check(fs::file_size(file)==2445824,"unexpected trained indexer weights");
    l.ixWeights=d.dev(fs::file_size(file));
    std::ifstream in(file,std::ios::binary);d.upload(l.ixWeights,&in);
    L start=d.vram;
    l.state=d.dev(bytes);l.ixKeys=d.dev(L(ctxCap)*132);l.kvScales=d.dev(L(ctxCap)*16);
    total+=d.vram-start;
    ++layers;
  }
  void ix(Device&d,Cmd c,Layer&l,U p,R x,bool force=false){
    auto run=[&](const char* name,U nx,U ny=1){
        d.run(c,name,{x,l.ixWeights,scratch,q,l.ixKeys,scores},{3072,0,p},nx,ny);
    };
    run("IX_NORM",1);run("IX_PROJ",644);run("IX_QUANT",5);
    if(force||p>=2048){
       U g=(p+8)/8;run("IX_SCORE",std::min(32768u,g),(g+32767)/32768);
    }
  }
  void attention(Device&d,Cmd c,Layer&l,U p,R x,R qkv,R z){
    if(nativeShort){
        d.run(c,"CACHE",{qkv,l.state},{16,0,p},8);
        d.run(c,"ATTN",{qkv,l.state,z},{16,0,p},16);
        return;
    }
    ix(d,c,l,p,x);
    if(p>=2048)topk(d,c,scores,hist,ids,p+1);
    U splits=p<64?0:32;
    Push pc{16,0,p,splits};
    d.run(c,"XSTORE",{qkv,l.state,l.kvScales,pages,ids,z},pc,4);
    d.run(c,"XREAD",{qkv,l.state,l.kvScales,pages,ids,splits?temp:z},pc,16*std::max(1u,splits));
    R dummy=whole(*d.dummy);
    if(splits)d.run(c,"XREDUCE",{temp,dummy,dummy,dummy,dummy,z},pc,16);
  }
  L active(U n){
    if(nativeShort)return L(n)*2048*8;
    if(!n)return 0;
    U p=(n-1)/64;
    return 8*(L(map.at(p)&~1u)+64*((map.at(p)&1)?512:320)+L(p+1)*64*148);
  }
};