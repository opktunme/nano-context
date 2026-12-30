// Offline shader validation on deterministic inputs. No model traffic.
static void gpuTests(fs::path bin){
  Device d(bin);
  auto host=[&](L sz){return &d.alloc(sz,true);};
  auto ss=host(1048576*4);auto h=host(1040+2048*8);auto sel=host(8192);
  for(U n:{2049u,2187u,4096u,17011u,131072u,1000000u,1048576u}){
    auto score=(float*)ss->mapped;
    vector<U> ord(n);
    for(U j=0;j<n;j++){
      ord[j]=j;
      score[j]=n==2187?0.f:n==4096?float(int(j%15)-7):float(int((j*747796405u+2891336453u)^0xa17e581bu)%65537)*.001f;
    }
    std::partial_sort(ord.begin(),ord.begin()+2048,ord.end(),[&](U a,U b){
        return score[a]==score[b]?a<b:score[a]>score[b];});
    auto t=clockms();
    d.compute.wait(d.compute.submit([&](Cmd c){topk(d,c,whole(*ss),whole(*h),whole(*sel),n);}));
    auto elapsed=clockms()-t;
    auto ret=(U*)sel->mapped;
    vector<U> got(ret,ret+2048);ord.resize(2048);
    std::sort(got.begin(),got.end());std::sort(ord.begin(),ord.end());
    if(got!=ord){
       auto data=(U*)h->mapped;
       std::cout<<"threshold "<<data[0]<<" rank "<<data[1]<<" greater "<<data[2]<<" tie "<<data[3]<<std::endl;
       for(U i=0;i<2048;i++)if(got[i]!=ord[i]){std::cout<<"mismatch "<<i<<" "<<got[i]<<" "<<ord[i]<<std::endl;break;}
    }
    check(got==ord,"top-k validation");
    std::cout<<"selection_ok "<<n<<" ms "<<elapsed<<std::endl;
  }
  ctxCap=64;maskName="-";
  Sparse sp;sp.init(d);
  auto x=host(3072*4);auto keys=host(132*64);auto q=host(516*4);auto scores=host(64*4);
  sp.q=whole(*q);sp.scores=whole(*scores);
  auto ix=loadFile<float>("ix_x.bin");
  check(ix.size()==3072*17,"bad sample");
  for(U j=0;j<8;j++){
    Layer l;sp.layer(d,l);l.ixKeys=whole(*keys);
    for(U i=0;i<17;i++){
       memcpy(x->mapped,ix.data()+3072*i,3072*4);
       d.compute.wait(d.compute.submit([&](Cmd c){sp.ix(d,c,l,i,whole(*x),true);}));
    }
    auto dump=[&](string name,Buffer* b,U size){
       std::ofstream f("ix_gpu"+to_string(j)+"_"+name+".bin",std::ios::binary);
       check(bool(f.write((const char*)b->mapped,size)),"dump");
    };
    dump("q",q,516*4);dump("k",keys,17*132);dump("s",scores,17*4);
  }
  std::cout<<"index_output_ready"<<std::endl;
  auto qkv=host((4096+512)*4),kv=host(2112*512),sc=host(2112*16),pages=host(33*4);
  auto out=host(4096*4);auto addr=(U*)pages->mapped;
  for(U i=0;i<33;i++)addr[i]=i*32768+U(i%2==0);
  auto v=(float*)qkv->mapped;
  for(U j=0;j<4096;j++)v[j]=0;
  // Simple known values test both page formats, including the transition to the selected path.
  for(U k=0;k<=2048;k+=64){
    for(U p=k;p<std::min(k+64,2049u);p++)
       for(U j=0;j<512;j++)v[4096+j]=1.f;
    d.compute.wait(d.compute.submit([&](Cmd c){
       for(U i=k;i<std::min(k+64,2049u);i++)d.run(c,"XSTORE",{whole(*qkv),whole(*kv),whole(*sc),whole(*pages),whole(*sel),whole(*out)},{16,0,i},4);
    }));
  }
  auto ids=(U*)sel->mapped;for(U j=0;j<2048;j++)ids[j]=2048-j;
  for(U p:{0u,63u,64u,65u,2047u,2048u})for(U s:{0u,32u}){
    d.compute.wait(d.compute.submit([&](Cmd c){
       R o=whole(*out),aux=whole(*d.dummy);
       d.run(c,"XREAD",{whole(*qkv),whole(*kv),whole(*sc),whole(*pages),whole(*sel),s?sp.temp:o},{16,0,p,s},s?512:16);
       if(s)d.run(c,"XREDUCE",{sp.temp,aux,aux,aux,aux,o},{16,0,p,s},16);
    }));
    for(U i=0;i<4096;i++)check(std::abs(((float*)out->mapped)[i]-1.f)<1e-4,"KV read mismatch "+to_string(p));
  }
  std::cout<<"kv_ok 12"<<std::endl;
}