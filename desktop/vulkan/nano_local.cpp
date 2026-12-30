// Research driver. Requires the modified host runtime described in README.md.
#include "src/hybrid/runtime.hpp"
namespace lab{
#include "tests.hpp"
#include "run.hpp"
}
int main(int argc,char**argv){
 using namespace lab;
 try{
    auto bin=fs::absolute(argv[0]).parent_path();
    if(argc==2&&string(argv[1])=="test"){gpuTests(bin);return 0;}
    check(argc==7,"expected runtime cap mask|-|original targetMiB slotCap serve");
    ctxCap=U(std::stoul(argv[2]));maskName=argv[3];nativeShort=maskName=="original";
    targetMiB=U(std::stoul(argv[4]));pinSlots=U(std::stoul(argv[5]));
    check(string(argv[6])=="serve"&&targetMiB>=10240&&targetMiB<=14592&&pinSlots<=512,"bad limits");
    check(availableRAM()>=56*GiB,"insufficient free physical memory");
    Engine model(argv[1],bin);model.prepare();model.serve();return 0;
 }catch(std::exception&ex){std::cerr<<"failure "<<ex.what()<<std::endl;return 2;}
}