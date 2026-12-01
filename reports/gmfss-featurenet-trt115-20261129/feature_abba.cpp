// Banc de recherche : ni modification de noyau, ni choix d'un moteur produit.
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>
#include "gpu/cuda/backend/gmfss_pair_native_net.h"
#include "prepare/gmfss_pair_native.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace kn = kirari::gpu::cuda;
constexpr int h=576,w=960;
constexpr std::array<const char*,3> names{"feature0_1","source0_2","source0_3"};
constexpr std::array<int,3> channels{64,128,192};
constexpr std::size_t image_bytes=3ULL*4*h*w*2;
constexpr std::size_t bytes(int i){return std::size_t(channels[i])*(h>>i)*(w>>i)*2;}
void need(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct Device{void* p{};explicit Device(std::size_t n){ck(cudaMalloc(&p,n));}~Device(){cudaFree(p);}Device(const Device&)=delete;};
struct Stream{cudaStream_t s{};Stream(){ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));}~Stream(){cudaStreamDestroy(s);}};
struct Event{cudaEvent_t e{};Event(){ck(cudaEventCreate(&e));}~Event(){cudaEventDestroy(e);}};
struct Log:nvinfer1::ILogger{void log(Severity s,const char* m)noexcept override{if(s<=Severity::kWARNING)std::cerr<<m<<'\n';}};
std::vector<std::byte> read(const fs::path& p){
 std::ifstream f(p,std::ios::binary|std::ios::ate);need(bool(f),"fichier absent");auto n=f.tellg();need(n>0,"fichier vide");
 std::vector<std::byte> v(static_cast<std::size_t>(n));f.seekg(0);need(bool(f.read(reinterpret_cast<char*>(v.data()),n)),"lecture courte");return v;
}
void write(const fs::path& p,const std::vector<std::byte>& v){need(!fs::exists(p),"sortie existe");std::ofstream f(p,std::ios::binary);need(bool(f.write(reinterpret_cast<const char*>(v.data()),v.size())),"ecriture sortie");}
std::vector<std::byte> fetch(cudaStream_t s,const Device& d,std::size_t n){std::vector<std::byte> v(n);ck(cudaMemcpyAsync(v.data(),d.p,n,cudaMemcpyDeviceToHost,s));ck(cudaStreamSynchronize(s));return v;}

int run(int argc,char** argv){
 need(argc==5||argc==6,"PAIR.onnx PLAN.engine INPUT.f16 OUTDIR [--bench]");
 const bool bench=argc==6&&std::string(argv[5])=="--bench";need(argc==5||bench,"option invalide");
 const fs::path out=argv[4];need(fs::is_directory(out),"dossier sortie absent");
 auto pair=read(argv[1]);auto nets=kirari::prepare::gmfss_pair_nets(pair);need(bool(nets),"poids natifs refusés");
 auto input=read(argv[3]);need(input.size()==image_bytes,"entrée CHW statique refusée");
 Stream stream;std::string error;
 std::vector<kn::GmfssConvTuned> known;
 const auto tune_path=out/"native-choices.txt";
 if(bench){std::ifstream f(tune_path);need(bool(f),"tactiques de la qualification absentes");kn::GmfssConvTuned c;
   while(f>>c.layer>>c.sums>>c.kc>>c.ct>>c.rows>>c.ksplit>>c.bands>>c.ahead>>c.compact_encoder>>c.resident_residual)known.push_back(c);
   need(f.eof()&&!known.empty(),"tactiques de référence invalides");
 }
 // Même réglage CUDA de production, seule la précision explicitement attestée f16 est retenue.
 auto native=kn::GmfssPairNativeNet::create(*nets,h,w,stream.s,error,true,known);
 if(!native)throw std::runtime_error(error);
 const auto& choices=native->tuning().chosen;
 if(bench){need(known==choices,"le réglage natif a changé depuis la qualification");}
 else {need(!fs::exists(tune_path)&&!choices.empty(),"tactiques absentes ou fichier existant");std::ofstream f(tune_path);
   for(const auto& c:choices)f<<c.layer<<' '<<c.sums<<' '<<c.kc<<' '<<c.ct<<' '<<c.rows<<' '<<c.ksplit<<' '<<c.bands<<' '<<c.ahead<<' '<<c.compact_encoder<<' '<<c.resident_residual<<'\n';need(bool(f),"écriture tactiques");}
 using S=kn::RifeNativeSums;using P=kn::RifeNativePrecision;
 const std::array<P,2> precision{{{S::kF16,S::kF16},{S::kF16,S::kF16}}};
 native->use(precision);native->trim();
 std::cout<<"native_tuning,"<<native->tuning().layers<<','<<native->tuning().measured<<','<<native->tuning().rejected<<','<<native->workspace_bytes()<<','<<native->tuning().restored<<'\n';
 Log log;auto plan=read(argv[2]);std::unique_ptr<nvinfer1::IRuntime> rt(nvinfer1::createInferRuntime(log));need(bool(rt),"runtime");
 std::unique_ptr<nvinfer1::ICudaEngine> eng(rt->deserializeCudaEngine(plan.data(),plan.size()));need(bool(eng)&&eng->getNbIOTensors()==4,"moteur/I/O");
 std::unique_ptr<nvinfer1::IExecutionContext> ctx(eng->createExecutionContext());need(bool(ctx),"contexte");
 auto check=[&](const char* name,bool in,int c,int y,int x){
   need(eng->getTensorIOMode(name)==(in?nvinfer1::TensorIOMode::kINPUT:nvinfer1::TensorIOMode::kOUTPUT),"nom/mode binding");
   const auto d=eng->getTensorShape(name),s=ctx->getTensorStrides(name);
   need(d.nbDims==4&&d.d[0]==1&&d.d[1]==c&&d.d[2]==y&&d.d[3]==x&&s.nbDims==4&&s.d[3]==1&&s.d[2]==x&&s.d[1]==y*x&&s.d[0]==c*y*x,"forme/strides CHW");
   need(eng->getTensorDataType(name)==nvinfer1::DataType::kHALF&&eng->getTensorFormat(name)==nvinfer1::TensorFormat::kLINEAR&&eng->getTensorLocation(name)==nvinfer1::TensorLocation::kDEVICE,"format/type/location");
 };
 Device image(image_bytes);ck(cudaMemcpy(image.p,input.data(),image_bytes,cudaMemcpyHostToDevice));check("image",true,3,2*h,2*w);
 need(ctx->setTensorAddress("image",image.p),"adresse entrée");
 // Exactement les mêmes adresses des banques planaires pour les deux bras, sans copie supplémentaire.
 std::array<std::unique_ptr<Device>,3> storage;kn::GmfssPairFeatures dst;
 for(int i=0;i<3;++i){storage[i]=std::make_unique<Device>(bytes(i));dst.levels[i]=storage[i]->p;check(names[i],false,channels[i],h>>i,w>>i);need(ctx->setTensorAddress(names[i],storage[i]->p),"adresse sortie");}
 auto call=[&](bool trt){if(trt)need(ctx->enqueueV3(stream.s),"TRT enqueue");else ck(native->features(stream.s,image.p,dst));};
 auto snapshot=[&](bool trt){
   for(int i=0;i<3;++i)ck(cudaMemsetAsync(storage[i]->p,0xff,bytes(i),stream.s));
   call(trt);
   for(int i=0;i<3;++i){auto data=fetch(stream.s,*storage[i],bytes(i));
     const auto p=out/(trt?"trt":"native")/(std::string(names[i])+".f16");
     if(bench)need(data==read(p),"sortie différente depuis la qualification");else write(p,data);
   }
 };
 if(!bench){need(fs::create_directory(out/"trt")&&fs::create_directory(out/"native"),"sorties existent");snapshot(true);snapshot(false);return 0;}
 snapshot(true);snapshot(false);
 // Cette branche ne doit être appelée qu'après compare (oracle externe) vert sur CE payload.
 // CUDA Graph identique sur le même flux et les mêmes adresses (allocation exclue).
 struct Captured{cudaGraph_t graph{};cudaGraphExec_t exec{};~Captured(){if(exec)cudaGraphExecDestroy(exec);if(graph)cudaGraphDestroy(graph);}};
 std::array<Captured,2> captured{};
 for(int arm=0;arm<2;++arm){call(arm==0);ck(cudaStreamSynchronize(stream.s));ck(cudaStreamBeginCapture(stream.s,cudaStreamCaptureModeThreadLocal));call(arm==0);ck(cudaStreamEndCapture(stream.s,&captured[arm].graph));ck(cudaGraphInstantiate(&captured[arm].exec,captured[arm].graph,0));}
 Event begin,end;
 for(int block=0;block<8;++block){const int arm=std::array<int,8>{0,1,1,0,1,0,0,1}[block];
   for(int j=0;j<8;++j)ck(cudaGraphLaunch(captured[arm].exec,stream.s));ck(cudaStreamSynchronize(stream.s));
   for(int j=0;j<32;++j){ck(cudaEventRecord(begin.e,stream.s));ck(cudaGraphLaunch(captured[arm].exec,stream.s));ck(cudaEventRecord(end.e,stream.s));ck(cudaEventSynchronize(end.e));float ms{};ck(cudaEventElapsedTime(&ms,begin.e,end.e));std::cout<<"sample,"<<block<<','<<(arm==0?"TRT":"native")<<','<<j<<','<<ms<<'\n';}
 }
 snapshot(true);snapshot(false);return 0;
}
int main(int argc,char** argv){try{return run(argc,argv);}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}}
