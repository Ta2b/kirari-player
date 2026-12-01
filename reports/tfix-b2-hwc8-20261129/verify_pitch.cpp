// Contrat physique TensorRT 11.3, bloc2 Light. Aucun appel d'inférence.
#include <NvInfer.h>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tr=nvinfer1;
using Four=std::array<int64_t,4>;

struct Logger final:tr::ILogger {
  void log(Severity severity,const char* msg) noexcept override {
    if(severity<=Severity::kWARNING) std::fprintf(stderr,"TensorRT: %s\n",msg);
  }
};

void require(bool ok,const char* reason){ if(!ok) throw std::runtime_error(reason); }
bool equal(tr::Dims d,Four expected){
  return d.nbDims==4 && d.d[0]==expected[0] && d.d[1]==expected[1] &&
    d.d[2]==expected[2] && d.d[3]==expected[3];
}

void binding(const tr::ICudaEngine& e,const tr::IExecutionContext& c,const char* name,
             bool input,bool hwc8,Four shape){
  require(e.getTensorIOMode(name)==(input?tr::TensorIOMode::kINPUT:tr::TensorIOMode::kOUTPUT),"I/O mode");
  require(e.getTensorLocation(name)==tr::TensorLocation::kDEVICE && !e.isShapeInferenceIO(name),"I/O device");
  require(e.getTensorDataType(name)==tr::DataType::kHALF && equal(e.getTensorShape(name),shape) &&
          equal(c.getTensorShape(name),shape),"I/O FP16 static shape");
  require(e.getTensorFormat(name)==(hwc8?tr::TensorFormat::kHWC8:tr::TensorFormat::kLINEAR),"format");
  const auto vector_dim=e.getTensorVectorizedDim(name),components=e.getTensorComponentsPerElement(name);
  std::printf("%s vector_dim=%d components=%d\n",name,vector_dim,components);
  require(vector_dim==(hwc8?1:-1) && components==(hwc8?8:-1),"vectorisation");
  if(input) for(auto sel:{tr::OptProfileSelector::kMIN,tr::OptProfileSelector::kOPT,tr::OptProfileSelector::kMAX})
    require(equal(e.getProfileShape(name,0,sel),shape),"profile static");
  auto channels=shape[1],h=shape[2],w=shape[3],vectors=(channels+7)/8;
  Four strides=hwc8?Four{h*w*vectors,1,w*vectors,vectors}:Four{channels*h*w,h*w,w,1};
  const auto actual_strides=c.getTensorStrides(name);
  if(actual_strides.nbDims==4) std::printf("%s actual strides=(%ld,%ld,%ld,%ld)\n",name,
    long(actual_strides.d[0]),long(actual_strides.d[1]),long(actual_strides.d[2]),long(actual_strides.d[3]));
  require(equal(actual_strides,strides),"context tensor strides");
  std::printf("%s %s stride=(%ld,%ld,%ld,%ld) pitch=%ld\n",name,hwc8?"HWC8":"CHW",
    long(strides[0]),long(strides[1]),long(strides[2]),long(strides[3]),long(hwc8?8*vectors:0));
}

int main(int argc,char** argv){
  try{
    require(argc==3,"usage verify-pitch PLAN chw|hwc8");
    const std::string fmt=argv[2]; require(fmt=="chw"||fmt=="hwc8","invalid format");
    require(getInferLibVersion()==110300,"runtime not 11.3");
    std::ifstream f(argv[1],std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(f)),std::istreambuf_iterator<char>());
    require(!bytes.empty(),"empty plan");
    Logger logger; std::unique_ptr<tr::IRuntime> runtime{tr::createInferRuntime(logger)};
    require(bool(runtime),"runtime"); std::unique_ptr<tr::ICudaEngine> engine{runtime->deserializeCudaEngine(bytes.data(),bytes.size())};
    require(bool(engine)&&engine->getNbIOTensors()==2&&engine->getNbOptimizationProfiles()==1,"engine I/O profiles");
    std::unique_ptr<tr::IExecutionContext> context{engine->createExecutionContext()}; require(bool(context),"execution context");
    binding(*engine,*context,"/aligner/blocks.2/Concat_output_0",true,fmt=="hwc8",Four{6,26,270,480});
    binding(*engine,*context,"/aligner/blocks.2/out_conv/Conv_output_0",false,false,Four{6,11,68,120});
    return 0;
  }catch(const std::exception& e){ std::fprintf(stderr,"contract: %s\n",e.what());return 1; }
}
