// Private CPU driver for the exact fork's Vulkan passes. No changes to the vendor source;
// bypass only unrelated libtriton/Python frontend that fails on the installed LLVM SDK.
#include "Conversion/TritonToLinalg.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/AllocationOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVDialect.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#include "mlir/Dialect/SPIRV/Transforms/Passes.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Target/SPIRV/Serialization.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"
#include <chrono>
#include <string>
#include <system_error>

using namespace mlir;
namespace vk=mlir::triton::vulkan;

int main(int argc,char** argv){
  llvm::InitLLVM init(argc,argv);
  if(argc!=3){llvm::errs()<<"TTIR output.spv\n";return 2;}
  DialectRegistry registry;
  registry.insert<triton::TritonDialect, affine::AffineDialect, arith::ArithDialect, bufferization::BufferizationDialect,
      cf::ControlFlowDialect, func::FuncDialect, gpu::GPUDialect, linalg::LinalgDialect, math::MathDialect,
      memref::MemRefDialect, scf::SCFDialect, tensor::TensorDialect, spirv::SPIRVDialect>();
  bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(registry);
  arith::registerBufferizableOpInterfaceExternalModels(registry);linalg::registerBufferizableOpInterfaceExternalModels(registry);
  tensor::registerBufferizableOpInterfaceExternalModels(registry);scf::registerBufferizableOpInterfaceExternalModels(registry);
  memref::registerAllocationOpInterfaceExternalModels(registry);
  MLIRContext context(registry);context.loadAllAvailableDialects();
  auto mod=parseSourceFile<ModuleOp>(argv[1],&context);if(!mod)return 3;
  const auto start=std::chrono::steady_clock::now();
  auto stage=[&](const char* name,auto add){
    PassManager pm(&context);add(pm);if(failed(pm.run(*mod))){llvm::errs()<<"FAILED "<<name<<'\n';return false;}
    std::error_code ec;llvm::raw_fd_ostream file(std::string(argv[2])+"."+name+".mlir",ec);if(ec)return false;mod->print(file);return true;
  };
  // The actual fork's compiler.py make_ttir/make_linalg/make_memref/make_spirv sequence.
  if(!stage("ttir",[](PassManager& p){p.addPass(createInlinerPass());p.addPass(createCanonicalizerPass());
        p.addPass(triton::createTritonCombineOps());p.addPass(triton::createTritonReorderBroadcast());p.addPass(createCSEPass());
        p.addPass(createSymbolDCEPass());p.addPass(triton::createTritonLoopUnroll());}))return 13;
  if(!stage("linalg",[](PassManager& p){p.addPass(vk::createTritonToLinalgPass());}))return 4;
  if(!stage("memref",[](PassManager& p){bufferization::OneShotBufferizePassOptions o;o.bufferizeFunctionBoundaries=true;
        p.addPass(bufferization::createOneShotBufferizePass(o));p.addPass(vk::createConvertReductionToParallelPass());
        p.addPass(vk::createConvertMatmulToCooperativePass());p.addNestedPass<func::FuncOp>(createConvertLinalgToLoopsPass());
        p.addPass(createLowerAffinePass());p.addPass(createSCFToControlFlowPass());p.addPass(createCanonicalizerPass());p.addPass(createCSEPass());}))return 5;
  if(!stage("prep",[](PassManager& p){p.addPass(vk::createPrepareSPIRVPass());p.addPass(createSCFToControlFlowPass());p.addPass(createCanonicalizerPass());}))return 6;
  if(!stage("map",[](PassManager& p){p.addPass(createMapMemRefStorageClassPass());p.addPass(vk::createFixAllocaStorageClassPass());}))return 7;
  if(!stage("convert",[](PassManager& p){p.addPass(createConvertMemRefToSPIRVPass());p.addPass(createConvertArithToSPIRVPass());
        p.addPass(createConvertMathToSPIRVPass());p.addPass(createConvertControlFlowToSPIRVPass());p.addPass(createConvertFuncToSPIRVPass());p.addPass(createCanonicalizerPass());}))return 8;
  if(!stage("vulkanize",[](PassManager& p){p.addPass(vk::createVulkanizePass());}))return 9;
  spirv::ModuleOp spv;unsigned count=0;mod->walk([&](spirv::ModuleOp m){spv=m;++count;});if(count!=1)return 10;
  llvm::SmallVector<uint32_t,0> words;if(failed(spirv::serialize(spv,words)))return 11;
  std::error_code ec;llvm::raw_fd_ostream out(argv[2],ec);if(ec)return 12;out.write(reinterpret_cast<const char*>(words.data()),words.size()*4);
  llvm::outs()<<"PASS words="<<words.size()<<" compile_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<'\n';
}
