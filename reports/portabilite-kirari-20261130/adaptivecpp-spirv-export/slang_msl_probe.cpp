// Compiler-only proof for the exact Slang pool, no Metal/Vulkan runtime created.
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <slang.h>
#include <slang-com-ptr.h>

using Slang::ComPtr;
void need(bool x,const char* why){if(!x)throw std::runtime_error(why);}
void ok(SlangResult s,const char* why){need(SLANG_SUCCEEDED(s),why);}
void diag(ISlangBlob* d){if(d&&d->getBufferSize())std::cerr.write(static_cast<const char*>(d->getBufferPointer()),static_cast<std::streamsize>(d->getBufferSize()));}
int main(int argc,char** argv) try {
  need(argc==3&&!std::filesystem::exists(argv[2]),"exact source and fresh MSL output");
  std::ifstream input(argv[1],std::ios::binary);need(bool(input),"source");
  const std::string source((std::istreambuf_iterator<char>(input)),std::istreambuf_iterator<char>());
  ComPtr<slang::IGlobalSession> global;ok(slang::createGlobalSession(global.writeRef()),"Slang global");
  slang::TargetDesc target{};target.format=SLANG_METAL;
  slang::SessionDesc desc{};desc.targets=&target;desc.targetCount=1;
  ComPtr<slang::ISession> session;ok(global->createSession(desc,session.writeRef()),"Slang session");
  ComPtr<ISlangBlob> diagnostics;
  ComPtr<slang::IModule> module(session->loadModuleFromSourceString("kirari_pool",argv[1],source.c_str(),diagnostics.writeRef()));
  diag(diagnostics);need(bool(module),"Slang module");
  ComPtr<slang::IEntryPoint> entry;ok(module->findEntryPointByName("main",entry.writeRef()),"entry main");
  std::array<slang::IComponentType*,2> parts{module.get(),entry.get()};ComPtr<slang::IComponentType> combined,linked;
  ok(session->createCompositeComponentType(parts.data(),parts.size(),combined.writeRef(),diagnostics.writeRef()),"composite");diag(diagnostics);
  ok(combined->link(linked.writeRef(),diagnostics.writeRef()),"link");diag(diagnostics);
  ComPtr<ISlangBlob> msl;const auto result=linked->getEntryPointCode(0,0,msl.writeRef(),diagnostics.writeRef());diag(diagnostics);ok(result,"MSL emit");
  need(msl&&msl->getBufferSize()>0,"MSL blob");
  std::ofstream out(argv[2],std::ios::binary);out.write(static_cast<const char*>(msl->getBufferPointer()),static_cast<std::streamsize>(msl->getBufferSize()));out.close();need(out.good(),"write");
  std::cout<<"CPU compiler-only MSL "<<msl->getBufferSize()<<" bytes\n";return 0;
} catch(const std::exception& e){std::cerr<<"REFUS "<<e.what()<<'\n';return 1;}
