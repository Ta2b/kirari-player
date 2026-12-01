#include <cuda_runtime.h>
#include "cpu-v1/pool.cu"
#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

void ck(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
void need(bool x,const char* why){if(!x)throw std::runtime_error(why);}
std::vector<unsigned char> read_file(const char* p){std::ifstream f(p,std::ios::binary|std::ios::ate);need(bool(f),"input missing");
  const auto n=f.tellg();need(n>0,"empty input");std::vector<unsigned char> v(static_cast<std::size_t>(n));f.seekg(0);f.read(reinterpret_cast<char*>(v.data()),n);need(bool(f),"short read");return v;}

int main(int argc,char** argv) try {
  need(argc==7&&std::string(argv[1])=="--authorized-owner","cuda-pool --authorized-owner X ORACLE W H 0");
  need(std::string(argv[6])=="0","CUDA oracle qualification only");
  const int w=std::stoi(argv[4]),h=std::stoi(argv[5]);need((w==31&&h==17)||(w==960&&h==540),"fixed shapes");
  const auto input=read_file(argv[2]),oracle=read_file(argv[3]);const auto count=std::size_t(3)*w*h;
  need(input.size()==8*count&&oracle.size()==2*count,"bytes");
  constexpr std::array<unsigned char,16> expected{0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
  int n=0,id=-1;ck(cudaGetDeviceCount(&n));for(int i=0;i<n;++i){cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,i));
    if(std::memcmp(p.uuid.bytes,expected.data(),16)==0&&std::string(p.name)=="NVIDIA GeForce RTX 4070 Ti")id=i;}
  need(id>=0,"exact RTX UUID");ck(cudaSetDevice(id));
  __half *x=nullptr,*y=nullptr;ck(cudaMalloc(&x,input.size()));ck(cudaMalloc(&y,oracle.size()));
  ck(cudaMemcpy(x,input.data(),input.size(),cudaMemcpyHostToDevice));std::vector<unsigned char> actual(oracle.size());
  for(int replay=0;replay<2;++replay){ck(cudaMemset(y,0x7e,oracle.size()));
    pool_kernel<<<dim3((w+15)/16,(h+15)/16),dim3(16,16)>>>(x,y,h,w);ck(cudaGetLastError());ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(actual.data(),y,actual.size(),cudaMemcpyDeviceToHost));need(actual==oracle,"CUDA pool differs from CPU oracle");}
  ck(cudaFree(y));ck(cudaFree(x));std::cout<<"PASS quality "<<count<<" codes exact x2, UUID RTX\n";return 0;
} catch(const std::exception& e){std::cerr<<"REFUS "<<e.what()<<'\n';return 1;}
