// Vérification de la dérivation réellement appelée dans le patch (CPU seul).
#include "prepare/onnx_split.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
int main(int argc,char** argv){
    if(argc!=3 || std::filesystem::exists(argv[2]))return 2;
    const std::size_t n=std::filesystem::file_size(argv[1]);
    std::vector<std::byte> raw(n);std::ifstream input(argv[1],std::ios::binary);
    if(!input.read(reinterpret_cast<char*>(raw.data()),raw.size()))return 3;
    using namespace kirari::prepare;
    const SplitTensor from{.name="/conf_head/Concat_output_0",.dims={2,25,270,480}};
    const SplitTensor to{.name="/conf_head/net/net.2/Conv_output_0",.dims={2,1,270,480}};
    auto cut=extract_subgraph(raw,std::span(&from,1),std::span(&to,1),"conf_n2");
    if(!cut){std::cerr<<cut.error().detail<<'\n';return 4;}
    std::ofstream output(argv[2],std::ios::binary);
    output.write(reinterpret_cast<const char*>(cut->data()),cut->size());
    return output?0:5;
}
