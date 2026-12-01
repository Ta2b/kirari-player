// Tests CPU de l'ancien et du nouveau format de clés d'artefact.
#include "gpu/cuda/backend/fused_keys.h"
#include <cstdlib>
#include <iostream>
int main(){
  using namespace kirari::gpu::cuda;
  const std::string original="tfix-fused:window:540x960:1:b0,b1,b2,n6";
  auto k=tfix_fused_artifact_key_parse(original);
  if(!k||k->engines.size()!=4||tfix_fused_artifact_key(*k)!=original)return 1;
  k->engines.push_back("n2");
  auto changed=tfix_fused_artifact_key(*k);
  auto parsed=tfix_fused_artifact_key_parse(changed);
  if(changed!=original+":n2:n2"||!parsed||parsed->engines.size()!=5||parsed->engines[4]!="n2")return 2;
  for(const auto* bad:{"tfix-fused:window:540x960:0:b0,b1,b2,n6:n2:n2",
      "tfix-fused:window:542x960:1:b0,b1,b2,n6:n2:n2","tfix-fused:window:540x960:1:b0,b1,b2,n6:n2:../n2",
      "tfix-fused:window:540x960:1:b0,b1,b2,n6:n2:n6","tfix-fused:encoder:540x960:1:enc:n2:n2",
      "tfix-fused:window:540x960:1:b0,b1,b2,n6:other:n2"}){
    if(tfix_fused_artifact_key_parse(bad))return 3;
  }
  std::cout<<"PASS ancien/new roundtrip, 6 refus structure/shape/alias\n";
}
