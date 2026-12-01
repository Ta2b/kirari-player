// Probe isolé : chemins FP16 de la fenêtre RC11, seule la taille de lot de la tête change.
#include "gpu/cuda/backend/tfix_fused_kernels.h"
#include <NvInferRuntime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace trt = nvinfer1;
namespace k = kirari::kernels;
namespace c = kirari::gpu::cuda;
constexpr int H = 540, W = 960;
constexpr size_t net = 3ULL * H * W, full = net * 4, plane = H * W / 4;
constexpr size_t cin = 6 * 25 * plane, cout = 6 * plane;
constexpr auto lay = k::tfix_layout(H, W, true, false);
constexpr auto packed = k::tfix_packed(H,W,true);
static_assert(cin / 3 * 2 % 256 == 0 && cout / 3 * 2 % 256 == 0);
using Words = std::vector<uint16_t>;

void require(bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }
void ck(cudaError_t e) { require(e == cudaSuccess, cudaGetErrorString(e)); }
template<class T> std::vector<T> read(const fs::path& path) {
    auto bytes = fs::file_size(path);
    require(bytes % sizeof(T) == 0, "taille invalide: " + path.string());
    std::vector<T> v(bytes / sizeof(T));
    std::ifstream f(path, std::ios::binary);
    require(bool(f.read(reinterpret_cast<char*>(v.data()), bytes)), "lecture: " + path.string());
    return v;
}
void write(const fs::path& path, const Words& v) {
    std::ofstream f(path, std::ios::binary);
    require(bool(f.write(reinterpret_cast<const char*>(v.data()), v.size()*2)), "écriture: " + path.string());
}
struct Device {
    void* p{};
    explicit Device(size_t bytes) { ck(cudaMalloc(&p, std::max(size_t{256}, bytes))); }
    ~Device() { if (p) cudaFree(p); }
    Device(const Device&) = delete;
    void* at(size_t words) { return static_cast<uint16_t*>(p)+words; }
};
struct Stream {
    cudaStream_t s{};
    Stream() { ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(s); }
    Stream(const Stream&) = delete;
};
struct Log : trt::ILogger {
    void log(Severity sev,const char* msg) noexcept override { if (sev<=Severity::kWARNING) std::cerr << msg << '\n'; }
};
using Dims = std::array<int64_t,4>;
struct Engine {
    std::unique_ptr<trt::ICudaEngine> engine;
    std::string input, output;
    Engine(trt::IRuntime& rt, const fs::path& path, Dims in, Dims out) {
        auto blob = read<char>(path);
        engine.reset(rt.deserializeCudaEngine(blob.data(), blob.size()));
        require(bool(engine), "désérialisation: " + path.string());
        require(engine->getNbIOTensors()==2, "deux I/O requis");
        for (int i=0;i<2;++i) {
            const char* n=engine->getIOTensorName(i);
            const auto mode=engine->getTensorIOMode(n);
            const bool is_in=mode==trt::TensorIOMode::kINPUT;
            require(is_in || mode==trt::TensorIOMode::kOUTPUT, "direction I/O");
            auto& dst=is_in?input:output;
            require(dst.empty(), "I/O dupliqué"); dst=n;
            require(engine->getTensorDataType(n)==trt::DataType::kHALF &&
                    engine->getTensorFormat(n)==trt::TensorFormat::kLINEAR &&
                    engine->getTensorVectorizedDim(n)==-1 &&
                    engine->getTensorLocation(n)==trt::TensorLocation::kDEVICE, "FP16 NCHW linéaire device");
            auto dims=engine->getTensorShape(n); auto expected=is_in?in:out;
            require(dims.nbDims==4 && std::equal(expected.begin(),expected.end(),dims.d), "forme: "+dst);
        }
        require(!input.empty()&&!output.empty(), "I/O manquante");
    }
    size_t bytes() const { return static_cast<size_t>(engine->getDeviceMemorySizeV2()); }
};
struct Context {
    Engine& e;
    std::unique_ptr<trt::IExecutionContext> ctx;
    std::vector<std::unique_ptr<Stream>> aux;
    std::vector<cudaStream_t> aux_ids;
    Context(Engine& eng,Device& work,size_t bytes):e(eng),ctx(eng.engine->createExecutionContext(trt::ExecutionContextAllocationStrategy::kUSER_MANAGED)) {
        require(bool(ctx), "contexte"); ctx->setDeviceMemoryV2(work.p,bytes);
        for(auto name:{e.input,e.output}) {
            auto shape=ctx->getTensorShape(name.c_str()),stride=ctx->getTensorStrides(name.c_str());
            int64_t s=1; require(stride.nbDims==4,"rang stride");
            for(int i=3;i>=0;--i){require(stride.d[i]==s,"stride non contigu: "+name);s*=shape.d[i];}
        }
        for(int i=0;i<eng.engine->getNbAuxStreams();++i){aux.push_back(std::make_unique<Stream>());aux_ids.push_back(aux.back()->s);}
    }
    ~Context(){ctx.reset();}
    void bind(void* in,void* out) {
        require(reinterpret_cast<uintptr_t>(in)%256==0&&reinterpret_cast<uintptr_t>(out)%256==0,"alignement 256 octets");
        require(ctx->setTensorAddress(e.input.c_str(),in)&&ctx->setTensorAddress(e.output.c_str(),out),"bindings");
    }
    void run(cudaStream_t stream) {
        if (!aux_ids.empty()) ctx->setAuxStreams(aux_ids.data(),static_cast<int>(aux_ids.size()));
        require(ctx->enqueueV3(stream),"enqueueV3");
    }
    void inspect(const fs::path& path) {
        std::unique_ptr<trt::IEngineInspector> insp(e.engine->createEngineInspector());
        require(bool(insp)&&insp->setExecutionContext(ctx.get()),"engine inspector");
        auto info=insp->getEngineInformation(trt::LayerInformationFormat::kJSON);
        require(info&&*info,"inspector vide"); std::ofstream f(path); f<<info; require(bool(f),"inspector écriture");
    }
};
struct Graph {
    cudaGraph_t graph{}; cudaGraphExec_t exec{};
    ~Graph(){if(exec)cudaGraphExecDestroy(exec);if(graph)cudaGraphDestroy(graph);}
    template<class F> void capture(cudaStream_t s,F&& f){
        ck(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal)); f(); ck(cudaStreamEndCapture(s,&graph));
        ck(cudaGraphInstantiate(&exec,graph,0));
    }
    void run(cudaStream_t s){ck(cudaGraphLaunch(exec,s));}
};
struct Frame { Device rgb{full*2}, data{packed.elements*2}; };
struct Window {
    std::array<Frame,7> frames;
    Window(const fs::path& path,Context& enc,cudaStream_t s){
        auto pixels=read<uint16_t>(path); require(pixels.size()==7*full,"taille RGB fenêtre");
        for(size_t i=0;i<7;++i){
            auto& f=frames[i]; ck(cudaMemcpyAsync(f.rgb.p,pixels.data()+i*full,full*2,cudaMemcpyHostToDevice,s));
            ck(cudaMemsetAsync(f.data.p,0,packed.elements*2,s));
            ck(c::launch_tfix_pool(f.rgb.p,f.data.p,H,W,s));
            enc.bind(f.data.at(packed.image),f.data.at(packed.traits)); enc.run(s);
            ck(c::launch_tfix_pyramid(f.rgb.p,f.data.p,H,W,true,s));
            // L'adresse du contexte encodeur ne change qu'après consommation de la précédente.
            ck(cudaStreamSynchronize(s));
        }
    }
    c::TfixTable table(void* out){
        c::TfixTable t{}; t.out=out;
        for(size_t i=0;i<7;++i){t.rgb[i]=frames[i].rgb.p;t.packed[i]=frames[i].data.p;}return t;
    }
};
struct Arm {
    c::TfixShape shape;
    std::vector<std::unique_ptr<Context>> blocks, heads;
    Arm(std::array<Engine*,3> eng,Engine& head,int calls,Device& zone,Device& work,size_t bytes):shape(c::tfix_shape(H,W,true,zone.p,false)){
        for(size_t i=0;i<3;++i){blocks.push_back(std::make_unique<Context>(*eng[i],work,bytes));blocks.back()->bind(zone.at(lay.x[i]),zone.at(lay.y[i]));}
        for(int i=0;i<calls;++i){heads.push_back(std::make_unique<Context>(head,work,bytes));
            heads.back()->bind(zone.at(lay.conf_in+i*cin/calls),zone.at(lay.conf_out+i*cout/calls));}
    }
    void run(cudaStream_t s){
        ck(c::launch_tfix_first(shape,s)); blocks[0]->run(s);
        for(int i=1;i<3;++i){ck(c::launch_tfix_glue(shape,i,s));blocks[i]->run(s);}
        ck(c::launch_tfix_conf(shape,s)); for(auto& p:heads)p->run(s);
        ck(c::launch_tfix_blend(shape,s));
    }
};
Words pull(void* p,size_t n){Words w(n);ck(cudaMemcpy(w.data(),p,n*2,cudaMemcpyDeviceToHost));return w;}
std::vector<uint64_t> fingerprints(Window& w){
    std::vector<uint64_t> result;
    for(auto& frame:w.frames) for(auto [ptr,n]:std::array<std::pair<void*,size_t>,2>{{{frame.rgb.p,full},{frame.data.p,packed.elements}}}){
        uint64_t hash=14695981039346656037ULL;
        for(auto value:pull(ptr,n)){hash^=value;hash*=1099511628211ULL;}result.push_back(hash);
    }
    return result;
}
bool finite(const Words& w){return std::none_of(w.begin(),w.end(),[](auto i){return (i&0x7c00)==0x7c00;});}
struct Result {Words conf_in,conf_out,net_out,output;};
Result collect(Device& zone,Device& output){
    Result r{pull(zone.at(lay.conf_in),cin),pull(zone.at(lay.conf_out),cout),pull(zone.at(lay.net_out),net),pull(output.p,full)};
    require(finite(r.conf_in)&&finite(r.conf_out)&&finite(r.net_out)&&finite(r.output),"sortie non finie");return r;
}
void identical(const Result& a,const Result& b,const std::string& label,bool required=true){
    auto compare=[&](auto& x,auto& y,const char* field){size_t diff=0; for(size_t i=0;i<x.size();++i)diff+=x[i]!=y[i];
        std::cout<<label<<' '<<field<<" words="<<x.size()<<" diff="<<diff<<std::endl;require(!required||diff==0,"écart FP16: "+label+" "+field);};
    compare(a.conf_in,b.conf_in,"conf_in");compare(a.conf_out,b.conf_out,"conf_out");compare(a.net_out,b.net_out,"net");compare(a.output,b.output,"rgb");
}
void select(Window& w,Device& zone,Device& out,Device& untouched,cudaStream_t s){
    auto t=w.table(out.p);ck(cudaMemsetAsync(out.p,0xff,full*2,s));ck(cudaMemsetAsync(untouched.p,0xa5,full*2,s));
    ck(cudaMemsetAsync(zone.p,0xff,lay.bytes(),s));
    ck(cudaMemcpyAsync(zone.at(lay.table),&t,sizeof(t),cudaMemcpyHostToDevice,s));ck(cudaStreamSynchronize(s));
}
void guard(Device& d){auto v=pull(d.p,full);require(std::all_of(v.begin(),v.end(),[](auto k){return k==0xa5a5;}),"slot inactif écrasé");}
void save(const fs::path& out,const std::string& prefix,const Result& r){
    write(out/(prefix+".conf.f16"),r.conf_out);write(out/(prefix+".net.f16"),r.net_out);write(out/(prefix+".output.f16"),r.output);
}
void independent_ref(const Words& got,const fs::path& ref_path){
    auto ref=read<float>(ref_path);require(got.size()==ref.size(),"taille oracle CPU");
    double sum=0;for(size_t i=0;i<got.size();++i){require(std::isfinite(ref[i]),"oracle non fini");
        __half_raw raw{};raw.x=got[i];double diff=static_cast<double>(__half2float(__half(raw)))-ref[i];sum+=diff*diff;}
    double psnr=-10*std::log10(std::max(sum/got.size(),1e-300));
    std::cout<<"oracle "<<ref_path.filename()<<" psnr_db="<<psnr<<std::endl;require(psnr>=52,"oracle CPU <52 dB");
}
struct Event {
    cudaEvent_t event{}; Event(){ck(cudaEventCreate(&event));}~Event(){cudaEventDestroy(event);}
};
long long wall_ms(){return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();}
void timing(Graph& a,Graph& b,cudaStream_t s,const fs::path& out){
    std::array<Graph*,2> arms{&a,&b};constexpr int samples=60;
    std::ofstream f(out/"timing.csv"); f<<"pass,run,arm,sample,gpu_ms,wall_ms\n";
    Event start,end;
    for(int pass=0;pass<2;++pass){
        // État chaud identique aux deux contextes avant chaque passage ; ordre inversé.
        for(int j=0;j<8;++j){arms[pass]->run(s);arms[1-pass]->run(s);}ck(cudaStreamSynchronize(s));
        const std::array<int,4> order{pass,1-pass,1-pass,pass};
        for(size_t run=0;run<order.size();++run){int arm=order[run];
            for(int j=0;j<4;++j){arms[arm]->run(s);}ck(cudaStreamSynchronize(s));
            std::cout<<"timing start pass="<<pass<<" run="<<run<<" arm="<<arm<<" wall_ms="<<wall_ms()<<std::endl;
            for(int i=0;i<samples;++i){
                ck(cudaEventRecord(start.event,s));arms[arm]->run(s);ck(cudaEventRecord(end.event,s));ck(cudaEventSynchronize(end.event));
                float ms{};ck(cudaEventElapsedTime(&ms,start.event,end.event));require(ms>0&&std::isfinite(ms),"temps GPU invalide");
                f<<pass<<','<<run<<','<<(arm?"N2":"N6")<<','<<i<<','<<ms<<','<<wall_ms()<<'\n';
            }
            f.flush();require(bool(f),"écriture chrono");
            std::cout<<"timing end pass="<<pass<<" run="<<run<<" wall_ms="<<wall_ms()<<std::endl;
        }
    }
}
int main(int argc,char** argv) try {
    if(argc==2&&std::string(argv[1])=="--layout"){
        std::cout<<"layout_bytes="<<lay.bytes()<<" packed_bytes="<<packed.elements*2<<" pair_in_bytes="<<cin/3*2<<" pair_out_bytes="<<cout/3*2<<'\n';return 0;
    }
    const bool measure=argc==10&&std::string(argv[9])=="--desktop-diagnostic";
    const bool stock_quality=argc==10&&std::string(argv[9])=="--stock-quality";
    require(argc==9||measure||stock_quality,"usage: window ENCODE B0 B1 B2 N6 N2 FIXTURES OUT [--desktop-diagnostic|--stock-quality] (ou --layout CPU)");
    cudaDeviceProp prop{};ck(cudaSetDevice(0));ck(cudaGetDeviceProperties(&prop,0));
    require(std::string(prop.name).find("RTX 4070 Ti")!=std::string::npos&&prop.major==8&&prop.minor==9,"RTX Ada 4070 Ti attendue");
    constexpr std::array<unsigned char,16> uuid{0x73,0x4b,0x8f,0x77,0x02,0x47,0xbd,0x1e,0x82,0xeb,0x5a,0x94,0xbb,0x03,0x1e,0x31};
    require(std::equal(uuid.begin(),uuid.end(),reinterpret_cast<const unsigned char*>(prop.uuid.bytes)),"UUID RTX attendu");
    fs::path fixtures=argv[7],out=argv[8];require(fs::create_directory(out),"sorties existantes");
    Stream stream; Log log; std::unique_ptr<trt::IRuntime> rt(trt::createInferRuntime(log)); require(bool(rt),"runtime");
    Engine enc(*rt,argv[1],{1,3,H,W},{1,4,H,W});
    auto dims=[](int i,bool input){auto d=input?k::tfix_block_x(i,H,W):k::tfix_block_y(i,H,W);return Dims{6,d.channels,d.height,d.width};};
    Engine b0(*rt,argv[2],dims(0,true),dims(0,false)),b1(*rt,argv[3],dims(1,true),dims(1,false)),b2(*rt,argv[4],dims(2,true),dims(2,false));
    Engine n6(*rt,argv[5],{6,25,H/2,W/2},{6,1,H/2,W/2}),n2(*rt,argv[6],{2,25,H/2,W/2},{2,1,H/2,W/2});
    size_t bytes=std::max({enc.bytes(),b0.bytes(),b1.bytes(),b2.bytes(),n6.bytes(),n2.bytes(),size_t{256}});
    std::cout<<"workspace_bytes="<<bytes<<'\n';Device work(bytes),zone(lay.bytes()),slot0(full*2),slot1(full*2);
    Context encoder(enc,work,bytes); Arm a({&b0,&b1,&b2},n6,1,zone,work,bytes),b({&b0,&b1,&b2},n2,3,zone,work,bytes);
    // Deux fenêtres réellement résidentes ; deux tables, deux sorties, une zone, un flux.
    Window w0(fixtures/"first002.rgb.f16",encoder,stream.s),w1(fixtures/"first013.rgb.f16",encoder,stream.s);
    auto immutable0=fingerprints(w0),immutable1=fingerprints(w1);
    std::array<Window*,2> ws{&w0,&w1}; std::array<std::string,2> labels{"first002","first013"};
    encoder.inspect(out/"encode.inspector.json");
    for(int i=0;i<3;++i)a.blocks[i]->inspect(out/("b"+std::to_string(i)+".inspector.json"));
    a.heads[0]->inspect(out/"n6.inspector.json");b.heads[0]->inspect(out/"n2.inspector.json");
    std::vector<Result> baseline,candidate;
    for(size_t i=0;i<2;++i){
        select(*ws[i],zone,slot0,slot1,stream.s);a.run(stream.s);ck(cudaStreamSynchronize(stream.s));guard(slot1);
        baseline.push_back(collect(zone,slot0));save(out,labels[i]+".N6",baseline.back());
        select(*ws[i],zone,slot1,slot0,stream.s);b.run(stream.s);ck(cudaStreamSynchronize(stream.s));guard(slot0);
        auto r=collect(zone,slot1);identical(baseline.back(),r,labels[i]+" N2-direct",!stock_quality);save(out,labels[i]+".N2",r);
        if(stock_quality){
            independent_ref(baseline.back().net_out,fixtures/(labels[i]+".net.ref.f32"));
            independent_ref(baseline.back().output,fixtures/(labels[i]+".output.ref.f32"));
            candidate.push_back(r);
        }
        independent_ref(r.net_out,fixtures/(labels[i]+".net.ref.f32"));
        independent_ref(r.output,fixtures/(labels[i]+".output.ref.f32"));
    }
    select(w0,zone,slot0,slot1,stream.s);a.run(stream.s);ck(cudaStreamSynchronize(stream.s));
    Graph ga,gb;ga.capture(stream.s,[&]{a.run(stream.s);});
    select(w0,zone,slot0,slot1,stream.s);b.run(stream.s);ck(cudaStreamSynchronize(stream.s));
    gb.capture(stream.s,[&]{b.run(stream.s);});
    for(size_t j:{0,1,0,1}) for(int arm:{0,1}){
        auto& dst=(j+arm)%2?slot1:slot0;auto& idle=(j+arm)%2?slot0:slot1;
        select(*ws[j],zone,dst,idle,stream.s);(arm?gb:ga).run(stream.s);ck(cudaStreamSynchronize(stream.s));guard(idle);
        identical(stock_quality&&arm?candidate[j]:baseline[j],collect(zone,dst),labels[j]+(arm?" N2-graph":" N6-graph"));
    }
    require(fingerprints(w0)==immutable0&&fingerprints(w1)==immutable1,"sources/cache encodeur modifiés");
    std::cout<<"PASS 2 fenêtres, 2 comparaisons directes et 8 captures, tous les mots et slots, oracle CPU"<<std::endl;
    if(measure){
        // Prenons la fenêtre non triviale, mêmes table/slot/arena/cache pour tout ABBA.
        // La table posée avant chrono n'est pas incluse ; tous les consommateurs de la fenêtre le sont.
        select(w1,zone,slot0,slot1,stream.s);timing(ga,gb,stream.s,out);
        guard(slot1);identical(baseline[1],collect(zone,slot0),"first013 post-timing");
        require(fingerprints(w0)==immutable0&&fingerprints(w1)==immutable1,"sources/cache après chrono");
    }
    return 0;
} catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}
