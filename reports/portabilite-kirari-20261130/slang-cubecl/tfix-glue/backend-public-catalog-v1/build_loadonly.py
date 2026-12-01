"""CPU-only generate exact fixed/tuned cache-load harness from reviewed private_window."""
import json
from pathlib import Path
import subprocess

import relink_catalog as r

LOADER=r'''std::unique_ptr<Engine> load_piece(VulkanBackend& b, const fs::path& manifest, std::string sha,
                                   size_t inputs, Artifact& receipt, bool tuned) {
  auto manifest_raw = take(tfix_vk_read(manifest, 16 * 1024, 0, sha));
  const std::string_view text(reinterpret_cast<const char*>(manifest_raw.data()), manifest_raw.size());
  auto m = take(prepare::parse_tfix_manifest(text));
  need(tfix_vk_stock_identity(m, core::to_utf8(manifest.stem())), "manifest hors stock");
  std::vector<std::string> identities;
  std::vector<std::string> shaders;
  for (std::size_t i = 0; i < m.pieces.size(); ++i) {
    auto path = manifest.parent_path() / core::path_from_utf8(m.pieces[i]);
    auto raw = take(tfix_vk_read(path, kTfixVkSourceCap, m.sizes[i], m.digests[i]));
    const ModelSpec spec{.id=tfix_vk_piece_id(core::to_utf8(path.stem()), tuned), .onnx_path=path,
                         .sha256=m.digests[i], .precision=TensorType::F16};
    auto piece_shape = tfix_vk_piece_shape(m.role, i).in;
    const ShapeSet shape{.min=piece_shape,.opt=piece_shape,.max=piece_shape};
    auto artifact_path = b.artifact_path(spec, shape);
    auto plan = take(tfix_vk_read(artifact_path, kTfixVkArtifactCap));
    identities.push_back(core::to_utf8(artifact_path.filename()));
    identities.push_back(tfix_vk_sha(plan));
    std::cout << "LOADED_INPUT " << identities[identities.size()-2] << " " << identities.back() << '\n';
  }
  for (const auto name : kTfixVkShaders) {
    prepare::Sha256 h; h.text(name); h.update(std::as_bytes(spirv::words(name))); shaders.push_back(h.hex());
  }
  const auto a=Artifact{.cache_key=tfix_vk_cache_key(sha,b.profile().key,identities,shaders), .path=manifest};
  auto bad=a; bad.cache_key.back()=bad.cache_key.back()=='0'?'1':'0';
  auto invalid=b.load(bad);
  need(!invalid && invalid.error().code==RefusalCode::CacheIo,"clef corrompue acceptee");
  auto e=take(b.load(a));
  need(e->input_names().size()==inputs && e->output_names().size()==1,"ports");
  receipt=a;
  return e;
}
'''

BENCH=r'''  if (benchmark) {
    using Clock=std::chrono::steady_clock;
    auto timer=StageClock::create(b->context(),b->memory(),b->queue());
    need(bool(timer),"horodatage GPU indisponible");
    const auto measure=[&](std::string_view name, auto&& operation) {
      auto until=Clock::now()+std::chrono::seconds(1);
      do {operation();finish(*b);} while(Clock::now()<until);
      for (int i=0;i<32;++i) {
        const auto start=Clock::now();
        auto pair=timer->open(name);need(pair!=StageClock::kNone,"estampille debut refusee");
        operation();timer->close(pair);finish(*b);
        std::cout << "SERVICE " << name << ' ' << i << ' '
                  << std::chrono::duration<double,std::milli>(Clock::now()-start).count() << '\n';
      }
    };
    const auto encode_one=[&] {std::array in{input[0]},dst{input[7]};ok(b->enqueue(*encoder,in,dst));};
    const auto window_reuse=[&] {ok(b->enqueue(*window,input,outputs));};
    measure("encode",encode_one); measure("window_reuse",window_reuse);
    for (const auto& entry:timer->profile()) {
      need(entry.count==32 && entry.median_ms>0.0 && entry.p95_ms>0.0,"32 timestamps GPU attendus");
      std::cout << "GPU_TIME " << entry.name << ' ' << entry.count << ' ' << entry.median_ms << ' '
                << entry.p95_ms << ' ' << entry.total_ms << '\n';
    }
    auto last=download(*b,outputs[0]);finite(last);need(last==first,"chrono sortie differente");
  }
'''


def main():
    source=r.corrected/'private_window.cpp';text=source.read_text()
    def replace(old,new):
        nonlocal text
        r.require(text.count(old)==1,f'source drift {old[:80]}');text=text.replace(old,new)
    replace('#include <array>','#include <array>\n#include <chrono>')
    replace('#include "prepare/sha256.h"','#include "prepare/sha256.h"\n#include "gpu/vulkan/backend/stage_clock.h"\n#include "gpu/vulkan/backend/tfix_fused_engine.h"\n#include "kirari_vk_compute_spirv.h"')
    begin=text.index('std::unique_ptr<Engine> load_piece(');end=text.index('void refuse_call(',begin);text=text[:begin]+LOADER+text[end:]
    replace('private_window run CACHE RGB7.f16 OUTPUT.f16 ENCODER_MANIFEST SHA WINDOW_MANIFEST SHA','private_window_loadonly run CACHE RGB7.f16 OUTPUT.f16 ENCODER_MANIFEST SHA WINDOW_MANIFEST SHA fixed|tuned quality|bench')
    replace('need(argc == 9 && std::string_view(argv[1]) == "run", "arguments");', '''need(argc == 11 && std::string_view(argv[1]) == "run", "arguments");
  const bool tuned=std::string_view(argv[9])=="tuned";
  const bool benchmark=std::string_view(argv[10])=="bench";
  need((tuned || std::string_view(argv[9])=="fixed") && (benchmark || std::string_view(argv[10])=="quality"),"mode");''')
    replace('  fs::create_directories(cache);','  need(fs::is_directory(cache), "cache existant obligatoire");')
    replace('auto b = take(VulkanBackend::create(init, BackendOptions{.autotune = false}));',
            'auto b = take(VulkanBackend::create(init, BackendOptions{.autotune = tuned, .strict_precision = tuned}));')
    replace('1, encoder_artifact);','1, encoder_artifact, tuned);');replace('14, window_artifact);','14, window_artifact, tuned);')
    replace('    const auto manifest = fs::path(argv[5]);\n    const ModelSpec spec{.id = core::to_utf8(manifest.stem()), .onnx_path = manifest, .sha256 = argv[6]};\n    const ShapeSet shape{.min = im, .opt = im, .max = im};\n    Progress progress;\n','')
    replace('    auto no_build = off->build(spec, shape, progress);\n','')
    replace('    need(!no_build && no_build.error().code == RefusalCode::FeatureUnavailable && !no_load &&\n             no_load.error().code == RefusalCode::FeatureUnavailable,\n         "build/load off acceptés");','    need(!no_load && no_load.error().code == RefusalCode::FeatureUnavailable,"load off accepte");')
    replace('BackendOptions{.autotune = true}));','BackendOptions{.autotune = !tuned, .strict_precision = tuned}));')
    replace('"artefact fixe chargé sous tuned"','"artefact autre namespace charge"')
    replace('PASS opt-in disabled build/load/enqueue, moteur étranger, namespace tuned','PASS opt-in disabled load/enqueue, moteur étranger, namespace opposé')
    replace('  std::cout << "PASS 7 encodes, 2 fenetres, 15 vues distinctes, offsets 256 valides, cache repeat exact,',BENCH+'  std::cout << "PASS 7 encodes, 2 fenetres, 15 vues distinctes, offsets 256 valides, cache repeat exact,')
    replace('bord répété exact, aucune mesure','bord répété exact')
    r.require('->build(' not in text and '.build(' not in text,'build forbidden')
    gen=r.job/'private_window_loadonly_v3.cpp'
    with gen.open('x') as f:f.write(text)
    subprocess.run(['clang-format-20','-i',str(gen)],check=True)
    obj=r.scratch/'objects/private_window_loadonly_v3.cpp.o';exe=r.scratch/'private_window_loadonly_v3'
    compile=r.rewrite(r.cmd(r.logs/'private_window.compile.log'),obj,{str(source):gen})
    r.run(compile,'loadonly-v3.compile.log');old=r.scratch/'objects/private_window.cpp.o'
    r.run(r.rewrite(r.cmd(r.logs/'private_window.link.log'),exe,{str(old):obj}),'loadonly-v3.link.log')
    r.run([str(exe),'--help'],'loadonly-v3.help.log')
    result={'gpu':False,'original_source':r.record(source),'generated_source':r.record(gen),'object':r.record(obj),'exe':r.record(exe),
            'relink_sha256':r.sha(r.job/'relink-receipt.json'),'no_builder_calls':True,'samples_per_role':32,'warm_per_role_s':1,
            'strict_precision_matches_existing':{'fixed':False,'tuned':True},'key_proof':r.record(r.logs/'loadonly-key.run.log')}
    with (r.job/'loadonly-build-receipt-v3.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print('CPU PASS load-only fixed/tuned, exact composite key, timestamps, Release build')


if __name__=='__main__':main()
