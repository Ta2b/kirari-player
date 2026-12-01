#!/usr/bin/env python3
"""0003: keep stock RIFE engine/tests intact; isolate dual engine and add CPU contracts."""
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];UP=ROOT/'build/chantier-nvidia/upgrade-11.5-20261130';BASE=UP/'rc115-stack-only-candidate';V2=UP/'portable-convergence-source-v2/src-tree';DEST=UP/'portable-convergence-tests-v1';TREE=DEST/'src-tree';BACK=Path('src/gpu/vulkan/backend');TEST=Path('tests/unit/vk_backend');CAP=100*1024**2


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def digest(b):return hashlib.sha256(b).hexdigest()


def r(txt,old,new):assert txt.count(old)==1,old;return txt.replace(old,new)


def before(rel):
    f=V2/rel if (V2/rel).is_file() else BASE/rel
    return f.read_bytes() if f.is_file() else None


def diff(old,new,path):
    a=[] if old is None else old.decode().splitlines(keepends=True);b=new.decode().splitlines(keepends=True)
    assert all(x.endswith('\n') for x in a+b),path
    return ''.join(difflib.unified_diff(a,b,fromfile='/dev/null' if old is None else 'a/'+str(path),tofile='b/'+str(path)))


def rename_dual(txt):
    # Pure symbol/filename separation; no formula, SPIR-V, precision or graph changes.
    for a,b in (('rife_fused_engine.h','rife_dual_engine.h'),('RifeFusedEngine','RifeDualEngine'),('RifeFusedKey','RifeDualKey'),('rife_fused_artifact_key','rife_dual_artifact_key'),('record_rife_fused_entry','record_rife_dual_entry'),('record_rife_fused_glue','record_rife_dual_glue'),('record_rife_fused_finish','record_rife_dual_finish'),('build_rife_fused','build_rife_dual'),('load_rife_fused','load_rife_dual')):
        txt=txt.replace(a,b)
    return txt


TEST_SOURCE='''#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/backend/rife_dual_engine.h"
#include "gpu/vulkan/backend/rife_fused_engine.h"
#include "gpu/vulkan/backend/vulkan_backend.h"

namespace kirari::gpu::vk::test {
namespace {

RifeDualKey image425() {
  return {.height = 1088, .width = 1920, .motion = false,
          .plan = {.blocks = 5, .reduce = {8, 8, 4, 2, 1}},
          .artifacts = {"C:/cache/vulkan/e", "/c/b0", "/c/b1", "/c/b2", "/c/b3", "/c/b4"}};
}
}  // namespace

TEST_CASE("RIFE dual : contrat FP32 préfixe et mode B2", "[vk_backend][rife_dual_cpu]") {
  for (int k : {0, 1}) {
    CHECK(rife_dual_block_bytes(k, false) == 4U);
    CHECK(rife_dual_block_bytes(k, true) == 4U);
  }
  CHECK(rife_dual_block_bytes(2, false) == 2U);
  CHECK(rife_dual_block_bytes(2, true) == 4U);
  for (int k : {3, 4}) {
    CHECK(rife_dual_block_bytes(k, false) == 2U);
    CHECK(rife_dual_block_bytes(k, true) == 2U);
  }
  const auto key = image425();
  const auto x0 = kernels::rife_fused_x(key.plan, 0, key.height, key.width);
  const auto b0 = static_cast<std::uint64_t>(x0.elements());
  CHECK_FALSE(rife_dual_range_fits(b0 * 2U, b0, 4U));
  CHECK(rife_dual_range_fits(b0 * 4U, b0, 4U));
  const auto b2 = static_cast<std::uint64_t>(kernels::rife_fused_y(key.plan, 2, key.height, key.width).elements());
  CHECK(rife_dual_range_fits(b2 * 2U, b2, rife_dual_block_bytes(2, false)));
  CHECK_FALSE(rife_dual_range_fits(b2 * 2U, b2, rife_dual_block_bytes(2, true)));
  CHECK(rife_dual_range_fits(b2 * 4U, b2, rife_dual_block_bytes(2, true)));
  CHECK_FALSE(rife_dual_range_fits(0U, 1U, 4U));
  CHECK_FALSE(rife_dual_range_fits(1U, 0U, 4U));
}

TEST_CASE("RIFE dual : whitelist géométrie mode et warp", "[vk_backend][rife_dual_cpu]") {
  auto key = image425();
  CHECK(rife_dual_key_supported(key));
  key.motion = true;
  CHECK(rife_dual_key_supported(key));
  key.height = 384;
  key.width = 640;
  CHECK_FALSE(rife_dual_key_supported(key));
  key.motion = false;
  CHECK(rife_dual_key_supported(key));
  key.height = 64;
  key.width = 128;
  CHECK_FALSE(rife_dual_key_supported(key));
  key = image425();
  key.plan = {.blocks = 4, .reduce = {8, 4, 2, 1}};
  CHECK(rife_dual_key_supported(key));
  key.motion = true;
  CHECK_FALSE(rife_dual_key_supported(key));
  key.motion = false;
  key.warp = kernels::RifeWarp::CatmullRom;
  CHECK_FALSE(rife_dual_key_supported(key));
  key = image425();
  key.plan = {.blocks = 5, .reduce = {16, 8, 4, 2, 1}};
  CHECK_FALSE(rife_dual_key_supported(key));
}

TEST_CASE("RIFE dual : namespace distinct et aucune activation implicite", "[vk_backend][rife_dual_cpu]") {
  const auto image = image425();
  auto motion = image;
  motion.motion = true;
  motion.artifacts[3] = "/c/b2.fp32";
  const auto i = rife_dual_artifact_key(image);
  const auto m = rife_dual_artifact_key(motion);
  CHECK(i != m);
  CHECK(rife_dual_artifact_key_parse(i) == image);
  CHECK(rife_dual_artifact_key_parse(m) == motion);
  CHECK_FALSE(rife_fused_artifact_key_parse(i));
  CHECK_FALSE(rife_fused_artifact_key_parse(m));
  const RifeFusedKey legacy{.height = image.height, .width = image.width, .motion = image.motion,
                            .warp = image.warp, .plan = image.plan, .artifacts = image.artifacts};
  const auto old = rife_fused_artifact_key(legacy);
  CHECK(rife_fused_artifact_key_parse(old) == legacy);
  CHECK_FALSE(rife_dual_artifact_key_parse(old));
  CHECK_FALSE(rife_dual_artifact_key_parse("rife-fused-vk-mixed-dual-v1:1088x1920:image:8,8,4,2,1:/a|/b"));
  CHECK_FALSE(rife_dual_artifact_key_parse("rife-fused-vk-mixed-dual-v1:1000x1920:image:8,8,4,2,1:/a|/b|/c|/d|/e|/f"));
  const BackendOptions defaults{};
  CHECK_FALSE(defaults.rife_fused_for_tests);
  CHECK_FALSE(defaults.rife_dual_for_tests);
  CHECK_FALSE(rife_test_route(defaults));
  BackendOptions legacy_opts{};
  legacy_opts.rife_fused_for_tests = true;
  CHECK(rife_test_route(legacy_opts));
  BackendOptions dual_opts{};
  dual_opts.rife_dual_for_tests = true;
  CHECK(rife_test_route(dual_opts));
  dual_opts.rife_fused_for_tests = true;
  CHECK_FALSE(rife_test_route(dual_opts));
}

}  // namespace kirari::gpu::vk::test
'''


def main():
    global DEST,TREE
    final='--v3' in sys.argv[1:];test_only='--test-only' in sys.argv[1:] or final;assert sys.argv[1:] in ([],['--test-only'],['--v3'])
    tag='-v3' if final else '-v2' if test_only else '';patch=HERE/('0003-rife-isolate-legacy-dual-tests'+tag+'.patch');rec_path=HERE/('tests-patch-receipt'+tag+'.json')
    if test_only:DEST=UP/('portable-convergence-tests'+tag);TREE=DEST/'src-tree'
    assert not DEST.exists() and not patch.exists() and shutil.disk_usage(UP).free>CAP+128*1024**2
    old_receipt=json.loads((HERE/'receipt.json').read_text());assert all(sha(V2/k)==v['final_sha256'] for k,v in old_receipt['changes'].items())
    wanted={}
    def put(rel,txt):wanted[rel]=txt.encode() if isinstance(txt,str) else txt
    for f in ('rife_fused_engine.cpp','rife_fused_engine.h','vulkan_rife_fused.cpp'):
        put(BACK/f,(BASE/BACK/f).read_bytes())
    # Rename all external dual symbols, old legacy class retains original public helper API.
    head=rename_dual((V2/BACK/'rife_fused_engine.h').read_text())
    head=r(head,'// rife-fused-vk:<h>x<w>:','// rife-fused-vk-mixed-dual-v1:<h>x<w>:')
    head=r(head,'// Les trois noyaux de colle, enregistrés tels quels (le moteur ; les tests contre kernels/ref/rife_fused.h).\n// Tenseurs FP16 aux formes du découpage : entrée 11 plans, encodage 8 plans, X_k, Y_k (y : Y_0 à Y_{k-1}).', '''// Contrat des six variantes mixtes : entrée FP16 11 plans, E/B0/B1 FP32,
// B2 FP32 seulement en motion 4.25 ; pièces suivantes FP16. Les vues legacy ne sont PAS compatibles.
constexpr std::size_t rife_dual_block_bytes(int k, bool motion) {
  return (k < 2 || (motion && k == 2)) ? 4U : 2U;
}
constexpr bool rife_dual_range_fits(std::uint64_t view_bytes, std::uint64_t elements, std::size_t bytes) {
  return elements != 0U && bytes != 0U && elements <= view_bytes / bytes;
}
bool rife_dual_key_supported(const RifeDualKey& key);''')
    put(BACK/'rife_dual_engine.h',head)
    eng=rename_dual((V2/BACK/'rife_fused_engine.cpp').read_text());eng=r(eng,'constexpr std::size_t block_bytes(int k,bool motion) { return (k<2 || (motion && k==2)) ? 4U : 2U; }\n','');eng=eng.replace('block_bytes(','rife_dual_block_bytes(')
    eng=r(eng,'}  // namespace\n\nstd::string rife_dual_artifact_key','}  // namespace\n\nbool rife_dual_key_supported(const RifeDualKey& key) { return private_key(key); }\n\nstd::string rife_dual_artifact_key')
    eng=r(eng,'if (!private_key(key))','if (!rife_dual_key_supported(key))')
    # Minimum binding extent, before dispatch. Not a new numerical gate; refuse accidentally passed legacy half views.
    eng=r(eng,'  const EntryPush push{u32(height), u32(width), u32(plan.reduce[0]), u32(x.height), u32(x.width)};', '''  const auto plane = static_cast<std::uint64_t>(height) * static_cast<std::uint64_t>(width);
  if (!rife_dual_range_fits(input.size, 11U * plane, 2U) ||
      !rife_dual_range_fits(encode.size, 8U * plane, 4U) ||
      !rife_dual_range_fits(x0.size, static_cast<std::uint64_t>(x.elements()), 4U))
    return refuse(RefusalCode::InputMismatch, "RIFE dual : tailles des vues entrée FP16 / E-X FP32");
  const EntryPush push{u32(height), u32(width), u32(plan.reduce[0]), u32(x.height), u32(x.width)};''')
    eng=r(eng,'  GluePush push{};','''  const auto plane = static_cast<std::uint64_t>(height) * static_cast<std::uint64_t>(width);
  if (!rife_dual_range_fits(input.size, 11U * plane, 2U) ||
      !rife_dual_range_fits(encode.size, 8U * plane, 4U) ||
      !rife_dual_range_fits(xk.size, static_cast<std::uint64_t>(x.elements()), rife_dual_block_bytes(k, motion)))
    return refuse(RefusalCode::InputMismatch, "RIFE dual : tailles des vues colle");
  for (int s = 0; s < k; ++s) {
    const auto dims = kernels::rife_fused_y(plan, s, height, width);
    if (!rife_dual_range_fits(y[static_cast<std::size_t>(s)].size, static_cast<std::uint64_t>(dims.elements()),
                              rife_dual_block_bytes(s, motion)))
      return refuse(RefusalCode::InputMismatch, "RIFE dual : taille Y précédente");
  }
  GluePush push{};''')
    eng=r(eng,'  const FinishPush push{u32(height), u32(width), u32(y.height), u32(y.width)};', '''  const auto x = kernels::rife_fused_x(plan, plan.blocks - 1, height, width);
  const auto plane = static_cast<std::uint64_t>(height) * static_cast<std::uint64_t>(width);
  if (!rife_dual_range_fits(input.size, 11U * plane, 2U) ||
      !rife_dual_range_fits(x_last.size, static_cast<std::uint64_t>(x.elements()), 2U) ||
      !rife_dual_range_fits(y_last.size, static_cast<std::uint64_t>(y.elements()), 2U) ||
      !rife_dual_range_fits(first.size, (motion ? 4U : 3U) * plane, 2U) ||
      (motion && !rife_dual_range_fits(mask.size, plane, 2U)))
    return refuse(RefusalCode::InputMismatch, "RIFE dual : tailles des vues sortie");
  const FinishPush push{u32(height), u32(width), u32(y.height), u32(y.width)};''')
    put(BACK/'rife_dual_engine.cpp',eng)
    loader=rename_dual((V2/BACK/'vulkan_rife_fused.cpp').read_text());put(BACK/'vulkan_rife_dual.cpp',loader)
    h=(V2/BACK/'vulkan_backend.h').read_text();h=r(h,'  bool strict_precision = false;','  bool strict_precision = false;\n  bool rife_dual_for_tests = false;  // nouveau contrat mixte, distinct du legacy pour les tests')
    h=r(h,'// Un réseau chargé :','// Une seule voie fusionnée expérimentale à la fois (jamais un repli implicite entre elles).\ninline constexpr bool rife_test_route(const BackendOptions& options) {\n  return options.rife_fused_for_tests != options.rife_dual_for_tests;\n}\n\n// Un réseau chargé :')
    h=r(h,'  std::expected<std::unique_ptr<Engine>, Refusal> load_rife_fused(const Artifact& artifact);','''  std::expected<std::unique_ptr<Engine>, Refusal> load_rife_fused(const Artifact& artifact);
  std::expected<Artifact, Refusal> build_rife_dual(const ModelSpec& model, const ShapeSet& shapes,
                                                    Progress& progress);
  std::expected<std::unique_ptr<Engine>, Refusal> load_rife_dual(const Artifact& artifact);''');put(BACK/'vulkan_backend.h',h)
    b=(V2/BACK/'vulkan_backend.cpp').read_text();b=r(b,'#include "gpu/vulkan/backend/rife_fused_engine.h"','#include "gpu/vulkan/backend/rife_dual_engine.h"\n#include "gpu/vulkan/backend/rife_fused_engine.h"')
    b=r(b,'.rife_fused = options_.rife_fused_for_tests && profile_.target.f16_storage,','.rife_fused = rife_test_route(options_) && profile_.target.f16_storage,')
    b=r(b,'''    if (!options_.rife_fused_for_tests)
      return refuse_backend(RefusalCode::FeatureUnavailable,
                            "RIFE fusionné Vulkan non qualifié : RIFE entier");
    return build_rife_fused(model, shapes, progress);''','''    if (!rife_test_route(options_))
      return refuse_backend(RefusalCode::FeatureUnavailable,
                            "RIFE fusionné Vulkan non qualifié : RIFE entier");
    if (options_.rife_dual_for_tests) return build_rife_dual(model, shapes, progress);
    return build_rife_fused(model, shapes, progress);''')
    b=r(b,'''  if (rife_fused_artifact_key_parse(artifact.cache_key)) {
    if (!options_.rife_fused_for_tests)
      return refuse_backend(RefusalCode::FeatureUnavailable,
                            "RIFE fusionné Vulkan non qualifié : RIFE entier");
    return load_rife_fused(artifact);
  }''','''  if (rife_dual_artifact_key_parse(artifact.cache_key)) {
    if (!rife_test_route(options_) || !options_.rife_dual_for_tests)
      return refuse_backend(RefusalCode::FeatureUnavailable, "RIFE dual Vulkan privé désactivé");
    return load_rife_dual(artifact);
  }
  if (rife_fused_artifact_key_parse(artifact.cache_key)) {
    if (!rife_test_route(options_) || !options_.rife_fused_for_tests)
      return refuse_backend(RefusalCode::FeatureUnavailable,
                            "RIFE fusionné Vulkan non qualifié : RIFE entier");
    return load_rife_fused(artifact);
  }''')
    if test_only:
        # Shipping configuration contains no legacy engine implementation. Tests retain the exact old code.
        b=r(b,'#include "gpu/vulkan/backend/rife_fused_engine.h"\n','')
        b=r(b,'.rife_fused = rife_test_route(options_) && profile_.target.f16_storage,','''#ifdef KIRARI_RIFE_LEGACY_TEST_ENGINE
          .rife_fused = rife_test_route(options_) && profile_.target.f16_storage,
#else
          .rife_fused = rife_test_route(options_) && options_.rife_dual_for_tests && profile_.target.f16_storage,
#endif''')
        b=r(b,'''    if (options_.rife_dual_for_tests) return build_rife_dual(model, shapes, progress);
    return build_rife_fused(model, shapes, progress);''','''    if (options_.rife_dual_for_tests) return build_rife_dual(model, shapes, progress);
#ifdef KIRARI_RIFE_LEGACY_TEST_ENGINE
    return build_rife_fused(model, shapes, progress);
#else
    return refuse_backend(RefusalCode::FeatureUnavailable, "RIFE fusionné legacy réservé aux tests");
#endif''')
        b=r(b,'if (rife_dual_artifact_key_parse(artifact.cache_key))','if (artifact.cache_key.starts_with("rife-fused-vk-mixed-dual-v1:"))')
        b=r(b,'''  if (rife_fused_artifact_key_parse(artifact.cache_key)) {
    if (!rife_test_route(options_) || !options_.rife_fused_for_tests)
      return refuse_backend(RefusalCode::FeatureUnavailable,
                            "RIFE fusionné Vulkan non qualifié : RIFE entier");
    return load_rife_fused(artifact);
  }''','''  if (artifact.cache_key.starts_with("rife-fused-vk:")) {
#ifdef KIRARI_RIFE_LEGACY_TEST_ENGINE
    if (rife_test_route(options_) && options_.rife_fused_for_tests) return load_rife_fused(artifact);
#endif
    return refuse_backend(RefusalCode::FeatureUnavailable, "RIFE fusionné legacy réservé aux tests");
  }''')
        if final:
            b=r(b,'''  if (auto* rife = dynamic_cast<RifeFusedEngine*>(&engine)) {
    if (!queue_) {
      rife->drop_hint();
      return refuse_backend(RefusalCode::DeviceUnavailable, "file du backend absente");
    }
    const StageClock::Scope role(clock, "rôle interpolation");
    const StageClock::Scope timed(clock, fused_stage("RIFE", inputs));
    return rife->enqueue(*queue_, inputs, outputs);
  }''','''  const auto enqueue_rife = [&](auto& rife) -> std::expected<void, Refusal> {
    if (!queue_) {
      rife.drop_hint();
      return refuse_backend(RefusalCode::DeviceUnavailable, "file du backend absente");
    }
    const StageClock::Scope role(clock, "rôle interpolation");
    const StageClock::Scope timed(clock, fused_stage("RIFE", inputs));
    return rife.enqueue(*queue_, inputs, outputs);
  };
  if (auto* rife = dynamic_cast<RifeDualEngine*>(&engine)) {
    if (!rife_test_route(options_) || !options_.rife_dual_for_tests)
      return refuse_backend(RefusalCode::FeatureUnavailable, "RIFE dual Vulkan privé désactivé");
    return enqueue_rife(*rife);
  }
#ifdef KIRARI_RIFE_LEGACY_TEST_ENGINE
  if (auto* rife = dynamic_cast<RifeFusedEngine*>(&engine)) {
    if (!rife_test_route(options_) || !options_.rife_fused_for_tests)
      return refuse_backend(RefusalCode::FeatureUnavailable, "RIFE fusionné legacy réservé aux tests");
    return enqueue_rife(*rife);
  }
#endif''')
            b=r(b,'#include "gpu/vulkan/backend/rife_dual_engine.h"','#include "gpu/vulkan/backend/rife_dual_engine.h"\n#ifdef KIRARI_RIFE_LEGACY_TEST_ENGINE\n#include "gpu/vulkan/backend/rife_fused_engine.h"\n#endif')
    put(BACK/'vulkan_backend.cpp',b)
    e=(V2/BACK/'entry.cpp').read_text();e=r(e,'options.rife_fused_for_tests=','options.rife_dual_for_tests=');put(BACK/'entry.cpp',e)
    cm=(V2/BACK/'CMakeLists.txt').read_text();cm=r(cm,'    rife_fused_engine.cpp\n','    rife_fused_engine.cpp\n    rife_dual_engine.cpp\n');cm=r(cm,'    vulkan_rife_fused.cpp\n','    vulkan_rife_fused.cpp\n    vulkan_rife_dual.cpp\n')
    if test_only:
        cm=r(cm,'    rife_fused_engine.cpp\n','');cm=r(cm,'    vulkan_rife_fused.cpp\n','')
        cm=r(cm,'set(shaders "${PROJECT_SOURCE_DIR}/src/gpu/vulkan/shaders")','''# Le moteur legacy n'est pas embarqué en release sans tests ; ses assertions historiques restent actives.
if(KIRARI_BUILD_TESTS)
  target_sources(kirari_vk_backend PRIVATE rife_fused_engine.cpp vulkan_rife_fused.cpp)
  target_compile_definitions(kirari_vk_backend PRIVATE KIRARI_RIFE_LEGACY_TEST_ENGINE)
endif()

set(shaders "${PROJECT_SOURCE_DIR}/src/gpu/vulkan/shaders")''')
    put(BACK/'CMakeLists.txt',cm)
    tc=(BASE/TEST/'CMakeLists.txt').read_text();tc=r(tc,'    rife_fused_test.cpp\n','    rife_fused_test.cpp\n    rife_dual_test.cpp\n');put(TEST/'CMakeLists.txt',tc);put(TEST/'rife_dual_test.cpp',TEST_SOURCE)
    # Keep both historic tests byte-exact. No private source/distributed artifact changed before an explicit apply.
    DEST.mkdir();shutil.copytree(V2,TREE)
    for rel in wanted:
        if (TREE/rel).is_file():continue
        if (BASE/rel).is_file():dst=TREE/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(BASE/rel,dst)
    patch.write_text(''.join(diff(before(k),v,k) for k,v in sorted(wanted.items())))
    for dry in (True,False):subprocess.run(['patch','--batch','--fuzz=0',*(['--dry-run'] if dry else []),'-p1','-i',str(patch)],cwd=TREE,check=True,stdout=subprocess.DEVNULL,timeout=60)
    assert all((TREE/k).read_bytes()==v for k,v in wanted.items())
    for n in ('rife_fused_engine.cpp','rife_fused_engine.h','vulkan_rife_fused.cpp'):assert sha(TREE/BACK/n)==sha(BASE/BACK/n)
    legacy_tests={n:sha(BASE/TEST/n) for n in ('rife_fused_test.cpp','rife_fused_chain_test.cpp','backend_rig.cpp')}
    rec={'scope':'0003 optional source follow-up: legacy test engine exactly restored; dual separated, opt-ins and key namespaces exclusive, pre-dispatch view-size guards; no GPU and no math changes','legacy_engine_test_build_only':test_only,'v2_sha256':sha(HERE/'receipt.json'),'patch_sha256':sha(patch),'changes':{str(k):{'before_sha256':digest(before(k)) if before(k) is not None else None,'after_sha256':digest(v)} for k,v in wanted.items()},'legacy_test_sources_unchanged':legacy_tests,'gpu':False,'requires_rebuild_all_backend_options_callers':True,'scratch_bytes':sum(x.stat().st_size for x in DEST.rglob('*') if x.is_file()),'next':'compile CPU, hardware legacy and dual fixtures remain future'}
    assert rec['scratch_bytes']<CAP;rec_path.write_text(json.dumps(rec,indent=2)+'\n');print('PASS 0003 sparse',len(wanted),'files',rec['scratch_bytes'])


if __name__=='__main__':main()
