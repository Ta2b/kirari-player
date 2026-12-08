// Tables pré-réglées du moteur Vulkan (tune/presets.h), générées par tools/vk/presets_from_cache.py
// depuis le cache de l'autotuner d'un PC de référence : ne pas modifier à la main. Version des
// candidats : c13 ; abaissement : 18.
// NvidiaAda (NvidiaProprietary), c13 : 10de:2782:NVIDIA, 50 couches.
#include "gpu/vulkan/backend/tune/presets.h"

#include <array>
#include <span>

namespace kirari::gpu::vk::net {

namespace {

constexpr std::array<PresetEntry, 50> kNvidiaAdaNvidiaProprietaryc13{{
    {.signature = 0x0106565fc0b4e08d,
     .ranked = {{{"c64_wino", "1,4", 1.000},
                 {"c64_wino", "2,4", 1.141},
                 {"coopmat_acc16", "4,8,0,0,1,0,1,1", 1.176}}}},
    {.signature = 0x02e14e4e49b24fcd,
     .ranked = {{{"coopmat", "1,2,0,1,0,0,1,1", 1.000},
                 {"coopmat_acc16", "1,16,0,0,0,0,1,1", 1.013},
                 {"coopmat_acc16", "1,2,0,0,0,0,1,1", 1.035}}}},
    {.signature = 0x122959fd5978b3d9,
     .ranked = {{{"coopmat", "1,16,0,0,0,0,1,1", 1.023},
                 {"coopmat_acc16", "1,16,0,0,0,0,1,1", 1.000},
                 {"coopmat_acc16", "1,16", 1.048}}}},
    {.signature = 0x12543d922fd79de3,
     .ranked =
         {{{"coopmat", "1,2", 1.029}, {"coopmat_acc16", "1,2", 1.000}, {"coopmat_acc16", "2,2", 1.135}}}},
    {.signature = 0x14e1f785d240d9b6,
     .ranked = {{{"direct_f16p", "4,128", 1.000},
                 {"direct_f16p", "4,64", 1.049},
                 {"direct_f16p", "4,64,2", 1.217}}}},
    {.signature = 0x15641d4a22a53ec6,
     .ranked =
         {{{"coopmat", "1,2", 1.035}, {"coopmat_acc16", "1,2", 1.000}, {"coopmat_acc16", "1,4", 1.089}}}},
    {.signature = 0x157d6e32148463fc,
     .ranked = {{{"coopmat_acc16", "2,4,0,0,1", 1.000},
                 {"coopmat", "1,2", 1.273},
                 {"coopmat_acc16", "1,2", 1.286}}}},
    {.signature = 0x1c008071ebc933a8,
     .ranked = {{{"c16_wino", "2,1", 1.000},
                 {"coopmat_acc16", "2,4,0,0,1", 1.434},
                 {"coopmat_acc16", "1,4,0,0,1", 1.465}}}},
    {.signature = 0x24ddcfcc84719715,
     .ranked =
         {{{"coopmat_acc16", "1,2", 1.000}, {"coopmat", "1,2", 1.128}, {"coopmat_acc16", "1,4", 1.251}}}},
    {.signature = 0x25506f637aa05a05,
     .ranked =
         {{{"coopmat", "1,2", 1.022}, {"coopmat_acc16", "1,2", 1.000}, {"coopmat_acc16", "1,4", 1.074}}}},
    {.signature = 0x2a648995798dd175,
     .ranked =
         {{{"coopmat_acc16", "1,2", 1.000}, {"coopmat", "1,2", 1.091}, {"coopmat_acc16", "2,2", 1.295}}}},
    {.signature = 0x306e15edd1f378eb,
     .ranked = {{{"coopmat_acc16", "2,4,0,0,1", 1.000},
                 {"coopmat_acc16", "4,4,0,0,1", 1.023},
                 {"coopmat", "2,4,0,0,1", 1.098}}}},
    {.signature = 0x3075839d8745d335,
     .ranked =
         {{{"coopmat", "1,2", 1.034}, {"coopmat_acc16", "1,2", 1.000}, {"coopmat_acc16", "2,2", 1.069}}}},
    {.signature = 0x31ece80c75ffa02b,
     .ranked = {{{"coopmat_acc16", "2,2,0,0,1", 1.000},
                 {"coopmat", "2,2,0,0,1", 1.071},
                 {"coopmat_acc16", "8,4,0,0,1", 1.393}}}},
    {.signature = 0x489d67f754851b0b,
     .ranked = {{{"coopmat", "2,4,0,0,1", 1.030},
                 {"coopmat_acc16", "2,4,0,0,1", 1.000},
                 {"coopmat_acc16", "2,2,0,0,1", 1.059}}}},
    {.signature = 0x4925695df92696d5,
     .ranked =
         {{{"coopmat_acc16", "1,2", 1.000}, {"coopmat", "1,2", 1.291}, {"coopmat_acc16", "1,8", 1.818}}}},
    {.signature = 0x4ac5065ef79c4a5a,
     .ranked =
         {{{"coopmat", "1,4,0,1", 1.000}, {"coopmat", "2,2,0,1", 1.009}, {"coopmat", "1,2,0,1", 1.019}}}},
    {.signature = 0x4d19e250df4142c4,
     .ranked =
         {{{"coopmat_acc16", "1,2", 1.000}, {"coopmat", "1,2", 1.134}, {"coopmat_acc16", "2,2", 1.430}}}},
    {.signature = 0x546883c995d30011,
     .ranked = {{{"coopmat", "2,2,0,1,1", 1.000},
                 {"coopmat", "2,2,0,1,1,0,1,1", 1.000},
                 {"coopmat", "2,4,0,1,1", 1.037}}}},
    {.signature = 0x68ee966a5dcc83a5,
     .ranked = {{{"coopmat", "4,2,0,1", 1.000}, {"coopmat_acc16", "2,4", 1.215}, {"coopmat", "2,4", 1.260}}}},
    {.signature = 0x787b47d0f042d575,
     .ranked =
         {{{"coopmat_acc16", "1,2", 1.000}, {"coopmat", "1,2", 1.089}, {"coopmat_acc16", "1,4", 1.222}}}},
    {.signature = 0x7937bfa097b0c330,
     .ranked =
         {{{"coopmat", "1,2", 1.011}, {"coopmat_acc16", "1,2", 1.000}, {"coopmat_acc16", "2,2", 1.097}}}},
    {.signature = 0x7cd2cbfa07b08ca1,
     .ranked =
         {{{"direct", "1,128", 1.039}, {"direct_f16p", "1,128", 1.000}, {"direct_f16p", "1,64", 1.008}}}},
    {.signature = 0x7e8c41d8fdfad735,
     .ranked =
         {{{"coopmat", "1,2", 1.034}, {"coopmat_acc16", "1,2", 1.000}, {"coopmat_acc16", "2,2", 1.086}}}},
    {.signature = 0x816350ef9e268237,
     .ranked =
         {{{"coopmat", "2,8,1", 1.000}, {"coopmat_acc16", "2,8", 1.016}, {"coopmat_acc16", "1,2", 1.073}}}},
    {.signature = 0x953cfa4632c91d84,
     .ranked =
         {{{"direct_f16p", "4,64", 1.000}, {"direct_f16p", "4,128", 1.003}, {"direct_f16p", "2,64", 1.139}}}},
    {.signature = 0x9decd0c6c536b56c,
     .ranked = {{{"c64_wino", "1,4", 1.000},
                 {"c64_wino", "2,4", 1.194},
                 {"coopmat_acc16", "4,8,0,0,1,0,1,1", 1.244}}}},
    {.signature = 0xa082ec0125f40ed5,
     .ranked =
         {{{"coopmat_acc16", "1,8", 1.000}, {"coopmat_acc16", "1,2", 5.970}, {"coopmat", "1,2", 6.710}}}},
    {.signature = 0xa27f42050c880411,
     .ranked = {{{"coopmat", "1,8", 1.000}, {"coopmat_acc16", "1,8", 1.013}, {"coopmat", "1,16", 1.181}}}},
    {.signature = 0xa3bac618fd26a011,
     .ranked = {{{"coopmat_acc16", "1,2", 1.000},
                 {"coopmat", "1,2", 1.156},
                 {"coopmat_acc16", "1,4,0,0,1", 1.179}}}},
    {.signature = 0xa68f0b5e1e151afe,
     .ranked = {{{"direct_f16p", "4,64", 1.000},
                 {"direct_f16p", "4,128", 1.005},
                 {"direct_f16p", "4,64,2", 1.160}}}},
    {.signature = 0xab2e74a469b58ede,
     .ranked =
         {{{"coopmat", "1,2", 1.028}, {"coopmat_acc16", "1,2", 1.000}, {"coopmat_acc16", "2,2", 1.022}}}},
    {.signature = 0xab5a1e041f0372d1,
     .ranked = {{{"coopmat", "1,2", 1.033}, {"coopmat_acc16", "1,2", 1.000}, {"coopmat", "2,2", 1.484}}}},
    {.signature = 0xaebf6d60d80b59b5,
     .ranked =
         {{{"coopmat_acc16", "1,2", 1.000}, {"coopmat", "1,2", 1.091}, {"coopmat_acc16", "1,8", 1.477}}}},
    {.signature = 0xb4b6685a1a69785f,
     .ranked = {{{"direct", "4,64", 1.000}, {"direct", "2,64", 1.007}, {"direct", "4,128", 1.012}}}},
    {.signature = 0xb4d06768e5c35b75,
     .ranked =
         {{{"coopmat", "1,2", 1.034}, {"coopmat_acc16", "1,2", 1.000}, {"coopmat_acc16", "2,2", 1.086}}}},
    {.signature = 0xb6e886278e90f7e6,
     .ranked =
         {{{"coopmat_acc16", "1,2", 1.000}, {"coopmat", "1,2", 1.057}, {"coopmat_acc16", "2,2", 1.229}}}},
    {.signature = 0xb81cd730bc2e83b5,
     .ranked = {{{"direct_f16p", "4,64", 1.000}, {"direct", "2,64", 1.338}, {"direct", "2,128", 1.346}}}},
    {.signature = 0xbbb3f2694a0edb79,
     .ranked =
         {{{"coopmat", "2,2,0,0,0,2", 1.000}, {"coopmat_acc16", "1,2", 1.326}, {"coopmat", "1,2", 1.402}}}},
    {.signature = 0xc91d66807f5ed4a0,
     .ranked = {{{"coopmat_acc16", "4,8,0,0,1,0,1,1", 1.000},
                 {"coopmat_acc16", "4,8,0,0,1", 1.009},
                 {"coopmat_acc16", "2,8,0,0,1,0,1,1", 1.213}}}},
    {.signature = 0xd30706f24cc05975,
     .ranked =
         {{{"coopmat_acc16", "1,2", 1.000}, {"coopmat", "1,2", 1.091}, {"coopmat_acc16", "2,2", 1.318}}}},
    {.signature = 0xd75f1c5ec810bc13,
     .ranked = {{{"direct", "2,64", 1.000}, {"direct", "2,128", 1.000}, {"direct", "1,64", 1.167}}}},
    {.signature = 0xd8c36794f4508851,
     .ranked = {{{"coopmat", "2,2,0,1,1,0,1,1", 1.000},
                 {"coopmat", "2,2,0,1,1", 1.041},
                 {"coopmat", "2,4,0,1,1", 1.041}}}},
    {.signature = 0xd91800fa5a785b35,
     .ranked =
         {{{"coopmat", "1,2", 1.034}, {"coopmat_acc16", "1,2", 1.000}, {"coopmat_acc16", "2,2", 1.086}}}},
    {.signature = 0xd958674cceb9b606,
     .ranked =
         {{{"coopmat", "2,4,0,1", 1.019}, {"coopmat_acc16", "2,2", 1.000}, {"coopmat_acc16", "1,2", 1.132}}}},
    {.signature = 0xe0fe3ef9834da6b1,
     .ranked =
         {{{"direct", "1,128", 1.006}, {"direct_f16p", "1,128", 1.000}, {"direct_f16p", "1,64", 1.006}}}},
    {.signature = 0xeb26cc7ad9fbe733,
     .ranked = {{{"direct", "2,64", 1.000}, {"direct", "4,64", 1.014}, {"direct", "4,128", 1.016}}}},
    {.signature = 0xee99aa3c9ca912d5,
     .ranked =
         {{{"coopmat_acc16", "1,2", 1.000}, {"coopmat", "1,2", 1.093}, {"coopmat_acc16", "1,4", 1.204}}}},
    {.signature = 0xfa9f67ea1b71133c,
     .ranked = {{{"coopmat", "2,4,0,1,1", 1.000},
                 {"coopmat", "2,2,0,1,1", 1.022},
                 {"coopmat_acc16", "2,4,0,0,1", 1.044}}}},
    {.signature = 0xfd0b012669058811,
     .ranked = {{{"coopmat", "1,4,0,0,1", 1.008},
                 {"coopmat_acc16", "1,4,0,0,1", 1.000},
                 {"coopmat", "1,2,0,0,1", 1.017}}}},
}};

}  // namespace

std::span<const PresetTable> preset_tables() {
  static constexpr std::array<PresetTable, 1> kTables{{
      {.family = GpuFamily::NvidiaAda,
       .driver = DriverKind::NvidiaProprietary,
       .candidates = "c13",
       .lowering = 18,
       .entries = kNvidiaAdaNvidiaProprietaryc13,
       .driver_build = "620.85.02:9b154080",
       .cards = "10de:2782:NVIDIA"},
  }};
  return kTables;
}

}  // namespace kirari::gpu::vk::net
