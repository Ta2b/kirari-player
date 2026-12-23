// The place of an episode read in real file names: release groups of four languages, titles that hold a
// number, brackets, ranges, specials and films. A name read here keeps its reading.
#include "app/play/session/episode_name.h"

#include <array>
#include <filesystem>
#include <string>
#include <string_view>

#include <catch2/catch_test_macros.hpp>

#include "app/play/ui/recent_list.h"
#include "core/utf8_path.h"

namespace kirari::app::play {
namespace {

struct Read {
  std::string_view stem;
  std::string_view series;  // in lower case
  int episode = 0;
  int season = 1;
  int part = 0;
  int last = 0;  // 0: a single episode
  int year = 0;
};

constexpr std::string_view kFolder = "My Show";

constexpr std::array kRead = {
    // --- Japanese raws ---
    Read{"[Ohys-Raws] Mob Psycho 100 II - 05 (EX 1280x720 x264 AAC)", "mob psycho 100 ii", 5},
    Read{"[Leopard-Raws] 22-7 - 05 RAW (MX 1280x720 x264 AAC)", "22-7", 5},
    Read{"[Leopard-Raws] Sword Art Online - Alicization 2 - 05 (BS11 1280x720 x264 AAC)",
         "sword art online - alicization 2", 5},
    Read{"[ReinForce] Area 88 - 05 (BDRip 1920x1080 x264 FLAC)", "area 88", 5},
    Read{"[Moozzi2] 3-gatsu no Lion - 05 (BD 1920x1080 x.264 Flac)", "3-gatsu no lion", 5},
    Read{"[Moozzi2] Mobile Suit Gundam 00 - 12 END (BD 1920x1080 x.264 FLACx2)", "mobile suit gundam 00", 12},
    Read{"[アニメ BD] 3月のライオン 第05話 「迷い」 (1920x1080 x264 FLAC)", "3月のライオン", 5},
    Read{"86 第05話 「7人の夜」 (BS11 1280x720 x264 AAC)", "86", 5},
    Read{"86 #05 「共に」 (MX 1280x720 x264 AAC)", "86", 5},
    Read{"第２話", "my show", 2},
    // --- English groups ---
    Read{"[SubsPlease] Sousou no Frieren - 05 (1080p) [ABCD1234]", "sousou no frieren", 5},
    Read{"[SubsPlease] Mob Psycho 100 S3 - 05 (1080p) [0F2D37C5]", "mob psycho 100", 5, 3},
    Read{"[SubsPlease] Zom 100 - Bucket List of the Dead - 05v2 (1080p) [A1B2C3D4]",
         "zom 100 - bucket list of the dead", 5},
    Read{"[SubsPlease] Fate strange Fake - 00 (1080p) [12345678]", "fate strange fake", 0},
    Read{"[Erai-raws] 86 - 05 [1080p][Multiple Subtitle]", "86", 5},
    Read{"[Erai-raws] Kaijuu 8 Gou - 05 [1080p CR WEB-DL AVC AAC][MultiSub][B1C2D3E4]", "kaijuu 8 gou", 5},
    Read{"[Erai-raws] Kusuriya no Hitorigoto - 12v2 [1080p][Multiple Subtitle]", "kusuriya no hitorigoto",
         12},
    Read{"[HorribleSubs] 22_7 - 05 [1080p]", "22 7", 5},
    Read{"[HorribleSubs] One Piece - 899 [720p]", "one piece", 899},
    Read{"[HorribleSubs] Boku no Hero Academia - 48.5 [1080p]", "boku no hero academia", 48, 1, 500},
    Read{"[HorribleSubs] Boku no Hero Academia - 20.5 [1080p]", "boku no hero academia", 20, 1, 500},
    Read{"[Judas] Show (Season 2) - 05 [1080p][HEVC x265 10bit]", "show", 5, 2},
    Read{"[Judas] Fruits Basket (2019) - S01E05", "fruits basket", 5, 1, 0, 0, 2019},
    Read{"[Group] Hunter x Hunter (2011) - 148 [1080p]", "hunter x hunter", 148, 1, 0, 0, 2011},
    Read{"[Coalgirls]_K-On!!_05_(1920x1080_Blu-Ray_FLAC)_[CB1A4D5B]", "k-on!!", 5},
    Read{"[gg]_Steins;Gate_0_-_05_[8A1B2C3D]", "steins;gate 0", 5},
    Read{"[UTW-Mazui]_Toaru_Kagaku_no_Railgun_S_-_05v0_[720p][0A1B2C3D]", "toaru kagaku no railgun s", 5},
    Read{"[Exiled-Destiny]_Seikai_no_Monshou_Ep05v2_(F4E1CE0B)", "seikai no monshou", 5},
    Read{"[DeadFish] Zankyou no Terror - 01-02 [720p][AAC]", "zankyou no terror", 1, 1, 0, 2},
    Read{"[Group] Detective Conan - 1080 [1080p]", "detective conan", 1080},
    Read{"[Group] Eyeshield 21 145 [480p]", "eyeshield 21", 145},
    Read{"[Group] Cyborg 009 05 [480p]", "cyborg 009", 5},
    Read{"Mob.Psycho.100.S03E05.1080p.WEB.H264-SENPAI", "mob psycho 100", 5, 3},
    Read{"Kaiju.No.8.S01E05.The.Defense.Force.Exam.1080p.CR.WEB-DL.AAC2.0.H.264-VARYG", "kaiju no 8", 5},
    Read{"Kaiju.No.8.S01E05-GRP", "kaiju no 8", 5},
    Read{"86.EIGHTY-SIX.S01E05.1080p.BluRay.Opus2.0.x265", "86 eighty-six", 5},
    Read{"Frieren.S01E01-E04.1080p.WEB-DL.DUAL.AAC2.0.H.264", "frieren", 1, 1, 0, 4},
    Read{"Show.S01E01E02.1080p.WEB.x264", "show", 1, 1, 0, 2},
    Read{"Mushoku Tensei - S02E00 - Guardian Fitz", "mushoku tensei", 0, 2},
    Read{"Show - S00E02 - Recap", "show", 2, 0},
    Read{"Show - SP01 [1080p]", "show", 1, 0},
    Read{"Re:Zero - 2016 Special - 03", "re:zero - 2016 special", 3},
    // --- French groups ---
    Read{"[Kaerizaki-Fansub] One Piece 1015 VOSTFR FHD (1920x1080)", "one piece", 1015},
    Read{"[Tsundere-Raws] 86 - Eighty Six - 05 VOSTFR [CR 1080p]", "86 - eighty six", 5},
    Read{"Naruto Shippuden 05 VOSTFR [720p]", "naruto shippuden", 5},
    Read{"Naruto 03 - Room 10", "naruto", 3},
    Read{"Naruto 03 - 10 Years Later", "naruto", 3},
    Read{"Albator 84 05 VF", "albator 84", 5},
    Read{"Ulysse 31 - 05 - VF DVDRip", "ulysse 31", 5},
    Read{"Cyborg 009 - 12 VOSTFR", "cyborg 009", 12},
    Read{"Nicky Larson - 1x05 - Le prix de 3 vies", "nicky larson", 5},
    Read{"Jujutsu Kaisen - Saison 2 - 05 VOSTFR 1080p", "jujutsu kaisen - saison 2", 5},
    Read{"Zom 100 - Bucket List of the Dead 11 VOSTFR 1080p", "zom 100 - bucket list of the dead", 11},
    Read{"Show OAV 1 VOSTFR", "show oav", 1},
    // --- Chinese groups ---
    Read{"[VCB-Studio] Mob Psycho 100 [01][Ma10p_1080p][x265_flac_aac]", "mob psycho 100", 1},
    Read{"[VCB-Studio] 86 [01][Ma10p_1080p][x265_flac]", "86", 1},
    Read{"[VCB-Studio] Kaiju No. 8 [01][Ma10p_1080p][x265_flac]", "kaiju no 8", 1},
    Read{"[VCB-Studio] Show 2 [12 END][Ma10p_1080p][x265_flac]", "show 2", 12},
    Read{"[VCB-Studio] Fate Zero [00][Hi10p_1080p][x264_flac]", "fate zero", 0},
    Read{"[VCB-Studio] Strike the Blood [13(OVA)][Ma10p_1080p]", "strike the blood", 13},
    Read{"[VCB-Studio] Mob Psycho 100 [SP01][Ma10p_1080p][x265_flac]", "mob psycho 100", 1, 0},
    Read{"[Nekomoe kissaten][Sousou no Frieren][05][1080p][JPSC]", "sousou no frieren", 5},
    Read{"[Nekomoe kissaten&LoliHouse] Sousou no Frieren - 05 [WebRip 1080p HEVC-10bit AAC ASSx2]",
         "sousou no frieren", 5},
    Read{"[Sakurato][Mob Psycho 100 III][05v2][AVC-8bit 1080p AAC][CHS]", "mob psycho 100 iii", 5},
    Read{"【喵萌奶茶】★10月新番★[葬送的芙莉莲][05][1080p][简日双语]", "葬送的芙莉莲", 5},
    Read{"[桜都字幕组][鬼灭之刃 柱训练篇][第05话][BIG5][1080P]", "鬼灭之刃 柱训练篇", 5},
    Read{"[DMG][One Piece][1080][1080P][BIG5]", "one piece", 1080},
    Read{"[DMG][86][01-02][720P][GB]", "86", 1, 1, 0, 2},
    Read{"[HYSUB]Show 3[05][BIG5_MP4][1280X720]", "show 3", 5},
    Read{"[Group][Show][S2][05][1080p]", "show", 5, 2},
    Read{"[Lilith-Raws] Mob Psycho 100 S03 - 05 [Baha][WEB-DL][1080p][AVC AAC][CHT][MP4]", "mob psycho 100",
         5, 3},
    // --- A number in brackets after the one of the episode: codec, bit depth, total ---
    Read{"[Group] Show 05 [264][AAC]", "show", 5},
    Read{"[Group] Show 05 [10][1080p]", "show", 5},
    Read{"[Group] Show 05 [12]", "show", 5},
    Read{"[Group] Show 12 [265][FLAC]", "show", 12},
    Read{"[Group] Show 1-05 [10][1080p]", "show", 5},
    Read{"05 [10][1080p]", "my show", 5},
    Read{"[Group] 07 Ghost [05][1080p]", "07 ghost", 5},
    Read{"[Group] 07 Ghost [10][1080p]", "07 ghost", 10},
    Read{"[Group] Show 02 [05][1080p]", "show 02", 5},
    Read{"[Group] One Piece [264][1080p]", "one piece", 264},
    Read{"[Group] Eyeshield 21 [145][480p]", "eyeshield 21", 145},
    Read{"[VCB-Studio] Mob Psycho 100 [10][Ma10p_1080p]", "mob psycho 100", 10},
    // --- The number first, a number in the title of the episode ---
    Read{"02 - Beta", "my show", 2},
    Read{"03 - The 7 Blades", "my show", 3},
    Read{"03 - 7 Blades", "my show", 3},
    Read{"13 - The 7 Blades", "my show", 13},
    Read{"13 - The Last Battle Part 2", "my show", 13},
    Read{"03. The 7 Blades", "my show", 3},
    Read{"13. The 7 Blades", "my show", 13},
    Read{"03 The 7 Blades", "my show", 3},
    Read{"07 Ghost 12", "07 ghost", 12},
    Read{"Zom 100 - Bucket List 11 - The 7 Kings", "zom 100 - bucket list", 11},
    Read{"86 - Eighty Six 10", "86 - eighty six", 10},
    Read{"Persona 5 - The Animation 10 [1080p]", "persona 5 - the animation", 10},
    Read{"01 - Dragon Ball - 05", "01 - dragon ball", 5},
    Read{"Show - 105 - The Number 23", "show", 105},
    // --- Two numbers joined by "-": what the name alone says (episodes_test.cpp for what the folder says)
    // ---
    Read{"Show 1-05", "show", 5},
    Read{"Show 1-01", "show", 1},
    Read{"Show 1-12", "show", 12},
    Read{"Show 2-02 [1080p]", "show", 2, 2},
    Read{"Show 1-05v2 [1080p]", "show", 5},
    Read{"Show 1-12.5 [1080p]", "show", 12, 1, 500},
    Read{"Show - 1-05 - The 7 Blades", "show", 5},
    Read{"Show - 1-05 - 7 Blades", "show", 5},
    Read{"Show 1-05 - Room 10", "show", 5},
    Read{"Show Season 1-05", "show", 5},
    Read{"Show Season 02-05", "show", 5, 2},
    Read{"Show Saison 2-05 VOSTFR", "show", 5, 2},
    Read{"[Group] Show [2-05][1080p]", "show", 5, 2},
    Read{"[Group][Show][2-05][1080p]", "show", 5, 2},
    Read{"2-05", "my show", 5, 2},
    Read{"2-05 - The 7 Blades", "my show", 5, 2},
    Read{"02-01", "my show", 1, 2},
    Read{"Show 0-02", "show", 2, 0},
    // A season named before the word "Season": the two numbers are the episodes of the file.
    Read{"Show Final Season 03-04", "show final season", 3, 1, 0, 4},
    Read{"Show 2nd Season 03-04 [1080p]", "show 2nd season", 3, 1, 0, 4},
    Read{"Show Second Season 12-13", "show second season", 12, 1, 0, 13},
    Read{"Show 2e Saison 03-04 VOSTFR", "show 2e saison", 3, 1, 0, 4},
    Read{"Show Dernière Saison 03-04", "show dernière saison", 3, 1, 0, 4},
    Read{"Show S2 Season 03-04", "show s2 season", 3, 1, 0, 4},
    Read{"Show Season 01-02", "show", 2},
    Read{"Mob Psycho 100 Season 03-04", "mob psycho 100", 4, 3},
    Read{"Show 24-24", "show", 24},
    Read{"Show 01-02", "show", 1, 1, 0, 2},
    Read{"Show 9-10", "show", 9, 1, 0, 10},
    Read{"Show S2 01-02 [1080p]", "show", 1, 2, 0, 2},
    Read{"[Group] Show 01-12 batch [1080p]", "show", 1, 1, 0, 12},
    Read{"[Group] Show - 01-12 [Batch][1080p]", "show", 1, 1, 0, 12},
    Read{"Show S01E01-E02", "show", 1, 1, 0, 2},
    Read{"Show 05 4-3 VOSTFR", "show", 5},
    Read{"Show 05 AAC 5-1", "show", 5},
    Read{"Show 05 1080p DTS-HD MA 7-1 x264", "show", 5},
    Read{"Show 05 FLAC 2-0 [1080p]", "show", 5},
    Read{"Show 2-05 E-AC3 5-1", "show", 5, 2},
    Read{"Show 5-1", "show", 1, 5},
    // --- What looks like a number and is not one ---
    Read{"3x3 Eyes - 05", "3x3 eyes", 5},
    Read{"2.43 Seiin Koukou Danshi Volley-bu - 05", "2.43 seiin koukou danshi volley-bu", 5},
    Read{"Lucky ★ Star - 05", "lucky ★ star", 5},
    Read{"Dororo 2019 - 05 [1080p]", "dororo 2019", 5},
    Read{"Show 05 [1080]", "show", 5},
    Read{"Show 05 (1)", "show", 5},
    Read{"Show 05 1080 x264", "show", 5},
    Read{"Show 105 720 VOSTFR", "show", 105},
    Read{"Detective Conan 1080 VOSTFR", "detective conan", 1080},
    Read{"Show 05 60 fps", "show", 5},
    Read{"Show 05 23.976 FPS VOSTFR", "show", 5},
    Read{"Show 1 of 12", "show", 1},
    Read{"Show 01 of 12 VOSTFR 1080p", "show", 1},
    Read{"Show 1 of 12 - The Last 7", "show", 1},
    Read{"The Best of 7 - 05", "the best of 7", 5},
    // --- "1 of 12" beside another number: the one the name writes as the episode ---
    Read{"Cowboy Bebop - 12 - Jupiter Jazz Part 1 of 2", "cowboy bebop", 12},
    Read{"Cowboy Bebop 12 - Jupiter Jazz Part 1 of 2", "cowboy bebop", 12},
    Read{"[Group] Show - 05 - The Trial 2 of 3 [1080p]", "show", 5},
    Read{"Show 05 - The Trial Part 2 of 3", "show", 5},
    Read{"Show #05 The Trial 1 of 2", "show", 5},
    Read{"13 - The Last Battle Part 1 of 2", "my show", 13},
    Read{"Show Part 1 of 2 - 05 VOSTFR", "show part 1 of 2", 5},
    Read{"Show Part 1 of 2 [05][1080p]", "show part 1 of 2", 5},
    Read{"[Group] Show 05 [1 of 2]", "show", 5},
    Read{"Show - Episode 3 of 12", "show", 3},
    Read{"Show Ep. 3 of 12", "show", 3},
    Read{"Show S01 Episode 03 of 12", "show", 3},
    Read{"Show S2 1 of 12", "show", 1, 2},
    Read{"Show OVA 1 of 2 [1080p]", "show ova", 1},
    Read{"Show - The Trial 1 of 12", "show - the trial", 1},
    // --- "2 of 12", then a title that holds a number ---
    Read{"Show 02 of 12 The War Part 1", "show", 2},
    Read{"[Grp]_Show_03_of_12_The_War_Part_2", "show", 3},
    Read{"Show 2 of 12 Apollo 13", "show", 2},
    Read{"86 1 of 12 The War Part 1", "86", 1},
    Read{"Show Part 1 of 2 05", "show part 1 of 2", 5},
    Read{"Show 01 of 05 - The Last Battle", "show", 1},
    Read{"Show 1 of 12 - 7 Blades", "show", 1},
    Read{"Show 1 of 12 [10][1080p]", "show", 1},
    Read{"Mob Psycho 100 1 of 12", "mob psycho 100", 1},
    // --- A dash between the season and the episode, an episode in several parts ---
    Read{"Show S01-E05 1080p", "show", 5},
    Read{"Show.S02-EP05.1080p", "show", 5, 2},
    Read{"Show - 05A", "show", 5, 1, 1},
    Read{"Show - 05b [1080p]", "show", 5, 1, 2},
    Read{"Show S01E05A 1080p", "show", 5, 1, 1},
    Read{"Show - 12Bv2", "show", 12, 1, 2},
    Read{"[Group][Show][05B][1080p]", "show", 5, 1, 2},
    Read{"Show 3D - 05", "show 3d", 5},
    Read{"Show 05 10bit", "show", 5},
    // --- "10b", the depth of the picture or of the sound, but the second part of the tenth episode ---
    Read{"Show 05 1080p 10b x265", "show", 5},
    Read{"Show 05 HEVC 10b FLAC 24b", "show", 5},
    Read{"Show 12 [10b][1080p]", "show", 12},
    Read{"Show 12 [1080p][10b]", "show", 12},
    Read{"[Group][Show][05][10b][1080p]", "show", 5},
    Read{"Mob Psycho 100 - 10b", "mob psycho 100", 10, 1, 2},
    Read{"[VCB-Studio] Mob Psycho 100 [10B][Ma10p_1080p]", "mob psycho 100", 10, 1, 2},
    Read{"[Group] Show [10b][1080p]", "show", 10, 1, 2},
    Read{"[Group][Mob Psycho 100][10b][1080p]", "mob psycho 100", 10, 1, 2},
    Read{"Show 10B 1080p", "show", 10, 1, 2},
    Read{"Show S2 10b", "show", 10, 2, 2},
    Read{"Show 2 Episode 10b", "show 2", 10, 1, 2},
    // --- "Épisode", composed or not ---
    Read{"Naruto Épisode 05 VOSTFR", "naruto", 5},
    Read{"Naruto épisode 5", "naruto", 5},
    Read{"Naruto \xC3\x89PISODE 05", "naruto", 5},
    Read{"Naruto E\xCC\x81pisode 05", "naruto", 5},
    Read{"Naruto - \x65\xCC\x81pisode05", "naruto", 5},
    Read{"Épisode 05", "my show", 5},
};

TEST_CASE("Episode place: the number, the season and the title of real names", "[app][episodes]") {
  for (const Read& read : kRead) {
    INFO(read.stem);
    const auto place = episode_place(read.stem, kFolder);
    CHECK(place.has_value());
    if (!place) continue;
    CHECK(place->series == read.series);
    CHECK(place->year == read.year);
    CHECK(place->season == read.season);
    CHECK(place->episode == read.episode);
    CHECK(place->part == read.part);
    CHECK(place->last == (read.last > 0 ? read.last : read.episode));
  }
}

// The other reading a folder can prefer (episodes_test.cpp): only where the name alone took a later number.
TEST_CASE("Episode place: the number before the title of the episode", "[app][episodes]") {
  struct Before {
    std::string_view stem;
    std::string_view series;
    int episode = 0;
  };
  for (const Before& read : std::array{
           Before{"12 - Jupiter Jazz 1", "my show", 12}, Before{"003 - Team 7", "my show", 3},
           Before{"24 - Apollo 13 VOSTFR [1080p]", "my show", 24}, Before{"12 - 7 Blades", "my show", 12},
           Before{"Naruto 012 - Room 10", "naruto", 12}, Before{"86 - Eighty Six 10", "my show", 86}}) {
    INFO(read.stem);
    const auto place = place_before_title(read.stem, kFolder);
    CHECK(place.has_value());
    if (!place) continue;
    CHECK(place->series == read.series);
    CHECK(place->episode == read.episode);
  }
  for (const std::string_view stem :
       {"01 - Room 10", "13 - The Last Battle Part 2", "Naruto - 003 - Team 7", "Show - 05", "86 - 12 VOSTFR",
        "Show S01E12 - Jupiter Jazz 1", "E12 - Jupiter Jazz 1", "Suzume (2022)"}) {
    INFO(stem);
    CHECK_FALSE(place_before_title(stem, kFolder));
  }
}

// The titles of the home screen, of "Next episode" and of the window: cut out of the same names, they must
// tell one episode from another.
TEST_CASE("The title shown for a real name reads as the same episode", "[app][episodes]") {
  for (const Read& read : kRead) {
#ifdef _WIN32
    // No file has such a name there: the path takes what follows the colon for a stream of the file "Re".
    if (read.stem.contains(':')) continue;
#endif
    const std::filesystem::path file = core::path_from_utf8(std::string("/anime/") + std::string(kFolder) +
                                                            "/" + std::string(read.stem) + ".mkv");
    const std::string title = recent_title(file);
    INFO(read.stem << " -> " << title);
    const auto place = episode_place(title, kFolder);
    CHECK(place.has_value());
    if (!place) continue;
    CHECK(place->series == read.series);
    CHECK(place->season == read.season);
    CHECK(place->episode == read.episode);
    CHECK(place->part == read.part);
    CHECK(place->last == (read.last > 0 ? read.last : read.episode));
  }
}

TEST_CASE("Episode place: a film or a bonus without a number has none", "[app][episodes]") {
  for (const std::string_view stem :
       {"Kimi no Na wa 2016 1080p BluRay", "[Group] Suzume no Tojimari (2022) [BD 1080p]",
        "Jujutsu Kaisen 0 2021 1080p BluRay x264", "[VCB-Studio] Show [OVA][Ma10p_1080p]", "2012",
        "Title.1080p.WEB-DL.DDP5.1.H.264-GRP", "Show S2 [1080p]"}) {
    INFO(stem);
    CHECK_FALSE(episode_place(stem, kFolder));
  }
}

TEST_CASE("Episode name: a film's year in parentheses", "[app][episodes]") {
  struct Film {
    std::string_view stem;
    std::string_view title;
    int year = 0;
  };
  for (const Film& film :
       std::array{Film{"Kimi no Na wa (2016) [BD 1080p]", "Kimi no Na wa", 2016},
                  Film{"[Group] Suzume no Tojimari (2022) [BD 1080p]", "Suzume no Tojimari", 2022},
                  Film{"Your Name (2016) 1080p BluRay x264", "Your Name", 2016},
                  Film{"Blade Runner 2049 (2017) [1080p]", "Blade Runner 2049", 2017},
                  Film{"Your.Name.2016.1080p.BluRay", "Your Name", 2016},
                  Film{"Suzume (2022) [1080p] [BluRay] [5.1] [YTS.MX]", "Suzume", 2022},
                  Film{"The Menu (2022) [1080p]", "The Menu", 2022},
                  Film{"The.Lorax.2012.DVDRip.XviD.AC3.Hive-CM8", "The Lorax", 2012},
                  Film{"Akira 1988 1080p BluRay x265 10b", "Akira", 1988},
                  Film{"Akira (1988) [10b][1080p]", "Akira", 1988},
                  Film{"Ghost in the Shell 1995 BluRay 1080p 24b FLAC", "Ghost in the Shell", 1995}}) {
    INFO(film.stem);
    CHECK(episode_name(film.stem, kFolder) ==
          EpisodeName{.title = std::string(film.title), .episode = 1, .film = true, .year = film.year});
  }
  // The year of a series before what is not an episode of it.
  for (const std::string_view stem :
       {"Soma (2015) - Menu", "Show (2019) NCOP1 [1080p]", "(2016) [1080p]", "Show (2019) NCOP1a [1080p]",
        "[VCB-Studio] Show (2019) [NCOP][Ma10p_1080p]", "[VCB-Studio] Show (2019) [NCED_EP03][Ma10p_1080p]",
        "[VCB-Studio] Show (2019) [Menu01][Ma10p_1080p]", "[VCB-Studio] Show (2019) [PV01][Ma10p_1080p]",
        "[VCB-Studio] Show (2019) [OVA][Ma10p_1080p]", "[Group] Show (2019) [OAD]", "Show (2019) [SP][1080p]",
        "Show (2019) [CM Collection][1080p]", "Show (2019) [Trailer 2]", "Show (2019) [Extras] [1080p]",
        "[Group] Show (2019) [Creditless OP][1080p]", "[Group] Show (2019) [Clean Opening]",
        "Show 2019 NCOP 1080p"}) {
    INFO(stem);
    CHECK_FALSE(episode_name(stem, kFolder));
  }
}

// The layout of media libraries: the title is the folder's above the season's.
TEST_CASE("Episode name: a folder that only says the season leaves the title to the one above",
          "[app][episodes]") {
  struct InFolder {
    std::string_view file;
    EpisodeName name;
  };
  const std::array kInFolders = {
      InFolder{"/anime/Frieren/Season 1/S01E05.mkv", {"Frieren", 1, 5}},
      InFolder{"/anime/Frieren/Season 01/05.mkv", {"Frieren", 1, 5}},
      InFolder{"/anime/Frieren/Season 1/05 - Phantoms of the Dead.mkv", {"Frieren", 1, 5}},
      InFolder{"/anime/Frieren/Saison 2/Episode 05.mkv", {"Frieren", 2, 5}},
      InFolder{"/anime/[Group] Frieren (BD 1080p)/S02 [1080p]/05.mkv", {"Frieren", 2, 5}},
      InFolder{"/anime/Frieren/2nd Season/05.mkv", {"Frieren", 2, 5}},
      // The season written in the name wins over the folder's.
      InFolder{"/anime/Frieren/Season 1/S02E05.mkv", {"Frieren", 2, 5}},
      InFolder{"/anime/Frieren/Season 1/Dandadan - 05.mkv", {"Dandadan", 0, 5}},
      InFolder{"/anime/Frieren/Specials/S00E02.mkv",
               {.title = "Frieren", .season = 0, .episode = 2, .special = true}},
      InFolder{"/anime/Frieren/Specials/02.mkv",
               {.title = "Frieren", .season = 0, .episode = 2, .special = true}},
      InFolder{"/anime/Special A/05.mkv", {"Special A", 0, 5}},
  };
  for (const InFolder& one : kInFolders) {
    INFO(one.file);
    CHECK(file_episode_name(core::path_from_utf8(one.file)) == one.name);
  }
  // No title above either: nothing is asked for a season's name.
  for (const std::string_view file :
       {"/Season 1/S01E05.mkv", "Season 1/S01E05.mkv", "/anime/Frieren/Season 1/Specials/S00E01.mkv"}) {
    INFO(file);
    CHECK_FALSE(file_episode_name(core::path_from_utf8(file)));
  }
}

TEST_CASE("Episode name: online, only an episode that a single number names", "[app][episodes]") {
  CHECK(episode_name("[VCB-Studio] Mob Psycho 100 [01][Ma10p_1080p]") == EpisodeName{"Mob Psycho 100", 0, 1});
  CHECK(episode_name("[Judas] Show (Season 2) - 05 [1080p]") == EpisodeName{"Show", 2, 5});
  CHECK(episode_name("Show 2-05 [1080p]") == EpisodeName{"Show", 2, 5});
  CHECK(episode_name("Show Season 12-05") == EpisodeName{"Show", 12, 5});
  for (const std::string_view stem :
       {"Fate Strange Fake - 00", "Show.S02E00.1080p", "Show.S01E01E02.1080p", "Show - 01-02",
        "[VCB-Studio] Mob Psycho 100 [SP01][Ma10p_1080p]", "Kaiju.No.8.S01E01E02.1080p",
        // "13" and "88" are the title's: a folder is ordered all the same, nothing is asked online.
        "Golgo 13-05", "Area 88-05 [1080p]", "Show 01-12 batch"}) {
    INFO(stem);
    CHECK_FALSE(episode_name(stem));
  }
}

}  // namespace
}  // namespace kirari::app::play
