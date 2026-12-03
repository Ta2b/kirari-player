#include "subs/srt.h"

#include <catch2/catch_test_macros.hpp>

using kirari::RefusalCode;
using kirari::subs::parse_srt;
using kirari::subs::srt_text_to_ass;

TEST_CASE("parse_srt : numéros, CRLF, BOM et horodatages exacts", "[srt]") {
  const auto cues = parse_srt(
      "\xEF\xBB\xBF"
      "1\r\n"
      "00:00:01,500 --> 00:00:03,250\r\n"
      "Première ligne\r\n"
      "<i>seconde</i>\r\n"
      "\r\n"
      "2\r\n"
      "01:02:03.004 --> 01:02:04.000 X1:10 X2:20\r\n"
      "Fin\r\n");
  REQUIRE(cues);
  REQUIRE(cues->size() == 2);
  CHECK((*cues)[0].start_us == 1'500'000);
  CHECK((*cues)[0].end_us == 3'250'000);
  CHECK((*cues)[0].text == "Première ligne\n<i>seconde</i>");
  CHECK((*cues)[1].start_us == ((1 * 60 + 2) * 60 + 3) * 1'000'000LL + 4'000);
  CHECK((*cues)[1].end_us == ((1 * 60 + 2) * 60 + 4) * 1'000'000LL);
  CHECK((*cues)[1].text == "Fin");
}

TEST_CASE("parse_srt : numéros facultatifs, lignes vides en trop, fichier vide", "[srt]") {
  const auto cues =
      parse_srt("\n\n00:00:00,000 --> 00:00:01,000\nA\n\n\n\n00:00:02,000 --> 00:00:03,000\nB\n");
  REQUIRE(cues);
  REQUIRE(cues->size() == 2);
  CHECK((*cues)[1].text == "B");
  const auto empty = parse_srt("");
  REQUIRE(empty);
  CHECK(empty->empty());
}

TEST_CASE("parse_srt : les horodatages délimitent les cues, même sans ligne vide", "[srt]") {
  // Numéro collé au texte précédent, ligne vide dans un texte, texte numérique :
  // le démultiplexeur SRT de FFmpeg (lecteur actuel) lit ces fichiers ainsi.
  const auto cues = parse_srt(
      "1\n00:00:01,000 --> 00:00:02,000\nA\n"
      "2\n00:00:03,000 --> 00:00:04,000\nB1\n\nB2\n\n"
      "3\n00:00:05,000 --> 00:00:06,000\n42\n2009\n");
  REQUIRE(cues);
  REQUIRE(cues->size() == 3);
  CHECK((*cues)[0].text == "A");
  CHECK((*cues)[1].start_us == 3'000'000);
  CHECK((*cues)[1].text == "B1\nB2");
  CHECK((*cues)[2].text == "42\n2009");  // un nombre sans horodatage après lui reste du texte

  const auto bare = parse_srt("00:00:01,000 --> 00:00:02,000\nA\n00:00:03,000 --> 00:00:04,000\nB\n");
  REQUIRE(bare);
  REQUIRE(bare->size() == 2);
  CHECK((*bare)[0].text == "A");
  CHECK((*bare)[1].text == "B");
}

TEST_CASE("parse_srt : une cue à l'horodatage mal formé est écartée, pas le fichier", "[srt]") {
  std::vector<std::string> skipped;
  const auto broken = parse_srt(
      "1\n00:00:01,000 --> 00:00:02,000\nA\n\n2\n00:00:03,000 --> 00:00:04\nB\n\n3\n"
      "00:00:05,000 --> 00:00:06,000\nC\n",
      &skipped);
  REQUIRE(broken);
  REQUIRE(broken->size() == 2);
  CHECK(broken->at(0).text == "A");
  CHECK(broken->at(1).text == "C");
  REQUIRE(skipped.size() == 1);
  CHECK(skipped.front().find("ligne 6") != std::string::npos);
  // Une flèche dans un dialogue n'est pas un horodatage.
  const auto arrow = parse_srt("00:00:01,000 --> 00:00:02,000\nA --> B\n");
  REQUIRE(arrow);
  CHECK(arrow->front().text == "A --> B");
}

TEST_CASE("parse_srt : refuse un horodatage hors plage ou mal formé, avec la ligne", "[srt]") {
  const auto minutes = parse_srt("1\n00:61:00,000 --> 00:62:00,000\nA\n");
  REQUIRE_FALSE(minutes);
  CHECK(minutes.error().code == RefusalCode::SubtitleFormat);
  CHECK(minutes.error().detail.find("ligne 2") != std::string::npos);

  const auto backwards = parse_srt("00:00:05,000 --> 00:00:04,000\nA\n");
  REQUIRE_FALSE(backwards);
  CHECK(backwards.error().detail.find("fin avant début") != std::string::npos);

  const auto short_millis = parse_srt("00:00:01,5 --> 00:00:02,000\nA\n");  // entier, comme FFmpeg
  REQUIRE(short_millis);
  CHECK(short_millis->front().start_us == 1'005'000);
  CHECK_FALSE(parse_srt("00:00:01,000 -> 00:00:02,000\nA\n"));       // flèche
  CHECK_FALSE(parse_srt("00:00:01,000 --> 00:00:02,000junk\nA\n"));  // suite collée
  CHECK_FALSE(parse_srt("Bonjour\n"));
  CHECK_FALSE(parse_srt("1\n"));
}

// Audit ponytail : des « < » sans « > » avant la fin faisaient chercher le « > » jusqu'au bout pour chacun
// (quadratique : des minutes pour 1 Mo). Une balise de plus de 256 octets reste du texte.
TEST_CASE("srt_text_to_ass : une suite de « < » sans balise reste linéaire", "[srt]") {
  const std::string trap = std::string(400'000, '<') + ">";
  const std::string out = srt_text_to_ass(trap);
  CHECK(out.size() == trap.size());
  CHECK(srt_text_to_ass("<" + std::string(300, 'a') + ">x") == "<" + std::string(300, 'a') + ">x");
  CHECK(srt_text_to_ass("<i>x</i>") == "{\\i1}x{\\i0}");
}

TEST_CASE("srt_text_to_ass : styles, retours à la ligne et blocs ASS", "[srt]") {
  CHECK(srt_text_to_ass("<i>a</i> <B>b</B> <u>c</u> <s>d</s>") ==
        "{\\i1}a{\\i0} {\\b1}b{\\b0} {\\u1}c{\\u0} {\\s1}d{\\s0}");
  CHECK(srt_text_to_ass("un\ndeux\r\ntrois") == "un\\Ndeux\\Ntrois");
  CHECK(srt_text_to_ass("{\\an8}en haut") == "{\\an8}en haut");
  CHECK(srt_text_to_ass("je <3 les sous-titres") == "je <3 les sous-titres");
  CHECK(srt_text_to_ass("a < b > c") == "a < b > c");
  CHECK(srt_text_to_ass("<i>pas fermée") == "{\\i1}pas fermée");
}

// C17-02 : un bloc {…} sans balise est un commentaire pour libass, donc le texte disparaîtrait.
TEST_CASE("srt_text_to_ass : les accolades de texte sont échappées, celles des balises ASS passent",
          "[srt]") {
  CHECK(srt_text_to_ass("{Soupir} Bonjour") == "\\{Soupir} Bonjour");
  CHECK(srt_text_to_ass("{\\an8}en haut {musique}") == "{\\an8}en haut \\{musique}");
  CHECK(srt_text_to_ass("fin {") == "fin \\{");
}

// C17-03 : un SRT dont les lignes ne finissent que par '\r' se lit comme les autres.
TEST_CASE("parse_srt : fins de ligne '\\r' seules et mélangées", "[srt]") {
  for (const char* text :
       {"1\r00:00:01,000 --> 00:00:03,000\rBonjour\rtoi\r\r2\r00:00:04,000 --> 00:00:05,000\rFin\r",
        "1\r\n00:00:01,000 --> 00:00:03,000\nBonjour\rtoi\r\n\n2\n00:00:04,000 --> 00:00:05,000\rFin"}) {
    const auto cues = parse_srt(text);
    REQUIRE(cues);
    REQUIRE(cues->size() == 2);
    CHECK((*cues)[0].text == "Bonjour\ntoi");
    CHECK((*cues)[1].text == "Fin");
  }
}

TEST_CASE("srt_text_to_ass : couleurs et polices, restaurées à la fermeture", "[srt]") {
  CHECK(srt_text_to_ass("<font color=\"#FF8000\">orange</font>") == "{\\c&H0080FF&}orange{\\c}");
  CHECK(srt_text_to_ass("<font color=red>rouge</font>") == "{\\c&H0000FF&}rouge{\\c}");
  CHECK(srt_text_to_ass("<font face='Noto Sans' size=\"20\">x</font>") == "{\\fnNoto Sans\\fs20}x{\\fn\\fs}");
  // B17-03 : l'échelle HTML 1 à 7 devient des tailles lisibles, au-delà des points bornés.
  CHECK(srt_text_to_ass("<font size=\"3\">x</font>") == "{\\fs16}x{\\fs}");
  CHECK(srt_text_to_ass("<font size=\"5\">x</font>") == "{\\fs24}x{\\fs}");
  CHECK(srt_text_to_ass("<font size=\"20\">x</font>") == "{\\fs20}x{\\fs}");
  CHECK(srt_text_to_ass("<font size=\"5px\">x</font>") == "{\\fs5}x{\\fs}");
  CHECK(srt_text_to_ass("<font size=\"9999\">x</font>") == "{\\fs200}x{\\fs}");
  CHECK(srt_text_to_ass("<font size=\"+1\">x</font>") == "x");
  // B17-04 : rien de la valeur ne sort du bloc de balises.
  CHECK(srt_text_to_ass("<font face=\"a}{\\p1\">x</font>") == "x");
  CHECK(srt_text_to_ass("<font size=\"1}{\\p1\">x</font>") == "x");
  // Imbrication : la fermeture rend la couleur de la balise englobante.
  CHECK(srt_text_to_ass("<font color=\"#0000FF\">b<font color=\"#00FF00\">v</font>b</font>") ==
        "{\\c&HFF0000&}b{\\c&H00FF00&}v{\\c&HFF0000&}b{\\c}");
  // Couleur illisible : la balise est reconnue, sans effet.
  CHECK(srt_text_to_ass("<font color=\"bleu-roi\">x</font>") == "x");
}

TEST_CASE("text_track_header : un style Default et un format d'événements", "[srt]") {
  const std::string_view header = kirari::subs::text_track_header();
  CHECK(header.find("[Script Info]") != std::string_view::npos);
  CHECK(header.find("Style: Default,") != std::string_view::npos);
  CHECK(header.find("Format: Layer, Start, End, Style") != std::string_view::npos);
}

TEST_CASE("text_track_header : le bandeau est un BorderStyle 3, le contour un BorderStyle 1", "[srt]") {
  using kirari::subs::TextLook;
  const std::string_view outline = kirari::subs::text_track_header(TextLook::Outline);
  const std::string_view box = kirari::subs::text_track_header(TextLook::Box);
  CHECK(outline.find(",0,0,1,1,1,2,") != std::string_view::npos);
  CHECK(box.find(",0,0,3,3,0,2,") != std::string_view::npos);
  CHECK(box.find("[Events]") != std::string_view::npos);
  CHECK(outline == kirari::subs::text_track_header());
}
