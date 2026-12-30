// The lines of the on-screen statistics: a section ("Video: hevc …"), then its details, indented under it. A
// line holds one or more fields, each a label and its value; osd_text.cpp writes the labels in bold.
#pragma once

#include <string>
#include <vector>

namespace kirari::app::play {

struct OsdField {
  std::string label;  // without its colon; empty: the value alone
  std::string value;
  friend bool operator==(const OsdField&, const OsdField&) = default;
};

struct OsdLine {
  std::vector<OsdField> fields;
  bool detail = false;  // under the section before it
  friend bool operator==(const OsdLine&, const OsdLine&) = default;
};

// The chain in the statistics: models, sizes, engine.
struct ChainLines {
  std::vector<OsdLine> upscaling;
  std::string interpolation;  // the engine and its factor; empty: turned off
};

// "Video: hevc 1920x1080 · Decoder: nvdec", for the log.
std::string plain_text(const OsdLine& line);

}  // namespace kirari::app::play
