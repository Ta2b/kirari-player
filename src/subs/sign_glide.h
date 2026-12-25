// The signs a script places picture by picture (motion tracking: one line per source, each with its own
// \pos), taken between two sources with the interpolated picture. Drawn as written, they would stay still for
// a whole source while the picture moves under them, then jump: up to half a source's motion off, 24 times a
// second.
//
// Two lines follow each other when they only differ by the numbers of their placement (position, angles,
// scales, clip, drawing, colors): each number is then taken on the way between the two. A line that animates
// by itself (\t, \move, \fad, karaoke), one without \pos or one whose text changes stays as the script says.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

struct ass_track;

namespace kirari::subs {

// A line cut into what must be equal to follow another, and what moves.
struct SignShape {
  struct Value {
    enum class Kind : unsigned char { Number, Whole, Angle, Color, Outline };
    Kind kind = Kind::Number;
    std::string_view text;  // in the line
  };
  std::string frame;  // the line, each value replaced by kValueMark
  std::vector<Value> values;
};
inline constexpr char kValueMark = '\x01';

// The shape of a line's text, which must outlive it; nothing: the line does not follow the picture.
std::optional<SignShape> sign_shape(std::string_view text);
// The line on the way between two of the same frame, at 0 to 1; nothing: they do not follow each other.
std::optional<std::string> sign_between(const SignShape& from, const SignShape& to, double at);

// During its life, the track shows at now_ms the signs on their way between from_ms and to_ms. The track is
// given back as it was: ass_render_frame keeps nothing of an event.
class SignGlide {
 public:
  SignGlide(ass_track& track, long long from_ms, long long to_ms, double at, long long now_ms);
  ~SignGlide();
  SignGlide(const SignGlide&) = delete;
  SignGlide& operator=(const SignGlide&) = delete;
  bool moves() const { return !changed_.empty(); }

 private:
  struct Changed {
    int event = 0;
    long long start = 0;
    long long duration = 0;
    char* text = nullptr;
  };
  void show(int event, long long now_ms, std::string* text);
  void hide(int event, long long now_ms);

  ass_track& track_;
  std::vector<Changed> changed_;
  std::vector<std::string> texts_;  // the lines on their way, that the events point to
};

}  // namespace kirari::subs
