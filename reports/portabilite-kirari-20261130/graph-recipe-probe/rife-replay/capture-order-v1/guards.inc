  if (!motion_ || height_ != 1088 || width_ != 1920 || plan_.blocks != 5 || pieces_.size() != 6 ||
      outputs.size() != 2 || first_block != 0) {
    return refuse(RefusalCode::ShapeInvalid, "Rejeu CUDA transcrit : variante absente des captures");
  }
#include "capture_schedule.inc"
  const std::span<const Operation> order = [&]() -> std::span<const Operation> {
    switch (encode) {
      case ReplayEncode::Both: return kBoth;
      case ReplayEncode::Second: return kSecond;
      case ReplayEncode::None: return kNone;
    }
    return {};
  }();
  if (order.empty()) return refuse(RefusalCode::InputMismatch, "Rejeu CUDA transcrit : encodage inconnu");
