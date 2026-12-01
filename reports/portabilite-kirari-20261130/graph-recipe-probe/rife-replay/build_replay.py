#!/usr/bin/env python3
"""Relie une variante privée du moteur RIFE B2 aux objets RC115 existants, sans utiliser le GPU."""
import difflib
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess

from inventory import HERE, PRIVATE, UPGRADE

SOURCES = UPGRADE / "rc115-stack-only-candidate/src"
BASE = PRIVATE / "engine-private"
PRIVATE_COMPILE = UPGRADE / "rife-motion-b2-engine-private-v1/compile"
BUILD = UPGRADE / "build"
OUT = HERE / "build-private"
OVERLAY = OUT / "overlay/src"
BACKEND = "gpu/vulkan/backend"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Ancre non unique: {old[:120]}")
    return text.replace(old, new)


def net_code(text):
    text = replace_once(text, "  // Une estampille de fin", """  if (auto ok = append_dispatches(*recorder, inputs, outputs, stamps); !ok)
    return std::unexpected(ok.error());
  return recorder->finish();
}

Done NetEngine::append_to(Recorder& recorder, std::span<const BufferView> inputs,
                         std::span<const BufferView> outputs) const {
  if (auto ok = check_views(inputs, outputs); !ok) return ok;
  return append_dispatches(recorder, inputs, outputs, nullptr);
}

Done NetEngine::append_dispatches(Recorder& recorder, std::span<const BufferView> inputs,
                                  std::span<const BufferView> outputs, QueryPool* stamps) const {
  // Une estampille de fin""")
    text = replace_once(text, "return recorder->commands([&](VkCommandBuffer cb)", 
                        "return recorder.commands([&](VkCommandBuffer cb)")
    text = replace_once(text, "if (auto ok = recorder->dispatch(*pipelines_[k]", 
                        "if (auto ok = recorder.dispatch(*pipelines_[k]")
    text = replace_once(text, "  return recorder->finish();\n}\n\nstd::expected<void, Refusal> NetEngine::read_stamps",
                        "  return {};\n}\n\nstd::expected<void, Refusal> NetEngine::read_stamps")
    signature = """std::expected<Recording*, Refusal> NetEngine::recording(std::span<const BufferView> inputs,
                                                        std::span<const BufferView> outputs) {"""
    text = replace_once(text, signature, """Done NetEngine::check_views(std::span<const BufferView> inputs,
                            std::span<const BufferView> outputs) const {""")
    return replace_once(text, "  ++uses_;", f"""  return {{}};
}}

{signature}
  if (auto ok = check_views(inputs, outputs); !ok) return std::unexpected(ok.error());
  ++uses_;""")


def net_header(text):
    return replace_once(text, "  std::size_t recordings() const", """  // Ajoute le vrai programme à un enregistrement de composition. Ce moteur, son
  // arène et ses pipelines doivent vivre jusqu'au dernier rejeu de l'enregistrement.
  Done append_to(Recorder& recorder, std::span<const BufferView> inputs,
                 std::span<const BufferView> outputs) const;
  std::size_t recordings() const""").replace(
        "  // Lit les enregistrements du profil",
        """  Done check_views(std::span<const BufferView> inputs, std::span<const BufferView> outputs) const;
  Done append_dispatches(Recorder& recorder, std::span<const BufferView> inputs,
                         std::span<const BufferView> outputs, QueryPool* stamps) const;
  // Lit les enregistrements du profil""", 1)


def rife_header(text):
    text = replace_once(text, "  std::array<Tensor,2> diagnostic_motion_tail() const;", """  std::array<Tensor,2> diagnostic_motion_tail() const;
  const Recording* diagnostic_replay() const {
    return replays_.empty() ? nullptr : replays_.back().commands.get();
  }""")
    return replace_once(text, "  BufferView scratch(", """  enum class ReplayEncode : std::uint8_t { Both, Second, None };
  struct Replay {
    std::array<BufferView, 3> io;
    ReplayEncode encode;
    int first_block;
    std::unique_ptr<Recording> commands;
  };
  Done append_cast(Recorder& recorder, const BufferView& input);
  Done append_entry(Recorder& recorder, const BufferView& input);
  Done append_glue(Recorder& recorder, const BufferView& input, int block);
  Done append_finish(Recorder& recorder, const BufferView& input, std::span<const BufferView> outputs);
  Done append_shift(Recorder& recorder);
  std::expected<Recording*, Refusal> replay_for(const BufferView& input, std::span<const BufferView> outputs,
                                                 ReplayEncode encode, int first_block);
  void forget_destroyed();
  BufferView scratch(""").replace(
        "  std::unique_ptr<Recording> shift_;",
        """  std::uint64_t destroyed_mark_ = context_.destroyed().mark();
  std::vector<std::uint64_t> destroyed_buffers_;
  std::vector<Replay> replays_;
  std::array<std::uint64_t, 3> replay_modes_{};
  std::uint64_t replay_warm_ = 0;
  std::uint64_t replay_refusals_ = 0;
  std::unique_ptr<Recording> shift_;""", 1)


def rife_code(text):
    text = "#include <spdlog/logger.h>\n" + text
    text = replace_once(text, "RifeFusedEngine::~RifeFusedEngine() = default;", """RifeFusedEngine::~RifeFusedEngine() {
  context_.log().info("RIFE rejeu Vulkan privé : {} Both, {} Second, {} None, {} à chaud, {} refus de capture",
                      replay_modes_[0], replay_modes_[1], replay_modes_[2], replay_warm_, replay_refusals_);
}""")
    idx = text.index("std::expected<Recording*, Refusal> RifeFusedEngine::shift_encoding()")
    end = text.index("Done RifeFusedEngine::submit_net", idx)
    text = text[:idx] + """Done RifeFusedEngine::append_shift(Recorder& recorder) {
  const std::int64_t planes = std::int64_t{kFusedEncodePlanes / 2} * height_ * width_;
  const BufferView first = scratch(layout_.encode, planes, 4);
  const BufferView second = scratch(layout_.encode + static_cast<std::size_t>(first.size), planes, 4);
  const auto copy = [&](VkCommandBuffer cb) {
    const VkBufferCopy region{.srcOffset = second.offset, .dstOffset = first.offset, .size = first.size};
    context_.fn().vkCmdCopyBuffer(cb, first.buffer, first.buffer, 1, &region);
  };
  // Les deux plages résident dans le même VkBuffer, suivi en écriture par la file.
  return recorder.commands(copy, std::span(&first, 1), false);
}

std::expected<Recording*, Refusal> RifeFusedEngine::shift_encoding() {
  if (shift_) return shift_.get();
  auto recorder = Recorder::begin(context_, memory_);
  if (!recorder) return std::unexpected(recorder.error());
  if (auto ok = append_shift(*recorder); !ok) return std::unexpected(ok.error());
  auto recording = recorder->finish();
  if (!recording) return std::unexpected(recording.error());
  shift_ = std::move(*recording);
  return shift_.get();
}

""" + text[end:]
    signatures = {
        "cast": ("const BufferView& input", "input"),
        "entry": ("const BufferView& input", "input"),
        "glue": ("const BufferView& input, int k", "input, k"),
        "finish": ("const BufferView& input, std::span<const BufferView> outputs", "input, outputs"),
    }
    for name, (decl, call) in signatures.items():
        start = text.index(f"std::expected<std::unique_ptr<Recording>, Refusal> RifeFusedEngine::record_{name}(")
        end = text.index("\n}\n", start) + len("\n}\n")
        original = text[start:end]
        body = original[original.index("!recorder"):].split("\n", 1)[1]
        body = body.replace("*recorder", "recorder")
        body = body[:body.index("  return recorder->finish();")] + "  return {};\n}\n"
        text = text[:start] + f"""std::expected<std::unique_ptr<Recording>, Refusal> RifeFusedEngine::record_{name}({decl}) {{
  auto recorder = Recorder::begin(context_, memory_);
  if (!recorder) return std::unexpected(recorder.error());
  if (auto ok = append_{name}(*recorder, {call}); !ok) return std::unexpected(ok.error());
  return recorder->finish();
}}

Done RifeFusedEngine::append_{name}(Recorder& recorder, {decl}) {{
""" + body + text[end:]
    text = replace_once(text, "  const std::optional<BufferView> encoded_from =\n",
                        """  forget_destroyed();
  const int first_block = warm && warm_ready_ ? warm_blocks_ : 0;
  warm_ready_ = false;
  const std::optional<BufferView> encoded_from =
""")
    text = replace_once(text, "  auto glue = glue_for(*input,", """  const auto out_views = std::span<const BufferView>(outs).first(outputs_.size());
  const bool same_pair = encoded_from && encoded_from->buffer == input->buffer &&
                         encoded_from->offset == input->offset && encoded_from->size == input->size;
  const ReplayEncode encode = hint == Hint::TimesOnly && same_pair ? ReplayEncode::None :
                              hint == Hint::Follows && encoded_from ? ReplayEncode::Second : ReplayEncode::Both;
  if (std::ranges::none_of(pieces_, [](const auto& piece) { return piece->net().profiling(); })) {
    // Une erreur d'enregistrement laisse le chemin décomposé disponible : aucun travail n'a
    // encore été soumis. Une erreur de soumission ne rejoue pas une écriture potentiellement engagée.
    auto replay = replay_for(*input, out_views, encode, first_block);
    if (replay) {
      auto done = queue.submit(**replay);
      if (done) {
        encoded_from_ = *input;
        warm_ready_ = true;
        ++replay_modes_[static_cast<std::size_t>(encode)];
        replay_warm_ += first_block > 0;
        encodes_ += encode == ReplayEncode::Both ? 2U : encode == ReplayEncode::Second ? 1U : 0U;
      }
      return done;
    }
    ++replay_refusals_;
  }
  auto glue = glue_for(*input,""")
    text = replace_once(text, "  const int first_block = warm ? warm_blocks_ : 0;\n"
                              "  warm_ready_ = false;  // repris si la chaîne va au bout\n", "")
    return replace_once(text, "std::expected<void, Refusal> RifeFusedEngine::enqueue(",
                        (HERE / "replay_methods.inc").read_text() + "\nstd::expected<void, Refusal> RifeFusedEngine::enqueue(")


def sha(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def run(args, log, cwd=BUILD):
    with log.open("w") as stream:
        subprocess.run(args, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    directory = OVERLAY / BACKEND
    directory.mkdir(parents=True, exist_ok=True)
    b2 = json.loads((BASE / "build-v1.json").read_text())
    transforms = {"rife_fused_engine.cpp": rife_code, "rife_fused_engine.h": rife_header,
                  "net_engine.cpp": net_code, "net_engine.h": net_header}
    combined_diff = []
    for name, transform in transforms.items():
        source = (BASE / "overlay/src" if name.startswith("rife") else SOURCES) / BACKEND / name
        original = source.read_text()
        revised = transform(original)
        (directory / name).write_text(revised)
        combined_diff.extend(difflib.unified_diff(original.splitlines(True), revised.splitlines(True),
                                                  fromfile=f"a/{BACKEND}/{name}", tofile=f"b/{BACKEND}/{name}"))
    (HERE / "private-replay.patch").write_text("".join(combined_diff))
    compile_db = json.loads((BUILD / "compile_commands.json").read_text())
    stock_net = next(row for row in compile_db if row["file"].endswith("/backend/net_engine.cpp"))
    compile_commands = {name: cmd for name, cmd in b2["commands"].items() if name.endswith(".cpp")}
    compile_commands["net_engine.cpp"] = shlex.split(stock_net["command"])
    objects, command_receipt = [], {}
    for name, original in compile_commands.items():
        cmd = original[:]
        source = next(i for i, word in enumerate(cmd) if word.endswith(f"/backend/{name}"))
        if (directory / name).is_file():
            cmd[source] = str(directory / name)
        cmd.insert(1, f"-I{OVERLAY}")
        cmd = [word.replace(str(UPGRADE / "src/src"), str(SOURCES)) for word in cmd]
        obj = OUT / (name + ".o")
        cmd[cmd.index("-o") + 1] = str(obj)
        run(cmd, OUT / (name + ".log"))
        command_receipt[name] = cmd
        objects.append(obj)
    archive = OUT / "libkirari_vk_backend.a"
    shutil.copyfile(PRIVATE_COMPILE / archive.name, archive)
    run(["ar", "r", str(archive), *(str(obj) for obj in objects if obj.name != "entry.cpp.o")],
        OUT / "archive.log")
    module = OUT / "kirari_backend_vulkan.so"
    link = [str(archive) if word.endswith("/libkirari_vk_backend.a") else
            str(OUT / "entry.cpp.o") if word.endswith("/entry.cpp.o") else word for word in b2["commands"]["link"]]
    link[link.index("-o") + 1] = str(module)
    run(link, OUT / "link.log")
    command_receipt["link"] = link
    receipt = {"scope": "RIFE 4.25 B2 motion, une soumission Vulkan, build CPU, GPU non exécuté",
               "archive_sha256": sha(archive), "module_sha256": sha(module), "commands": command_receipt,
               "objects": {obj.name: sha(obj) for obj in objects}}
    (HERE / "private-build-v1.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(f"Module privé compilé {module}, SHA256 {receipt['module_sha256']}")


if __name__ == "__main__":
    main()
