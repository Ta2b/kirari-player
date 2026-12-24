// Launching the runs of the bench and the A/B comparator; the contract is in auto_bench_run.h.
#include "app/play/bench/auto_bench_run.h"

#include <algorithm>
#include <cctype>
#include <deque>
#include <format>
#include <fstream>
#include <system_error>

#include "app/play/bench/bench_events.h"
#include "app/play/bench/machine_calibration.h"
#include "app/play/i18n/i18n.h"
#include "app/play/settings/data_dirs.h"
#include "app/play/settings/paths.h"
#include "app/play/ui/chain_labels.h"
#include "app/play/ui/visible_error.h"
#include "core/log.h"
#include "core/process.h"
#include "core/text.h"
#include "core/utf8_path.h"
#include "core/wall_clock.h"
#include "media/bench_clip.h"

namespace kirari::app::play {

// --- Command lines of the runs ---

namespace {

// What a run gave: its reading, or why it did not give one.
struct Trial {
  std::optional<BenchReading> reading;
  bool cancelled = false;
  bool timed_out = false;
  std::chrono::milliseconds elapsed{};
  std::string why;  // a sentence for the user when there is no reading
};

// A run's window options: silent, rendered off screen at the size of the user's screen (--hidden: no window
// shows, placebo_offscreen.cpp); otherwise full screen.
void window_args(const BenchPlan& plan, std::vector<std::string>& args) {
  if (plan.silent) {
    args.emplace_back("--hidden");
    args.push_back(std::format("--window={}x{}", plan.display_width > 0 ? plan.display_width : 1920,
                               plan.display_height > 0 ? plan.display_height : 1080));
    // The calibrated screen's HDR and refresh rate: the hidden window lands on the main screen, which can be
    // another one (SDR at 60 Hz, the player on an HDR screen at 144 Hz). The grade only plays in HDR, and
    // Auto's multiplier follows the rate.
    if (!plan.display_hdr)
      args.emplace_back("--sdr");
    else if (plan.display_peak > 0.0)
      args.push_back(std::format("--display-peak={}", plan.display_peak));
    if (plan.display_hz > 0.0) args.push_back(std::format("--display-hz={:.3f}", plan.display_hz));
    return;
  }
  if (plan.fullscreen) args.emplace_back("--fullscreen");
}

}  // namespace

std::vector<std::string> bench_child_args(const BenchPlan& plan, const std::optional<Tier>& level,
                                          const std::filesystem::path& data_dir,
                                          const std::filesystem::path& out_file,
                                          const std::vector<std::string>& extra) {
  std::vector<std::string> args{
      "play",
      core::to_utf8(plan.video),
      std::format("--seconds={}", plan.seconds),
      "--mute",
      "--no-resume",
      std::format("--data-dir={}", core::to_utf8(data_dir)),
      std::format("--bench-out={}", core::to_utf8(out_file)),
      std::format("--bench-level={}", level ? std::to_string(static_cast<int>(*level)) : "auto")};
  window_args(plan, args);
  args.insert(args.end(), extra.begin(), extra.end());
  return args;
}

std::vector<std::string> variant_child_args(const BenchPlan& plan, const Variant& variant,
                                            const std::filesystem::path& data_dir,
                                            const std::filesystem::path& out_file) {
  std::vector<std::string> args{"play",
                                core::to_utf8(plan.video),
                                std::format("--seconds={}", plan.seconds),
                                "--mute",
                                "--no-resume",
                                std::format("--data-dir={}", core::to_utf8(data_dir)),
                                std::format("--bench-out={}", core::to_utf8(out_file))};
  window_args(plan, args);
  args.emplace_back("--debug");  // the compared variants are often trial options
  args.insert(args.end(), variant.args.begin(), variant.args.end());
  return args;
}

// --- A run ---

namespace {

// The run's settings could not be copied into its throwaway folder (disk full, locked file): the run does not
// play, it would have measured the default settings under the requested chain's name.
Trial unprepared(const std::string& what, const std::error_code& error) {
  const auto log = log_channel("app");
  log->warn("trial {}: settings not copied ({})", what, error.message());
  Trial trial;
  trial.why = i18n::tr_format("Test {} could not start: {}", what, error.message());
  return trial;
}

}  // namespace

std::string keep_trial_traces(const std::filesystem::path& child_data, const std::filesystem::path& crashes,
                              int index) {
  std::error_code error;
  // The child's minidumps (crash_dump.cpp) go beside the player's own, named after the run so that two runs
  // never overwrite each other.
  if (!crashes.empty()) {
    for (const auto& entry : std::filesystem::directory_iterator(child_data / "crashes", error)) {
      if (!entry.is_regular_file(error)) continue;
      std::filesystem::create_directories(crashes, error);
      std::filesystem::path name(std::format("trial-{}-", index));
      name += entry.path().filename();
      const std::filesystem::path to = crashes / name;
      std::filesystem::rename(entry.path(), to, error);
      if (error) {
        std::filesystem::copy_file(entry.path(), to, std::filesystem::copy_options::overwrite_existing,
                                   error);
      }
      if (error)
        log_channel("app")->warn("trial {}: minidump not kept ({})", index, error.message());
      else
        log_channel("app")->warn("trial {}: minidump kept in crashes as {}", index,
                                 core::to_utf8(to.filename()));
    }
  }
  // The end of its log: the "crash" line, its step and the Linux stack only went there, not to stderr.
  std::ifstream in(child_data / "kirari.log", std::ios::binary);
  std::deque<std::string> lines;
  for (std::string line; std::getline(in, line);) {
    lines.push_back(std::move(line));
    if (lines.size() > kKeptTrialLogLines) lines.pop_front();
  }
  std::string tail;
  for (const std::string& line : lines) tail += line + '\n';
  return tail;
}

namespace {

// The run's throwaway settings folder: the engines chosen by the user and the wizard already seen (otherwise
// each run would reopen the welcome screen and not move forward), then the variant's play.toml. A trial that
// says why when the folder could not be prepared.
std::optional<Trial> prepare_folder(const BenchPlan& plan, const Variant* variant,
                                    const std::filesystem::path& dir, const std::string& what) {
  std::error_code error;
  std::filesystem::create_directories(dir / "settings", error);
  if (error) return unprepared(what, error);
  if (plan.engines) {
    core::Settings engines = *plan.engines;
    engines.first_run_done = true;
    engines.first_run_step = 8;
    if (auto written = core::save_settings(dir / "settings" / "settings.toml", engines); !written)
      return unprepared(what, std::make_error_code(std::errc::io_error));
  } else if (!plan.data.empty() && std::filesystem::exists(plan.data / "settings.toml", error)) {
    // The engine chosen by the user, the one Auto compares the calibration with (calibration_host): forcing
    // CUDA when they chose Vulkan would return a measurement Auto never follows.
    std::filesystem::copy_file(plan.data / "settings.toml", dir / "settings" / "settings.toml", error);
    if (error) return unprepared(what, error);
  } else {
    // A disk full here would start the child on the welcome screen, until its delay runs out.
    std::ofstream minimal(dir / "settings" / "settings.toml");
    minimal << "version = 1\nfirst_run_done = true\nfirst_run_step = 8\n";
    minimal.flush();
    if (!minimal) return unprepared(what, std::make_error_code(std::errc::io_error));
  }
  if (variant != nullptr && !variant->settings.empty()) {
    std::filesystem::copy_file(variant->settings, dir / "settings" / "play.toml", error);
    if (error) return unprepared(what, error);
  }
  return std::nullopt;
}

// A run: the child plays, returns its reading; a missing reading is an empty run (does not hold), said in one
// sentence (what: "the "Fast" settings"). allowance: the delay on top of the run's duration.
Trial play_one(const BenchPlan& plan, const std::optional<Tier>& level, const Variant* variant, int index,
               const std::stop_token& stop, std::chrono::seconds allowance, const std::string& what,
               const std::vector<std::string>& extra = {}) {
  Trial trial;
  const std::filesystem::path dir = plan.work_dir / std::format("trial-{}", index);
  std::error_code error;
  std::filesystem::remove_all(dir, error);
  const std::filesystem::path out = dir / "measures.toml";
  if (auto refused = prepare_folder(plan, variant, dir, what)) return std::move(*refused);
  const std::chrono::seconds limit = std::chrono::seconds(plan.seconds) + allowance;
  core::ProcessSpec spec{.program = plan.executable,
                         .args = variant != nullptr
                                     ? variant_child_args(plan, *variant, dir / "settings", out)
                                     : bench_child_args(plan, level, dir / "settings", out, extra),
                         .timeout = limit};
  const auto log = log_channel("app");
  ChildTail tail;
  std::string refused;    // the refusal the child reported (bench_events.h), preferred to its last lines
  bool building = false;  // it said it builds its engines
  const auto exit = core::run_process(
      spec,
      [&](std::string_view line) {
        tail.add(line);
        log->info("trial: {}", line);
        const auto event = parse_bench_event(line);
        if (!event) return;
        if (event->event == "refusal") refused = event->detail.empty() ? event->code : event->detail;
        if (event->event == "build" && plan.shown != nullptr) {
          building = true;
          plan.shown->set_note(
              i18n::tr("Preparing the compute engines: the first time only, it can take a few minutes."));
        }
      },
      stop);
  if (building) plan.shown->set_note({});  // built: the next run measures
  const std::string problem = refused.empty() ? tail.problem() : refused;
  if (!exit) {
    log_channel("app")->warn("trial {}: {} {}", what, name(exit.error().code), exit.error().detail);
    trial.why = i18n::tr_format("Test {} could not start: {}", what, visible_error(exit.error()));
  } else {
    trial.elapsed = exit->elapsed;
    if (exit->kind == core::ExitKind::Cancelled) {
      trial.cancelled = true;
    } else if (exit->kind != core::ExitKind::Exited || exit->code != 0) {
      trial.timed_out = exit->kind == core::ExitKind::TimedOut;
      trial.why = explain_trial(what, *exit, problem, limit);
      // The child's exit code and last lines: enough to conclude without redoing the run.
      log->warn("trial {}: {}; last lines of the child:\n{}", what, core::describe(*exit), tail.text());
    } else if (auto read = load_reading(out)) {
      trial.reading = std::move(*read);
    } else {
      trial.why = explain_no_reading(what, problem);
      log->warn("trial {}: {}; last lines of the child:\n{}", what, read.error().detail, tail.text());
    }
  }
  if (!trial.why.empty()) log->warn("{}", trial.why);
  // Its folder goes; a run that failed leaves its trace first (keep_trial_traces).
  if (!trial.reading && !trial.cancelled) {
    const std::filesystem::path crashes =
        plan.diagnostics.empty() ? std::filesystem::path{} : plan.diagnostics / "crashes";
    if (const std::string kept = keep_trial_traces(dir / "settings", crashes, index); !kept.empty())
      log->warn("trial {}: end of the child's log:\n{}", what, kept);
  }
  std::filesystem::remove_all(dir, error);
  return trial;
}

std::string level_what(const std::optional<Tier>& level) {
  return level ? i18n::tr_format("of the \"{}\" settings", tier_label(*level))
               : std::string(i18n::tr("of preparation"));
}

// Does an exploration run hold? A run that returned nothing (model not found, refusal) is said in the
// report's notes: otherwise the search stops silently and Auto keeps the level's chain without anything
// explaining it. A run played on another engine than the first (a verdict that sends CUDA's chain to Vulkan)
// does not count: the result only holds for the first run's engine. A run without a reading leaves its reason
// in notes.
void keep_engine(Trial& trial, const std::string& engine, std::vector<std::string>& notes) {
  if (trial.reading && trial.reading->engine != engine) {
    log_channel("app")->warn("trial played on {} instead of {}: set aside", trial.reading->engine, engine);
    trial.reading.reset();
    trial.why = i18n::tr("A test ran on another engine than the first one: it is not counted.");
  }
  if (!trial.reading && !trial.why.empty()) notes.push_back(trial.why);
}

// The chain a run is judged on: the stages it played. An older player does not say them: asked stands for it.
ChainCandidate played_chain(const BenchReading& reading, ChainCandidate asked) {
  if (reading.played) {
    asked.span = reading.played->span;
    asked.rife = reading.played->rife;
  }
  return asked;
}

// A level's chain: Economy asks for neither SPAN nor RIFE (auto_config.cpp), the other levels for both, RIFE
// only where the display shows it.
ChainCandidate level_chain(const BenchReading& reading) {
  const bool full = reading.run.level != Tier::Economy;
  return played_chain(reading, {.span = full, .rife = full, .height = reading.work_height});
}

// A level whose interpolation this display showed nothing of: the run does not tell what the level costs on a
// faster display, which reads the same bench.toml.
bool still_level(const std::optional<BenchReading>& reading) {
  return reading && reading->run.level != Tier::Economy && !level_chain(*reading).rife;
}

// The next level to run after this reading; nothing: the climb stops.
std::optional<Tier> level_to_run(const BenchOutcome& outcome, const std::optional<BenchReading>& last) {
  const std::optional<Tier> level = next_level(outcome.runs, outcome.estimated);
  if (level && *level > outcome.estimated && still_level(last)) return std::nullopt;
  return level;
}

// Keeps the best level the runs held. Returned: its reading, which the exploration starts from; none on a
// display that shows no interpolated frame, where nothing above the estimate is kept.
std::optional<BenchReading> settle_level(BenchOutcome& outcome,
                                         const std::vector<std::optional<BenchReading>>& readings) {
  outcome.result.level = best_level(outcome.runs);
  if (std::ranges::any_of(readings, still_level)) {
    outcome.result.level = std::min(outcome.result.level, outcome.estimated);
    outcome.notes.push_back(
        i18n::tr("This display shows no interpolated frame: nothing above the card's estimate is kept."));
    return std::nullopt;
  }
  std::optional<BenchReading> base;
  for (std::size_t i = 0; i < readings.size(); ++i) {
    if (readings[i] && outcome.runs[i].level == outcome.result.level && holds(outcome.runs[i]))
      base = readings[i];
  }
  return base;
}

bool explore_held(Trial& trial, const std::string& engine, std::vector<std::string>& notes) {
  keep_engine(trial, engine, notes);
  return trial.reading && holds(judged_run(*trial.reading));
}

}  // namespace

BenchRun judged_run(const BenchReading& reading) {
  BenchRun run = reading.run;
  const ChainCandidate chain = level_chain(reading);
  run.short_of_target = !trial_holds(chain, reading, trial_target_fps(chain, run.period_us));
  return run;
}

std::expected<BenchReading, Refusal> play_variant(const BenchPlan& plan, const Variant& variant, int index,
                                                  const std::stop_token& stop,
                                                  std::chrono::seconds allowance) {
  Trial trial = play_one(plan, std::nullopt, &variant, index, stop, allowance,
                         i18n::tr_format("of the \"{}\" variant", variant.name));
  if (trial.cancelled) return refuse(RefusalCode::Cancelled, i18n::tr("evaluation cancelled"));
  if (!trial.reading) {
    Refusal refusal{
        RefusalCode::DecodeFailed,
        trial.why.empty() ? i18n::tr_format("the \"{}\" variant produced nothing", variant.name) : trial.why};
    refusal.key = std::string(trial.timed_out ? kTrialTimedOutKey : kTrialSilentKey);
    return std::unexpected(std::move(refusal));
  }
  return std::move(*trial.reading);
}

// --- A/B comparator ---

namespace {

// A compared variant's verdict, the calibration's (trial_holds): its losses per target frame, and with RIFE
// its credited frame rate.
bool compare_holds(const BenchReading& r) {
  const ChainCandidate chain =
      played_chain(r, {.span = r.work_height > 0, .rife = !r.rife_model.empty(), .height = r.work_height});
  return trial_holds(chain, r, trial_target_fps(chain, r.run.period_us));
}

}  // namespace

BenchReading worse_pass(const BenchReading& x, const BenchReading& y) {
  // Each pass judged whole, as the verdict reads it: mixing the presentations of one with the losses of the
  // other made a rate neither pass had, and the frame rate RIFE's verdict reads came from the first pass
  // only.
  const bool x_holds = compare_holds(x);
  if (x_holds != compare_holds(y)) return x_holds ? y : x;
  BenchReading out = loss_rate(y.run) > loss_rate(x.run) ? y : x;
  // Shown side by side in the report: the longer of each.
  out.run.lag_p95_us = std::max(x.run.lag_p95_us, y.run.lag_p95_us);
  out.interval_median_us = std::max(x.interval_median_us, y.interval_median_us);
  out.interval_p95_us = std::max(x.interval_p95_us, y.interval_p95_us);
  out.render_median_us = std::max(x.render_median_us, y.render_median_us);
  return out;
}

std::expected<CompareOutcome, Refusal> run_compare(const BenchPlan& plan, const Variant& a, const Variant& b,
                                                   const std::stop_token& stop,
                                                   const std::function<void(const std::string&)>& progress) {
  const Variant* order[4] = {&a, &b, &b, &a};
  std::optional<BenchReading> got[2];
  for (int index = 0; index < 4; ++index) {
    const Variant& variant = *order[index];
    if (progress) progress(i18n::tr_format("Test {}/4: {}", index + 1, variant.name));
    Trial trial = play_one(plan, std::nullopt, &variant, index, stop, plan.first_allowance,
                           i18n::tr_format("of the \"{}\" variant", variant.name));
    if (trial.cancelled) return refuse(RefusalCode::Cancelled, i18n::tr("comparison cancelled"));
    if (!trial.reading)
      return refuse(RefusalCode::DecodeFailed,
                    trial.why.empty() ? i18n::tr_format("the \"{}\" variant produced nothing", variant.name)
                                      : trial.why);
    std::optional<BenchReading>& slot = got[&variant == &a ? 0 : 1];
    slot = slot ? worse_pass(*slot, *trial.reading) : std::move(trial.reading);
  }
  const std::optional<BenchReading>& first = got[0];
  const std::optional<BenchReading>& second = got[1];
  if (!first || !second)
    return refuse(RefusalCode::DecodeFailed, i18n::tr("comparison: a variant produced nothing"));
  return CompareOutcome{.a = a, .b = b, .reading_a = *first, .reading_b = *second};
}

std::string format_compare_report(const CompareOutcome& outcome) {
  const auto line = [](const Variant& variant, const BenchReading& r) {
    return i18n::tr_format(
        "  {:<24} {:>5.1f} % lost, p95 delay {:>6.1f} ms, frame {:>6.1f} ms (p95 {:>6.1f}), compositing "
        "{:>5.1f} ms: {}\n",
        variant.name, 100.0 * loss_rate(r.run), static_cast<double>(r.run.lag_p95_us) / 1000.0,
        static_cast<double>(r.interval_median_us) / 1000.0, static_cast<double>(r.interval_p95_us) / 1000.0,
        static_cast<double>(r.render_median_us) / 1000.0,
        compare_holds(r) ? i18n::tr("holds") : i18n::tr("does not hold"));
  };
  std::string out = i18n::tr_format("Card: {}\n", outcome.reading_a.gpu) +
                    line(outcome.a, outcome.reading_a) + line(outcome.b, outcome.reading_b);
  const bool a_holds = compare_holds(outcome.reading_a);
  const bool b_holds = compare_holds(outcome.reading_b);
  if (a_holds != b_holds) {
    out += i18n::tr_format("Only \"{}\" holds.\n", a_holds ? outcome.a.name : outcome.b.name);
  } else {
    const auto delta = outcome.reading_b.interval_p95_us - outcome.reading_a.interval_p95_us;
    out += i18n::tr_format("At p95, \"{}\" is lighter by {:.1f} ms per frame.\n",
                           delta >= 0 ? outcome.a.name : outcome.b.name,
                           static_cast<double>(delta >= 0 ? delta : -delta) / 1000.0);
  }
  return out;
}

// --- Evaluating the machine ---

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
std::expected<BenchOutcome, Refusal> run_bench(const BenchPlan& plan, const std::stop_token& stop,
                                               const std::function<void(const std::string&)>& progress) {
  const auto say = [&](BenchStep step, const std::string& what, float within, const std::string& note = {}) {
    if (plan.shown != nullptr) plan.shown->set(step, what, within, note);
    if (progress) progress(step_line(step, what));
  };
  const auto log = log_channel("app");
  BenchOutcome outcome;
  std::optional<Tier> level;                          // absent: "auto", the first run
  std::vector<std::optional<BenchReading>> readings;  // one per run, like outcome.runs
  int index = 0;
  bool any_held = false;
  std::chrono::milliseconds first_elapsed{};
  for (; index <= kTierCount; ++index) {
    const bool first = outcome.runs.empty();
    const Tier current = level.value_or(outcome.estimated);  // the level played (the first run: the estimate)
    if (first) {
      say(BenchStep::Prepare, i18n::tr("preparing engines and first measurement"), 0.1F,
          i18n::tr("If this is the first time on this PC, building the engines can take several minutes."));
    } else {
      say(BenchStep::Levels, i18n::tr_format("testing the \"{}\" settings", tier_label(current)),
          std::min(0.9F, static_cast<float>(outcome.runs.size() - 1) / 3.0F));
    }
    // As long as no level has held, the result depends on this run: it gets the time it needs. Afterwards, a
    // level whose engines take too long to build is reported as untested.
    const std::chrono::seconds allowance = any_held ? plan.build_allowance : plan.first_allowance;
    Trial trial = play_one(plan, level, nullptr, index, stop, allowance, level_what(level));
    if (trial.cancelled) return refuse(RefusalCode::Cancelled, i18n::tr("evaluation cancelled"));
    if (first) {
      if (!trial.reading) return refuse(RefusalCode::DecodeFailed, trial.why);
      outcome.estimated = trial.reading->run.level;
      // The run's card, driver and engine: a level only holds for them.
      outcome.result = {
          .gpu = trial.reading->gpu, .driver = trial.reading->driver, .engine = trial.reading->engine};
      first_elapsed = trial.elapsed;
    }
    if (!first && !trial.reading && trial.timed_out && any_held) {
      outcome.notes.push_back(
          i18n::tr_format("The \"{}\" settings were not tested: their engines take long to build. Run the "
                          "optimization again to continue.",
                          tier_label(current)));
      log->warn("{}", outcome.notes.back());
      break;
    }
    keep_engine(trial, outcome.result.engine, outcome.notes);
    outcome.runs.push_back(trial.reading ? judged_run(*trial.reading)
                                         : BenchRun{.level = current});  // empty: does not hold
    readings.push_back(trial.reading);
    if (holds(outcome.runs.back())) any_held = true;
    level = level_to_run(outcome, readings.back());
    if (!level) break;
  }
  const std::optional<BenchReading> base = settle_level(outcome, readings);

  // The exploration, once the level is known: the work height above the level's as long as the machine holds,
  // then the RIFE model above the light one. The multiplier stays in Auto mode, which sets it live. A run
  // that returns nothing or does not hold stops the track. A new height builds its engine
  // (explore_allowance); if the level's engines have just been built, it waits for the next one.
  if (base && outcome.result.level != Tier::Economy && base->work_height > 0) {
    if (first_elapsed > std::chrono::seconds(plan.seconds) + std::chrono::seconds(90)) {
      outcome.notes.push_back(i18n::tr(
          "The search for a finer picture is left to the next optimization: the engines were just built."));
      log->info("{}", outcome.notes.back());
    } else {
      bool cancelled = false;
      int tried = 0;
      const auto explore = [&](const std::string& what, const std::vector<std::string>& extra) {
        say(BenchStep::Explore, i18n::tr_format("searching for a finer picture ({})", what),
            std::min(0.9F, static_cast<float>(tried) / 3.0F));
        Trial trial = play_one(plan, outcome.result.level, nullptr, ++index + tried++, stop,
                               plan.explore_allowance, i18n::tr_format("of search ({})", what), extra);
        if (trial.cancelled) {
          cancelled = true;
          return false;
        }
        return explore_held(trial, outcome.result.engine, outcome.notes);
      };
      int height = base->work_height;
      while (const auto next = next_work_height(height, kExplorationSourceHeight)) {
        if (!explore(std::format("{}p", *next), {std::format("--work-height={}", *next)})) break;
        height = *next;
        outcome.result.work_height = height;
      }
      if (!cancelled) {
        if (const auto better = next_rife_model(base->rife_model)) {
          std::vector<std::string> extra{std::format("--rife-model={}", *better)};
          if (outcome.result.work_height > 0)
            extra.push_back(std::format("--work-height={}", outcome.result.work_height));
          if (explore(*better, extra)) outcome.result.rife_model = *better;
        }
      }
      if (cancelled || stop.stop_requested())
        return refuse(RefusalCode::Cancelled, i18n::tr("evaluation cancelled"));
    }
  }
  return outcome;
}

std::expected<Evaluation, Refusal> evaluate_machine(const BenchPlan& plan,
                                                    const std::filesystem::path& data_dir,
                                                    const std::stop_token& stop,
                                                    const std::function<void(const std::string&)>& progress) {
  // Without a video, the player writes the evaluation sequence itself, once and for all (media/bench_clip.h).
  BenchPlan own = plan;
  if (own.video.empty()) {
    // Outside the roaming profile.
    own.video = local_data(data_dir) / std::string(media::kBenchClipName);
    std::error_code error;
    if (!std::filesystem::is_regular_file(own.video, error)) {
      if (plan.shown != nullptr)
        plan.shown->set(BenchStep::Prepare, i18n::tr("writing the test sequence"), 0.0F);
      if (auto written = media::write_bench_clip(own.video, {}, stop); !written)
        return std::unexpected(std::move(written.error()));
    }
  }
  auto outcome = run_bench(own, stop, progress);
  if (!outcome) return std::unexpected(std::move(outcome.error()));
  Evaluation done;
  done.result = outcome->result;
  done.result.date = core::local_today();
  done.report = format_bench_report(*outcome);
  if (const auto saved = save_bench(paths::bench(data_dir), done.result); !saved)
    done.report += i18n::tr("bench.toml: ") + saved.error().detail + "\n";
  for (const std::string& note : outcome->notes) done.report += note + "\n";
  done.outcome = std::move(*outcome);
  log_channel("app")->info("machine assessment:\n{}", done.report);  // i18n-ok: log
  return done;
}

std::string format_bench_report(const BenchOutcome& outcome) {
  std::string out = i18n::tr_format(
      "Card: {} (driver {})\nEstimated level: {}\n", outcome.result.gpu,
      outcome.result.driver.empty() ? std::string(i18n::tr("unknown")) : outcome.result.driver,
      tier_label(outcome.estimated));
  for (const BenchRun& run : outcome.runs) {
    out += i18n::tr_format("  {:<8} {:>5} presentations, {:>5.1f} % lost, p95 delay {:>6.1f} ms: {}\n",
                           tier_label(run.level), run.presents, 100.0 * loss_rate(run),
                           static_cast<double>(run.lag_p95_us) / 1000.0,
                           holds(run) ? i18n::tr("holds") : i18n::tr("does not hold"));
  }
  out += i18n::tr_format("Level kept: {}\n", tier_label(outcome.result.level));
  if (outcome.result.work_height > 0)
    out += i18n::tr_format("Exploration: the machine holds a working height of {}p.\n",
                           outcome.result.work_height);
  if (!outcome.result.rife_model.empty())
    out += i18n::tr_format("Exploration: the machine holds the {} model.\n", outcome.result.rife_model);
  return out;
}

}  // namespace kirari::app::play
