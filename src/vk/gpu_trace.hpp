#pragma once

// The GPU trace of the Vulkan backend: GPU time by pass, from timestamp queries. Compiled in
// only with REGFX_GPU_TRACE=ON (REGFX_ENABLE_GPU_TRACE); see DX12GpuTrace for its D3D12 twin.

#if defined(REGFX_ENABLE_GPU_TRACE)

#include "api.hpp"

#include <util.hpp>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__ANDROID__)
#include <android/log.h>
#include <sys/system_properties.h>
#endif

namespace regfx {

/// GPU time by pass, from timestamp queries (off by default). Turned on by
/// REGFX_GPU_TRACE=<command buffers per report> in the environment or, on Android, where an
/// application is given no environment, by the system property debug.regfx.gpu_trace (set
/// before the application starts: `adb shell setprop debug.regfx.gpu_trace 120`).
///
/// A command buffer marks the start of a span wherever what it does changes - a render pass
/// begins or ends, a blit or compute pass begins - and the time to the next mark is that
/// span's. Unlike DX12GpuTrace there is no mark inside a render pass: on a tiling GPU a pass is
/// drawn tile by tile after it is recorded, so a timestamp between two draws means nothing,
/// and asking for one may make the driver draw the whole pass in system memory instead, which
/// is the very cost being measured. What a pass draws with is counted instead: its draws by
/// program, and how much of its target its render area covers.
///
/// The marks of a buffer are read back when it is next reset or begun, which a caller only
/// does once the GPU has run it. Summed over the device and printed - to logcat on Android,
/// to stderr elsewhere - every so many buffers.
class VKGpuTrace {
public:
  static constexpr uint32_t MAX_MARKS = 1024;

  struct Span {
    std::string key;
    uint32_t draws = 0;
    uint64_t instances = 0;
    uint64_t area_pixels = 0;   // the render area of a pass
    uint64_t target_pixels = 0; // and the whole of its target
    std::vector<std::pair<std::string, uint32_t>> programs; // draws by program label
  };

  bool enabled = false;
  uint32_t report_every = 0;
  /// Also a mark wherever a render pass changes program (REGFX_GPU_TRACE_DRAWS=1, Android:
  /// debug.regfx.gpu_trace_draws). Timed by program, at the price the class describes: on a
  /// tiling GPU the pass may be drawn otherwise than it is without them. For which program a
  /// pass spends its time on, not for how long the pass takes.
  bool marks_in_passes = false;
  /// Programs whose draws are not issued (REGFX_GPU_TRACE_SKIP, Android:
  /// debug.regfx.gpu_trace_skip; labels separated by commas). An experiment, not a view: the
  /// time a pass loses without them is what they cost it, which on a tiling GPU no timestamp
  /// can say. What is drawn is then wrong, of course.
  std::vector<std::string> skipped_programs;
  /// Every scissor cut down to its first pixel (REGFX_GPU_TRACE_SCISSOR=1, Android:
  /// debug.regfx.gpu_trace_scissor). An experiment too: the draws and every change of state
  /// stay, the pixels go, so what a pass still takes is what its draws cost apart from filling.
  bool pixel_scissors = false;

  auto skips(const std::string& label) const -> bool {
    return !skipped_programs.empty() && std::find(skipped_programs.begin(), skipped_programs.end(), label) != skipped_programs.end();
  }

  /// What turns the trace on: <= 0 when nothing does.
  static auto text(const char* env_name, const char* property) -> std::string {
    if (const char* env = std::getenv(env_name); env && *env) return env;
#if defined(__ANDROID__)
    char value[PROP_VALUE_MAX] = {};
    if (__system_property_get(property, value) > 0) return value;
#else
    (void)property;
#endif
    return {};
  }

  static auto setting(const char* env_name = "REGFX_GPU_TRACE", const char* property = "debug.regfx.gpu_trace") -> int {
    if (const char* env = std::getenv(env_name); env && *env) return std::atoi(env);
#if defined(__ANDROID__)
    char value[PROP_VALUE_MAX] = {};
    if (__system_property_get(property, value) > 0) return std::atoi(value);
#else
    (void)property;
#endif
    return 0;
  }

  /// `period`: VkPhysicalDeviceLimits::timestampPeriod. `valid_bits`: the queue family's
  /// timestampValidBits; 0 means it has no timestamps, and the trace stays off.
  void init(float period, uint32_t valid_bits) {
    const int every = setting();
    if (every <= 0) return;
    if (valid_bits == 0 || period <= 0.0f) {
      print("regfx gpu trace: the queue has no timestamps; the trace is off");
      return;
    }
    ms_per_tick = static_cast<double>(period) / 1e6;
    valid_mask = valid_bits >= 64 ? ~uint64_t(0) : (uint64_t(1) << valid_bits) - 1;
    report_every = static_cast<uint32_t>(every);
    marks_in_passes = setting("REGFX_GPU_TRACE_DRAWS", "debug.regfx.gpu_trace_draws") > 0;
    pixel_scissors = setting("REGFX_GPU_TRACE_SCISSOR", "debug.regfx.gpu_trace_scissor") > 0;
    if (pixel_scissors) print("regfx gpu trace: every scissor is one pixel");
    const std::string skip = text("REGFX_GPU_TRACE_SKIP", "debug.regfx.gpu_trace_skip");
    for (size_t start = 0; start < skip.size();) {
      const size_t comma = std::min(skip.find(',', start), skip.size());
      if (comma > start) skipped_programs.emplace_back(skip.substr(start, comma - start));
      start = comma + 1;
    }
    for (const std::string& program : skipped_programs) {
      print("regfx gpu trace: the draws of %s are skipped", program.c_str());
    }
    enabled = true;
    print("regfx gpu trace: on, a report every %u command buffers (%.3f ns per tick)%s", report_every,
          static_cast<double>(period), marks_in_passes ? ", timed by program inside passes" : "");
  }

  /// `ticks` has one more entry than `spans`: the mark that ended the last of them.
  void collect(const std::vector<Span>& spans, const uint64_t* ticks) {
    if (spans.empty()) return;
    std::lock_guard lock(mutex);
    const auto at = [&](size_t i) { return ticks[i] & valid_mask; };
    const uint64_t first = at(0), last = at(spans.size());
    if (last < first) return; // (wrapped around, or the buffer never ran)
    for (size_t i = 0; i < spans.size(); i++) {
      if (at(i + 1) < at(i)) continue;
      const Span& span = spans[i];
      Stat& stat = stats[span.key];
      stat.ms += static_cast<double>(at(i + 1) - at(i)) * ms_per_tick;
      stat.spans++;
      stat.draws += span.draws;
      stat.instances += span.instances;
      stat.area_pixels += span.area_pixels;
      stat.target_pixels += span.target_pixels;
      for (const auto& [program, draws] : span.programs) {
        stat.programs[program] += draws;
      }
    }
    total_ms += static_cast<double>(last - first) * ms_per_tick;
    if (++buffers >= report_every) {
      report();
    }
  }

  static void print(const char* format, ...) {
    va_list args;
    va_start(args, format);
#if defined(__ANDROID__)
    __android_log_vprint(ANDROID_LOG_INFO, "regfx", format, args);
#else
    std::vfprintf(stderr, format, args);
    std::fputc('\n', stderr);
    std::fflush(stderr);
#endif
    va_end(args);
  }

private:
  struct Stat {
    double ms = 0.0;
    uint64_t spans = 0;
    uint64_t draws = 0;
    uint64_t instances = 0;
    uint64_t area_pixels = 0;
    uint64_t target_pixels = 0;
    std::unordered_map<std::string, uint64_t> programs;
  };

  /// The programs a pass drew with most, by draws, as "label xN, ...".
  static auto topPrograms(const Stat& stat, double n) -> std::string {
    constexpr size_t SHOWN = 4;
    std::vector<std::pair<std::string, uint64_t>> rows(stat.programs.begin(), stat.programs.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    std::string out;
    for (size_t i = 0; i < rows.size() && i < SHOWN; i++) {
      char part[160];
      std::snprintf(part, sizeof(part), "%s%s x%.1f", i ? ", " : "", rows[i].first.empty() ? "?" : rows[i].first.c_str(),
                    static_cast<double>(rows[i].second) / n);
      out += part;
    }
    if (rows.size() > SHOWN) out += regfx::format(", +{} more", rows.size() - SHOWN);
    return out;
  }

  void report() {
    std::vector<std::pair<std::string, Stat>> rows(stats.begin(), stats.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    const double n = static_cast<double>(buffers);
    print("regfx gpu trace: %u command buffers, %.3f ms GPU each, %.1f ms in all", buffers, total_ms / n, total_ms);
    print("  %8s %6s %7s %7s %8s %6s  %s", "ms", "%", "spans", "draws", "inst", "area%", "pass  (per buffer)");
    for (const auto& [key, stat] : rows) {
      const double area = stat.target_pixels ? 100.0 * static_cast<double>(stat.area_pixels) / static_cast<double>(stat.target_pixels) : 0.0;
      print("  %8.3f %5.1f%% %7.2f %7.1f %8.1f %6.1f  %s", stat.ms / n, total_ms > 0.0 ? 100.0 * stat.ms / total_ms : 0.0,
            static_cast<double>(stat.spans) / n, static_cast<double>(stat.draws) / n,
            static_cast<double>(stat.instances) / n, area, key.c_str());
      if (!stat.programs.empty()) {
        print("  %8s %6s %7s %7s %8s %6s    %s", "", "", "", "", "", "", topPrograms(stat, n).c_str());
      }
    }
    stats.clear();
    buffers = 0;
    total_ms = 0.0;
  }

  double ms_per_tick = 0.0;
  uint64_t valid_mask = ~uint64_t(0);
  std::mutex mutex;
  std::unordered_map<std::string, Stat> stats;
  uint32_t buffers = 0;
  double total_ms = 0.0;
};

} // namespace regfx

#endif
