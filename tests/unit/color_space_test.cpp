// Transfer functions of regfx/color_space.hpp and the headroom tone map pictures are fitted to
// an output with (ToneMapHeadroom, ColorSpaceXform::limitHeadroom): the CPU forms of what the
// image program does, and the reference tests/gpu/hdr_output.cpp checks the GPU against.

#include <regfx/color_space.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

#include "support/check.hpp"

using namespace regfx;

namespace {

void transferRoundTrips() {
  const TransferFunction curves[] = {TransferFunction::SRGB(), TransferFunction::Rec709(), TransferFunction::PQ(),
                                     TransferFunction::HLG(), TransferFunction::Gamma(2.2f)};
  for (const TransferFunction& tf : curves) {
    for (int i = 0; i <= 64; i++) {
      const float x = static_cast<float>(i) / 64.0f;
      CHECK_NEAR(tf.fromLinear(tf.toLinear(x)), x, 2e-4);
    }
  }
  // Linear 1.0 is SDR white, 203 nits (BT.2408): PQ 0.5807, and HLG's 75% signal.
  CHECK_NEAR(TransferFunction::PQ().fromLinear(1.0f), 0.5807, 5e-4);
  CHECK_NEAR(TransferFunction::PQ().toLinear(1.0f), 10000.0 / 203.0, 0.05);
  CHECK_NEAR(TransferFunction::HLG().fromLinear(1.0f), 0.75, 2e-3);
  // sRGB keeps extended values (scRGB) sign-symmetric.
  CHECK_NEAR(TransferFunction::SRGB().toLinear(-0.5f), -TransferFunction::SRGB().toLinear(0.5f), 1e-6);
  CHECK_NEAR(TransferFunction::SRGB().fromLinear(TransferFunction::SRGB().toLinear(1.5f)), 1.5, 1e-4);
}

auto mapped(float r, float g, float b, float content, float target) -> std::array<float, 3> {
  std::array<float, 3> rgb {r, g, b};
  ToneMapHeadroom(rgb.data(), content, target);
  return rgb;
}

void toneMap() {
  // No limit, or content known to fit: nothing changes.
  CHECK(!NeedsHeadroomToneMap(4.0f, 0.0f));
  CHECK(!NeedsHeadroomToneMap(2.0f, 2.0f));
  CHECK(NeedsHeadroomToneMap(0.0f, 2.0f));
  CHECK(NeedsHeadroomToneMap(4.0f, 2.0f));
  CHECK(mapped(3.0f, 1.0f, 0.5f, 4.0f, 0.0f)[0] == 3.0f);
  CHECK(mapped(1.9f, 1.0f, 0.5f, 2.0f, 2.0f)[0] == 1.9f);

  // Below the knee (80% of the target) nothing changes; at the content's peak, the target.
  CHECK(mapped(0.79f, 0.2f, 0.1f, 8.0f, 1.0f)[0] == 0.79f);
  CHECK_NEAR(mapped(8.0f, 0.0f, 0.0f, 8.0f, 1.0f)[0], 1.0, 1e-6);
  CHECK_NEAR(mapped(49.26f, 0.0f, 0.0f, 49.26f, 4.0f)[0], 4.0, 1e-5);

  // Continuous with slope 1 at the knee (what is left is second order), monotonic above it, and
  // below the target throughout.
  const float knee = 0.8f;
  CHECK_NEAR(mapped(knee + 1e-3f, 0, 0, 8.0f, 1.0f)[0], knee + 1e-3f, 1e-5);
  float last = 0.0f;
  for (int i = 0; i <= 400; i++) {
    const float x = static_cast<float>(i) * 0.02f;
    const float y = mapped(x, 0, 0, 8.0f, 1.0f)[0];
    CHECK_MSG(y >= last && y <= 1.0f + 1e-6f, "at %.3f: %.6f after %.6f", x, y, last);
    last = y;
  }
  // No known peak: towards the target, never reaching it.
  const float far = mapped(1e6f, 0, 0, 0.0f, 1.0f)[0];
  CHECK(far < 1.0f && far > 0.999f);

  // Hue kept: the three channels scaled alike.
  const auto c = mapped(4.0f, 2.0f, 1.0f, 0.0f, 1.0f);
  CHECK_NEAR(c[1] / c[0], 0.5, 1e-6);
  CHECK_NEAR(c[2] / c[0], 0.25, 1e-6);
}

void xformHeadroom() {
  // An HDR10 picture on an SDR output: SDR white of the picture lands a little under the
  // output's white, leaving room for the highlights, and PQ's peak lands on it.
  ColorSpaceXform to_srgb(ColorSpace::Rec2020PQ(), ColorSpace::SRGB());
  const Color white = to_srgb.apply(Color {0.5807f, 0.5807f, 0.5807f, 1.0f});
  CHECK_NEAR(white.r, 1.0, 1e-3); // no limit: SDR white is the output's white...
  const Color peak = to_srgb.apply(Color {1.0f, 1.0f, 1.0f, 1.0f});
  CHECK(peak.r > 1.5f); // ...and PQ's peak far above it, clipped by whatever stores it

  to_srgb.limitHeadroom(10000.0f / 203.0f, 1.0f);
  CHECK(!to_srgb.identity);
  const Color fitted_white = to_srgb.apply(Color {0.5807f, 0.5807f, 0.5807f, 1.0f});
  CHECK(fitted_white.r < 1.0f && fitted_white.r > 0.9f);
  CHECK_NEAR(to_srgb.apply(Color {1.0f, 1.0f, 1.0f, 1.0f}).r, 1.0, 1e-4);

  // The same space both ways is still a transform once it has something to fit.
  ColorSpaceXform same(ColorSpace::SRGBLinear(), ColorSpace::SRGBLinear());
  CHECK(same.identity);
  same.limitHeadroom(1.0f, 1.0f);
  CHECK(same.identity);
  same.limitHeadroom(0.0f, 2.0f);
  CHECK(!same.identity);
  CHECK(same.apply(Color {6.0f, 0.0f, 0.0f, 1.0f}).r < 2.0f);
  CHECK_NEAR(same.apply(Color {1.0f, 0.5f, 0.0f, 1.0f}).r, 1.0, 1e-6);
}

} // namespace

int main() {
  transferRoundTrips();
  toneMap();
  xformHeadroom();
  return regfx_test::finish();
}
