#version 450

#extension GL_GOOGLE_include_directive : enable

#include "dxvk_present_common.glsl"

layout(constant_id = 6) const bool c_bilinear = false;  // one bilinear tap: the Catmull-Rom costs a weak GPU ms

layout(location = 0) in  vec2 i_coord;
layout(location = 0) out vec4 o_color;

// Mafia II port: the game renders below the screen's resolution, and this pass scales its frame up to the screen.
// Bilinear made it soft; this is a Catmull-Rom (bicubic) filter in 9 bilinear taps, followed by a light
// contrast-limited sharpening (the result stays within the neighbourhood's range, so edges do not ring).
// The sampler takes pixel coordinates.

vec4 tap(vec2 p) {
  return textureLod(s_image, p, 0.0f);
}

vec4 catmull_rom(vec2 p) {
  vec2 t  = p - 0.5f;
  vec2 c  = floor(t) + 0.5f;
  vec2 f  = t - floor(t);
  vec2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));
  vec2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
  vec2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
  vec2 w3 = f * f * (-0.5f + 0.5f * f);
  vec2 w12 = w1 + w2;
  vec2 p0  = c - 1.0f;
  vec2 p3  = c + 2.0f;
  vec2 p12 = c + w2 / w12;
  vec4 r = vec4(0.0f);
  r += tap(vec2(p0.x,  p0.y))  * w0.x  * w0.y;
  r += tap(vec2(p12.x, p0.y))  * w12.x * w0.y;
  r += tap(vec2(p3.x,  p0.y))  * w3.x  * w0.y;
  r += tap(vec2(p0.x,  p12.y)) * w0.x  * w12.y;
  r += tap(vec2(p12.x, p12.y)) * w12.x * w12.y;
  r += tap(vec2(p3.x,  p12.y)) * w3.x  * w12.y;
  r += tap(vec2(p0.x,  p3.y))  * w0.x  * w3.y;
  r += tap(vec2(p12.x, p3.y))  * w12.x * w3.y;
  r += tap(vec2(p3.x,  p3.y))  * w3.x  * w3.y;
  return r;
}

void main() {
  vec2 lo = vec2(src_offset) + 0.5f;
  vec2 hi = vec2(src_offset + src_extent) - 0.5f;
  vec2 coord = vec2(src_offset) + vec2(src_extent) * i_coord;
  if (c_bilinear) {
    o_color = sc_rgb_to_output(input_to_sc_rgb(tap(clamp(coord, lo, hi))));
    return;
  }
  vec2 nearest = clamp(floor(coord) + 0.5f, lo, hi);

  vec4 color = catmull_rom(clamp(coord, lo, hi));

  // Neighbourhood of the nearest source pixel: limits for the filter's overshoot and the base for sharpening.
  vec4 n = tap(clamp(nearest + vec2( 0.0f, -1.0f), lo, hi));
  vec4 s = tap(clamp(nearest + vec2( 0.0f,  1.0f), lo, hi));
  vec4 e = tap(clamp(nearest + vec2( 1.0f,  0.0f), lo, hi));
  vec4 w = tap(clamp(nearest + vec2(-1.0f,  0.0f), lo, hi));
  vec4 m = tap(nearest);
  vec4 mn = min(min(min(n, s), min(e, w)), m);
  vec4 mx = max(max(max(n, s), max(e, w)), m);
  vec4 blur = (n + s + e + w) * 0.25f;
  const float sharpness = 0.35f;
  color = clamp(color + sharpness * (color - blur), mn, mx);

  o_color = input_to_sc_rgb(color);
  o_color = sc_rgb_to_output(o_color);
}
