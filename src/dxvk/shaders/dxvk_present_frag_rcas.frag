#version 450

#extension GL_GOOGLE_include_directive : enable

#include "dxvk_present_common.glsl"

// Android ports: AMD FSR 1.0 RCAS (robust contrast-adaptive sharpening), after GPUOpen ffx_fsr1.h (MIT license),
// then the usual colour space conversion. Reads the EASU result 1:1 (src_offset is the pass's own origin).

layout(constant_id = 7) const float c_rcas_con = 0.87055f;  // exp2(-sharpness in stops)

layout(location = 0) in  vec2 i_coord;
layout(location = 0) out vec4 o_color;

vec4 fetchc(ivec2 p) {
  return texelFetch(s_image, clamp(p, src_offset, src_offset + src_extent - 1), 0);
}

void main() {
  ivec2 p = src_offset + ivec2(gl_FragCoord.xy) - dst_offset;
  vec4 e4 = fetchc(p);
  vec3 b = fetchc(p + ivec2( 0, -1)).rgb;
  vec3 d = fetchc(p + ivec2(-1,  0)).rgb;
  vec3 f = fetchc(p + ivec2( 1,  0)).rgb;
  vec3 h = fetchc(p + ivec2( 0,  1)).rgb;
  vec3 e = e4.rgb;

  vec3 mn4 = min(min(b, d), min(f, h));
  vec3 mx4 = max(max(b, d), max(f, h));
  vec3 hitMin = min(mn4, e) / max(4.0f * mx4, 1e-5f);
  vec3 hitMax = (1.0f - max(mx4, e)) / min(4.0f * mn4 - 4.0f, -1e-5f);
  vec3 lobe3 = max(-hitMin, hitMax);
  float lobe = max(-(0.25f - 1.0f / 16.0f), min(max(lobe3.r, max(lobe3.g, lobe3.b)), 0.0f)) * c_rcas_con;
  vec3 pix = (lobe * (b + d + f + h) + e) / (4.0f * lobe + 1.0f);

  o_color = sc_rgb_to_output(input_to_sc_rgb(vec4(pix, e4.a)));
}
