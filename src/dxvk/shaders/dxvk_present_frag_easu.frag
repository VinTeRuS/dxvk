#version 450

#extension GL_GOOGLE_include_directive : enable

#include "dxvk_present_common.glsl"

// Android ports: AMD FSR 1.0 EASU (edge-adaptive spatial upsampling), after GPUOpen ffx_fsr1.h (MIT license).
// Works on the source's raw values (perceptual space) and writes them unconverted; the RCAS pass converts.

layout(location = 0) in  vec2 i_coord;
layout(location = 0) out vec4 o_color;

vec3 fetchc(ivec2 p) {
  ivec2 hi = src_offset + src_extent - 1;
  return texelFetch(s_image, clamp(p, src_offset, hi), 0).rgb;
}

float luma(vec3 c) { return c.b * 0.5f + c.g + c.r * 0.5f; }

void easu_set(inout vec2 dir, inout float len, float w,
              float lA, float lB, float lC, float lD, float lE) {
  float lenX = 1.0f / max(max(abs(lD - lC), abs(lC - lB)), 1e-6f);
  float dirX = lD - lB;
  dir.x += dirX * w;
  lenX = clamp(abs(dirX) * lenX, 0.0f, 1.0f);
  len += lenX * lenX * w;
  float lenY = 1.0f / max(max(abs(lE - lC), abs(lC - lA)), 1e-6f);
  float dirY = lE - lA;
  dir.y += dirY * w;
  lenY = clamp(abs(dirY) * lenY, 0.0f, 1.0f);
  len += lenY * lenY * w;
}

void easu_tap(inout vec3 aC, inout float aW, vec2 off, vec2 dir, vec2 len, float lob, float clp, vec3 c) {
  vec2 v = vec2(off.x * dir.x + off.y * dir.y, off.x * -dir.y + off.y * dir.x) * len;
  float d2 = min(dot(v, v), clp);
  float wB = 0.4f * d2 - 1.0f;
  float wA = lob * d2 - 1.0f;
  wB *= wB;
  wA *= wA;
  wB = 1.5625f * wB - 0.5625f;
  float w = wB * wA;
  aC += c * w;
  aW += w;
}

void main() {
  // Position of the output pixel centre in source pixels, minus 0.5: 'f' is the texel at floor(pp).
  vec2 pp = vec2(src_extent) * i_coord - 0.5f;
  vec2 fp = floor(pp);
  pp -= fp;
  ivec2 f0 = src_offset + ivec2(fp);

  //    b c
  //  e f g h
  //  i j k l
  //    n o
  vec3 bC = fetchc(f0 + ivec2( 0, -1));
  vec3 cC = fetchc(f0 + ivec2( 1, -1));
  vec3 eC = fetchc(f0 + ivec2(-1,  0));
  vec3 fC = fetchc(f0);
  vec3 gC = fetchc(f0 + ivec2( 1,  0));
  vec3 hC = fetchc(f0 + ivec2( 2,  0));
  vec3 iC = fetchc(f0 + ivec2(-1,  1));
  vec3 jC = fetchc(f0 + ivec2( 0,  1));
  vec3 kC = fetchc(f0 + ivec2( 1,  1));
  vec3 lC = fetchc(f0 + ivec2( 2,  1));
  vec3 nC = fetchc(f0 + ivec2( 0,  2));
  vec3 oC = fetchc(f0 + ivec2( 1,  2));
  float bL = luma(bC), cL = luma(cC), eL = luma(eC), fL = luma(fC), gL = luma(gC), hL = luma(hC);
  float iL = luma(iC), jL = luma(jC), kL = luma(kC), lL = luma(lC), nL = luma(nC), oL = luma(oC);

  vec2 dir = vec2(0.0f);
  float len = 0.0f;
  easu_set(dir, len, (1.0f - pp.x) * (1.0f - pp.y), bL, eL, fL, gL, jL);
  easu_set(dir, len,         pp.x  * (1.0f - pp.y), cL, fL, gL, hL, kL);
  easu_set(dir, len, (1.0f - pp.x) *         pp.y,  fL, iL, jL, kL, nL);
  easu_set(dir, len,         pp.x  *         pp.y,  gL, jL, kL, lL, oL);

  float dirR = dot(dir, dir);
  bool zro = dirR < (1.0f / 32768.0f);
  dirR = zro ? 1.0f : inversesqrt(dirR);
  dir.x = zro ? 1.0f : dir.x;
  dir *= dirR;
  len = len * 0.5f;
  len *= len;
  float stretch = dot(dir, dir) / max(max(abs(dir.x), abs(dir.y)), 1e-6f);
  vec2 len2 = vec2(1.0f + (stretch - 1.0f) * len, 1.0f - 0.5f * len);
  float lob = 0.5f + (0.25f - 0.04f - 0.5f) * len;
  float clp = 1.0f / lob;

  vec3 min4 = min(min(fC, gC), min(jC, kC));
  vec3 max4 = max(max(fC, gC), max(jC, kC));
  vec3 aC = vec3(0.0f);
  float aW = 0.0f;
  easu_tap(aC, aW, vec2( 0.0f, -1.0f) - pp, dir, len2, lob, clp, bC);
  easu_tap(aC, aW, vec2( 1.0f, -1.0f) - pp, dir, len2, lob, clp, cC);
  easu_tap(aC, aW, vec2(-1.0f,  1.0f) - pp, dir, len2, lob, clp, iC);
  easu_tap(aC, aW, vec2( 0.0f,  1.0f) - pp, dir, len2, lob, clp, jC);
  easu_tap(aC, aW, vec2( 0.0f,  0.0f) - pp, dir, len2, lob, clp, fC);
  easu_tap(aC, aW, vec2(-1.0f,  0.0f) - pp, dir, len2, lob, clp, eC);
  easu_tap(aC, aW, vec2( 1.0f,  1.0f) - pp, dir, len2, lob, clp, kC);
  easu_tap(aC, aW, vec2( 2.0f,  1.0f) - pp, dir, len2, lob, clp, lC);
  easu_tap(aC, aW, vec2( 2.0f,  0.0f) - pp, dir, len2, lob, clp, hC);
  easu_tap(aC, aW, vec2( 1.0f,  0.0f) - pp, dir, len2, lob, clp, gC);
  easu_tap(aC, aW, vec2( 1.0f,  2.0f) - pp, dir, len2, lob, clp, oC);
  easu_tap(aC, aW, vec2( 0.0f,  2.0f) - pp, dir, len2, lob, clp, nC);

  o_color = vec4(min(max4, max(min4, aC / aW)), 1.0f);
}
