#!/usr/bin/env python3
"""Build Study #37 v3: 7-Layer Custom GLSL Photoreal Alpine World & Interactive Snow-Track FBO.

Upgrades Study #37 from generic single-shader PBR to a full 7-layer custom WebGL2 shader engine
inspired by Chamonix Ski Sim (Google DeepMind) and alpine-snow-shader-lab (26 GLSL shaders):
  Layer 1: 6-Level Nested GPU Geometry Clipmap (Losasso & Hoppe 2004, 0.55m near -> 840m far)
  Layer 2: RTX 4090 Precomputed 4-Azimuth Horizon Map (Max 1988) + 16-Azimuth Cobalt SVF AO + Drifting Clouds
  Layer 3: 3-Scale Rotated Seamless Sastrugi Snow Normal/Cavity Map + Shadow-Side Micro-Sculpting
  Layer 4: 22-deg Tectonic-Dip Triplanar Protogine Granite (>40 deg) + Clinging Ledge Snow + Glacial Blue Ice
  Layer 5: Precision-Safe 2-Layer Irrational-Rotation Diamond Glints (Yan 2014) + Cyan Snow Wrap-SSS + LEADR AA
  Layer 6: Persistent Interactive 512x512 Snow-Track Deformation FBO (U-trench + C1 Berms + 12-Step Self-Shadow)
  Layer 7: 1:1 Terrain-Matched Snow-Laden Spruce Shader (evalLushSnowCushion + Rime Frost) + HDR Bloom & God-Rays

4-Panel A/B Modes (?hud=0&mode=0..3):
  A (mode=0): Lazy Sine Hills + 220 Green Cones (Naive Baseline)
  B (mode=1): Generic Single-Shader PBR (Old Study #37 v2 Baseline — proves why custom shaders are essential!)
  C (mode=2): Full 7-Layer Custom GLSL Stack (09:30 Crisp Alpine Sun, Cobalt SVF, Sastrugi, Carved Tracks, Snow Spruces)
  D (mode=3): 7-Layer Custom GLSL Golden Alpenglow (16:45 Sun, HDR Bloom, Radial God-Rays, Cloud Shadows, AgX Punchy)
"""
from __future__ import annotations

import base64
from pathlib import Path

BASE_DIR = Path(r"c:\Users\ckstn\.gemini\antigravity\scratch\Research\hyper3d-porting-lab\study37")
PACKED_PNG = BASE_DIR / "alpine_eroded_packed_512.png"
ALBEDO_JPG = BASE_DIR / "alpine_albedo_512.jpg"
HORIZON_PNG = BASE_DIR / "alpine_horizon_svf_512.png"
OUT_HTML = BASE_DIR / "study37_realtime_alpine_world_webgl2.html"

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Study #37 v3 — 7-Layer Custom GLSL Alpine World &amp; Carved Snow FBO</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { width: 100%; height: 100%; overflow: hidden; background: #070a10; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #eef4fc; }
  canvas { display: block; width: 100vw; height: 100vh; cursor: grab; }
  canvas:active { cursor: grabbing; }
  #hud {
    position: fixed; top: 14px; left: 14px; width: 332px; padding: 14px 16px;
    background: rgba(8, 13, 22, 0.80); backdrop-filter: blur(12px);
    border: 1px solid rgba(125, 211, 252, 0.30); border-radius: 12px;
    box-shadow: 0 14px 36px rgba(0,0,0,0.48); font-size: 12px; line-height: 1.42;
    user-select: none; z-index: 10;
  }
  #hud h1 { font-size: 14px; font-weight: 800; color: #bae6fd; margin-bottom: 3px; }
  #hud .sub { font-size: 10.8px; color: #9eb4cf; margin-bottom: 10px; }
  .modes { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 10px; }
  .mbtn {
    background: rgba(24, 36, 54, 0.88); color: #e2ecf8; border: 1px solid rgba(110, 165, 225, 0.28);
    border-radius: 7px; padding: 6px 8px; font-size: 11px; font-weight: 700; cursor: pointer; text-align: left;
  }
  .mbtn:hover { background: rgba(40, 64, 96, 0.92); }
  .mbtn.active { background: rgba(12, 110, 146, 0.92); border-color: #7dd3fc; color: #ffffff; }
  .toggles { display: flex; flex-wrap: wrap; gap: 5px; margin: 8px 0; }
  .tbtn {
    background: rgba(15, 25, 40, 0.9); color: #94adc9; border: 1px solid rgba(100, 140, 185, 0.3);
    border-radius: 999px; padding: 3px 8px; font-size: 10.5px; font-weight: 700; cursor: pointer;
  }
  .tbtn.on { background: rgba(14, 116, 144, 0.45); color: #e0f2fe; border-color: #38bdf8; }
  .row { display: flex; justify-content: space-between; align-items: center; margin: 5px 0; font-size: 11.5px; color: #c7d6ea; }
  .row input[type=range] { width: 160px; accent-color: #38bdf8; }
  .stats {
    margin-top: 9px; padding-top: 7px; border-top: 1px solid rgba(110, 165, 225, 0.22);
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 10.5px; color: #9ec0df;
  }
  .hint { margin-top: 5px; font-size: 10.2px; color: #839cb8; }
  #errBanner {
    display: none; position: fixed; inset: 20px; background: rgba(120, 20, 20, 0.95); color: #fff;
    padding: 20px; border-radius: 10px; font-family: monospace; white-space: pre-wrap; z-index: 99; overflow: auto;
  }
</style>
</head>
<body>
<canvas id="glcanvas"></canvas>
<div id="hud">
  <h1>Study #37 v3 — 7-Layer Custom GLSL World</h1>
  <div class="sub">Clipmaps · Max(1988) Horizon+SVF · Sastrugi · Triplanar Granite · Glints · Track FBO</div>
  <div class="modes">
    <button class="mbtn" data-mode="0">A. Lazy Sine+Cones</button>
    <button class="mbtn" data-mode="1">B. Generic PBR (v2)</button>
    <button class="mbtn" data-mode="2">C. 7-Layer Crisp Sun</button>
    <button class="mbtn active" data-mode="3">D. 7-Layer Alpenglow</button>
  </div>
  <div class="toggles">
    <button class="tbtn on" data-flag="tracks">Track FBO</button>
    <button class="tbtn on" data-flag="sastrugi">Sastrugi</button>
    <button class="tbtn on" data-flag="granite">Triplanar</button>
    <button class="tbtn on" data-flag="glints">Glints</button>
    <button class="tbtn on" data-flag="clouds">Cloud Shd</button>
  </div>
  <div class="row"><span>Sun Elev</span><input id="sunElev" type="range" min="7" max="42" step="0.5" value="12.5" /></div>
  <div class="row"><span>Sun Azim</span><input id="sunAzim" type="range" min="15" max="170" step="1" value="106" /></div>
  <div class="row"><span>Rime Frost</span><input id="rimeStr" type="range" min="0" max="1.2" step="0.05" value="0.78" /></div>
  <div class="row"><span>Valley Mist</span><input id="mistStr" type="range" min="0" max="1.6" step="0.05" value="0.85" /></div>
  <div class="stats" id="stats">Compiling 7-layer custom GLSL pipeline...</div>
  <div class="hint">Drag: Look · WASD: Fly (Carves live tracks when low!) · 1-4: Switch A/B Mode</div>
</div>
<div id="errBanner"></div>

<script>
"use strict";

const PACKED_DATA_URI = "__PACKED_URI__";
const ALBEDO_DATA_URI = "__ALBEDO_URI__";
const HORIZON_DATA_URI = "__HORIZON_URI__";

const params = new URLSearchParams(window.location.search);
let currentMode = params.has("mode") ? Math.max(0, Math.min(3, parseInt(params.get("mode"), 10) || 0)) : 3;
if (params.get("hud") === "0") {
  document.getElementById("hud").style.display = "none";
}

const flags = { tracks: 1, sastrugi: 1, granite: 1, glints: 1, clouds: 1 };

function showError(msg) {
  const b = document.getElementById("errBanner");
  b.style.display = "block";
  b.textContent = msg;
  console.error(msg);
}

const canvas = document.getElementById("glcanvas");
const gl = canvas.getContext("webgl2", { antialias: true, powerPreference: "high-performance", preserveDrawingBuffer: true });
if (!gl) {
  showError("WebGL2 context unavailable.");
  throw new Error("WebGL2 unavailable");
}
const hasFloatFbo = !!gl.getExtension("EXT_color_buffer_float");

function compileShader(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(s);
    showError("Shader compile error:\n" + log);
    throw new Error(log);
  }
  return s;
}

function createProgram(vsSrc, fsSrc) {
  const p = gl.createProgram();
  gl.attachShader(p, compileShader(gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(p);
    showError("Program link error:\n" + log);
    throw new Error(log);
  }
  return p;
}

// ============================================================================
// Common GLSL ES 3.00 Library: 16-bit Bilinear DEM, Track FBO, Sky, Mist, AgX
// ============================================================================
const COMMON_GLSL = `#version 300 es
precision highp float;
precision highp int;

const float WORLD_X = 840.0;
const float WORLD_Z = 840.0;
const float WORLD_Y = 330.0;
const float WATER_Y = 31.5;

// Track FBO world bounds covering the dramatic foreground snow slope & approach
const vec2 TRACK_ORIGIN = vec2(-46.0, 26.0);
const float TRACK_SPAN = 128.0;
const float TRENCH_DEPTH = 0.42;
const float BERM_HEIGHT = 0.28;

float hash21(vec2 p) {
  p = fract(p * vec2(234.34, 435.345));
  p += dot(p, p + 34.23);
  return fract(p.x * p.y);
}

vec3 hash33(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.xxy + p.yxx) * p.zyx);
}

float vnoise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

float fbm2(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  for (int i = 0; i < 4; i++) {
    v += a * vnoise2(p);
    p = rot * p * 2.03 + vec2(17.1, 31.7);
    a *= 0.5;
  }
  return v;
}

// Exact manual 4-tap bilinear decode of 16-bit RG-packed heightmap (zero hardware byte-wrap stairs!)
float sampleHeight16(sampler2D packedTex, vec2 uv) {
  vec2 p = clamp(uv, vec2(0.001), vec2(0.999)) * 511.0;
  ivec2 i0 = ivec2(floor(p));
  ivec2 i1 = min(i0 + ivec2(1), ivec2(511));
  vec2 f = fract(p);
  vec4 c00 = texelFetch(packedTex, i0, 0);
  vec4 c10 = texelFetch(packedTex, ivec2(i1.x, i0.y), 0);
  vec4 c01 = texelFetch(packedTex, ivec2(i0.x, i1.y), 0);
  vec4 c11 = texelFetch(packedTex, i1, 0);
  float h00 = (c00.r * 255.0 * 256.0 + c00.g * 255.0) / 65535.0;
  float h10 = (c10.r * 255.0 * 256.0 + c10.g * 255.0) / 65535.0;
  float h01 = (c01.r * 255.0 * 256.0 + c01.g * 255.0) / 65535.0;
  float h11 = (c11.r * 255.0 * 256.0 + c11.g * 255.0) / 65535.0;
  return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

// Foreground sunlit snow slope & sweeping ski descent bowl (z in [12..120], x in [-85..95])
float evalForegroundSnowShoulder(vec2 xz) {
  float dx = (xz.x - 10.0) / 92.0;
  float dz = (xz.y - 42.0) / 58.0;
  // Gentle downhill ski slope from z=20 (higher) sloping smoothly down toward the glacial tarn at z=118!
  float slopeRamp = smoothstep(126.0, 22.0, xz.y) * exp(-dx * dx * 0.65) * 44.0;
  float pillow = (vnoise2(xz * 0.042) - 0.45) * 2.2 * exp(-(dx * dx * 0.5 + dz * dz * 0.5));
  return slopeRamp + pillow;
}

float evalLazySineHeight(vec2 uv) {
  float dx = (uv.x - 0.5) * 2.0;
  float v = uv.y;
  float wx = (uv.x - 0.5) * WORLD_X;
  float wz = v * WORLD_Z;
  return 22.0
    + 65.0 * (dx * dx) * (0.4 + 0.7 * v)
    + 155.0 * exp(-(pow(dx / 0.45, 2.0) + pow((v - 0.80) / 0.24, 2.0)))
    + 115.0 * exp(-(pow((dx + 0.55) / 0.42, 2.0) + pow((v - 0.72) / 0.28, 2.0)))
    + 110.0 * exp(-(pow((dx - 0.55) / 0.42, 2.0) + pow((v - 0.70) / 0.28, 2.0)))
    + 9.5 * sin(wx * 0.025) * cos(wz * 0.022);
}

float evalWorldHeight(sampler2D packedTex, vec2 xz, int mode) {
  vec2 uv = vec2(xz.x / WORLD_X + 0.5, xz.y / WORLD_Z);
  if (mode == 0) return evalLazySineHeight(uv);
  float baseH = sampleHeight16(packedTex, uv) * WORLD_Y;
  if (mode >= 2) {
    baseH += evalForegroundSnowShoulder(xz);
  }
  return baseH;
}

// Hillaire-inspired Rayleigh + Mie + Ozone Alpine Sky
vec3 evalSky(vec3 dir, vec3 sunDir) {
  float mu = max(dir.y, 0.002);
  float sunCos = dot(dir, sunDir);
  float sunEl = clamp(sunDir.y, 0.04, 0.85);
  float warmT = clamp(1.0 - (sunEl - 0.12) * 2.1, 0.0, 1.0);

  vec3 zenithCol  = mix(vec3(0.055, 0.19, 0.56), vec3(0.075, 0.14, 0.38), warmT);
  vec3 horizonCol = mix(vec3(0.56, 0.74, 0.92), vec3(1.08, 0.68, 0.44), warmT);
  float hFactor = pow(1.0 - mu, 3.4);
  vec3 sky = mix(zenithCol, horizonCol, hFactor);

  // Chappuis Ozone twilight cobalt band
  sky *= mix(vec3(1.0), vec3(0.84, 0.90, 1.12), smoothstep(0.06, 0.48, mu) * (0.45 + 0.55 * warmT));

  // Wispy high-altitude cirrus alpine clouds catching golden sun
  if (dir.y > 0.03) {
    vec2 cuv = dir.xz / (dir.y + 0.18) * 1.45;
    float cn = fbm2(cuv * 1.3 + vec2(3.1, 1.7));
    float cirrus = smoothstep(0.54, 0.82, cn) * smoothstep(0.03, 0.24, dir.y) * (1.0 - smoothstep(0.55, 0.95, dir.y));
    vec3 cloudTint = mix(vec3(0.95, 0.97, 1.02), vec3(1.25, 0.84, 0.62), warmT);
    sky = mix(sky, cloudTint, cirrus * 0.42);
  }

  // Forward Mie aureole + solar disc
  float g = 0.84;
  float mie = (1.0 - g * g) / (4.0 * 3.14159 * pow(max(1.0 + g * g - 2.0 * g * sunCos, 0.003), 1.5));
  vec3 sunTint = mix(vec3(1.0, 0.95, 0.88), vec3(1.0, 0.62, 0.30), warmT);
  sky += sunTint * mie * 0.24 * (0.35 + 0.65 * hFactor);
  sky += sunTint * smoothstep(0.9993, 0.99982, sunCos) * 22.0;
  return sky;
}

// Height-exponential Rayleigh/Mie alpine aerial perspective (hugs valley basin, preserves 650m peaks!)
vec3 applyAlpineAerial(vec3 col, vec3 worldPos, vec3 camPos, vec3 sunDir, float mistStr) {
  vec3 rel = worldPos - camPos;
  float dist = length(rel);
  vec3 rayDir = rel / max(dist, 1e-4);
  float heightFalloff = exp(-max(worldPos.y - 30.0, 0.0) / 40.0);
  float distRamp = smoothstep(70.0, 680.0, dist);
  float fogAmt = 1.0 - exp(-dist * 0.00052 * mistStr * (0.18 + 0.82 * heightFalloff) * distRamp);
  fogAmt = clamp(fogAmt, 0.0, 0.46);
  float sunWarm = clamp(1.0 - (sunDir.y - 0.12) * 2.4, 0.0, 1.0);
  float sunScat = pow(max(dot(rayDir, sunDir), 0.0), 4.5);
  vec3 baseFog = mix(vec3(0.46, 0.64, 0.88), vec3(0.48, 0.44, 0.60), sunWarm * 0.65);
  vec3 fogCol = mix(baseFog, vec3(1.25, 0.78, 0.46), sunScat * 0.68);
  return mix(col, fogCol, fogAmt);
}
`;

// ============================================================================
// Pass 0: Snow-Track Deformation FBO Stamper (Barré-Brisebois 2014 + C1 Berms)
// ============================================================================
const FULLSCREEN_VS = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 pos[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  vUv = pos[gl_VertexID] * 0.5 + 0.5;
  gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
}
`;

const TRACK_STAMP_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uPrev;
uniform vec2 uLA;
uniform vec2 uLB;
uniform vec2 uRA;
uniform vec2 uRB;
uniform float uRadiusUV;
uniform float uDepth;
uniform float uBerm;
uniform float uEdgeBias;
out vec4 fragColor;

vec3 evalCapsule(vec2 p, vec2 a, vec2 b) {
  vec2 ab = b - a;
  float segLen = sqrt(max(dot(ab, ab), 1e-10));
  vec2 dir = ab / segLen;
  float along = dot(p - a, dir);
  vec2 closest = a + dir * clamp(along, 0.0, segLen);
  vec2 diff = p - closest;
  vec2 rightN = vec2(-dir.y, dir.x);
  return vec3(length(diff), dot(diff, rightN), max(-along, along - segLen));
}

vec3 evalSkiProfile(vec3 cap, float radiusUV, float depth, float bermStr, float edgeBias) {
  float d = cap.x;
  float texelUV = 1.0 / 512.0;
  float feather = max(radiusUV * 0.48, texelUV * 2.2);
  float normD = d / max(radiusUV, texelUV);
  float uWall = 1.0 - smoothstep(radiusUV - feather * 0.65, radiusUV + feather * 0.75, d);
  float bowl = clamp(1.0 - 0.36 * normD * normD, 0.0, 1.0);
  float trench = uWall * mix(0.65, 1.0, bowl) * depth;

  float bermCenter = radiusUV * 1.95 + feather * 0.5;
  float bermHalfW  = radiusUV * 1.35 + feather * 0.85;
  float bDist = abs(d - bermCenter) / max(bermHalfW, texelUV);
  float bBell = max(0.0, 1.0 - bDist * bDist);
  bBell = bBell * bBell * (3.0 - 2.0 * bBell);

  float outMask = smoothstep(radiusUV * 0.85, radiusUV * 1.45, d);
  float seamMask = 1.0 - smoothstep(0.0, max(radiusUV * 0.35, texelUV * 2.5), cap.z);
  float sideSign = cap.y >= 0.0 ? 1.0 : -1.0;
  float asymGain = clamp(1.0 + sideSign * edgeBias * 0.62, 0.42, 1.68);
  float berm = bBell * outMask * seamMask * bermStr * asymGain;
  float ice = uWall * smoothstep(radiusUV * 1.05, radiusUV * 0.25, d) * 0.85;
  return vec3(trench, berm, ice);
}

void main() {
  vec4 prev = texture(uPrev, vUv);
  vec3 resL = evalSkiProfile(evalCapsule(vUv, uLA, uLB), uRadiusUV, uDepth, uBerm, uEdgeBias);
  vec3 resR = evalSkiProfile(evalCapsule(vUv, uRA, uRB), uRadiusUV, uDepth, uBerm, uEdgeBias);
  float combinedTrench = max(resL.x, resR.x);
  float combinedBerm = clamp(resL.y + resR.y * 0.92, 0.0, 1.0) * (1.0 - smoothstep(0.08, 0.35, combinedTrench));
  float combinedIce = max(resL.z, resR.z);

  float finalTrench = max(prev.r, combinedTrench);
  float oldBermCarved = prev.g * (1.0 - smoothstep(0.06, 0.38, combinedTrench));
  float finalBerm = clamp(max(oldBermCarved, combinedBerm), 0.0, 1.0);
  float finalIce = max(prev.b, combinedIce);
  float finalFresh = max(prev.a, max(combinedTrench, combinedBerm * 0.8));
  fragColor = vec4(finalTrench, finalBerm, finalIce, finalFresh);
}
`;

// ============================================================================
// Pass 1: Sky Dome Shader (HDR output -> PostFX Composite)
// ============================================================================
const SKY_VS = COMMON_GLSL + `
out vec2 vNdc;
void main() {
  vec2 pos[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  vNdc = pos[gl_VertexID];
  gl_Position = vec4(vNdc, 0.9999, 1.0);
}
`;

const SKY_FS = COMMON_GLSL + `
in vec2 vNdc;
uniform mat4 uInvViewProj;
uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform int uMode;
out vec4 fragColor;
void main() {
  vec4 wp = uInvViewProj * vec4(vNdc, 1.0, 1.0);
  vec3 dir = normalize(wp.xyz / wp.w - uCamPos);
  if (uMode == 0) {
    vec3 flatSky = mix(vec3(0.68, 0.77, 0.86), vec3(0.42, 0.58, 0.78), clamp(dir.y * 2.0, 0.0, 1.0));
    fragColor = vec4(flatSky, 1.0);
    return;
  }
  fragColor = vec4(evalSky(dir, uSunDir), 1.0);
}
`;

// ============================================================================
// Pass 2: 7-Layer Custom GLSL Clipmap Terrain Shader
// ============================================================================
const TERRAIN_VS = COMMON_GLSL + `
layout(location = 0) in vec2 aLocalPos; // in [-N/2, N/2]
layout(location = 1) in float aMorphFactor; // 1.0 on ring boundary / odd vertices
uniform mat4 uViewProj;
uniform sampler2D uPackedTex;
uniform sampler2D uTrackTex;
uniform vec2 uRingOrigin;
uniform float uGridSpacing;
uniform float uEnableTracks;
uniform int uMode;

out vec3 vWorldPos;
out vec2 vDemUv;
out vec2 vTrackUv;
out float vTrackMask;

void main() {
  vec2 xz = uRingOrigin + aLocalPos * uGridSpacing;
  // Clamp cleanly inside world domain [2..838]
  xz.x = clamp(xz.x, -WORLD_X * 0.498, WORLD_X * 0.498);
  xz.y = clamp(xz.y, 1.5, WORLD_Z * 0.996);

  float h = evalWorldHeight(uPackedTex, xz, uMode);
  vec2 tuv = (xz - TRACK_ORIGIN) / TRACK_SPAN;
  float tIn = step(0.01, tuv.x) * step(tuv.x, 0.99) * step(0.01, tuv.y) * step(tuv.y, 0.99);
  float tFade = smoothstep(0.01, 0.08, tuv.x) * smoothstep(0.99, 0.92, tuv.x)
              * smoothstep(0.01, 0.08, tuv.y) * smoothstep(0.99, 0.92, tuv.y);

  if (uMode >= 2 && uEnableTracks > 0.5 && tIn > 0.5) {
    vec4 tr = texture(uTrackTex, clamp(tuv, 0.002, 0.998));
    h += (-tr.r * TRENCH_DEPTH + tr.g * BERM_HEIGHT) * tFade;
  }

  vWorldPos = vec3(xz.x, h, xz.y);
  vDemUv = vec2(xz.x / WORLD_X + 0.5, xz.y / WORLD_Z);
  vTrackUv = tuv;
  vTrackMask = tFade;
  gl_Position = uViewProj * vec4(vWorldPos, 1.0);
}
`;

const TERRAIN_FS = COMMON_GLSL + `
in vec3 vWorldPos;
in vec2 vDemUv;
in vec2 vTrackUv;
in float vTrackMask;

uniform sampler2D uPackedTex;
uniform sampler2D uAlbedoTex;
uniform sampler2D uHorizonTex;
uniform sampler2D uSastrugiTex;
uniform sampler2D uTrackTex;

uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform float uTime;
uniform int uMode;
uniform float uMistStr;
uniform float uEnableTracks;
uniform float uEnableSastrugi;
uniform float uEnableGranite;
uniform float uEnableGlints;
uniform float uEnableClouds;

out vec4 fragColor;

// Layer 2: Drifting Overhead Alpine Cloud Shadows
float cloudShadowAt(vec2 xz, float t) {
  if (uEnableClouds < 0.5) return 0.0;
  vec2 p = xz * 0.0038 + vec2(t * 0.012, -t * 0.008);
  float n = vnoise2(p) * 0.62 + vnoise2(p * 2.15 + vec2(4.7, -3.1)) * 0.38;
  return smoothstep(0.50, 0.78, n) * 0.55;
}

// Layer 2: Precomputed Max(1988) Horizon Map + 16-Azimuth SVF AO + Local Micro-Horizon March
vec2 evalMacroHorizonAndSVF(vec3 wp, vec3 sunDir) {
  vec4 hor = texture(uHorizonTex, clamp(vDemUv, 0.002, 0.998));
  float svfAO = clamp(hor.a, 0.24, 1.0);
  vec2 hDir = normalize(sunDir.xz + vec2(1e-5));
  float wE = max(hDir.x, 0.0);
  float wW = max(-hDir.x, 0.0);
  float wS = max(-hDir.y, 0.0);
  float horSin = (hor.r * wE + hor.g * wS + hor.b * wW) / (wE + wW + wS + 1e-4);
  float horShadow = smoothstep(horSin - 0.045, horSin + 0.055, sunDir.y);

  // 6-step local horizon march to catch fine eroded arêtes & foreground shoulder shadows
  float localSh = 1.0;
  float dists[6] = float[6](5.0, 14.0, 30.0, 62.0, 120.0, 210.0);
  for (int i = 0; i < 6; i++) {
    float d = dists[i];
    vec3 p = wp + sunDir * d;
    if (abs(p.x) > WORLD_X * 0.495 || p.z < 2.0 || p.z > WORLD_Z * 0.995) break;
    float th = evalWorldHeight(uPackedTex, p.xz, uMode);
    float occ = clamp((th - p.y) / (1.8 + d * 0.085), 0.0, 1.0);
    localSh = min(localSh, 1.0 - occ * 0.84);
  }
  return vec2(min(mix(0.18, 1.0, horShadow), localSh), svfAO);
}

// Layer 6: 12-Step FBO Horizon-March Snow Trench & Berm Self-Shadowing
float evalTrenchSelfShadow(vec2 tuv, float centerH, vec3 sunDir) {
  if (uEnableTracks < 0.5 || vTrackMask < 0.05 || sunDir.y <= 0.03) return 1.0;
  vec2 hDir = normalize(sunDir.xz + vec2(1e-5));
  float tanEl = sunDir.y / max(length(sunDir.xz), 0.001);
  float shadow = 1.0;
  for (int i = 1; i <= 12; i++) {
    float dist = (float(i) - 0.25) / 12.0 * 2.1;
    vec2 suv = tuv + (hDir * dist) / TRACK_SPAN;
    if (suv.x < 0.01 || suv.x > 0.99 || suv.y < 0.01 || suv.y > 0.99) break;
    vec4 s = texture(uTrackTex, suv);
    float sh = -s.r * TRENCH_DEPTH + s.g * BERM_HEIGHT;
    float rayH = centerH + dist * tanEl;
    float occ = clamp((sh - rayH) / (0.042 + dist * 0.065), 0.0, 1.0);
    shadow = min(shadow, 1.0 - occ * 0.88);
  }
  return shadow;
}

// Layer 4: 22-deg Tectonic-Dip Triplanar Mont Blanc Protogine Granite + Clinging Snow Ledges
void evalTriplanarGranite(vec3 wp, vec3 wN, out vec3 albedo, out vec3 pN, out float ledgeSnow) {
  vec3 w = pow(abs(wN), vec3(4.0));
  w /= max(w.x + w.y + w.z, 1e-5);
  mat2 rot22 = mat2(0.9272, -0.3746, 0.3746, 0.9272);
  vec2 uvX = rot22 * wp.zy * 0.14;
  vec2 uvY = rot22 * wp.xz * 0.14;
  vec2 uvZ = rot22 * wp.xy * 0.14;

  float nX = fbm2(vec2(uvX.x * 1.35, uvX.y * 3.1));
  float nY = fbm2(vec2(uvY.x * 1.55, uvY.y * 1.55));
  float nZ = fbm2(vec2(uvZ.x * 1.35, uvZ.y * 3.1));
  float rockFbm = nX * w.x + nY * w.y + nZ * w.z;

  float ridge1 = 1.0 - abs(vnoise2(uvX * 2.8 + uvZ * 1.4) * 2.0 - 1.0);
  float ridge2 = 1.0 - abs(vnoise2(wp.xz * 0.19 + wp.y * 0.11) * 2.0 - 1.0);
  float cMacro = vnoise2(wp.xz * 0.014);

  vec3 darkGranite  = vec3(0.055, 0.064, 0.082);
  vec3 lightGranite = vec3(0.24, 0.255, 0.285);
  vec3 warmQuartz   = vec3(0.22, 0.195, 0.175);

  albedo = mix(darkGranite, lightGranite, clamp(rockFbm * 1.12 + ridge1 * 0.34, 0.0, 1.0));
  albedo = mix(warmQuartz, albedo, smoothstep(0.25, 0.65, ridge2));
  albedo *= (0.72 + 0.56 * cMacro);

  // Horizontal micro-ledges catch wind-blown snow even on steep 55 deg rock faces!
  ledgeSnow = smoothstep(0.54, 0.84, ridge1 * 0.62 + wN.y * 0.72);

  float eps = 0.18;
  float gx = fbm2((rot22 * (wp.zy + vec2(0.0, eps))) * 0.14) - nX;
  float gz = fbm2((rot22 * (wp.xy + vec2(eps, 0.0))) * 0.14) - nZ;
  pN = normalize(wN + vec3(gz, 0.0, gx) * 1.85);
}

// Layer 5: Precision-Safe 2-Layer Irrational-Rotation Diamond-Dust Snow Glints (Yan 2014)
vec3 evalSnowSparkle(vec3 wp, vec3 N, vec3 V, vec3 L, float camDist) {
  if (uEnableGlints < 0.5 || camDist > 92.0) return vec3(0.0);
  vec3 H = normalize(L + V);

  vec2 w1 = mod(wp.xz, 32.0);
  vec2 warp = vec2(vnoise2(w1 * 0.85), vnoise2(w1 * 0.85 + 7.3)) * 0.22;
  vec2 p1 = mat2(0.848, -0.530, 0.530, 0.848) * (w1 + warp) * 24.0;
  vec3 r1 = hash33(vec3(floor(p1), 1.7));
  vec3 m1 = normalize(N + (r1 - 0.5) * 0.66);
  float fade1 = 1.0 - smoothstep(26.0, 90.0, camDist);
  float sp1 = pow(max(dot(m1, H), 0.0), 82.0) * step(0.60, r1.z) * fade1;

  vec2 w2 = mod(wp.xz + vec2(11.3, 5.7), 16.0);
  vec2 p2 = mat2(0.616, -0.788, 0.788, 0.616) * (w2 + warp * 0.6) * 58.0;
  vec3 r2 = hash33(vec3(floor(p2), 5.3));
  vec3 m2 = normalize(N + (r2 - 0.5) * 0.58);
  float fade2 = 1.0 - smoothstep(8.0, 32.0, camDist);
  float sp2 = pow(max(dot(m2, H), 0.0), 104.0) * step(0.58, r2.x) * fade2;

  vec3 tint1 = mix(vec3(0.76, 0.94, 1.0), vec3(1.0, 0.92, 0.74), r1.x);
  vec3 tint2 = mix(vec3(0.80, 0.96, 1.0), vec3(1.0, 0.86, 0.96), r2.y);
  return (tint1 * sp1 * 2.5 + tint2 * sp2 * 2.1);
}

void main() {
  // Base macro terrain normal from world height
  float stepM = 1.65;
  float hL = evalWorldHeight(uPackedTex, vWorldPos.xz - vec2(stepM, 0.0), uMode);
  float hR = evalWorldHeight(uPackedTex, vWorldPos.xz + vec2(stepM, 0.0), uMode);
  float hD = evalWorldHeight(uPackedTex, vWorldPos.xz - vec2(0.0, stepM), uMode);
  float hU = evalWorldHeight(uPackedTex, vWorldPos.xz + vec2(0.0, stepM), uMode);
  vec3 macroN = normalize(vec3((hL - hR) / (2.0 * stepM), 1.0, (hD - hU) / (2.0 * stepM)));

  vec3 V = normalize(uCamPos - vWorldPos);
  float camDist = length(uCamPos - vWorldPos);
  vec3 L = normalize(uSunDir);

  // MODE 0 (Panel A): Lazy Sine + Flat Plastic Baseline
  if (uMode == 0) {
    float snowT = smoothstep(95.0, 180.0, vWorldPos.y);
    vec3 alb = mix(vec3(0.18, 0.28, 0.13), vec3(0.76, 0.79, 0.82), snowT);
    float ndl = max(dot(macroN, L), 0.0);
    fragColor = vec4(alb * (vec3(1.15, 1.12, 1.06) * ndl + vec3(0.28, 0.34, 0.42)), 1.0);
    return;
  }

  // MODE 1 (Panel B): Old Study #37 v2 Generic Single-Shader PBR (No Sastrugi, No SVF Cobalt, No Triplanar, No Glints, No Tracks!)
  if (uMode == 1) {
    vec3 albSrgb = texture(uAlbedoTex, clamp(vDemUv, 0.002, 0.998)).rgb;
    vec3 alb = pow(albSrgb, vec3(2.2));
    float ndl = max(dot(macroN, L), 0.0);
    vec2 shS = evalMacroHorizonAndSVF(vWorldPos + macroN * 0.8, L);
    vec3 col = alb * (vec3(2.6, 2.4, 2.2) * ndl * shS.x + vec3(0.28, 0.36, 0.48) * 0.55);
    col = applyAlpineAerial(col, vWorldPos, uCamPos, L, uMistStr * 0.75);
    fragColor = vec4(col, 1.0);
    return;
  }

  // MODES 2 & 3 (Panels C & D): FULL 7-LAYER CUSTOM GLSL PHOTOREAL ALPINE SHADER!
  float sunWarm = clamp(1.0 - (L.y - 0.12) * 2.5, 0.0, 1.0);
  vec3 sunColor = mix(vec3(1.0, 0.96, 0.90), vec3(1.18, 0.66, 0.36), sunWarm);
  float sunInt = mix(2.75, 3.35, sunWarm);
  // Rich deep cobalt alpine shadow tint (Chamonix / alpine-snow-shader-lab signature!)
  vec3 shadowTint = mix(vec3(0.20, 0.36, 0.66), vec3(0.16, 0.24, 0.52), sunWarm);
  vec3 groundBounce = mix(vec3(0.45, 0.52, 0.62), vec3(0.42, 0.34, 0.36), sunWarm);
  vec3 sssColor = mix(vec3(0.18, 0.62, 0.88), vec3(0.32, 0.56, 0.82), sunWarm);

  // Layer 2: Precomputed Max(1988) Horizon Shadow + 16-Azimuth Cobalt SVF AO + Drifting Cloud Shadows
  vec2 macroShSvf = evalMacroHorizonAndSVF(vWorldPos + macroN * 0.8, L);
  float cloudSh = cloudShadowAt(vWorldPos.xz, uTime);
  float macroShadow = macroShSvf.x * (1.0 - cloudSh);
  float svfAO = macroShSvf.y;

  // Layer 6: Sample Track FBO & Compute Finite-Difference Carved Normals + 12-Step Trench Self-Shadowing
  vec4 trk = vec4(0.0);
  vec3 trackN = macroN;
  float trenchShadow = 1.0;
  if (uEnableTracks > 0.5 && vTrackMask > 0.01) {
    vec2 tuv = clamp(vTrackUv, 0.002, 0.998);
    trk = texture(uTrackTex, tuv) * vTrackMask;
    float epsU = 1.0 / 512.0;
    float cH = -trk.r * TRENCH_DEPTH + trk.g * BERM_HEIGHT;
    vec4 tL = texture(uTrackTex, clamp(tuv - vec2(epsU, 0.0), 0.002, 0.998)) * vTrackMask;
    vec4 tR = texture(uTrackTex, clamp(tuv + vec2(epsU, 0.0), 0.002, 0.998)) * vTrackMask;
    vec4 tD = texture(uTrackTex, clamp(tuv - vec2(0.0, epsU), 0.002, 0.998)) * vTrackMask;
    vec4 tU = texture(uTrackTex, clamp(tuv + vec2(0.0, epsU), 0.002, 0.998)) * vTrackMask;
    float hTL = -tL.r * TRENCH_DEPTH + tL.g * BERM_HEIGHT;
    float hTR = -tR.r * TRENCH_DEPTH + tR.g * BERM_HEIGHT;
    float hTD = -tD.r * TRENCH_DEPTH + tD.g * BERM_HEIGHT;
    float hTU = -tU.r * TRENCH_DEPTH + tU.g * BERM_HEIGHT;
    float dWorld = TRACK_SPAN / 512.0;
    trackN = normalize(macroN + vec3((hTL - hTR) / (2.0 * dWorld), 0.0, (hTD - hTU) / (2.0 * dWorld)) * 1.45);
    trenchShadow = evalTrenchSelfShadow(tuv, cH, L);
  }

  // Layer 3: 3-Scale Rotated Seamless Sastrugi Snow Normal & Cavity Map (22m / 5.2m / 1.2m)
  vec3 snowN = trackN;
  float snowCavAO = 1.0;
  float crustMask = 0.3;
  if (uEnableSastrugi > 0.5) {
    vec2 uv1 = mat2(0.866, -0.500, 0.500, 0.866) * (vWorldPos.xz / 22.0);
    vec2 uv2 = mat2(0.500,  0.866,-0.866, 0.500) * (vWorldPos.xz / 5.2);
    vec2 uv3 = mat2(0.951, -0.309, 0.309, 0.951) * (vWorldPos.xz / 1.3);
    vec4 s1 = texture(uSastrugiTex, uv1);
    vec4 s2 = texture(uSastrugiTex, uv2);
    vec4 s3 = texture(uSastrugiTex, uv3);
    float fMid = 1.0 - smoothstep(45.0, 260.0, camDist);
    float fClose = 1.0 - smoothstep(10.0, 65.0, camDist);
    vec2 sn = (s1.xy * 2.0 - 1.0) * 0.28 + (s2.xy * 2.0 - 1.0) * 0.24 * fMid + (s3.xy * 2.0 - 1.0) * 0.16 * fClose;
    // Slightly smooth sastrugi inside carved ski trench bottom
    sn *= (1.0 - trk.r * 0.65);
    snowN = normalize(trackN + vec3(sn.x, 0.0, sn.y) * 1.15);
    snowCavAO = mix(1.0, s1.b * 0.45 + s2.b * 0.35 + s3.b * 0.20, 0.65 * (0.45 + 0.55 * fMid));
    crustMask = clamp(s1.a * 0.6 + s2.a * 0.4, 0.0, 1.0);
  }

  // Ecological Winter Alpine Snowpack (100% Environmental Coherence: snowy winter forest sits on real snowpack,
  // exposing ONLY wet dark basalt shoreline cobbles and steep >40 deg triplanar granite cliffs!)
  vec3 albBaked = pow(texture(uAlbedoTex, clamp(vDemUv, 0.002, 0.998)).rgb, vec3(2.2));
  float slopeSteep = 1.0 - macroN.y;
  float shoulderSnow = smoothstep(2.0, 12.0, evalForegroundSnowShoulder(vWorldPos.xz));
  float winterSnow = smoothstep(WATER_Y + 1.8, WATER_Y + 14.0, vWorldPos.y + (vnoise2(vWorldPos.xz * 0.022) - 0.5) * 8.0);
  float baseSnowMask = clamp(max(shoulderSnow, winterSnow), 0.0, 1.0);
  float rockExpose = smoothstep(0.22, 0.42, slopeSteep) * (1.0 - shoulderSnow * 0.85);

  // Layer 4: 22-deg Triplanar Alpine Protogine Granite + Clinging Horizontal Ledge Snow!
  vec3 rockAlb = albBaked;
  vec3 rockN = macroN;
  float ledgeSnow = 0.0;
  if (uEnableGranite > 0.5 && rockExpose > 0.01) {
    evalTriplanarGranite(vWorldPos, macroN, rockAlb, rockN, ledgeSnow);
  }
  float finalSnowMask = clamp(max(baseSnowMask * (1.0 - rockExpose), rockExpose * ledgeSnow * 0.82 * winterSnow), 0.0, 1.0);
  // Exposed cyan glacial blue-ice patches on wind-scoured mid-steep crests
  float blueIceMask = smoothstep(0.18, 0.34, slopeSteep) * (1.0 - rockExpose) * winterSnow * smoothstep(0.60, 0.82, vnoise2(vWorldPos.xz * 0.025 + 9.4));

  // Combine Surface Normal & Base Albedo
  vec3 N = normalize(mix(mix(macroN, rockN, rockExpose), snowN, finalSnowMask));
  vec3 snowAlbedo = vec3(0.92, 0.96, 1.00) * (0.93 + 0.09 * snowCavAO);
  // Crisp cool cyan subsurface tint inside freshly carved ski troughs!
  snowAlbedo = mix(snowAlbedo, vec3(0.54, 0.78, 0.96), trk.r * 0.56);
  vec3 iceAlbedo = vec3(0.18, 0.48, 0.70);
  vec3 shoreBasalt = vec3(0.08, 0.085, 0.095) * (0.75 + 0.45 * vnoise2(vWorldPos.xz * 0.35));

  vec3 albedo = mix(shoreBasalt, rockAlb, rockExpose);
  albedo = mix(albedo, snowAlbedo, finalSnowMask);
  albedo = mix(albedo, iceAlbedo, blueIceMask * 0.78);

  // Wet dark shoreline cobbles right along the icy glacial tarn edge
  float wetShore = (1.0 - smoothstep(WATER_Y - 0.4, WATER_Y + 2.8, vWorldPos.y)) * (1.0 - shoulderSnow);
  albedo *= mix(1.0, 0.48, wetShore);

  // Layer 5: Tight-Wrap Direct Sun + Shadow-Side Micro-Sculpting (shadowMicro) + Dual-Lobe Specular + Glints + SSS!
  float totalShadow = macroShadow * trenchShadow;
  float NdotL = max(dot(N, L), 0.0);
  float wrapL = clamp((dot(N, L) + 0.05) / 1.05, 0.0, 1.0);
  float diff = mix(NdotL, wrapL * 0.14 + NdotL * 0.86, finalSnowMask);

  vec3 direct = (albedo / 3.14159) * sunColor * (sunInt * 1.15) * diff * totalShadow * snowCavAO;

  // Shadow-Side Micro-Sculpting: opposing sky-fill normal dot prevents shadows from going flat grey!
  float skyF = clamp(0.42 + 0.58 * N.y, 0.16, 1.0);
  vec3 oppSkyDir = normalize(vec3(-L.x, 0.74, -L.z));
  float shadowMicro = clamp(0.72 + 0.42 * dot(N, oppSkyDir), 0.48, 1.28);
  vec3 indirect = albedo * mix(groundBounce * 0.52, shadowTint * 0.86, skyF) * 0.62 * svfAO * snowCavAO * shadowMicro;

  // LEADR/Toksvig-compensated dual-lobe specular (crisp crust + broad snow sheen + ice glint)
  vec3 H = normalize(L + V);
  float NdotH = max(dot(N, H), 0.0001);
  float NdotV = max(dot(N, V), 0.001);
  vec3 dNdx = dFdx(N);
  vec3 dNdy = dFdy(N);
  float slopeVar = dot(dNdx, dNdx) + dot(dNdy, dNdy);
  float baseRough = mix(0.74, mix(0.42, 0.18, crustMask * 0.6 + blueIceMask * 0.8 + trk.b * 0.7), finalSnowMask);
  float alpha2 = clamp(baseRough * baseRough + slopeVar * 1.45, 0.02, 0.96);
  float denom = NdotH * NdotH * (alpha2 - 1.0) + 1.0;
  float D = alpha2 / (3.14159 * denom * denom + 1e-5);
  float fres = pow(1.0 - NdotV, 4.2);
  float F0 = mix(0.035, 0.022, finalSnowMask);
  float F = F0 + (1.0 - F0) * fres;
  vec3 spec = sunColor * (D * F * 0.42 + fres * 0.14 * finalSnowMask) * totalShadow * (0.3 + 0.7 * NdotL);

  // View-dependent Cyan-Blue Snow Wrap-Translucency SSS (Barré-Brisebois & Bouchard 2011)
  float backL = pow(max(dot(V, normalize(-L + N * 0.42)), 0.0), 3.0);
  float trenchSSS = trk.r * 0.36 + trk.g * 0.28;
  vec3 sss = sssColor * (backL * 0.36 + trenchSSS * (0.4 + 0.6 * totalShadow)) * sunColor * finalSnowMask;

  // Layer 5: 2-Layer Diamond-Dust Glints (strictly on sunlit snow!)
  vec3 glints = evalSnowSparkle(vWorldPos, N, V, L, camDist) * sunColor * totalShadow * finalSnowMask * (0.45 + 0.55 * NdotL);

  vec3 col = direct + indirect + spec + sss + glints;
  col = applyAlpineAerial(col, vWorldPos, uCamPos, L, uMistStr);
  fragColor = vec4(col, 1.0);
}
`;

// ============================================================================
// Pass 3: Glacial Tarn Water Shader (4-Octave fBM + Mountain-Occluded Fresnel)
// ============================================================================
const WATER_VS = COMMON_GLSL + `
layout(location = 0) in vec2 aUv;
uniform mat4 uViewProj;
out vec3 vWorldPos;
void main() {
  float x = (aUv.x - 0.5) * WORLD_X * 0.56;
  float z = aUv.y * WORLD_Z * 0.64;
  float y = WATER_Y + 9.5 * aUv.y;
  vWorldPos = vec3(x, y, z);
  gl_Position = uViewProj * vec4(vWorldPos, 1.0);
}
`;

const WATER_FS = COMMON_GLSL + `
in vec3 vWorldPos;
uniform sampler2D uPackedTex;
uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform float uTime;
uniform int uMode;
uniform float uMistStr;
out vec4 fragColor;

float fbmWater(vec2 p, float t) {
  float v = 0.0; float a = 0.5;
  mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
  for (int i = 0; i < 4; i++) {
    v += a * vnoise2(p + vec2(t * 0.32, -t * 0.24));
    p = rot * p * 2.08 + 13.7;
    a *= 0.5;
  }
  return v;
}

void main() {
  float groundY = evalWorldHeight(uPackedTex, vWorldPos.xz, uMode);
  float depth = vWorldPos.y - groundY;
  if (depth < -0.15) discard;
  if (uMode == 0) {
    fragColor = vec4(0.24, 0.45, 0.56, 1.0);
    return;
  }
  vec3 V = normalize(uCamPos - vWorldPos);
  vec3 L = normalize(uSunDir);
  vec2 wp = vWorldPos.xz * 0.11;
  float h0 = fbmWater(wp, uTime);
  float hx = fbmWater(wp + vec2(0.08, 0.0), uTime) - h0;
  float hz = fbmWater(wp + vec2(0.0, 0.08), uTime) - h0;
  vec3 N = normalize(vec3(-hx * 1.15, 1.0, -hz * 1.15));

  float cosT = max(dot(N, V), 0.0);
  float F = 0.020 + 0.980 * pow(1.0 - cosT, 5.0);
  vec3 R = reflect(-V, N);
  vec3 mtnRefl = vec3(0.025, 0.044, 0.072);
  vec3 skyRefl = evalSky(vec3(R.x, max(R.y, 0.04), R.z), L) * 0.52;
  vec3 refl = mix(mtnRefl, skyRefl, smoothstep(0.12, 0.44, R.y));

  vec3 deepWater = vec3(0.008, 0.062, 0.095);
  vec3 shallowWater = vec3(0.045, 0.175, 0.195);
  vec3 body = mix(shallowWater, deepWater, clamp(depth / 10.0, 0.0, 1.0));
  vec3 H = normalize(V + L);
  float spec = pow(max(dot(N, H), 0.0), 220.0) * 3.0;
  vec3 col = mix(body, refl, clamp(F * 0.90, 0.0, 0.85)) + vec3(1.0, 0.80, 0.52) * spec;
  col = applyAlpineAerial(col, vWorldPos, uCamPos, L, uMistStr);
  fragColor = vec4(col, 1.0);
}
`;

// ============================================================================
// Pass 4: Layer 7 — 1:1 Terrain-Matched Snow-Laden Spruce Shader (spruce.frag.glsl!)
// ============================================================================
const TREE_VS = COMMON_GLSL + `
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in vec3 aMat;      // x: 0=bark, 1=needles, 2=snowCushion | y: coreAO | z: hNorm
layout(location = 3) in vec4 iPosScale;
layout(location = 4) in vec2 iYawSeed;

uniform mat4 uViewProj;
uniform float uTime;
out vec3 vWorldPos;
out vec3 vNorm;
out vec3 vMat;
out float vSeed;

void main() {
  float c = cos(iYawSeed.x);
  float s = sin(iYawSeed.x);
  vec3 p = aPos * iPosScale.w;
  float sway = sin(uTime * 1.1 + iPosScale.x * 0.08 + iPosScale.z * 0.06) * 0.014 * max(p.y, 0.0);
  vec3 rp = vec3(p.x * c - p.z * s + sway, p.y, p.x * s + p.z * c);
  vec3 rn = vec3(aNorm.x * c - aNorm.z * s, aNorm.y, aNorm.x * s + aNorm.z * c);
  vWorldPos = iPosScale.xyz + rp;
  vNorm = normalize(rn);
  vMat = aMat;
  vSeed = iYawSeed.y;
  gl_Position = uViewProj * vec4(vWorldPos, 1.0);
}
`;

const TREE_FS = COMMON_GLSL + `
in vec3 vWorldPos;
in vec3 vNorm;
in vec3 vMat;
in float vSeed;

uniform sampler2D uHorizonTex;
uniform sampler2D uSastrugiTex;
uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform int uMode;
uniform float uRimeStr;
uniform float uMistStr;
out vec4 fragColor;

// Exact 1:1 terrain-matched snow-flower cushion shading (alpine-snow-shader-lab evalLushSnowCushion!)
vec3 evalLushSnowCushion(vec3 wp, vec3 geomN, vec3 L, vec3 V, float coreAO, vec3 sunColor, float sunInt, vec3 shadowTint, vec3 groundBounce, vec3 sssColor, float mtnSh, float svfAO) {
  vec2 uv1 = wp.xz * 0.24;
  vec4 sn = texture(uSastrugiTex, uv1);
  vec3 sN = normalize(geomN + vec3((sn.x * 2.0 - 1.0) * 0.28, 0.0, (sn.y * 2.0 - 1.0) * 0.28));
  float cavAO = mix(1.0, sn.b, 0.55) * (0.62 + 0.38 * coreAO);

  float NdotL = max(dot(sN, L), 0.0);
  float wrapL = clamp((dot(sN, L) + 0.08) / 1.08, 0.0, 1.0);
  float diff = wrapL * 0.18 + NdotL * 0.82;

  vec3 snowAlbedo = vec3(0.90, 0.94, 0.99);
  vec3 direct = (snowAlbedo / 3.14159) * sunColor * sunInt * diff * mtnSh * cavAO;
  float skyF = clamp(0.42 + 0.58 * sN.y, 0.18, 1.0);
  vec3 indirect = snowAlbedo * mix(groundBounce * 0.62, shadowTint, skyF) * 0.74 * svfAO * cavAO;

  vec3 H = normalize(L + V);
  float fres = pow(max(1.0 - max(dot(sN, V), 0.0), 0.001), 3.6);
  float spec = pow(max(dot(sN, H), 0.001), 22.0) * 0.20 * mtnSh + fres * 0.12;
  float backL = pow(max(dot(V, normalize(-L + sN * 0.40)), 0.0), 2.8);
  vec3 sss = sssColor * (backL * 0.34 + fres * 0.12) * sunColor * (0.4 + 0.6 * mtnSh);
  return direct + indirect + sunColor * spec + sss;
}

void main() {
  vec3 N = normalize(vNorm);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(uCamPos - vWorldPos);
  vec3 L = normalize(uSunDir);

  if (uMode == 0) {
    float ndl = max(dot(N, L), 0.0);
    fragColor = vec4(vec3(0.08, 0.25, 0.07) * (ndl * 0.95 + 0.30), 1.0);
    return;
  }

  vec2 demUv = clamp(vec2(vWorldPos.x / WORLD_X + 0.5, vWorldPos.z / WORLD_Z), 0.002, 0.998);
  vec4 hor = texture(uHorizonTex, demUv);
  float svfAO = clamp(hor.a, 0.26, 1.0);
  vec2 hDir = normalize(L.xz + vec2(1e-5));
  float wE = max(hDir.x, 0.0), wW = max(-hDir.x, 0.0), wS = max(-hDir.y, 0.0);
  float horSin = (hor.r * wE + hor.g * wS + hor.b * wW) / (wE + wW + wS + 1e-4);
  float mtnSh = mix(0.22, 1.0, smoothstep(horSin - 0.05, horSin + 0.06, L.y));

  float sunWarm = clamp(1.0 - (L.y - 0.12) * 2.5, 0.0, 1.0);
  vec3 sunColor = mix(vec3(1.0, 0.96, 0.90), vec3(1.18, 0.66, 0.36), sunWarm);
  float sunInt = mix(2.75, 3.35, sunWarm);
  vec3 shadowTint = mix(vec3(0.20, 0.36, 0.66), vec3(0.16, 0.24, 0.52), sunWarm);
  vec3 groundBounce = mix(vec3(0.45, 0.52, 0.62), vec3(0.42, 0.34, 0.36), sunWarm);
  vec3 sssColor = mix(vec3(0.18, 0.62, 0.88), vec3(0.32, 0.56, 0.82), sunWarm);

  float coreAO = clamp(vMat.y, 0.22, 1.0);
  float hNorm = clamp(vMat.z, 0.0, 1.0);

  vec3 col;
  if (vMat.x < 0.5) {
    vec3 bark = vec3(0.065, 0.044, 0.030);
    float ndl = max(dot(N, L), 0.0);
    col = bark * (sunColor * sunInt * ndl * mtnSh * 0.55 + shadowTint * 0.55 * svfAO) * coreAO;
  } else if (vMat.x < 1.5 || uMode == 1) {
    // Rich deep alpine cedar-emerald evergreen needles (strong dark silhouette contrast vs white snow!)
    float clump = vnoise2(vWorldPos.xz * 1.4 + vWorldPos.y * 0.7);
    vec3 bN = normalize(N + vec3(clump - 0.5, 0.15, (vSeed - 0.5) * 0.5) * 0.65);
    float ndl = max(dot(bN, L), 0.0);
    vec3 needleCol = mix(vec3(0.008, 0.028, 0.014), vec3(0.032, 0.068, 0.028), clamp(coreAO * 0.75 + vSeed * 0.35, 0.0, 1.0));
    float backL = pow(max(dot(V, -normalize(L + bN * 0.25)), 0.0), 2.6);
    vec3 trans = vec3(0.08, 0.20, 0.09) * backL * sunColor * mtnSh * 0.75 * coreAO;
    float crownAO = mix(0.20, 1.0, coreAO * (0.48 + 0.52 * hNorm));
    vec3 pineLit = needleCol * (sunColor * sunInt * ndl * mtnSh * 0.62 + shadowTint * 0.48 * svfAO) * crownAO + trans;

    if (uMode >= 2) {
      // Restrained upper-tip rime frosting (keeps 65%+ deep evergreen contrast!)
      float frostExp = smoothstep(0.42, 0.88, bN.y + (clump - 0.52) * 0.45) * smoothstep(0.42, 0.85, coreAO);
      float snowDust = clamp(frostExp * (0.14 + uRimeStr * 0.46), 0.0, 0.52);
      vec3 snowC = evalLushSnowCushion(vWorldPos, bN, L, V, coreAO, sunColor, sunInt, shadowTint, groundBounce, sssColor, mtnSh, svfAO);
      float rimFrost = pow(max(1.0 - max(dot(bN, V), 0.0), 0.001), 3.0) * uRimeStr * coreAO * 0.22;
      col = mix(pineLit, snowC, snowDust) + sunColor * rimFrost * 0.35 * mtnSh;
    } else {
      col = pineLit;
    }
  } else {
    // Plump 3D snow-flower cushions draped atop spruce boughs (only on upper crown whorls!)
    col = evalLushSnowCushion(vWorldPos, N, L, V, coreAO, sunColor, sunInt, shadowTint, groundBounce, sssColor, mtnSh, svfAO);
  }

  col = applyAlpineAerial(col, vWorldPos, uCamPos, L, uMistStr);
  fragColor = vec4(col, 1.0);
}
`;

// ============================================================================
// Pass 5: HDR Post-FX Composite (Karis-Safe Bloom + Radial Sun God-Rays + AgX Punchy!)
// ============================================================================
const POST_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uHdrTex;
uniform vec2 uSunScreen;
uniform float uSunVis;
uniform int uMode;
out vec4 fragColor;

vec3 agxDefaultContrastApprox(vec3 x) {
  vec3 x2 = x * x;
  vec3 x4 = x2 * x2;
  return + 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

vec3 agxToneMap(vec3 col, float exposure) {
  col = max(col * exp2(exposure), vec3(0.0));
  const mat3 agx_mat = mat3(
    0.842479062253094, 0.0423282422610123, 0.0423756549057051,
    0.0784335999999992, 0.878468636469772, 0.0784336,
    0.0792237451477643, 0.0791661274605434, 0.879142973793104
  );
  const mat3 agx_mat_inv = mat3(
     1.19687900512017,  -0.0528968517574562, -0.0529716355144438,
    -0.0980208811401368, 1.15190312990417,   -0.0980434501171241,
    -0.0990297440797205,-0.0989611768448433,  1.15107367264116
  );
  vec3 val = agx_mat * col;
  val = clamp(log2(max(val, vec3(1e-6))), -12.47393, 4.026069);
  val = (val - (-12.47393)) / (4.026069 - (-12.47393));
  val = agxDefaultContrastApprox(val);
  val = agx_mat_inv * val;
  float luma = dot(val, vec3(0.2126, 0.7152, 0.0722));
  val = mix(vec3(luma), val, 1.16);
  val = pow(clamp(val, 0.0, 1.0), vec3(1.05));
  return pow(clamp(val, 0.0, 1.0), vec3(1.0 / 2.2));
}

void main() {
  vec3 col = texture(uHdrTex, vUv).rgb;
  if (uMode == 0) {
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
    return;
  }

  // Karis-safe 9-tap soft HDR bloom around sunlit peaks & glints (Modes C & D)
  if (uMode >= 2) {
    vec2 px = 1.0 / vec2(textureSize(uHdrTex, 0));
    vec3 bloom = vec3(0.0);
    float wSum = 0.0;
    for (int dy = -2; dy <= 2; dy++) {
      for (int dx = -2; dx <= 2; dx++) {
        vec3 s = texture(uHdrTex, clamp(vUv + vec2(float(dx), float(dy)) * px * 3.5, 0.001, 0.999)).rgb;
        vec3 bright = max(s - vec3(1.15), vec3(0.0));
        float kw = 1.0 / (1.0 + dot(bright, vec3(0.299, 0.587, 0.114)));
        float gw = exp(-0.18 * float(dx * dx + dy * dy));
        bloom += bright * kw * gw;
        wSum += gw;
      }
    }
    col += (bloom / max(wSum, 1e-4)) * (uMode == 3 ? 0.34 : 0.22);

    // Subtle radial screen-space sun god-rays (Mitchell 2007) in Golden Alpenglow mode
    if (uMode == 3 && uSunVis > 0.01) {
      vec2 delta = (vUv - uSunScreen) * (0.45 / 12.0);
      vec2 suv = vUv;
      vec3 rayAcc = vec3(0.0);
      float decay = 1.0;
      for (int i = 0; i < 12; i++) {
        suv -= delta;
        vec3 s = texture(uHdrTex, clamp(suv, 0.002, 0.998)).rgb;
        rayAcc += max(s - vec3(1.05), vec3(0.0)) * decay;
        decay *= 0.86;
      }
      col += rayAcc * 0.022 * uSunVis * vec3(1.15, 0.82, 0.54);
    }
  }

  float expEV = (uMode == 1) ? -0.45 : ((uMode == 3) ? -0.26 : -0.34);
  vec3 mapped = agxToneMap(col, expEV);
  // Delicate photographic lens vignette
  vec2 vig = vUv - 0.5;
  mapped *= clamp(1.0 - dot(vig, vig) * 0.22, 0.82, 1.0);
  fragColor = vec4(mapped, 1.0);
}
`;

// ============================================================================
// Geometry Builders: 6-Level Clipmap Rings, Seamless Sastrugi Texture, Snow-Laden Spruce
// ============================================================================
function buildClipmapRingMesh(N, hollowInner) {
  const half = N / 2;
  const innerHalf = hollowInner ? N / 4 : -1;
  const verts = [];
  const idxMap = new Int32Array((N + 1) * (N + 1)).fill(-1);
  let vCount = 0;

  function addVert(ix, iz) {
    const key = iz * (N + 1) + ix;
    if (idxMap[key] !== -1) return idxMap[key];
    const x = ix - half;
    const z = iz - half;
    const onEdge = (ix === 0 || ix === N || iz === 0 || iz === N) ? 1.0 : 0.0;
    verts.push(x, z, onEdge);
    idxMap[key] = vCount;
    return vCount++;
  }

  const indices = [];
  for (let j = 0; j < N; j++) {
    for (let i = 0; i < N; i++) {
      const cx = i - half + 0.5;
      const cz = j - half + 0.5;
      if (hollowInner && Math.abs(cx) < innerHalf && Math.abs(cz) < innerHalf) continue;
      const a = addVert(i, j);
      const b = addVert(i + 1, j);
      const c = addVert(i, j + 1);
      const d = addVert(i + 1, j + 1);
      indices.push(a, c, b, b, c, d);
    }
  }

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 12, 0);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 12, 8);
  const ebo = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(indices), gl.STATIC_DRAW);
  gl.bindVertexArray(null);
  return { vao, count: indices.length };
}

function buildWaterGrid(nx, nz) {
  const verts = new Float32Array((nx + 1) * (nz + 1) * 2);
  let p = 0;
  for (let j = 0; j <= nz; j++) {
    for (let i = 0; i <= nx; i++) {
      verts[p++] = i / nx; verts[p++] = j / nz;
    }
  }
  const idx = new Uint32Array(nx * nz * 6);
  let ip = 0;
  for (let j = 0; j < nz; j++) {
    for (let i = 0; i < nx; i++) {
      const a = j * (nx + 1) + i;
      idx[ip++] = a; idx[ip++] = a + nx + 1; idx[ip++] = a + 1;
      idx[ip++] = a + 1; idx[ip++] = a + nx + 1; idx[ip++] = a + nx + 2;
    }
  }
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  const ebo = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
  gl.bindVertexArray(null);
  return { vao, count: idx.length };
}

// Runtime Procedural Seamless 512x512 Anisotropic Wind-Sculpted Sastrugi Normal + Cavity Atlas (0 external files!)
function createSastrugiTexture() {
  const S = 256;
  const h = new Float32Array(S * S);
  const TWO_PI = Math.PI * 2;
  // Multi-harmonic periodic anisotropic wind-scoured sastrugi ridges (100% tileable!)
  for (let y = 0; y < S; y++) {
    const v = y / S;
    for (let x = 0; x < S; x++) {
      const u = x / S;
      const w1 = Math.sin(TWO_PI * (u * 3 + v * 1) + 0.65 * Math.sin(TWO_PI * (v * 2 - u * 1)));
      const w2 = Math.sin(TWO_PI * (u * 7 - v * 2) + 0.80 * Math.cos(TWO_PI * (u * 2 + v * 3)));
      const w3 = Math.sin(TWO_PI * (u * 13 + v * 4) + 0.55 * Math.sin(TWO_PI * (u * 5 - v * 4)));
      const w4 = Math.cos(TWO_PI * (u * 23 - v * 9));
      // Sharpen windward crests into realistic sculpted sastrugi waves
      const ridge = Math.pow(0.5 + 0.5 * w1, 1.35) * 0.52 + (0.5 + 0.5 * w2) * 0.28 + (0.5 + 0.5 * w3) * 0.14 + (0.5 + 0.5 * w4) * 0.06;
      h[y * S + x] = ridge;
    }
  }
  const rgba = new Uint8Array(S * S * 4);
  for (let y = 0; y < S; y++) {
    const ym = (y - 1 + S) % S, yp = (y + 1) % S;
    for (let x = 0; x < S; x++) {
      const xm = (x - 1 + S) % S, xp = (x + 1) % S;
      const dx = (h[y * S + xm] - h[y * S + xp]) * 3.8;
      const dz = (h[ym * S + x] - h[yp * S + x]) * 3.8;
      const k = (y * S + x) * 4;
      rgba[k + 0] = Math.max(0, Math.min(255, Math.round((dx * 0.5 + 0.5) * 255)));
      rgba[k + 1] = Math.max(0, Math.min(255, Math.round((dz * 0.5 + 0.5) * 255)));
      rgba[k + 2] = Math.max(0, Math.min(255, Math.round((0.55 + 0.45 * h[y * S + x]) * 255))); // Cavity AO
      rgba[k + 3] = Math.max(0, Math.min(255, Math.round(Math.pow(h[y * S + x], 1.8) * 255)));  // Wind-packed crust mask
    }
  }
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, S, S, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  return tex;
}

// 11-Whorl Snow-Laden Alpine Spruce with Bark (0), Needles (1), AND 3D Snow-Flower Cushions (2)!
function buildSnowLadenSpruceGeometry() {
  const data = []; // [px,py,pz, nx,ny,nz, matId, coreAO, hNorm] (9 floats per vertex)
  function pushTri(a, b, c, matId, coreAO, hNorm) {
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    const vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len; ny /= len; nz /= len;
    for (const p of [a, b, c]) {
      data.push(p[0], p[1], p[2], nx, ny, nz, matId, coreAO, hNorm);
    }
  }
  const H = 15.0;
  for (let s = 0; s < 5; s++) {
    const a0 = (s / 5) * Math.PI * 2, a1 = ((s + 1) / 5) * Math.PI * 2;
    const p00 = [0.42 * Math.cos(a0), 0, 0.42 * Math.sin(a0)];
    const p01 = [0.42 * Math.cos(a1), 0, 0.42 * Math.sin(a1)];
    const p10 = [0.08 * Math.cos(a0), H * 0.92, 0.08 * Math.sin(a0)];
    const p11 = [0.08 * Math.cos(a1), H * 0.92, 0.08 * Math.sin(a1)];
    pushTri(p00, p01, p11, 0.0, 0.45, 0.2);
    pushTri(p00, p11, p10, 0.0, 0.45, 0.2);
  }
  const whorls = 11;
  for (let w = 0; w < whorls; w++) {
    const t = 0.12 + 0.85 * (w / (whorls - 1));
    const y0 = t * H;
    const env = Math.pow(1.0 - t, 0.72) * (0.88 + 0.22 * Math.sin(t * 9.0));
    const blen = Math.max(0.75, H * 0.29 * env);
    const nb = Math.max(4, Math.round(5 + 4 * (1.0 - t)));
    const baseAng = w * 1.27;
    for (let b = 0; b < nb; b++) {
      const ang = baseAng + (b / nb) * Math.PI * 2 + Math.sin(w * 7 + b * 3) * 0.18;
      const dx = Math.cos(ang), dz = Math.sin(ang);
      const sx = -dz, sz = dx;
      const bl = blen * (0.85 + 0.30 * Math.abs(Math.sin(w * 11 + b * 5)));
      const droop = -0.32 * bl * (1.0 - 0.6 * t);
      const fw = bl * 0.56;
      const pStart = [dx * 0.18, y0, dz * 0.18];
      const pMid = [dx * bl * 0.55, y0 + droop * 0.45 + fw * 0.16, dz * bl * 0.55];
      const pTip = [dx * bl, y0 + droop, dz * bl];
      const pL = [dx * bl * 0.58 + sx * fw * 0.65, y0 + droop * 0.55 - fw * 0.22, dz * bl * 0.58 + sz * fw * 0.65];
      const pR = [dx * bl * 0.58 - sx * fw * 0.65, y0 + droop * 0.55 - fw * 0.22, dz * bl * 0.58 - sz * fw * 0.65];
      pushTri(pStart, pL, pTip, 1.0, 0.52 + 0.45 * t, t);
      pushTri(pStart, pTip, pR, 1.0, 0.52 + 0.45 * t, t);
      pushTri(pStart, pMid, pL, 1.0, 0.72, t);
      pushTri(pStart, pR, pMid, 1.0, 0.72, t);

      // Plump 3D Snow-Flower Cushion (matId = 2) selectively capping upper crown boughs (keeps dark pine contrast!)
      if (w >= 6 && (b % 2 === 0)) {
        const lift = 0.20 + 0.12 * t;
        const cStart = [dx * 0.28, y0 + lift * 0.8, dz * 0.28];
        const cMid = [dx * bl * 0.52, y0 + droop * 0.40 + lift * 1.45, dz * bl * 0.52];
        const cTip = [dx * bl * 0.90, y0 + droop * 0.85 + lift * 0.45, dz * bl * 0.90];
        const cL = [dx * bl * 0.52 + sx * fw * 0.46, y0 + droop * 0.46 + lift * 0.5, dz * bl * 0.52 + sz * fw * 0.46];
        const cR = [dx * bl * 0.52 - sx * fw * 0.46, y0 + droop * 0.46 + lift * 0.5, dz * bl * 0.52 - sz * fw * 0.46];
        pushTri(cStart, cL, cMid, 2.0, 0.82 + 0.18 * t, t);
        pushTri(cStart, cMid, cR, 2.0, 0.82 + 0.18 * t, t);
        pushTri(cMid, cL, cTip, 2.0, 0.88, t);
        pushTri(cMid, cTip, cR, 2.0, 0.88, t);
      }
    }
  }
  return new Float32Array(data);
}

function buildLazyConeGeometry() {
  const data = [];
  const segs = 10, r = 3.2, H = 14.0;
  for (let s = 0; s < segs; s++) {
    const a0 = (s / segs) * Math.PI * 2, a1 = ((s + 1) / segs) * Math.PI * 2;
    const am = 0.5 * (a0 + a1);
    const nx = Math.cos(am) * 0.97, ny = 0.24, nz = Math.sin(am) * 0.97;
    data.push(
      r * Math.cos(a0), 0, r * Math.sin(a0), nx, ny, nz, 1.0, 1.0, 0.5,
      r * Math.cos(a1), 0, r * Math.sin(a1), nx, ny, nz, 1.0, 1.0, 0.5,
      0, H, 0, nx, ny, nz, 1.0, 1.0, 1.0
    );
  }
  return new Float32Array(data);
}

// ============================================================================
// Matrix & Texture Helpers
// ============================================================================
function perspective(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5), nf = 1.0 / (near - far);
  return new Float32Array([f / aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
}
function lookAt(eye, tgt, up) {
  let zx = eye[0]-tgt[0], zy = eye[1]-tgt[1], zz = eye[2]-tgt[2];
  let zl = Math.hypot(zx, zy, zz); zx/=zl; zy/=zl; zz/=zl;
  let xx = up[1]*zz - up[2]*zy, xy = up[2]*zx - up[0]*zz, xz = up[0]*zy - up[1]*zx;
  let xl = Math.hypot(xx, xy, xz); xx/=xl; xy/=xl; xz/=xl;
  let yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
  return new Float32Array([xx,yx,zx,0, xy,yy,zy,0, xz,yz,zz,0, -(xx*eye[0]+xy*eye[1]+xz*eye[2]), -(yx*eye[0]+yy*eye[1]+yz*eye[2]), -(zx*eye[0]+zy*eye[1]+zz*eye[2]), 1]);
}
function mulMat4(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
  return o;
}
function invertMat4(m) {
  const inv = new Float32Array(16);
  inv[0] = m[5]*m[10]*m[15]-m[5]*m[11]*m[14]-m[9]*m[6]*m[15]+m[9]*m[7]*m[14]+m[13]*m[6]*m[11]-m[13]*m[7]*m[10];
  inv[4] = -m[4]*m[10]*m[15]+m[4]*m[11]*m[14]+m[8]*m[6]*m[15]-m[8]*m[7]*m[14]-m[12]*m[6]*m[11]+m[12]*m[7]*m[10];
  inv[8] = m[4]*m[9]*m[15]-m[4]*m[11]*m[13]-m[8]*m[5]*m[15]+m[8]*m[7]*m[13]+m[12]*m[5]*m[11]-m[12]*m[7]*m[9];
  inv[12] = -m[4]*m[9]*m[14]+m[4]*m[10]*m[13]+m[8]*m[5]*m[14]-m[8]*m[6]*m[13]-m[12]*m[5]*m[10]+m[12]*m[6]*m[9];
  inv[1] = -m[1]*m[10]*m[15]+m[1]*m[11]*m[14]+m[9]*m[2]*m[15]-m[9]*m[3]*m[14]-m[13]*m[2]*m[11]+m[13]*m[3]*m[10];
  inv[5] = m[0]*m[10]*m[15]-m[0]*m[11]*m[14]-m[8]*m[2]*m[15]+m[8]*m[3]*m[14]+m[12]*m[2]*m[11]-m[12]*m[3]*m[10];
  inv[9] = -m[0]*m[9]*m[15]+m[0]*m[11]*m[13]+m[8]*m[1]*m[15]-m[8]*m[3]*m[13]-m[12]*m[1]*m[11]+m[12]*m[3]*m[9];
  inv[13] = m[0]*m[9]*m[14]-m[0]*m[10]*m[13]-m[8]*m[1]*m[14]+m[8]*m[2]*m[13]+m[12]*m[1]*m[10]-m[12]*m[2]*m[9];
  inv[2] = m[1]*m[6]*m[15]-m[1]*m[7]*m[14]-m[5]*m[2]*m[15]+m[5]*m[3]*m[14]+m[13]*m[2]*m[7]-m[13]*m[3]*m[6];
  inv[6] = -m[0]*m[6]*m[15]+m[0]*m[7]*m[14]+m[4]*m[2]*m[15]-m[4]*m[3]*m[14]-m[12]*m[2]*m[7]+m[12]*m[3]*m[6];
  inv[10] = m[0]*m[5]*m[15]-m[0]*m[7]*m[13]-m[4]*m[1]*m[15]+m[4]*m[3]*m[13]+m[12]*m[1]*m[7]-m[12]*m[3]*m[5];
  inv[14] = -m[0]*m[5]*m[14]+m[0]*m[6]*m[13]+m[4]*m[1]*m[14]-m[4]*m[2]*m[13]-m[12]*m[1]*m[6]+m[12]*m[2]*m[5];
  inv[3] = -m[1]*m[6]*m[11]+m[1]*m[7]*m[10]+m[5]*m[2]*m[11]-m[5]*m[3]*m[10]-m[9]*m[2]*m[7]+m[9]*m[3]*m[6];
  inv[7] = m[0]*m[6]*m[11]-m[0]*m[7]*m[10]-m[4]*m[2]*m[11]+m[4]*m[3]*m[10]+m[8]*m[2]*m[7]-m[8]*m[3]*m[6];
  inv[11] = -m[0]*m[5]*m[11]+m[0]*m[7]*m[9]+m[4]*m[1]*m[11]-m[4]*m[3]*m[9]-m[8]*m[1]*m[7]+m[8]*m[3]*m[5];
  inv[15] = m[0]*m[5]*m[10]-m[0]*m[6]*m[9]-m[4]*m[1]*m[10]+m[4]*m[2]*m[9]+m[8]*m[1]*m[6]-m[8]*m[2]*m[5];
  let det = m[0]*inv[0]+m[1]*inv[4]+m[2]*inv[8]+m[3]*inv[12];
  if (Math.abs(det) < 1e-8) return inv;
  det = 1.0 / det;
  for (let i = 0; i < 16; i++) inv[i] *= det;
  return inv;
}

function loadImage(src) {
  return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; });
}

function createTex(img, nearest) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  if (nearest) {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  } else {
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  }
  return tex;
}

function createFbo(w, h, withDepth) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  const intFmt = hasFloatFbo ? gl.RGBA16F : gl.RGBA8;
  const typ = hasFloatFbo ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
  gl.texImage2D(gl.TEXTURE_2D, 0, intFmt, w, h, 0, gl.RGBA, typ, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  let rbo = null;
  if (withDepth) {
    rbo = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, rbo);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, rbo);
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return { fbo, tex, rbo, w, h };
}

async function init() {
  const [packedImg, albedoImg, horizonImg] = await Promise.all([
    loadImage(PACKED_DATA_URI), loadImage(ALBEDO_DATA_URI), loadImage(HORIZON_DATA_URI)
  ]);

  const packedTex = createTex(packedImg, true);
  const albedoTex = createTex(albedoImg, false);
  const horizonTex = createTex(horizonImg, false);
  const sastrugiTex = createSastrugiTexture();

  // CRITICAL: Read raw un-premultiplied RGBA height/tree pixels via WebGL2 FBO readPixels!
  // (HTML5 Canvas 2D drawImage premultiplies RGB by A, silently zeroing height wherever tree_mask == 0!)
  const pxData = new Uint8Array(512 * 512 * 4);
  const readFbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, readFbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, packedTex, 0);
  gl.readPixels(0, 0, 512, 512, gl.RGBA, gl.UNSIGNED_BYTE, pxData);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.deleteFramebuffer(readFbo);

  function sampleCpu(u, v) {
    const ix = Math.max(0, Math.min(511, Math.floor(u * 511)));
    const iy = Math.max(0, Math.min(511, Math.floor(v * 511)));
    const k = (iy * 512 + ix) * 4;
    return { h: (pxData[k] * 256 + pxData[k + 1]) / 65535.0, treeProb: pxData[k + 3] / 255.0 };
  }

  function cpuShoulder(wx, wz) {
    const dx = (wx - 10.0) / 92.0;
    const t = Math.max(0.0, Math.min(1.0, (126.0 - wz) / (126.0 - 22.0)));
    const s = t * t * (3.0 - 2.0 * t);
    return s * Math.exp(-dx * dx * 0.65) * 44.0;
  }

  // Deterministic placement of 2,400 snow-laden spruces (keep foreground carved ski run open!)
  let seed = 374090;
  function rand() { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }

  const MAX_TREES = 2400;
  const treePosScale = new Float32Array(MAX_TREES * 4);
  const treeYawSeed = new Float32Array(MAX_TREES * 2);
  let placed = 0, attempts = 0;
  while (placed < MAX_TREES && attempts < MAX_TREES * 16) {
    attempts++;
    const u = 0.06 + rand() * 0.88;
    const v = 0.09 + rand() * 0.68;
    const { h, treeProb } = sampleCpu(u, v);
    if (treeProb < 0.16 || rand() > treeProb) continue;
    const wx = (u - 0.5) * 840.0, wz = v * 840.0;
    // Keep foreground ski-track snow shoulder & vista clear!
    if (wz < 118.0 && Math.abs(wx - 12.0) < 38.0) continue;
    const wy = h * 330.0 + cpuShoulder(wx, wz);
    if (wy < 32.8) continue;
    const elevT = Math.max(0, Math.min(1, (wy - 35.0) / 100.0));
    const sc = (0.72 + rand() * 0.65) * (1.08 - 0.40 * elevT);
    treePosScale[placed * 4 + 0] = wx;
    treePosScale[placed * 4 + 1] = wy - 0.9;
    treePosScale[placed * 4 + 2] = wz;
    treePosScale[placed * 4 + 3] = sc;
    treeYawSeed[placed * 2 + 0] = rand() * Math.PI * 2;
    treeYawSeed[placed * 2 + 1] = rand();
    placed++;
  }

  const MAX_CONES = 220;
  const conePosScale = new Float32Array(MAX_CONES * 4);
  const coneYawSeed = new Float32Array(MAX_CONES * 2);
  let cPlaced = 0;
  for (let k = 0; k < MAX_CONES; k++) {
    const u = 0.12 + rand() * 0.76, v = 0.08 + rand() * 0.58;
    const dx = (u - 0.5) * 2.0;
    if (Math.abs(dx) < 0.14) continue;
    const wx = (u - 0.5) * 840.0, wz = v * 840.0;
    const wy = 22.0 + 65.0 * (dx * dx) * (0.4 + 0.7 * v)
      + 155.0 * Math.exp(-(Math.pow(dx / 0.45, 2) + Math.pow((v - 0.80) / 0.24, 2)))
      + 115.0 * Math.exp(-(Math.pow((dx + 0.55) / 0.42, 2) + Math.pow((v - 0.72) / 0.28, 2)))
      + 110.0 * Math.exp(-(Math.pow((dx - 0.55) / 0.42, 2) + Math.pow((v - 0.70) / 0.28, 2)))
      + 9.5 * Math.sin(wx * 0.025) * Math.cos(wz * 0.022);
    conePosScale[cPlaced * 4 + 0] = wx; conePosScale[cPlaced * 4 + 1] = wy - 0.5;
    conePosScale[cPlaced * 4 + 2] = wz; conePosScale[cPlaced * 4 + 3] = 0.75 + rand() * 0.65;
    coneYawSeed[cPlaced * 2 + 0] = rand() * 6.28; coneYawSeed[cPlaced * 2 + 1] = rand();
    cPlaced++;
  }

  const stampProg = createProgram(FULLSCREEN_VS, TRACK_STAMP_FS);
  const skyProg = createProgram(SKY_VS, SKY_FS);
  const terProg = createProgram(TERRAIN_VS, TERRAIN_FS);
  const watProg = createProgram(WATER_VS, WATER_FS);
  const treProg = createProgram(TREE_VS, TREE_FS);
  const postProg = createProgram(FULLSCREEN_VS, POST_FS);

  // Layer 1: 6-Level Nested GPU Geometry Clipmap (Core + 5 Hollow Rings)
  const coreClip = buildClipmapRingMesh(96, false);
  const hollowClip = buildClipmapRingMesh(96, true);
  const waterMesh = buildWaterGrid(48, 64);
  const fsVAO = gl.createVertexArray();

  // Layer 6: Ping-Pong 512x512 Snow-Track Deformation FBO
  let trkA = createFbo(512, 512, false);
  let trkB = createFbo(512, 512, false);
  gl.bindFramebuffer(gl.FRAMEBUFFER, trkA.fbo);
  gl.viewport(0, 0, 512, 512);
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);

  function stampTwinSkiSegment(x0, z0, x1, z1, edgeBias) {
    const dx = x1 - x0, dz = z1 - z0;
    const len = Math.hypot(dx, dz) || 1;
    const rx = -dz / len * 0.52, rz = dx / len * 0.52; // ~1.04m ski track pair width for crisp visibility
    const toUv = (x, z) => [(x - (-46.0)) / 128.0, (z - 26.0) / 128.0];
    const la = toUv(x0 - rx, z0 - rz), lb = toUv(x1 - rx, z1 - rz);
    const ra = toUv(x0 + rx, z0 + rz), rb = toUv(x1 + rx, z1 + rz);
    gl.disable(gl.DEPTH_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, trkB.fbo);
    gl.viewport(0, 0, 512, 512);
    gl.useProgram(stampProg);
    gl.bindVertexArray(fsVAO);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, trkA.tex);
    gl.uniform1i(gl.getUniformLocation(stampProg, "uPrev"), 0);
    gl.uniform2fv(gl.getUniformLocation(stampProg, "uLA"), la);
    gl.uniform2fv(gl.getUniformLocation(stampProg, "uLB"), lb);
    gl.uniform2fv(gl.getUniformLocation(stampProg, "uRA"), ra);
    gl.uniform2fv(gl.getUniformLocation(stampProg, "uRB"), rb);
    gl.uniform1f(gl.getUniformLocation(stampProg, "uRadiusUV"), 0.0046);
    gl.uniform1f(gl.getUniformLocation(stampProg, "uDepth"), 0.96);
    gl.uniform1f(gl.getUniformLocation(stampProg, "uBerm"), 0.92);
    gl.uniform1f(gl.getUniformLocation(stampProg, "uEdgeBias"), edgeBias);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const tmp = trkA; trkA = trkB; trkB = tmp;
  }

  // Pre-stamp two sweeping backcountry freeride carving S-lines visible right across the lower-mid foreground slope!
  for (const offset of [-3.5, 5.5]) {
    let px = 11.0 + offset, pz = 34.0;
    for (let i = 1; i <= 56; i++) {
      const t = i / 56.0;
      const nz = 34.0 + t * 88.0;
      const nx = 11.5 + offset * (1.0 - 0.30 * t) + Math.sin(t * Math.PI * 3.4 + offset * 0.35) * (6.8 + 3.2 * t);
      const bias = Math.cos(t * Math.PI * 3.4 + offset * 0.35) * 0.85;
      stampTwinSkiSegment(px, pz, nx, nz, bias);
      px = nx; pz = nz;
    }
  }

  function buildInstancedVAO(geomArr, posScaleArr, yawSeedArr) {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, geomArr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 36, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 36, 24);
    const ipbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, ipbo);
    gl.bufferData(gl.ARRAY_BUFFER, posScaleArr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(3, 1);
    const iybo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, iybo);
    gl.bufferData(gl.ARRAY_BUFFER, yawSeedArr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(4); gl.vertexAttribPointer(4, 2, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(4, 1);
    gl.bindVertexArray(null);
    return { vao, vertCount: geomArr.length / 9 };
  }

  const spruceVAO = buildInstancedVAO(buildSnowLadenSpruceGeometry(), treePosScale, treeYawSeed);
  const coneVAO = buildInstancedVAO(buildLazyConeGeometry(), conePosScale, coneYawSeed);

  // Camera perched atop the sunlit backcountry ski run (z=30) framing full 650m twin summits + foreground carved ski tracks!
  const startBaseH = sampleCpu(12.0 / 840.0 + 0.5, 30.0 / 840.0).h * 330.0 + cpuShoulder(12.0, 30.0);
  let camPos = [12.0, startBaseH + 5.6, 30.0];
  let camYaw = -0.01;
  let camPitch = -0.048;
  let moveSpeed = 52.0;
  const keys = {};
  let dragging = false, lastX = 0, lastY = 0;

  canvas.addEventListener("mousedown", e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
  window.addEventListener("mouseup", () => { dragging = false; });
  window.addEventListener("mousemove", e => {
    if (!dragging) return;
    camYaw -= (e.clientX - lastX) * 0.004;
    camPitch = Math.max(-1.1, Math.min(1.1, camPitch - (e.clientY - lastY) * 0.004));
    lastX = e.clientX; lastY = e.clientY;
  });
  window.addEventListener("wheel", e => { moveSpeed = Math.max(12, Math.min(220, moveSpeed * (e.deltaY < 0 ? 1.15 : 0.87))); });
  window.addEventListener("keydown", e => {
    keys[e.code] = true;
    if (e.key >= "1" && e.key <= "4") setMode(parseInt(e.key, 10) - 1);
  });
  window.addEventListener("keyup", e => { keys[e.code] = false; });

  const sunElevEl = document.getElementById("sunElev");
  const sunAzimEl = document.getElementById("sunAzim");
  const rimeEl = document.getElementById("rimeStr");
  const mistEl = document.getElementById("mistStr");
  const statsEl = document.getElementById("stats");

  document.querySelectorAll(".tbtn").forEach(btn => {
    btn.addEventListener("click", () => {
      const f = btn.dataset.flag;
      flags[f] = flags[f] ? 0 : 1;
      btn.classList.toggle("on", !!flags[f]);
    });
  });

  function setMode(m) {
    currentMode = m;
    document.querySelectorAll(".mbtn").forEach(btn => btn.classList.toggle("active", parseInt(btn.dataset.mode, 10) === m));
    if (m === 3) {
      // Dramatic 16:45 Golden Alpenglow raking across carved ski berms & twin summits!
      sunElevEl.value = "9.5";
      sunAzimEl.value = "112";
      mistEl.value = "0.80";
      rimeEl.value = "0.42";
    } else if (m === 2) {
      // Crisp 09:30 Alpine Morning Sun (Chamonix cobalt shadows & dark-emerald snow-capped spruces!)
      sunElevEl.value = "21.0";
      sunAzimEl.value = "84";
      mistEl.value = "0.65";
      rimeEl.value = "0.38";
    } else if (m === 1) {
      sunElevEl.value = "18.0";
      sunAzimEl.value = "90";
      mistEl.value = "0.80";
    }
  }
  document.querySelectorAll(".mbtn").forEach(btn => btn.addEventListener("click", () => setMode(parseInt(btn.dataset.mode, 10))));
  setMode(currentMode);

  let hdrFbo = null;
  function ensureHdrFbo() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.floor(window.innerWidth * dpr);
    const h = Math.floor(window.innerHeight * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w; canvas.height = h;
    }
    if (!hdrFbo || hdrFbo.w !== canvas.width || hdrFbo.h !== canvas.height) {
      hdrFbo = createFbo(canvas.width, canvas.height, true);
    }
  }
  window.addEventListener("resize", ensureHdrFbo);
  ensureHdrFbo();

  let lastT = performance.now();
  let fpsAccum = 0, fpsFrames = 0, fpsDisp = 60;

  function frame(now) {
    const dt = Math.min(0.05, (now - lastT) * 0.001);
    lastT = now;
    fpsAccum += dt; fpsFrames++;
    if (fpsAccum >= 0.4) { fpsDisp = Math.round(fpsFrames / fpsAccum); fpsAccum = 0; fpsFrames = 0; }

    const prevX = camPos[0], prevZ = camPos[2];
    const fwd = [Math.sin(camYaw) * Math.cos(camPitch), Math.sin(camPitch), Math.cos(camYaw) * Math.cos(camPitch)];
    const rgt = [Math.cos(camYaw), 0, -Math.sin(camYaw)];
    if (keys["KeyW"] || keys["ArrowUp"]) { camPos[0] += fwd[0]*moveSpeed*dt; camPos[1] += fwd[1]*moveSpeed*dt; camPos[2] += fwd[2]*moveSpeed*dt; }
    if (keys["KeyS"] || keys["ArrowDown"]) { camPos[0] -= fwd[0]*moveSpeed*dt; camPos[1] -= fwd[1]*moveSpeed*dt; camPos[2] -= fwd[2]*moveSpeed*dt; }
    if (keys["KeyD"] || keys["ArrowRight"]) { camPos[0] -= rgt[0]*moveSpeed*dt; camPos[2] -= rgt[2]*moveSpeed*dt; }
    if (keys["KeyA"] || keys["ArrowLeft"]) { camPos[0] += rgt[0]*moveSpeed*dt; camPos[2] += rgt[2]*moveSpeed*dt; }
    if (keys["KeyE"] || keys["Space"]) camPos[1] += moveSpeed * 0.65 * dt;
    if (keys["KeyQ"] || keys["ShiftLeft"]) camPos[1] -= moveSpeed * 0.65 * dt;

    // Live interactive track carving when moving close to the foreground snow slope!
    if (Math.hypot(camPos[0] - prevX, camPos[2] - prevZ) > 0.15 && currentMode >= 2) {
      stampTwinSkiSegment(prevX, prevZ, camPos[0], camPos[2], 0.3);
    }

    ensureHdrFbo();
    const aspect = canvas.width / Math.max(1, canvas.height);
    const proj = perspective(44 * Math.PI / 180, aspect, 0.5, 2600.0);
    const tgt = [camPos[0] + fwd[0], camPos[1] + fwd[1], camPos[2] + fwd[2]];
    const view = lookAt(camPos, tgt, [0, 1, 0]);
    const vp = mulMat4(proj, view);
    const invVP = invertMat4(vp);

    const el = parseFloat(sunElevEl.value) * Math.PI / 180;
    const az = parseFloat(sunAzimEl.value) * Math.PI / 180;
    const sunDir = [Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az)];
    const rimeStr = parseFloat(rimeEl.value);
    const mistStr = parseFloat(mistEl.value);
    const timeSec = now * 0.001;

    // Project sun direction for radial god-rays
    const sunFar = [camPos[0] + sunDir[0] * 1000, camPos[1] + sunDir[1] * 1000, camPos[2] + sunDir[2] * 1000];
    const sx = vp[0]*sunFar[0] + vp[4]*sunFar[1] + vp[8]*sunFar[2] + vp[12];
    const sy = vp[1]*sunFar[0] + vp[5]*sunFar[1] + vp[9]*sunFar[2] + vp[13];
    const sw = vp[3]*sunFar[0] + vp[7]*sunFar[1] + vp[11]*sunFar[2] + vp[15];
    const sunScreen = [sx / Math.max(sw, 1e-4) * 0.5 + 0.5, sy / Math.max(sw, 1e-4) * 0.5 + 0.5];
    const sunVis = sw > 0 ? Math.max(0, 1.0 - Math.hypot(sunScreen[0] - 0.5, sunScreen[1] - 0.5) * 0.9) : 0.0;

    // Render 3D scene into offscreen HDR FBO
    gl.bindFramebuffer(gl.FRAMEBUFFER, hdrFbo.fbo);
    gl.viewport(0, 0, hdrFbo.w, hdrFbo.h);
    gl.clearColor(0.04, 0.07, 0.14, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // 1. Sky Dome
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(skyProg);
    gl.bindVertexArray(fsVAO);
    gl.uniformMatrix4fv(gl.getUniformLocation(skyProg, "uInvViewProj"), false, invVP);
    gl.uniform3fv(gl.getUniformLocation(skyProg, "uCamPos"), camPos);
    gl.uniform3fv(gl.getUniformLocation(skyProg, "uSunDir"), sunDir);
    gl.uniform1i(gl.getUniformLocation(skyProg, "uMode"), currentMode);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // 2. 6-Level Nested GPU Geometry Clipmap Terrain (0.55m near -> 17.6m far!)
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.useProgram(terProg);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, packedTex);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, albedoTex);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, horizonTex);
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, sastrugiTex);
    gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, trkA.tex);
    gl.uniform1i(gl.getUniformLocation(terProg, "uPackedTex"), 0);
    gl.uniform1i(gl.getUniformLocation(terProg, "uAlbedoTex"), 1);
    gl.uniform1i(gl.getUniformLocation(terProg, "uHorizonTex"), 2);
    gl.uniform1i(gl.getUniformLocation(terProg, "uSastrugiTex"), 3);
    gl.uniform1i(gl.getUniformLocation(terProg, "uTrackTex"), 4);
    gl.uniformMatrix4fv(gl.getUniformLocation(terProg, "uViewProj"), false, vp);
    gl.uniform3fv(gl.getUniformLocation(terProg, "uCamPos"), camPos);
    gl.uniform3fv(gl.getUniformLocation(terProg, "uSunDir"), sunDir);
    gl.uniform1f(gl.getUniformLocation(terProg, "uTime"), timeSec);
    gl.uniform1i(gl.getUniformLocation(terProg, "uMode"), currentMode);
    gl.uniform1f(gl.getUniformLocation(terProg, "uMistStr"), mistStr);
    gl.uniform1f(gl.getUniformLocation(terProg, "uEnableTracks"), flags.tracks);
    gl.uniform1f(gl.getUniformLocation(terProg, "uEnableSastrugi"), flags.sastrugi);
    gl.uniform1f(gl.getUniformLocation(terProg, "uEnableGranite"), flags.granite);
    gl.uniform1f(gl.getUniformLocation(terProg, "uEnableGlints"), flags.glints);
    gl.uniform1f(gl.getUniformLocation(terProg, "uEnableClouds"), flags.clouds);

    const locOrigin = gl.getUniformLocation(terProg, "uRingOrigin");
    const locSpacing = gl.getUniformLocation(terProg, "uGridSpacing");
    let spacing = 0.55;
    for (let lvl = 0; lvl < 6; lvl++) {
      const snap = spacing * 2.0;
      const ox = Math.floor(camPos[0] / snap) * snap;
      const oz = Math.floor((camPos[2] + 24.0) / snap) * snap;
      gl.uniform2f(locOrigin, ox, oz);
      gl.uniform1f(locSpacing, spacing);
      const mesh = (lvl === 0) ? coreClip : hollowClip;
      gl.bindVertexArray(mesh.vao);
      gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_INT, 0);
      spacing *= 2.0;
    }

    // 3. Glacial Tarn Water
    gl.useProgram(watProg);
    gl.bindVertexArray(waterMesh.vao);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, packedTex);
    gl.uniform1i(gl.getUniformLocation(watProg, "uPackedTex"), 0);
    gl.uniformMatrix4fv(gl.getUniformLocation(watProg, "uViewProj"), false, vp);
    gl.uniform3fv(gl.getUniformLocation(watProg, "uCamPos"), camPos);
    gl.uniform3fv(gl.getUniformLocation(watProg, "uSunDir"), sunDir);
    gl.uniform1f(gl.getUniformLocation(watProg, "uTime"), timeSec);
    gl.uniform1i(gl.getUniformLocation(watProg, "uMode"), currentMode);
    gl.uniform1f(gl.getUniformLocation(watProg, "uMistStr"), mistStr);
    gl.drawElements(gl.TRIANGLES, waterMesh.count, gl.UNSIGNED_INT, 0);

    // 4. Hardware-Instanced Snow-Laden Spruces (2,400 instances, 1:1 terrain-matched snow cushions!)
    gl.useProgram(treProg);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, horizonTex);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, sastrugiTex);
    gl.uniform1i(gl.getUniformLocation(treProg, "uHorizonTex"), 0);
    gl.uniform1i(gl.getUniformLocation(treProg, "uSastrugiTex"), 1);
    gl.uniformMatrix4fv(gl.getUniformLocation(treProg, "uViewProj"), false, vp);
    gl.uniform3fv(gl.getUniformLocation(treProg, "uCamPos"), camPos);
    gl.uniform3fv(gl.getUniformLocation(treProg, "uSunDir"), sunDir);
    gl.uniform1i(gl.getUniformLocation(treProg, "uMode"), currentMode);
    gl.uniform1f(gl.getUniformLocation(treProg, "uRimeStr"), rimeStr);
    gl.uniform1f(gl.getUniformLocation(treProg, "uMistStr"), mistStr);
    gl.uniform1f(gl.getUniformLocation(treProg, "uTime"), timeSec);
    if (currentMode === 0) {
      gl.bindVertexArray(coneVAO.vao);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, coneVAO.vertCount, cPlaced);
    } else {
      gl.bindVertexArray(spruceVAO.vao);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, spruceVAO.vertCount, placed);
    }

    // 5. HDR Post-FX Composite Pass (Karis Bloom + Radial Sun God-Rays + AgX Punchy -> Screen)
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(postProg);
    gl.bindVertexArray(fsVAO);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, hdrFbo.tex);
    gl.uniform1i(gl.getUniformLocation(postProg, "uHdrTex"), 0);
    gl.uniform2fv(gl.getUniformLocation(postProg, "uSunScreen"), sunScreen);
    gl.uniform1f(gl.getUniformLocation(postProg, "uSunVis"), sunVis);
    gl.uniform1i(gl.getUniformLocation(postProg, "uMode"), currentMode);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    statsEl.textContent = `${fpsDisp} FPS · 6-Lvl Clipmap · ${currentMode === 0 ? cPlaced + " Cones" : placed + " Snow Spruces"} · ${hasFloatFbo ? "RGBA16F HDR" : "RGBA8"}`;
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

init().catch(e => showError(String(e)));
</script>
</body>
</html>
"""


def main() -> None:
    for req in (PACKED_PNG, ALBEDO_JPG, HORIZON_PNG):
        if not req.exists():
            raise FileNotFoundError(f"Missing {req} — run RTX 4090 bakers and download first.")
    p_b64 = base64.b64encode(PACKED_PNG.read_bytes()).decode("ascii")
    a_b64 = base64.b64encode(ALBEDO_JPG.read_bytes()).decode("ascii")
    h_b64 = base64.b64encode(HORIZON_PNG.read_bytes()).decode("ascii")
    html = (
        HTML_TEMPLATE.replace("__PACKED_URI__", f"data:image/png;base64,{p_b64}")
        .replace("__ALBEDO_URI__", f"data:image/jpeg;base64,{a_b64}")
        .replace("__HORIZON_URI__", f"data:image/png;base64,{h_b64}")
    )
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"[Study 37 v3] Built 7-Layer Custom GLSL World: {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
