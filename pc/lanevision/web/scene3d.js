/**
 * LaneVision Forward-Only WebGL2 Renderer (GLSL ES 3.00)
 * World mapping: (x_gl = +x_m, y_gl = +y_m, z_gl = -z_m) with camera looking toward -Z_gl
 * so +x_m is strictly SCREEN RIGHT (no mirroring!).
 * Single front-camera perspective: NO ego car rendered, ONLY forward road/lanes/intersections/vehicles (Z >= 1.8m).
 */

const THEMES = {
  day: {
    bg: [0.957, 0.961, 0.969],       // #F4F5F7
    road: [0.918, 0.929, 0.945],     // #EAEDF1
    corridor: [0.18, 0.50, 0.98],    // Tesla FSD blue ego lane
    laneEgo: [0.36, 0.40, 0.46],
    laneAdj: [0.66, 0.70, 0.75],
    laneYellow: [0.90, 0.72, 0.16],
    carBody: [0.95, 0.96, 0.98],
    carGlass: [0.11, 0.14, 0.19],
    taillight: [0.92, 0.18, 0.18],
    headlight: [1.0, 0.99, 0.96],
    wheel: [0.10, 0.11, 0.13],
    trim: [0.16, 0.18, 0.21],
    rim: [0.78, 0.81, 0.85],
    shadowAlpha: 0.26,
  },
  night: {
    bg: [0.051, 0.067, 0.090],       // #0D1117
    road: [0.086, 0.106, 0.141],     // #161B24
    corridor: [0.24, 0.58, 1.00],    // Bright FSD blue ego lane
    laneEgo: [0.58, 0.63, 0.72],
    laneAdj: [0.31, 0.35, 0.42],
    laneYellow: [0.95, 0.79, 0.30],
    carBody: [0.84, 0.87, 0.91],
    carGlass: [0.05, 0.07, 0.11],
    taillight: [1.0, 0.24, 0.20],
    headlight: [1.0, 0.98, 0.92],
    wheel: [0.05, 0.06, 0.08],
    trim: [0.10, 0.12, 0.15],
    rim: [0.60, 0.64, 0.70],
    shadowAlpha: 0.45,
  },
};

function mat4Perspective(out, fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1.0 / (near - far);
  out[0] = f / aspect; out[1] = 0; out[2] = 0; out[3] = 0;
  out[4] = 0; out[5] = f; out[6] = 0; out[7] = 0;
  out[8] = 0; out[9] = 0; out[10] = (far + near) * nf; out[11] = -1;
  out[12] = 0; out[13] = 0; out[14] = 2 * far * near * nf; out[15] = 0;
  return out;
}

function mat4LookAt(out, eye, center, up) {
  let zx = eye[0] - center[0], zy = eye[1] - center[1], zz = eye[2] - center[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len; zy /= len; zz /= len;
  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1;
  xx /= len; xy /= len; xz /= len;
  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;
  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

function mat4ModelGL(out, tx, ty, tz_gl, yawRad, sx, sy, sz) {
  // Rotate around Y in GL space (note z_gl = -z_m)
  const c = Math.cos(-yawRad), s = Math.sin(-yawRad);
  out[0] = c * sx; out[1] = 0; out[2] = -s * sx; out[3] = 0;
  out[4] = 0; out[5] = sy; out[6] = 0; out[7] = 0;
  out[8] = s * sz; out[9] = 0; out[10] = c * sz; out[11] = 0;
  out[12] = tx; out[13] = ty; out[14] = tz_gl; out[15] = 1;
  return out;
}

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(sh) || "Shader compile error");
  }
  return sh;
}

function createProgram(gl, vsSrc, fsSrc) {
  const p = gl.createProgram();
  gl.attachShader(p, compileShader(gl, gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(p, compileShader(gl, gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(p) || "Program link error");
  }
  return p;
}

// --- Sculpted Low-Poly Vehicle Mesh Builder (Forward = -Z_gl, Rear = +Z_gl) ---
// matId: 0=body, 1=glass, 2=taillight (or headlight when facing_us), 3=wheel
function pushQuad(verts, p0, p1, p2, p3, matId) {
  const ux = p1[0] - p0[0], uy = p1[1] - p0[1], uz = p1[2] - p0[2];
  const vx = p2[0] - p0[0], vy = p2[1] - p0[1], vz = p2[2] - p0[2];
  let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
  const len = Math.hypot(nx, ny, nz) || 1;
  nx /= len; ny /= len; nz /= len;
  for (const p of [p0, p1, p2, p0, p2, p3]) {
    verts.push(p[0], p[1], p[2], nx, ny, nz, matId);
  }
}

function pushBox(verts, x0, y0, z0, x1, y1, z1, matId) {
  // +Y top, -Y bottom, +Z rear, -Z front, +X right, -X left
  pushQuad(verts, [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], matId);
  pushQuad(verts, [x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], matId);
  pushQuad(verts, [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], matId);
  pushQuad(verts, [x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], matId);
  pushQuad(verts, [x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], matId);
  pushQuad(verts, [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], matId);
}

function pushTaperedCabin(verts, wBot, wTop, y0, y1, zFrontBot, zFrontTop, zRearTop, zRearBot) {
  // Roof (body)
  pushQuad(verts, [-wTop, y1, zRearTop], [wTop, y1, zRearTop], [wTop, y1, zFrontTop], [-wTop, y1, zFrontTop], 0.0);
  // Front windshield (glass)
  pushQuad(verts, [wBot, y0, zFrontBot], [-wBot, y0, zFrontBot], [-wTop, y1, zFrontTop], [wTop, y1, zFrontTop], 1.0);
  // Rear glass
  pushQuad(verts, [-wBot, y0, zRearBot], [wBot, y0, zRearBot], [wTop, y1, zRearTop], [-wTop, y1, zRearTop], 1.0);
  // Right side glass
  pushQuad(verts, [wBot, y0, zRearBot], [wBot, y0, zFrontBot], [wTop, y1, zFrontTop], [wTop, y1, zRearTop], 1.0);
  // Left side glass
  pushQuad(verts, [-wBot, y0, zFrontBot], [-wBot, y0, zRearBot], [-wTop, y1, zRearTop], [-wTop, y1, zFrontTop], 1.0);
}

function pushWheels(verts, halfTrack, zFront, zRear, radius) {
  const w = 0.14;
  for (const sx of [-1, 1]) {
    const cx = sx * halfTrack;
    for (const cz of [zFront, zRear]) {
      pushBox(verts, cx - w, 0.02, cz - radius, cx + w, radius * 2.0, cz + radius, 3.0);
    }
  }
}

function buildVehicleMesh(type) {
  const v = [];
  if (type === "TRUCK" || type === "BUS") {
    const w = type === "BUS" ? 1.18 : 1.15;
    const h = type === "BUS" ? 2.75 : 2.90;
    const l = type === "BUS" ? 4.4 : 3.6;
    pushBox(v, -w, 0.36, -l * 0.5, w, h, l * 0.5, 0.0);
    // Rear bumper & red taillights (+Z_gl)
    pushBox(v, -w * 0.96, 0.24, l * 0.48, w * 0.96, 0.52, l * 0.52, 3.0);
    pushBox(v, -w * 0.90, 0.68, l * 0.49, -w * 0.58, 0.90, l * 0.52, 2.0);
    pushBox(v, w * 0.58, 0.68, l * 0.49, w * 0.90, 0.90, l * 0.52, 2.0);
    // Front windshield, grille & white headlights (-Z_gl)
    pushBox(v, -w * 0.90, h * 0.52, -l * 0.52, w * 0.90, h * 0.88, -l * 0.48, 1.0);
    pushBox(v, -w * 0.55, 0.48, -l * 0.52, w * 0.55, 0.92, -l * 0.49, 1.0);
    pushBox(v, -w * 0.90, 0.56, -l * 0.52, -w * 0.62, 0.78, -l * 0.49, 4.0);
    pushBox(v, w * 0.62, 0.56, -l * 0.52, w * 0.90, 0.78, -l * 0.49, 4.0);
    pushWheels(v, w - 0.06, -l * 0.34, l * 0.34, 0.38);
  } else if (type === "SUV") {
    pushBox(v, -0.92, 0.26, -2.20, 0.92, 0.92, 2.20, 0.0);
    pushTaperedCabin(v, 0.84, 0.72, 0.92, 1.66, -1.25, -0.65, 1.45, 1.98);
    // Slim rear LED bar (+Z_gl is rear)
    pushBox(v, -0.84, 0.74, 2.18, -0.40, 0.84, 2.22, 2.0);
    pushBox(v, 0.40, 0.74, 2.18, 0.84, 0.84, 2.22, 2.0);
    // Front grille & bright white headlights (-Z_gl is front)
    pushBox(v, -0.45, 0.38, -2.22, 0.45, 0.70, -2.18, 1.0);
    pushBox(v, -0.84, 0.64, -2.22, -0.50, 0.78, -2.18, 4.0);
    pushBox(v, 0.50, 0.64, -2.22, 0.84, 0.78, -2.18, 4.0);
    pushWheels(v, 0.86, -1.35, 1.35, 0.32);
  } else if (type === "MOTORCYCLE" || type === "BICYCLE") {
    pushBox(v, -0.22, 0.22, -0.95, 0.22, 0.90, 0.95, 0.0);
    pushBox(v, -0.18, 0.90, -0.22, 0.18, 1.48, 0.22, 1.0);
    pushBox(v, -0.12, 0.66, 0.93, 0.12, 0.78, 0.97, 2.0);
    pushBox(v, -0.12, 0.68, -0.97, 0.12, 0.82, -0.93, 4.0);
    pushWheels(v, 0.0, -0.68, 0.68, 0.26);
  } else if (type === "PEDESTRIAN") {
    pushBox(v, -0.20, 0.05, -0.16, 0.20, 1.32, 0.16, 0.0);
    pushBox(v, -0.13, 1.32, -0.13, 0.13, 1.68, 0.13, 1.0);
  } else {
    // Sleek Fastback SEDAN (Front = -Z_gl, Rear = +Z_gl)
    pushBox(v, -0.88, 0.22, -2.18, 0.88, 0.76, 2.18, 0.0);
    pushTaperedCabin(v, 0.78, 0.66, 0.76, 1.40, -1.10, -0.40, 1.05, 1.78);
    // Rear LED taillight bar (+Z_gl)
    pushBox(v, -0.80, 0.62, 2.16, -0.38, 0.71, 2.20, 2.0);
    pushBox(v, 0.38, 0.62, 2.16, 0.80, 0.71, 2.20, 2.0);
    // Front grille & white LED headlights (-Z_gl)
    pushBox(v, -0.42, 0.32, -2.20, 0.42, 0.56, -2.16, 1.0);
    pushBox(v, -0.80, 0.54, -2.20, -0.46, 0.66, -2.16, 4.0);
    pushBox(v, 0.46, 0.54, -2.20, 0.80, 0.66, -2.16, 4.0);
    pushWheels(v, 0.82, -1.32, 1.32, 0.28);
  }
  return new Float32Array(v);
}

const VEHICLE_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in float aMatId;

uniform mat4 uProj;
uniform mat4 uView;
uniform mat4 uModel;

out vec3 vWorldPos;
out vec3 vNormal;
out float vMatId;

void main() {
  vec4 wp = uModel * vec4(aPos, 1.0);
  vWorldPos = wp.xyz;
  vNormal = mat3(uModel) * aNorm;
  vMatId = aMatId;
  gl_Position = uProj * uView * wp;
}`;

const VEHICLE_FS = `#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec3 vNormal;
in float vMatId;

uniform vec3 uCamPos;
uniform vec3 uBodyColor;
uniform vec3 uGlassColor;
uniform vec3 uTailColor;
uniform vec3 uHeadColor;
uniform vec3 uWheelColor;
uniform vec3 uTrimColor;
uniform vec3 uRimColor;
uniform vec3 uFogColor;
uniform vec3 uHighlightColor;
uniform float uHighlightMix;
uniform float uAlpha;

out vec4 fragColor;

void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPos - vWorldPos);
  vec3 L = normalize(vec3(0.32, 0.88, 0.35));
  vec3 L2 = normalize(vec3(-0.55, 0.45, -0.40));
  vec3 H = normalize(L + V);

  float hemi = N.y * 0.5 + 0.5;
  float diff = max(dot(N, L), 0.0);
  float diff2 = max(dot(N, L2), 0.0);
  float ndv = max(dot(N, V), 0.0);
  float rim = pow(1.0 - ndv, 3.0);
  float fresnel = pow(1.0 - ndv, 4.0);
  vec3 R = reflect(-V, N);
  float skyRefl = smoothstep(-0.15, 0.65, R.y);
  vec3 envCol = mix(uFogColor * 0.72, vec3(1.0, 1.0, 1.0), skyRefl);
  float groundAO = mix(0.76, 1.0, smoothstep(0.0, 0.55, vWorldPos.y));

  float spec = pow(max(dot(N, H), 0.0), 42.0);
  float clearSpec = pow(max(dot(N, H), 0.0), 84.0);
  float glassSpec = pow(max(dot(N, H), 0.0), 96.0);

  vec3 base = uBodyColor;
  bool isEmissive = false;
  float specWeight = 0.22;
  if (vMatId > 5.5) {
    base = uRimColor;
    specWeight = 0.42;
  } else if (vMatId > 4.5) {
    base = uTrimColor;
    specWeight = 0.08;
  } else if (vMatId > 3.5) {
    base = uHeadColor * 1.35;
    isEmissive = true;
  } else if (vMatId > 2.5) {
    base = uWheelColor;
    specWeight = 0.04;
  } else if (vMatId > 1.5) {
    base = uTailColor * 1.30;
    isEmissive = true;
  } else if (vMatId > 0.5) {
    base = uGlassColor;
    specWeight = 0.55;
  }

  vec3 lit;
  if (isEmissive) {
    lit = base;
  } else if (vMatId < 0.5) {
    // Pearl-white clearcoat with secondary fill light, Fresnel sky reflection & ground AO
    vec3 shadowTint = vec3(0.74, 0.78, 0.85);
    vec3 shade = mix(shadowTint, vec3(1.04, 1.04, 1.05), 0.36 * hemi + 0.48 * diff + 0.16 * diff2);
    lit = (base * shade * groundAO)
        + vec3(0.34) * clearSpec
        + envCol * (0.06 + 0.16 * fresnel)
        + vec3(0.06) * rim;
  } else if (vMatId < 1.5) {
    // Tinted automotive glass with crisp sky reflection
    lit = base * (0.42 + 0.28 * hemi + 0.24 * diff + 0.10 * diff2)
        + envCol * (0.14 + 0.42 * fresnel)
        + vec3(0.65) * glassSpec;
  } else if (vMatId > 5.5) {
    // Metallic alloy rims
    lit = base * (0.50 + 0.30 * hemi + 0.35 * diff + 0.15 * diff2) * groundAO
        + vec3(specWeight) * spec
        + envCol * (0.20 * fresnel);
  } else {
    lit = base * (0.48 + 0.32 * hemi + 0.32 * diff + 0.12 * diff2) * groundAO
        + vec3(specWeight) * spec
        + vec3(0.10) * rim;
  }
  lit = mix(lit, uHighlightColor, uHighlightMix * (isEmissive ? 0.15 : 0.48));

  float dist = length(vWorldPos - uCamPos);
  float fog = 1.0 - exp(-pow(max(0.0, dist - 26.0) * 0.018, 2.0));
  vec3 col = mix(lit, uFogColor, clamp(fog, 0.0, 1.0));
  fragColor = vec4(col, uAlpha * (1.0 - clamp(fog * 0.92, 0.0, 0.95)));
}`;

const ROAD_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aUv;

uniform mat4 uProj;
uniform mat4 uView;

out vec3 vWorldPos;
out vec2 vUv;

void main() {
  vWorldPos = aPos;
  vUv = aUv;
  gl_Position = uProj * uView * vec4(aPos, 1.0);
}`;

const ROAD_FS = `#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec2 vUv;

uniform vec3 uCamPos;
uniform vec3 uColor;
uniform vec3 uFogColor;
uniform float uDashed;
uniform float uDashPhase;
uniform float uBaseAlpha;

out vec4 fragColor;

void main() {
  float alpha = uBaseAlpha;
  if (uDashed > 0.5) {
    // Forward distance is -vWorldPos.z
    float fwdZ = -vWorldPos.z;
    float cycle = fract((fwdZ + uDashPhase) / 7.5);
    float dash = smoothstep(0.02, 0.06, cycle) * (1.0 - smoothstep(0.42, 0.46, cycle));
    alpha *= dash;
  }
  float edge = 1.0 - smoothstep(0.32, 0.50, abs(vUv.x - 0.5));
  alpha *= edge;

  float dist = length(vWorldPos - uCamPos);
  float fog = 1.0 - exp(-pow(max(0.0, dist - 24.0) * 0.018, 2.0));
  vec3 col = mix(uColor, uFogColor, clamp(fog, 0.0, 1.0));
  fragColor = vec4(col, alpha * (1.0 - clamp(fog, 0.0, 1.0)));
}`;

const SHADOW_FS = `#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec2 vUv;
uniform vec3 uShadowColor;
uniform float uAlpha;
out vec4 fragColor;
void main() {
  float d = length((vUv - 0.5) * 2.0);
  float falloff = smoothstep(1.0, 0.15, d);
  fragColor = vec4(uShadowColor, falloff * uAlpha);
}`;

export class ForwardSceneRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
    if (!this.gl) {
      throw new Error("WebGL2 is required for LaneVision 3D view");
    }
    this.themeName = "day";
    this.dashPhase = 0.0;
    this.lastFrameMs = performance.now();
    this.targetSnapshot = null;
    this.interpVehicles = new Map();
    this.interpLanes = new Map();
    this._initGL();
  }

  setTheme(name) {
    this.themeName = name === "night" ? "night" : "day";
  }

  pushSnapshot(snap) {
    this.targetSnapshot = snap;
  }

  _initGL() {
    const gl = this.gl;
    this.vehicleProg = createProgram(gl, VEHICLE_VS, VEHICLE_FS);
    this.roadProg = createProgram(gl, ROAD_VS, ROAD_FS);
    this.shadowProg = createProgram(gl, ROAD_VS, SHADOW_FS);

    this.vehicleMeshes = {};
    for (const type of ["SEDAN", "SUV", "TRUCK", "BUS", "MOTORCYCLE", "BICYCLE", "PEDESTRIAN"]) {
      const data = buildVehicleMesh(type);
      const vao = gl.createVertexArray();
      const vbo = gl.createBuffer();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 28, 12);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 28, 24);
      this.vehicleMeshes[type] = { vao, count: data.length / 7, indexed: false };
    }
    this._loadBinaryMesh("SEDAN", "/static/assets/sedan_elantra_n.lvmesh");
    this._loadBinaryMesh("SUV", "/static/assets/suv_tucson.lvmesh");

    // Ground plane quad (-32..32, z_gl = 0..-90)
    const groundVerts = new Float32Array([
      -32, 0,   0,  0, 0,
       32, 0,   0,  1, 0,
       32, 0, -90,  1, 1,
      -32, 0,   0,  0, 0,
       32, 0, -90,  1, 1,
      -32, 0, -90,  0, 1,
    ]);
    this.groundVao = gl.createVertexArray();
    const gvbo = gl.createBuffer();
    gl.bindVertexArray(this.groundVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gvbo);
    gl.bufferData(gl.ARRAY_BUFFER, groundVerts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);

    this.ribbonVao = gl.createVertexArray();
    this.ribbonVbo = gl.createBuffer();
    gl.bindVertexArray(this.ribbonVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.ribbonVbo);
    gl.bufferData(gl.ARRAY_BUFFER, 32 * 6 * 5 * 4, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);

    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    // Cache all uniform locations once (0 lookups per frame)
    this.locRoad = {
      uProj: gl.getUniformLocation(this.roadProg, "uProj"),
      uView: gl.getUniformLocation(this.roadProg, "uView"),
      uCamPos: gl.getUniformLocation(this.roadProg, "uCamPos"),
      uFogColor: gl.getUniformLocation(this.roadProg, "uFogColor"),
      uColor: gl.getUniformLocation(this.roadProg, "uColor"),
      uDashed: gl.getUniformLocation(this.roadProg, "uDashed"),
      uDashPhase: gl.getUniformLocation(this.roadProg, "uDashPhase"),
      uBaseAlpha: gl.getUniformLocation(this.roadProg, "uBaseAlpha"),
    };
    this.locShadow = {
      uProj: gl.getUniformLocation(this.shadowProg, "uProj"),
      uView: gl.getUniformLocation(this.shadowProg, "uView"),
      uShadowColor: gl.getUniformLocation(this.shadowProg, "uShadowColor"),
      uAlpha: gl.getUniformLocation(this.shadowProg, "uAlpha"),
    };
    this.locVeh = {
      uProj: gl.getUniformLocation(this.vehicleProg, "uProj"),
      uView: gl.getUniformLocation(this.vehicleProg, "uView"),
      uModel: gl.getUniformLocation(this.vehicleProg, "uModel"),
      uCamPos: gl.getUniformLocation(this.vehicleProg, "uCamPos"),
      uBodyColor: gl.getUniformLocation(this.vehicleProg, "uBodyColor"),
      uGlassColor: gl.getUniformLocation(this.vehicleProg, "uGlassColor"),
      uTailColor: gl.getUniformLocation(this.vehicleProg, "uTailColor"),
      uHeadColor: gl.getUniformLocation(this.vehicleProg, "uHeadColor"),
      uWheelColor: gl.getUniformLocation(this.vehicleProg, "uWheelColor"),
      uTrimColor: gl.getUniformLocation(this.vehicleProg, "uTrimColor"),
      uRimColor: gl.getUniformLocation(this.vehicleProg, "uRimColor"),
      uFogColor: gl.getUniformLocation(this.vehicleProg, "uFogColor"),
      uHighlightColor: gl.getUniformLocation(this.vehicleProg, "uHighlightColor"),
      uHighlightMix: gl.getUniformLocation(this.vehicleProg, "uHighlightMix"),
      uAlpha: gl.getUniformLocation(this.vehicleProg, "uAlpha"),
    };

    // Pre-allocated scratch buffers (0 JS heap allocations per frame)
    this._ribbonBuf = new Float32Array(28 * 6 * 5);
    this._quadBuf = new Float32Array(6 * 5);
    this._shadowBuf = new Float32Array(6 * 5);
    this._camPosArr = new Float32Array([0.0, 5.4, 4.2]);
    this._shadowColArr = new Float32Array([0.04, 0.05, 0.08]);
    this._hColArr = new Float32Array(3);
    this._projMat = new Float32Array(16);
    this._viewMat = new Float32Array(16);
    this._modelMat = new Float32Array(16);
    this._lastW = 0;
    this._lastH = 0;
    this._lookTarget = [0.0, 0.4, -19.0];
    this._lookUp = [0.0, 1.0, 0.0];
    this._warnColArr = new Float32Array([0.94, 0.27, 0.27]);
    this._cautColArr = new Float32Array([0.96, 0.62, 0.04]);
    this._activeLaneKeys = new Set();
    this._activeVehIds = new Set();
    this._yellowOffsets = [-0.09, 0.09];
    this._singleOffset = [0.0];
  }

  async _loadBinaryMesh(type, url) {
    try {
      const resp = await fetch(url);
      if (!resp.ok) return;
      const buf = await resp.arrayBuffer();
      if (buf.byteLength < 16) return;
      const view = new DataView(buf);
      const magic = String.fromCharCode(
        view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3)
      );
      if (magic !== "LVM1") return;
      const vertCount = view.getUint32(4, true);
      const idxCount = view.getUint32(8, true);
      const vertsOffset = 16;
      const idxOffset = vertsOffset + vertCount * 7 * 4;
      if (buf.byteLength < idxOffset + idxCount * 2) return;

      const verts = new Float32Array(buf, vertsOffset, vertCount * 7);
      const indices = new Uint16Array(buf, idxOffset, idxCount);

      const gl = this.gl;
      const vao = gl.createVertexArray();
      const vbo = gl.createBuffer();
      const ebo = gl.createBuffer();
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 28, 12);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 28, 24);
      gl.bindVertexArray(null);

      this.vehicleMeshes[type] = { vao, count: idxCount, indexed: true };
    } catch (err) {
      console.warn(`Fallback to procedural ${type} mesh:`, err);
    }
  }

  _buildRibbonVerts(c0, c1, c2, halfWidth, yOffset = 0.025, zMin = 0.5, zMax = 74.0) {
    const segs = 28;
    const out = this._ribbonBuf;
    let ptr = 0;
    for (let i = 0; i < segs; i++) {
      const z0 = zMin + ((zMax - zMin) * i) / segs;
      const z1 = zMin + ((zMax - zMin) * (i + 1)) / segs;
      const z0Eff = Math.min(z0, 45.0) + Math.max(0.0, z0 - 45.0) * 0.5;
      const z1Eff = Math.min(z1, 45.0) + Math.max(0.0, z1 - 45.0) * 0.5;
      const x0 = c0 + c1 * z0 + c2 * z0Eff * z0Eff;
      const x1 = c0 + c1 * z1 + c2 * z1Eff * z1Eff;
      const xl0 = x0 - halfWidth, xr0 = x0 + halfWidth;
      const xl1 = x1 - halfWidth, xr1 = x1 + halfWidth;
      out[ptr++] = xl0; out[ptr++] = yOffset; out[ptr++] = -z0; out[ptr++] = 0; out[ptr++] = 0;
      out[ptr++] = xr0; out[ptr++] = yOffset; out[ptr++] = -z0; out[ptr++] = 1; out[ptr++] = 0;
      out[ptr++] = xr1; out[ptr++] = yOffset; out[ptr++] = -z1; out[ptr++] = 1; out[ptr++] = 1;
      out[ptr++] = xl0; out[ptr++] = yOffset; out[ptr++] = -z0; out[ptr++] = 0; out[ptr++] = 0;
      out[ptr++] = xr1; out[ptr++] = yOffset; out[ptr++] = -z1; out[ptr++] = 1; out[ptr++] = 1;
      out[ptr++] = xl1; out[ptr++] = yOffset; out[ptr++] = -z1; out[ptr++] = 0; out[ptr++] = 1;
    }
    return out;
  }

  _drawWorldQuad(x0, z0_m, x1, z1_m, yOffset, color, alpha) {
    const gl = this.gl;
    const b = this._quadBuf;
    b[0]=x0; b[1]=yOffset; b[2]=-z0_m; b[3]=0.5; b[4]=0;
    b[5]=x1; b[6]=yOffset; b[7]=-z0_m; b[8]=0.5; b[9]=0;
    b[10]=x1; b[11]=yOffset; b[12]=-z1_m; b[13]=0.5; b[14]=1;
    b[15]=x0; b[16]=yOffset; b[17]=-z0_m; b[18]=0.5; b[19]=0;
    b[20]=x1; b[21]=yOffset; b[22]=-z1_m; b[23]=0.5; b[24]=1;
    b[25]=x0; b[26]=yOffset; b[27]=-z1_m; b[28]=0.5; b[29]=1;
    gl.useProgram(this.roadProg);
    gl.bindVertexArray(this.ribbonVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.ribbonVbo);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, b);
    gl.uniform3fv(this.locRoad.uColor, color);
    gl.uniform1f(this.locRoad.uDashed, 0.0);
    gl.uniform1f(this.locRoad.uBaseAlpha, alpha);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  render() {
    const now = performance.now();
    const dt = Math.min(0.05, Math.max(0.001, (now - this.lastFrameMs) / 1000.0));
    this.lastFrameMs = now;

    const dpr = Math.min(1.5, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    const gl = this.gl;
    const theme = THEMES[this.themeName];
    gl.viewport(0, 0, w, h);
    gl.clearColor(theme.bg[0], theme.bg[1], theme.bg[2], 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const snap = this.targetSnapshot;
    const speedMps = snap ? (snap.speed.speed_kmh / 3.6) : 0.0;
    this.dashPhase = (this.dashPhase + speedMps * dt) % 7.5;

    const camPos = this._camPosArr;
    if (w !== this._lastW || h !== this._lastH) {
      this._lastW = w;
      this._lastH = h;
      const aspect = w / h;
      const fovDeg = aspect < 1.0 ? 52.0 : 44.0;
      mat4Perspective(this._projMat, (fovDeg * Math.PI) / 180.0, aspect, 0.3, 130.0);
      mat4LookAt(this._viewMat, camPos, this._lookTarget, this._lookUp);
    }
    const proj = this._projMat;
    const view = this._viewMat;

    // 1. Road ground plane
    const lr = this.locRoad;
    gl.useProgram(this.roadProg);
    gl.uniformMatrix4fv(lr.uProj, false, proj);
    gl.uniformMatrix4fv(lr.uView, false, view);
    gl.uniform3fv(lr.uCamPos, camPos);
    gl.uniform3fv(lr.uFogColor, theme.bg);
    gl.uniform3fv(lr.uColor, theme.road);
    gl.uniform1f(lr.uDashed, 0.0);
    gl.uniform1f(lr.uDashPhase, 0.0);
    gl.uniform1f(lr.uBaseAlpha, 1.0);
    gl.bindVertexArray(this.groundVao);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    gl.depthMask(false);

    // 2. Intersection crossroad + crosswalk zebra stripes when detected
    const inter = snap ? snap.intersection : null;
    if (inter && inter.is_intersection && inter.distance_m) {
      const iz = inter.distance_m;
      this._drawWorldQuad(-28.0, iz, 28.0, iz + 11.0, 0.008, theme.corridor, 0.75);
      this._drawWorldQuad(-3.6, iz - 0.6, 3.6, iz - 0.15, 0.022, theme.laneEgo, 0.85);
      for (let sx = -3.0; sx <= 3.0; sx += 1.0) {
        this._drawWorldQuad(sx - 0.22, iz + 0.3, sx + 0.22, iz + 2.3, 0.022, theme.laneAdj, 0.75);
      }
    }

    // 3. Ego corridor (blue driving lane) & Persistent Road Topology Lanes
    const lanes = snap ? snap.lanes : [];
    const activeKeys = this._activeLaneKeys;
    activeKeys.clear();
    for (let i = 0; i < lanes.length; i++) {
      const l = lanes[i];
      activeKeys.add(l.boundary_id !== null && l.boundary_id !== undefined ? `b:${l.boundary_id}` : l.slot);
    }
    for (const key of this.interpLanes.keys()) {
      if (!activeKeys.has(key)) this.interpLanes.delete(key);
    }

    const laneK = 1.0 - Math.exp(-8.0 * dt);
    let egoLeft = null;
    let egoRight = null;
    let yellowCurve = null;
    for (const lane of lanes) {
      const key = lane.boundary_id !== null && lane.boundary_id !== undefined ? `b:${lane.boundary_id}` : lane.slot;
      const targetZMax = lane.z_max_m !== null && lane.z_max_m !== undefined ? lane.z_max_m : 74.0;
      let cur = this.interpLanes.get(key);
      if (!cur) {
        cur = { c0: lane.c0, c1: lane.c1, c2: lane.c2, zMax: targetZMax };
        this.interpLanes.set(key, cur);
      } else {
        cur.c0 += (lane.c0 - cur.c0) * laneK;
        cur.c1 += (lane.c1 - cur.c1) * laneK;
        cur.c2 += (lane.c2 - cur.c2) * laneK;
        cur.zMax += (targetZMax - cur.zMax) * laneK;
      }
      if (lane.slot === "EGO_LEFT") egoLeft = cur;
      else if (lane.slot === "EGO_RIGHT") egoRight = cur;
      if (lane.color === "YELLOW") yellowCurve = cur;
    }

    if (egoLeft && egoRight) {
      const midC0 = 0.5 * (egoLeft.c0 + egoRight.c0);
      const midC1 = 0.5 * (egoLeft.c1 + egoRight.c1);
      const midC2 = 0.5 * (egoLeft.c2 + egoRight.c2);
      const corrHalfW = Math.max(1.0, Math.min(2.3, 0.5 * (egoRight.c0 - egoLeft.c0) - 0.10));
      const corrVerts = this._buildRibbonVerts(midC0, midC1, midC2, corrHalfW, 0.012);
      gl.bindVertexArray(this.ribbonVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.ribbonVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, corrVerts);
      gl.uniform3fv(lr.uColor, theme.corridor);
      gl.uniform1f(lr.uDashed, 0.0);
      gl.uniform1f(lr.uBaseAlpha, this.themeName === "night" ? 0.38 : 0.34);
      gl.drawArrays(gl.TRIANGLES, 0, 28 * 6);
    }

    const isUnmarked = Boolean(snap && snap.is_unmarked_road);
    for (const lane of lanes) {
      const key = lane.boundary_id !== null && lane.boundary_id !== undefined ? `b:${lane.boundary_id}` : lane.slot;
      const cur = this.interpLanes.get(key);
      const isYellow = lane.color === "YELLOW";
      const isEgo = lane.slot === "EGO_LEFT" || lane.slot === "EGO_RIGHT";
      const col = isYellow ? theme.laneYellow : (isEgo ? theme.laneEgo : theme.laneAdj);
      const offsets = isYellow ? this._yellowOffsets : this._singleOffset;
      const hw = isYellow ? 0.055 : 0.085;
      const baseA = Math.min(1.0, 0.45 + lane.confidence * 0.55) * (isUnmarked ? 0.45 : 1.0);

      for (const off of offsets) {
        const verts = this._buildRibbonVerts(cur.c0 + off, cur.c1, cur.c2, hw, 0.024, 0.5, cur.zMax);
        gl.bindVertexArray(this.ribbonVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.ribbonVbo);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, verts);
        gl.uniform3fv(lr.uColor, col);
        gl.uniform1f(lr.uDashed, lane.style === "DASHED" ? 1.0 : 0.0);
        gl.uniform1f(lr.uDashPhase, this.dashPhase);
        gl.uniform1f(lr.uBaseAlpha, baseA);
        gl.drawArrays(gl.TRIANGLES, 0, 28 * 6);
      }
    }

    // Subtle oncoming lane divider left of yellow center line when no real boundary exists there yet
    if (yellowCurve && snap && snap.road_state && snap.road_state.has_center_line) {
      const hasLeftOfYellow = lanes.some((l) => l.c0 < yellowCurve.c0 - 1.5);
      if (!hasLeftOfYellow) {
        const onVerts = this._buildRibbonVerts(yellowCurve.c0 - 3.5, yellowCurve.c1, yellowCurve.c2, 0.075, 0.022);
        gl.bindVertexArray(this.ribbonVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.ribbonVbo);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, onVerts);
        gl.uniform3fv(lr.uColor, theme.laneAdj);
        gl.uniform1f(lr.uDashed, 1.0);
        gl.uniform1f(lr.uDashPhase, this.dashPhase);
        gl.uniform1f(lr.uBaseAlpha, 0.35);
        gl.drawArrays(gl.TRIANGLES, 0, 28 * 6);
      }
    }

    // 4. Bottom-center proximity warning arc ONLY on CAUTION/WARNING
    if (snap && (snap.lead_proximity === "CAUTION" || snap.lead_proximity === "WARNING")) {
      const isWarn = snap.lead_proximity === "WARNING";
      const pulse = isWarn ? (0.55 + 0.45 * Math.sin(now * 0.012)) : 0.75;
      const arcCol = isWarn ? this._warnColArr : this._cautColArr;
      const arcVerts = this._buildRibbonVerts(0.0, 0.0, 0.0, 1.45, 0.032, 2.2, 4.4);
      gl.bindVertexArray(this.ribbonVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.ribbonVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, arcVerts);
      gl.uniform3fv(lr.uColor, arcCol);
      gl.uniform1f(lr.uDashed, 0.0);
      gl.uniform1f(lr.uBaseAlpha, 0.52 * pulse);
      gl.drawArrays(gl.TRIANGLES, 0, 28 * 6);
    }

    // 5. Velocity extrapolation + spring-damped interpolation for forward vehicles
    const activeIds = this._activeVehIds;
    activeIds.clear();
    const vehicles = snap ? snap.vehicles : [];
    const vehK = 1.0 - Math.exp(-9.0 * dt);
    for (const v of vehicles) {
      if (v.z_m < 1.8) continue;
      activeIds.add(v.track_id);
      let iv = this.interpVehicles.get(v.track_id);
      if (!iv) {
        iv = { ...v };
        this.interpVehicles.set(v.track_id, iv);
      } else {
        iv.x_m += v.vx_mps * dt * 0.45;
        iv.z_m += v.vz_mps * dt * 0.45;
        iv.x_m += (v.x_m - iv.x_m) * vehK;
        iv.z_m += (v.z_m - iv.z_m) * vehK;
        iv.yaw_rad += (v.yaw_rad - iv.yaw_rad) * vehK;
        iv.alpha += (v.alpha - iv.alpha) * vehK;
        iv.proximity = v.proximity;
        iv.vehicle_type = v.vehicle_type;
        iv.facing_us = Boolean(v.facing_us);
      }
    }
    for (const id of this.interpVehicles.keys()) {
      if (!activeIds.has(id)) this.interpVehicles.delete(id);
    }

    // Contact shadows pass (0 allocations)
    const ls = this.locShadow;
    gl.useProgram(this.shadowProg);
    gl.uniformMatrix4fv(ls.uProj, false, proj);
    gl.uniformMatrix4fv(ls.uView, false, view);
    gl.uniform3fv(ls.uShadowColor, this._shadowColArr);
    gl.bindVertexArray(this.ribbonVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.ribbonVbo);
    const shBuf = this._shadowBuf;
    for (const iv of this.interpVehicles.values()) {
      const sx = iv.vehicle_type === "TRUCK" || iv.vehicle_type === "BUS" ? 1.50 : 1.18;
      const sz = iv.vehicle_type === "TRUCK" || iv.vehicle_type === "BUS" ? 2.55 : 2.35;
      const yaw = iv.facing_us ? iv.yaw_rad + Math.PI : iv.yaw_rad;
      const c = Math.cos(yaw), s = Math.sin(yaw);
      const x00 = iv.x_m - sx * c - sz * s, z00 = -iv.z_m + sx * s - sz * c;
      const x10 = iv.x_m + sx * c - sz * s, z10 = -iv.z_m - sx * s - sz * c;
      const x11 = iv.x_m + sx * c + sz * s, z11 = -iv.z_m - sx * s + sz * c;
      const x01 = iv.x_m - sx * c + sz * s, z01 = -iv.z_m + sx * s + sz * c;
      shBuf[0]=x00;  shBuf[1]=0.028;  shBuf[2]=z00;  shBuf[3]=0;  shBuf[4]=0;
      shBuf[5]=x10;  shBuf[6]=0.028;  shBuf[7]=z10;  shBuf[8]=1;  shBuf[9]=0;
      shBuf[10]=x11; shBuf[11]=0.028; shBuf[12]=z11; shBuf[13]=1; shBuf[14]=1;
      shBuf[15]=x00; shBuf[16]=0.028; shBuf[17]=z00; shBuf[18]=0; shBuf[19]=0;
      shBuf[20]=x11; shBuf[21]=0.028; shBuf[22]=z11; shBuf[23]=1; shBuf[24]=1;
      shBuf[25]=x01; shBuf[26]=0.028; shBuf[27]=z01; shBuf[28]=0; shBuf[29]=1;
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, shBuf);
      gl.uniform1f(ls.uAlpha, theme.shadowAlpha * iv.alpha);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }
    gl.depthMask(true);

    // 6. Sculpted 3D Vehicle Meshes
    const lv = this.locVeh;
    gl.useProgram(this.vehicleProg);
    gl.uniformMatrix4fv(lv.uProj, false, proj);
    gl.uniformMatrix4fv(lv.uView, false, view);
    gl.uniform3fv(lv.uCamPos, camPos);
    gl.uniform3fv(lv.uBodyColor, theme.carBody);
    gl.uniform3fv(lv.uGlassColor, theme.carGlass);
    gl.uniform3fv(lv.uTailColor, theme.taillight);
    gl.uniform3fv(lv.uHeadColor, theme.headlight);
    gl.uniform3fv(lv.uWheelColor, theme.wheel);
    gl.uniform3fv(lv.uTrimColor, theme.trim);
    gl.uniform3fv(lv.uRimColor, theme.rim);
    gl.uniform3fv(lv.uFogColor, theme.bg);

    for (const iv of this.interpVehicles.values()) {
      const mesh = this.vehicleMeshes[iv.vehicle_type] || this.vehicleMeshes.SEDAN;
      const yaw = iv.facing_us ? iv.yaw_rad + Math.PI : iv.yaw_rad;
      const model = mat4ModelGL(this._modelMat, iv.x_m, 0.0, -iv.z_m, yaw, 1.0, 1.0, 1.0);
      gl.uniformMatrix4fv(lv.uModel, false, model);

      let hMix = 0.0;
      if (iv.proximity === "WARNING") {
        this._hColArr[0] = 0.95; this._hColArr[1] = 0.25; this._hColArr[2] = 0.25;
        hMix = 0.85;
      } else if (iv.proximity === "CAUTION") {
        this._hColArr[0] = 0.96; this._hColArr[1] = 0.62; this._hColArr[2] = 0.04;
        hMix = 0.70;
      } else {
        this._hColArr[0] = 0.0; this._hColArr[1] = 0.0; this._hColArr[2] = 0.0;
      }
      gl.uniform3fv(lv.uHighlightColor, this._hColArr);
      gl.uniform1f(lv.uHighlightMix, hMix);
      gl.uniform1f(lv.uAlpha, iv.alpha);

      gl.bindVertexArray(mesh.vao);
      if (mesh.indexed) {
        gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_SHORT, 0);
      } else {
        gl.drawArrays(gl.TRIANGLES, 0, mesh.count);
      }
    }
  }
}
