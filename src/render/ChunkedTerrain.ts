// Streams a 7x7 ring of angular low-poly 64m 3D terrain chunks around the ground camera.
// - WebGL2 sampler2DArray mipmapped 8-layer terrain splatting with anti-tiling noise rotation
//   and 20m-60m macro organic albedo/roughness variation
// - True carved 3D river channels with cross-sectionally flat downhill water, flow-aligned
//   ripples, true depth tinting, and rapid whitewater strictly on steep gradient drops
// - Valheim-style 3D rolling Gerstner ocean waves (96x96 inner wave grid + seamless horizon
//   skirt) with exact per-vertex ground elevation and dynamic animated washing swash foam
// - 4-draw-call InstancedMesh Valheim granite slabs (kept clear of active river centres)
//   with triplanar stone detail, solid collision spheres, and pooled sculpt dust bursts
// Zero plants, trees, grass, or ferns (Phase 1 bare-earth build).

import * as THREE from 'three';
import { BiomeId, BIOMES } from '../sim/biomes';
import { ClimateSim, bilerp } from '../sim/climateSim';
import { clamp, hash2D, lerp, smoothstep } from '../sim/noise';
import {
  CHUNK_SEGMENTS,
  CHUNK_SIZE,
  SculptTool,
  TerrainEditStore,
  VERTEX_SPACING,
  chunkKey,
} from '../sim/terrainEdits';
import { CELL_SIZE, GRID_SIZE, WORLD_SIZE, idx } from '../sim/worldGen';
import {
  LakeBasinSample,
  RiverChannelSample,
  sampleLakeBasin,
  sampleNaturalHeight,
  sampleRiverChannel,
  sampleTerrainHeight,
} from '../sim/worldQuery';
import { ProceduralTextureSet } from './ProceduralTextures';

const CHUNK_RADIUS = 3; // 7x7 ring = 49 chunks (448m x 448m loaded)
const VERTS_PER_SIDE = CHUNK_SEGMENTS + 1; // 33
const VERT_COUNT = VERTS_PER_SIDE * VERTS_PER_SIDE; // 1089
const RETICLE_SEGMENTS = 36;
const MAX_ROCK_INSTANCES = 1200;
const MAX_ORE_INSTANCES = 600;
const DUST_POOL_SIZE = 96;

// High-resolution inner ocean wave grid (384m / 96 = 4.0m vertex spacing) + horizon skirt
const OCEAN_INNER_SIZE = 384;
const OCEAN_INNER_SEGS = 96;
const OCEAN_OUTER_HALF = 860;
const OCEAN_SNAP_STEP = 16; // exact 4x multiple of 4m vertex spacing

interface InstanceRecord {
  variant: number; // 0..2 for rocks, -1 for ore shards
  matrix: THREE.Matrix4;
  tint: number;
}

export interface BoulderCollider {
  x: number;
  y: number;
  z: number;
  radius: number;
}

interface TerrainChunk {
  cx: number;
  cz: number;
  key: string;
  mesh: THREE.Mesh;
  geometry: THREE.BufferGeometry;
  deposits: InstanceRecord[];
  colliders: BoulderCollider[];
  riverMesh: THREE.Mesh | null;
  lakeMesh: THREE.Mesh | null;
}

const TOOL_COLORS: Record<SculptTool, number> = {
  explore: 0xffffff,
  dig: 0xf59e0b,
  flatten: 0x38bdf8,
  raise: 0x84cc16,
};

interface BiomeSplatProfile {
  moss: number;
  loam: number;
  gran: number;
  step: number;
  snow: number;
  pebb: number;
  sub: number;
  arid: number;
  cr: number;
  cg: number;
  cb: number;
  isOcean: boolean;
}

const DEFAULT_BIOME_PROFILE: BiomeSplatProfile = {
  moss: 0,
  loam: 0,
  gran: 0.15,
  step: 0,
  snow: 0,
  pebb: 0.85,
  sub: 0,
  arid: 0,
  cr: 0.96,
  cg: 0.96,
  cb: 0.96,
  isOcean: true,
};

const BIOME_SPLAT_PROFILES: Record<number, BiomeSplatProfile> = {
  [BiomeId.DeepOcean]: DEFAULT_BIOME_PROFILE,
  [BiomeId.StonyShore]: DEFAULT_BIOME_PROFILE,
  [BiomeId.CoastalTemperateRainforest]: {
    moss: 0.72, loam: 0.28, gran: 0, step: 0, snow: 0, pebb: 0, sub: 0, arid: 0,
    cr: 0.96, cg: 0.96, cb: 0.96, isOcean: false,
  },
  [BiomeId.BorealTaiga]: {
    moss: 0.72, loam: 0.28, gran: 0, step: 0, snow: 0, pebb: 0, sub: 0, arid: 0,
    cr: 0.90, cg: 0.94, cb: 0.96, isOcean: false,
  },
  [BiomeId.TemperateMeadow]: {
    moss: 0.32, loam: 0.68, gran: 0, step: 0, snow: 0, pebb: 0, sub: 0, arid: 0,
    cr: 0.96, cg: 0.96, cb: 0.96, isOcean: false,
  },
  [BiomeId.RiverMarsh]: {
    moss: 0.32, loam: 0.68, gran: 0, step: 0, snow: 0, pebb: 0, sub: 0, arid: 0,
    cr: 0.82, cg: 0.86, cb: 0.82, isOcean: false,
  },
  [BiomeId.RainShadowSteppe]: {
    moss: 0, loam: 0.22, gran: 0, step: 0.78, snow: 0, pebb: 0, sub: 0, arid: 0,
    cr: 0.96, cg: 0.96, cb: 0.96, isOcean: false,
  },
  [BiomeId.AridScrubDesert]: {
    moss: 0, loam: 0, gran: 0, step: 0.18, snow: 0, pebb: 0, sub: 0, arid: 0.82,
    cr: 0.96, cg: 0.96, cb: 0.96, isOcean: false,
  },
  [BiomeId.AlpineTundra]: {
    moss: 0, loam: 0.28, gran: 0.72, step: 0, snow: 0, pebb: 0, sub: 0, arid: 0,
    cr: 0.96, cg: 0.96, cb: 0.96, isOcean: false,
  },
  [BiomeId.GlacialPeak]: {
    moss: 0, loam: 0, gran: 0.55, step: 0, snow: 0.45, pebb: 0, sub: 0, arid: 0,
    cr: 0.96, cg: 0.96, cb: 0.96, isOcean: false,
  },
};

// Reusable scratch transforms (zero GC during streaming rebuilds)
const _parentMat = new THREE.Matrix4();
const _childMat = new THREE.Matrix4();
const _pos = new THREE.Vector3();
const _quat = new THREE.Quaternion();
const _scale = new THREE.Vector3();
const _euler = new THREE.Euler();
const _color = new THREE.Color();
const _sunDir = new THREE.Vector3();

function createFacetedRockGeometry(
  seed: number,
  radius: number,
  squashY: number,
  stretchX = 1.0,
  stretchZ = 1.0
): THREE.BufferGeometry {
  // Smoothly deformed subdivision-1 icosahedron -> heavy, slightly flattened Valheim granite slab
  const geo = new THREE.IcosahedronGeometry(radius, 1);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const p1 = (seed % 97) * 0.13;
  const p2 = ((seed * 7) % 89) * 0.17;
  const p3 = ((seed * 13) % 73) * 0.19;

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const len = Math.hypot(x, y, z) || 1;
    const nx = x / len;
    const ny = y / len;
    const nz = z / len;

    // Continuous 3D trig noise of unit direction guarantees shared vertices move identically
    const w1 = Math.sin(nx * 2.6 + p1) * Math.cos(nz * 2.3 + p2);
    const w2 = Math.sin((nx * 1.7 - nz * 1.9) * 2.2 + ny * 2.8 + p3);
    const w3 = Math.cos(ny * 3.1 - nx * 2.1 + p1 * 1.7);
    const sc = 0.9 + w1 * 0.12 + w2 * 0.08 + w3 * 0.05;

    const topCap = ny > 0.25 ? 1.0 - (ny - 0.25) * 0.26 : 1.0;
    const baseBroaden = ny < 0.0 ? 1.0 + (-ny) * 0.14 : 1.0;

    pos.setXYZ(
      i,
      x * sc * stretchX * baseBroaden,
      y * sc * squashY * topCap,
      z * sc * stretchZ * baseBroaden
    );
  }
  geo.computeVertexNormals();
  return geo;
}

function createSharedChunkIndices(): Uint16Array {
  const indices = new Uint16Array(CHUNK_SEGMENTS * CHUNK_SEGMENTS * 6);
  let ptr = 0;
  for (let iz = 0; iz < CHUNK_SEGMENTS; iz++) {
    for (let ix = 0; ix < CHUNK_SEGMENTS; ix++) {
      const a = iz * VERTS_PER_SIDE + ix;
      const b = a + 1;
      const c = a + VERTS_PER_SIDE;
      const d = c + 1;
      if ((ix + iz) % 2 === 0) {
        indices[ptr++] = a;
        indices[ptr++] = c;
        indices[ptr++] = b;
        indices[ptr++] = b;
        indices[ptr++] = c;
        indices[ptr++] = d;
      } else {
        indices[ptr++] = a;
        indices[ptr++] = c;
        indices[ptr++] = d;
        indices[ptr++] = a;
        indices[ptr++] = d;
        indices[ptr++] = b;
      }
    }
  }
  return indices;
}

/**
 * Builds a seamless 4-sided horizon skirt ring from +/-innerHalf out to +/-outerHalf
 * whose inner perimeter matches the exact vertex spacing of the 96x96 inner wave grid
 * so zero cracks or T-junctions appear at the wave-grid boundary.
 */
function createOceanSkirtGeometry(
  innerHalf: number,
  outerHalf: number,
  segs: number
): THREE.BufferGeometry {
  const positions: number[] = [];
  const groundYs: number[] = [];
  const indices: number[] = [];

  const addSide = (
    ix0: number,
    iz0: number,
    ix1: number,
    iz1: number,
    ox0: number,
    oz0: number,
    ox1: number,
    oz1: number
  ) => {
    const base = positions.length / 3;
    for (let i = 0; i <= segs; i++) {
      const t = i / segs;
      const ix = ix0 + (ix1 - ix0) * t;
      const iz = iz0 + (iz1 - iz0) * t;
      const ox = ox0 + (ox1 - ox0) * t;
      const oz = oz0 + (oz1 - oz0) * t;
      positions.push(ix, 0, iz);
      groundYs.push(-24.0);
      positions.push(ox, 0, oz);
      groundYs.push(-35.0);
    }
    for (let i = 0; i < segs; i++) {
      const a = base + i * 2;
      const b = a + 1;
      const c = a + 2;
      const d = a + 3;
      indices.push(a, b, c, c, b, d);
    }
  };

  // North (-Z), East (+X), South (+Z), West (-X) strips winding CCW upward (+Y)
  addSide(-innerHalf, -innerHalf, innerHalf, -innerHalf, -outerHalf, -outerHalf, outerHalf, -outerHalf);
  addSide(innerHalf, -innerHalf, innerHalf, innerHalf, outerHalf, -outerHalf, outerHalf, outerHalf);
  addSide(innerHalf, innerHalf, -innerHalf, innerHalf, outerHalf, outerHalf, -outerHalf, outerHalf);
  addSide(-innerHalf, innerHalf, -innerHalf, -innerHalf, -outerHalf, outerHalf, -outerHalf, -outerHalf);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('aGroundY', new THREE.Float32BufferAttribute(groundYs, 1));
  geo.setIndex(indices);
  return geo;
}

// =========================================================================
// 1. VALHEIM-STYLE 3D ROLLING GERSTNER OCEAN SHADERS
// =========================================================================
const OCEAN_VERTEX_SHADER = /* glsl */ `
  #include <common>
  #include <fog_pars_vertex>

  attribute float aGroundY;

  uniform float uTime;
  uniform vec2 uWindVec;
  uniform float uStorminess;

  varying vec3 vWorldPos;
  varying vec3 vWaveNormal;
  varying float vGroundY;
  varying float vWaterDepth;
  varying float vWaveCrest;

  void addGerstner(
    vec2 xz,
    vec2 dir,
    float wavelength,
    float amp,
    float steep,
    float speedScale,
    float horizMask,
    inout vec3 disp,
    inout vec3 tanX,
    inout vec3 tanZ
  ) {
    float k = 6.2831853 / wavelength;
    float c = sqrt(9.81 / k) * speedScale;
    float f = k * (dot(dir, xz) - c * uTime);
    float s = sin(f);
    float co = cos(f);
    float q = steep * horizMask;

    disp.x += dir.x * (q * amp * co);
    disp.y += amp * s;
    disp.z += dir.y * (q * amp * co);

    float ka = k * amp;
    float qka = q * ka;
    tanX += vec3(-dir.x * dir.x * qka * s, dir.x * ka * co, -dir.x * dir.y * qka * s);
    tanZ += vec3(-dir.x * dir.y * qka * s, dir.y * ka * co, -dir.y * dir.y * qka * s);
  }

  void main() {
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vec2 xz = worldPos.xz;

    float windSpd = length(uWindVec);
    vec2 wDir = windSpd > 0.12 ? uWindVec / windSpd : vec2(0.92, 0.39);
    // Calm rhythmic swells in light air -> heavy rolling Valheim storm waves in gales
    float energy = clamp(0.26 + windSpd * 0.055 + uStorminess * 0.68, 0.26, 1.55);

    // Full swells in deep water; gentle surging swash crests running up sloping beaches
    float deepMask = smoothstep(-0.25, 3.6, -aGroundY);
    float swashRunup = smoothstep(-1.15, 0.55, -aGroundY) * (1.0 - deepMask) * 0.36;
    float ampMask = deepMask + swashRunup;
    float horizMask = deepMask * 0.85;

    // 4 layered directional swells anchored strictly to continuous worldPos.xz
    vec2 d1 = wDir;
    vec2 d2 = normalize(vec2(wDir.x * 0.88 - wDir.y * 0.47, wDir.x * 0.47 + wDir.y * 0.88));
    vec2 d3 = normalize(vec2(wDir.x * 0.78 + wDir.y * 0.62, -wDir.x * 0.62 + wDir.y * 0.78));
    vec2 d4 = normalize(vec2(wDir.x * 0.46 - wDir.y * 0.89, wDir.x * 0.89 + wDir.y * 0.46));

    vec3 disp = vec3(0.0);
    vec3 tanX = vec3(1.0, 0.0, 0.0);
    vec3 tanZ = vec3(0.0, 0.0, 1.0);

    addGerstner(xz, d1, 38.0, 0.48 * energy * ampMask, 0.42, 0.86, horizMask, disp, tanX, tanZ);
    addGerstner(xz, d2, 23.0, 0.28 * energy * ampMask, 0.38, 0.96, horizMask, disp, tanX, tanZ);
    addGerstner(xz, d3, 13.5, 0.16 * energy * ampMask, 0.34, 1.05, horizMask, disp, tanX, tanZ);
    addGerstner(xz, d4, 7.8,  0.08 * energy * deepMask, 0.28, 1.12, horizMask, disp, tanX, tanZ);

    worldPos.xyz += disp;

    vWorldPos = worldPos.xyz;
    vWaveNormal = normalize(cross(tanZ, tanX));
    vGroundY = aGroundY;
    vWaterDepth = worldPos.y - aGroundY;
    vWaveCrest = clamp(disp.y / max(0.25, energy * 0.85), -1.0, 1.2);

    vec4 mvPosition = viewMatrix * worldPos;
    gl_Position = projectionMatrix * mvPosition;
    #include <fog_vertex>
  }
`;

const OCEAN_FRAGMENT_SHADER = /* glsl */ `
  #include <common>
  #include <fog_pars_fragment>

  uniform sampler2D uRippleMap;
  uniform vec2 uRippleOffsetA;
  uniform vec2 uRippleOffsetB;
  uniform float uTime;
  uniform float uStorminess;
  uniform vec3 uSunDir;
  uniform vec3 uSunColor;
  uniform vec3 uSkyColor;
  uniform float uDayFactor;

  varying vec3 vWorldPos;
  varying vec3 vWaveNormal;
  varying float vGroundY;
  varying float vWaterDepth;
  varying float vWaveCrest;

  void main() {
    // Physical moving waterline: dry beach above the wave crest is cleanly discarded
    if (vGroundY > 1.85 || vWaterDepth <= 0.002) discard;

    // Continuous smooth world-space multi-directional micro-ripples layered on top of 3D Gerstner normal
    vec2 uvA = vWorldPos.xz * 0.056 + uRippleOffsetA;
    vec2 uvB = vWorldPos.xz * 0.094 * vec2(0.84, -0.91) + uRippleOffsetB;
    vec2 uvC = vWorldPos.xz * 0.029 * vec2(-0.62, 0.78) - uRippleOffsetA * 0.42;

    vec4 sA = texture2D(uRippleMap, uvA);
    vec4 sB = texture2D(uRippleMap, uvB);
    vec4 sC = texture2D(uRippleMap, uvC);

    vec3 nA = sA.rgb * 2.0 - 1.0;
    vec3 nB = sB.rgb * 2.0 - 1.0;
    vec3 nC = sC.rgb * 2.0 - 1.0;

    float chop = 0.36 + uStorminess * 0.56;
    vec2 tilt = (nA.xy * 0.45 + nB.xy * 0.35 + nC.xy * 0.20) * 0.48 * chop;
    vec3 baseN = normalize(vWaveNormal);
    vec3 N = normalize(vec3(baseN.x + tilt.x, max(0.25, baseN.y), baseN.z + tilt.y));
    float crestNoise = sA.a * 0.45 + sB.a * 0.35 + sC.a * 0.20;

    float depth = max(0.0, vWaterDepth);
    float depthT = smoothstep(0.18, 12.5, depth);

    vec3 shallowCol = vec3(0.14, 0.34, 0.38);
    vec3 deepCol = vec3(0.035, 0.11, 0.18);
    vec3 waterBase = mix(shallowCol, deepCol, depthT);

    // Subtle emerald-teal subsurface glow through translucent storm wave crests
    float sss = clamp(vWaveCrest, 0.0, 1.0) * (0.18 + 0.32 * uDayFactor) * depthT;
    waterBase += vec3(0.03, 0.14, 0.14) * sss;

    float lightFloor = mix(0.24, 1.0, uDayFactor);
    waterBase *= mix(vec3(0.56, 0.66, 0.78), vec3(1.0), uDayFactor);

    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 L = normalize(uSunDir);
    vec3 H = normalize(L + V);

    float ndotl = max(dot(N, L), 0.0);
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.6);

    float specPow = mix(72.0, 34.0, uStorminess);
    float specRaw = pow(max(dot(N, H), 0.0), specPow);
    float specGlint = smoothstep(0.16, 0.66, specRaw) * (0.45 + 0.55 * specRaw);

    vec3 col = waterBase * (0.58 + 0.42 * ndotl) * lightFloor;
    col = mix(col, uSkyColor * 0.8, clamp(fresnel * 0.58, 0.0, 0.62));
    col += uSunColor * specGlint * mix(0.92, 0.42, uStorminess) * mix(0.38, 1.08, uDayFactor);

    // Dynamic animated washing swash foam: narrow lacy surf rings trailing the moving waterline
    float beachFade = smoothstep(0.0, 0.22, depth);
    float laceNoise = sA.a * 0.55 + sB.a * 0.45;
    float edgeLip = smoothstep(0.01, 0.09, depth) * (1.0 - smoothstep(0.12, 0.34, depth));
    float swashRing = smoothstep(0.06, 0.24, depth) * (1.0 - smoothstep(0.34, 0.74, depth));
    float surfWave = sin(depth * 7.5 - uTime * 2.4 + sC.a * 5.0) * 0.5 + 0.5;
    float swashFoam = smoothstep(
      0.48,
      0.74,
      edgeLip * (0.52 + laceNoise * 0.82) + swashRing * (0.36 + laceNoise * 0.56 + surfWave * 0.32)
    ) * 0.82;

    // Offshore whitecaps strictly on steep upper wave crests in wind/storms
    float whitecap =
      smoothstep(0.36, 0.92, vWaveCrest) *
      smoothstep(0.56 - uStorminess * 0.14, 0.84 - uStorminess * 0.08, crestNoise) *
      (0.24 + uStorminess * 0.76) *
      smoothstep(1.0, 3.5, depth);

    float foamMask = clamp(max(swashFoam, whitecap * 0.74), 0.0, 0.84);
    vec3 foamCol = mix(vec3(0.54, 0.62, 0.70), vec3(0.90, 0.94, 0.97), uDayFactor);
    col = mix(col, foamCol, foamMask);

    float alpha = beachFade * clamp(mix(0.52, 0.95, depthT) + foamMask * 0.22, 0.0, 0.97);

    gl_FragColor = vec4(col, alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
    #include <fog_fragment>
  }
`;

// =========================================================================
// 2. INLAND WATER SHADERS (LEVEL DOWNHILL RIVERS + CALM GLASSY LAKES)
// =========================================================================
const INLAND_WATER_VERTEX_SHADER = /* glsl */ `
  #include <common>
  #include <fog_pars_vertex>

  attribute float aWaterDepth;
  attribute vec2 aFlowDir;
  attribute float aRapid;
  attribute float aFlowSpeed;
  attribute float aJunctionFade;

  uniform float uTime;
  uniform vec2 uWindVec;
  uniform float uStorminess;
  uniform float uIsLake;

  varying vec3 vWorldPos;
  varying float vWaterDepth;
  varying vec2 vFlowDir;
  varying float vRapid;
  varying float vFlowSpeed;
  varying float vJunctionFade;

  void main() {
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    float bankDamp = smoothstep(0.08, 0.55, aWaterDepth) * aJunctionFade;

    if (uIsLake > 0.5) {
      float windSpd = length(uWindVec);
      vec2 wDir = windSpd > 0.1 ? uWindVec / windSpd : vec2(0.85, 0.52);
      float w1 = sin(dot(worldPos.xz, wDir) * 0.42 - uTime * (1.2 + windSpd * 0.08));
      float w2 = cos(dot(worldPos.xz, vec2(-wDir.y, wDir.x)) * 0.65 - uTime * 0.9);
      worldPos.y += (w1 * 0.65 + w2 * 0.35) * (0.008 + uStorminess * 0.012) * bankDamp;
    } else {
      // Subtle organic water-surface breath (no periodic cross-river sine ribs)
      float t1 = sin(worldPos.x * 0.19 + worldPos.z * 0.13 - uTime * 1.4);
      float t2 = cos(worldPos.x * 0.11 - worldPos.z * 0.23 - uTime * 1.1);
      worldPos.y += (t1 * t2) * 0.007 * bankDamp;
    }

    vWorldPos = worldPos.xyz;
    vWaterDepth = aWaterDepth;
    vFlowDir = aFlowDir;
    vRapid = aRapid;
    vFlowSpeed = aFlowSpeed;
    vJunctionFade = aJunctionFade;

    vec4 mvPosition = viewMatrix * worldPos;
    gl_Position = projectionMatrix * mvPosition;
    #include <fog_vertex>
  }
`;

const INLAND_WATER_FRAGMENT_SHADER = /* glsl */ `
  #include <common>
  #include <fog_pars_fragment>

  uniform sampler2D uRippleMap;
  uniform float uTime;
  uniform vec2 uWindVec;
  uniform float uStorminess;
  uniform vec3 uSunDir;
  uniform vec3 uSunColor;
  uniform vec3 uSkyColor;
  uniform float uDayFactor;
  uniform float uIsLake;

  varying vec3 vWorldPos;
  varying float vWaterDepth;
  varying vec2 vFlowDir;
  varying float vRapid;
  varying float vFlowSpeed;
  varying float vJunctionFade;

  vec2 riverCellHash(vec2 cell) {
    vec3 p3 = fract(vec3(cell.xyx) * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
  }

  /**
   * Samples flow-aligned elongated ripples using a 4-cell overlapping local-origin grid
   * so (alongFlow, acrossFlow) is projected on small local offsets (<14m) rather than raw
   * 10,000m world coordinates — completely eliminating bend phase-shear & sideways zebra bands.
   * Subtracting uTime * speed from alongFlow scrolls strictly downhill in +flowDir.
   */
  vec4 sampleRiverFlowLayer(
    vec2 worldXZ,
    vec2 fDir,
    vec2 fPerp,
    float acrossFreq,
    float alongFreq,
    float scrollSpeed
  ) {
    const float CELL_M = 14.0;
    vec2 gPos = worldXZ / CELL_M;
    vec2 iCell = floor(gPos);
    vec2 f = fract(gPos);
    vec2 w = f * f * (3.0 - 2.0 * f);

    vec4 acc = vec4(0.0);
    for (int j = 0; j <= 1; j++) {
      for (int i = 0; i <= 1; i++) {
        vec2 cId = iCell + vec2(float(i), float(j));
        vec2 cOrigin = (cId + 0.5) * CELL_M;
        vec2 rel = worldXZ - cOrigin;

        float acrossFlow = dot(rel, fPerp);
        float alongFlow = dot(rel, fDir);
        vec2 rnd = riverCellHash(cId);

        // High frequency across the channel, low frequency lengthwise along flowDir
        vec2 baseUv = vec2(
          acrossFlow * acrossFreq + rnd.x * 3.7,
          alongFlow * alongFreq - uTime * scrollSpeed + rnd.y * 5.3
        );
        // Gentle domain warp breaks any periodic repetition into organic sinuous filaments
        vec2 warpSample = texture2D(uRippleMap, baseUv * vec2(0.35, 0.55) + rnd).rg - 0.5;
        vec2 warpedUv = baseUv + warpSample * vec2(0.28, 0.14);

        float weight = (i == 0 ? 1.0 - w.x : w.x) * (j == 0 ? 1.0 - w.y : w.y);
        acc += texture2D(uRippleMap, warpedUv) * weight;
      }
    }
    return acc;
  }

  void main() {
    if (vWaterDepth <= 0.006 || vJunctionFade <= 0.005) discard;

    float depth = max(0.0, vWaterDepth);
    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 L = normalize(uSunDir);
    vec3 H = normalize(L + V);
    float lightFloor = mix(0.26, 1.0, uDayFactor);
    vec3 dayTint = mix(vec3(0.58, 0.68, 0.78), vec3(1.0), uDayFactor);

    if (uIsLake > 0.5) {
      // Calm, glassy wind-kissed inland lake surface (distinct from rivers and ocean swells)
      float windSpd = length(uWindVec);
      vec2 wDir = windSpd > 0.1 ? uWindVec / windSpd : vec2(0.85, 0.52);
      vec2 wPerp = vec2(-wDir.y, wDir.x);
      float drift = 0.024 + windSpd * 0.003;

      vec2 uvA = vWorldPos.xz * 0.048 - wDir * (uTime * drift);
      vec2 uvB = vWorldPos.xz * 0.082 + (wPerp * 0.62 - wDir * 0.48) * (uTime * drift * 0.74);

      vec4 sA = texture2D(uRippleMap, uvA);
      vec4 sB = texture2D(uRippleMap, uvB);
      vec3 nA = sA.rgb * 2.0 - 1.0;
      vec3 nB = sB.rgb * 2.0 - 1.0;

      float chop = 0.11 + uStorminess * 0.16;
      vec2 tilt = (nA.xy * 0.56 + nB.xy * 0.44) * chop;
      vec3 N = normalize(vec3(tilt.x, 1.0, tilt.y));
      float crest = sA.a * 0.55 + sB.a * 0.45;

      float depthT = smoothstep(0.14, 2.75, depth);
      vec3 shallowCol = vec3(0.10, 0.205, 0.215);
      vec3 deepCol = vec3(0.024, 0.088, 0.145);
      vec3 waterBase = mix(shallowCol, deepCol, depthT) * dayTint;

      float ndotl = max(dot(N, L), 0.0);
      float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.4);
      float specRaw = pow(max(dot(N, H), 0.0), mix(165.0, 78.0, uStorminess));
      float specRipple = 0.42 + 0.58 * smoothstep(0.36, 0.74, crest);
      float specGlint = smoothstep(0.24, 0.78, specRaw) * (0.45 + 0.55 * specRaw) * specRipple;

      vec3 col = waterBase * (0.64 + 0.36 * ndotl) * lightFloor;
      col = mix(col, uSkyColor * 0.86, clamp(fresnel * 0.66, 0.0, 0.68));
      col += uSunColor * specGlint * mix(0.68, 0.34, uStorminess) * mix(0.36, 1.0, uDayFactor);

      // Subtle broken lapping sheen right at the gravel waterline
      float edgeLip = smoothstep(0.015, 0.06, depth) * (1.0 - smoothstep(0.08, 0.20, depth));
      float edgeSheen = edgeLip * smoothstep(0.46, 0.78, crest) * 0.24;
      vec3 sheenCol = mix(vec3(0.56, 0.64, 0.72), vec3(0.86, 0.91, 0.95), uDayFactor);
      col = mix(col, sheenCol, edgeSheen);

      float edgeFade = smoothstep(0.0, 0.34, depth);
      float alpha = edgeFade * clamp(mix(0.22, 0.87, depthT) + edgeSheen * 0.12, 0.0, 0.90) * vJunctionFade;

      gl_FragColor = vec4(col, alpha);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
      #include <fog_fragment>
      return;
    }

    // Flowing carved river: ripples & foam streaks strictly PARALLEL to banks flowing downhill
    vec2 fDir = normalize(vFlowDir + vec2(0.0001, 0.0));
    vec2 fPerp = vec2(-fDir.y, fDir.x);

    float flowSpeed = max(0.20, vFlowSpeed);
    // Low frequency alongFlow (~0.08), high frequency acrossFlow (~0.48..0.64) -> lengthwise current
    vec4 sA = sampleRiverFlowLayer(vWorldPos.xz, fDir, fPerp, 0.46, 0.082, flowSpeed * 0.65);
    vec4 sB = sampleRiverFlowLayer(vWorldPos.xz + vec2(7.3, -4.1), fDir, fPerp, 0.68, 0.118, flowSpeed * 0.96);

    vec3 nA = sA.rgb * 2.0 - 1.0;
    vec3 nB = sB.rgb * 2.0 - 1.0;
    float chop = 0.22 + vRapid * 0.22 + uStorminess * 0.10;
    vec2 localTilt = (nA.xy * 0.58 + nB.xy * 0.42) * chop;
    // Across-channel normal slope stronger than along-channel -> elongated lengthwise sun glints
    vec2 worldTilt = fPerp * (localTilt.x * 1.15) + fDir * (localTilt.y * 0.45);
    vec3 N = normalize(vec3(worldTilt.x, 1.0, worldTilt.y));
    float crest = sA.a * 0.56 + sB.a * 0.44;

    float depthT = smoothstep(0.12, 2.35, depth);
    vec3 shallowCol = vec3(0.09, 0.19, 0.21);
    vec3 deepCol = vec3(0.024, 0.096, 0.152);
    vec3 waterBase = mix(shallowCol, deepCol, depthT) * dayTint;

    float ndotl = max(dot(N, L), 0.0);
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.6);
    float specRaw = pow(max(dot(N, H), 0.0), mix(92.0, 52.0, vRapid));
    float specGlint = smoothstep(0.16, 0.64, specRaw) * (0.44 + 0.56 * specRaw);

    vec3 col = waterBase * (0.62 + 0.38 * ndotl) * lightFloor;
    col = mix(col, uSkyColor * 0.80, clamp(fresnel * 0.56, 0.0, 0.58));
    col += uSunColor * specGlint * mix(0.84, 0.42, uStorminess) * mix(0.36, 1.00, uDayFactor);

    // Wispy, organic lengthwise downstream foam ribbons strictly on steep rapids (zero zebra stripes)
    float rapidMask = smoothstep(0.20, 0.60, vRapid);
    float streakFoam = 0.0;
    if (rapidMask > 0.01) {
      vec4 fLayer = sampleRiverFlowLayer(vWorldPos.xz + vec2(-3.7, 5.9), fDir, fPerp, 0.58, 0.072, flowSpeed * 1.18);
      float ribbon = fLayer.a * 0.62 + crest * 0.38;
      streakFoam = rapidMask * smoothstep(0.56, 0.82, ribbon) * smoothstep(0.16, 0.58, depth) * 0.44;
    }

    // Very fine broken sunlit lapping shimmer along shallow pebble banks
    float bankLip = smoothstep(0.015, 0.055, depth) * (1.0 - smoothstep(0.075, 0.16, depth));
    float bankShimmer = bankLip * smoothstep(0.50, 0.82, crest) * 0.24;

    float foamMask = clamp(max(streakFoam, bankShimmer), 0.0, 0.48);
    vec3 foamCol = mix(vec3(0.56, 0.64, 0.72), vec3(0.88, 0.92, 0.96), uDayFactor);
    col = mix(col, foamCol, foamMask);

    // Soft feathered bank alpha letting submerged river cobbles read cleanly through shallows,
    // fading smoothly to 0 as the river enters a lake basin or ocean waterline
    float edgeFade = smoothstep(0.0, 0.30, depth);
    float alpha = edgeFade * clamp(mix(0.26, 0.86, depthT) + foamMask * 0.24, 0.0, 0.91) * vJunctionFade;

    gl_FragColor = vec4(col, alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
    #include <fog_fragment>
  }
`;

export class ChunkedTerrain {
  public readonly group = new THREE.Group();
  public readonly terrainMeshes: THREE.Mesh[] = [];
  public readonly terrainMaterial: THREE.MeshStandardMaterial;

  private readonly sim: ClimateSim;
  private readonly edits: TerrainEditStore;
  private readonly textures: ProceduralTextureSet;
  private readonly isSoftwareGl: boolean;
  private readonly sharedIndices: THREE.BufferAttribute;

  private readonly chunks = new Map<string, TerrainChunk>();
  private lastCenterCx = Number.NaN;
  private lastCenterCz = Number.NaN;
  private climateRefreshCursor = 0;

  // InstancedMesh pools for buried boulder & ore deposits (4 draw calls total)
  private readonly rockGeos: THREE.BufferGeometry[];
  private readonly oreShardGeo: THREE.BufferGeometry;
  private readonly rockMat: THREE.MeshStandardMaterial;
  private readonly oreMat: THREE.MeshStandardMaterial;
  private readonly rockInstanced: THREE.InstancedMesh[];
  private readonly oreInstanced: THREE.InstancedMesh;

  // 3D rolling Gerstner ocean (inner high-res wave grid + horizon skirt), rivers, and calm lakes
  private readonly oceanInnerMesh: THREE.Mesh;
  private readonly oceanSkirtMesh: THREE.Mesh;
  private readonly oceanMat: THREE.ShaderMaterial;
  private readonly riverMat: THREE.ShaderMaterial;
  private readonly lakeMat: THREE.ShaderMaterial;
  private lastOceanSnapX = Number.NaN;
  private lastOceanSnapZ = Number.NaN;
  private oceanGroundDirty = true;
  private waterElapsed = 0;

  private readonly reticleLine: THREE.LineLoop;
  private readonly reticleMat: THREE.LineBasicMaterial;
  private readonly reticleInner: THREE.LineLoop;

  // Pooled pixelated sculpt dirt/dust particles
  private readonly dustPoints: THREE.Points;
  private readonly dustMat: THREE.PointsMaterial;
  private readonly dustPos: Float32Array;
  private readonly dustCol: Float32Array;
  private readonly dustVel: Float32Array;
  private readonly dustAge: Float32Array;
  private readonly dustLife: Float32Array;
  private dustCursor = 0;

  private readonly wetnessUniform = { value: 0.0 };
  private readonly rockSnowUniform = { value: 0.0 };

  constructor(
    sim: ClimateSim,
    edits: TerrainEditStore,
    textures: ProceduralTextureSet,
    isSoftwareGl: boolean
  ) {
    this.sim = sim;
    this.edits = edits;
    this.textures = textures;
    this.isSoftwareGl = isSoftwareGl;
    this.sharedIndices = new THREE.BufferAttribute(createSharedChunkIndices(), 1);

    // Terrain material sampling WebGL2 mipmapped 8-layer DataArrayTexture with anti-tiling & macro variation
    this.terrainMaterial = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      bumpMap: textures.terrainBump,
      bumpScale: 0.11,
      roughnessMap: textures.terrainRoughness,
      roughness: 0.92,
      metalness: 0.02,
      vertexColors: true,
      flatShading: true,
    });

    const wetnessRef = this.wetnessUniform;
    const atlasTex = textures.terrainAtlas;
    this.terrainMaterial.onBeforeCompile = (shader) => {
      shader.uniforms.uWetness = wetnessRef;
      shader.uniforms.uTerrainAtlas = { value: atlasTex };
      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          attribute vec4 aW0;
          attribute vec4 aW1;
          attribute float aShoreWet;
          varying vec4 vW0;
          varying vec4 vW1;
          varying float vShoreWet;
          varying vec2 vWorldXZ;
          varying vec2 vWorldMeters;`
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          vW0 = aW0;
          vW1 = aW1;
          vShoreWet = aShoreWet;
          vWorldXZ = uv;
          vWorldMeters = position.xz;`
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform highp sampler2DArray uTerrainAtlas;
          uniform float uWetness;
          varying vec4 vW0;
          varying vec4 vW1;
          varying float vShoreWet;
          varying vec2 vWorldXZ;
          varying vec2 vWorldMeters;

          float epochHash2(vec2 p) {
            vec3 p3 = fract(vec3(p.xyx) * 0.1031);
            p3 += dot(p3, p3.yzx + 33.33);
            return fract((p3.x + p3.y) * p3.z);
          }

          float epochNoise2(vec2 p) {
            vec2 i = floor(p);
            vec2 f = fract(p);
            vec2 u = f * f * (3.0 - 2.0 * f);
            return mix(
              mix(epochHash2(i + vec2(0.0, 0.0)), epochHash2(i + vec2(1.0, 0.0)), u.x),
              mix(epochHash2(i + vec2(0.0, 1.0)), epochHash2(i + vec2(1.0, 1.0)), u.x),
              u.y
            );
          }

          vec3 sampleAntiTile(float layer, vec2 tileUv, vec2 worldM, float macroN) {
            vec3 c1 = texture(uTerrainAtlas, vec3(tileUv, layer)).rgb;
            mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
            vec2 uv2 = (rot * tileUv) * 0.77 + vec2(0.37 + layer * 0.19, 0.61 + layer * 0.27) + macroN * 0.34;
            vec3 c2 = texture(uTerrainAtlas, vec3(uv2, layer)).rgb;
            float patchW = smoothstep(0.24, 0.76, epochNoise2(worldM * 0.048 + vec2(layer * 5.3, layer * 2.9)));
            return mix(c1, c2, patchW * 0.62);
          }`
        )
        .replace(
          '#include <map_fragment>',
          `float macroLarge = epochNoise2(vWorldMeters * 0.021);
          float macroMid = epochNoise2(vWorldMeters * 0.055 + vec2(17.3, -9.1));
          float macroVar = macroLarge * 0.62 + macroMid * 0.38;

          // Sub-metre organic feathering on the pebble shore layer so banks have zero polygon borders
          float shoreBreak = epochNoise2(vWorldMeters * 0.20) * 0.62 + epochNoise2(vWorldMeters * 0.52 + vec2(9.4, -5.2)) * 0.38;
          float pebbW = vW1.y;
          if (pebbW > 0.01 && pebbW < 2.6) {
            float edgeZone = smoothstep(0.01, 0.55, pebbW) * (1.0 - smoothstep(1.35, 2.6, pebbW));
            pebbW = max(0.0, pebbW + (shoreBreak - 0.5) * 1.15 * edgeZone);
          }

          vec3 cSum = vec3(0.0);
          float wSum = 0.0001;
          if (vW0.x > 0.01) { cSum += sampleAntiTile(0.0, vWorldXZ, vWorldMeters, macroLarge) * vW0.x; wSum += vW0.x; }
          if (vW0.y > 0.01) { cSum += sampleAntiTile(1.0, vWorldXZ, vWorldMeters, macroLarge) * vW0.y; wSum += vW0.y; }
          if (vW0.z > 0.01) { cSum += sampleAntiTile(2.0, vWorldXZ, vWorldMeters, macroLarge) * vW0.z; wSum += vW0.z; }
          if (vW0.w > 0.01) { cSum += sampleAntiTile(3.0, vWorldXZ, vWorldMeters, macroLarge) * vW0.w; wSum += vW0.w; }
          if (vW1.x > 0.01) { cSum += sampleAntiTile(4.0, vWorldXZ, vWorldMeters, macroLarge) * vW1.x; wSum += vW1.x; }
          if (pebbW > 0.01) { cSum += sampleAntiTile(5.0, vWorldXZ * 1.18, vWorldMeters, macroLarge) * pebbW; wSum += pebbW; }
          if (vW1.z > 0.01) { cSum += sampleAntiTile(6.0, vWorldXZ, vWorldMeters, macroLarge) * vW1.z; wSum += vW1.z; }
          if (vW1.w > 0.01) { cSum += sampleAntiTile(7.0, vWorldXZ, vWorldMeters, macroLarge) * vW1.w; wSum += vW1.w; }

          vec3 albedo = cSum / wSum;
          float snowMask = clamp(vW1.x / wSum, 0.0, 1.0);
          vec3 earthMacro = mix(vec3(0.90, 0.89, 0.86), vec3(1.09, 1.07, 1.01), macroVar);
          albedo *= mix(earthMacro, vec3(1.0), snowMask * 0.78);

          // Organic wet shoreline darkening right near the waterline (0..1.1m above waterY)
          float organicShoreWet = clamp(vShoreWet + (macroMid - 0.5) * 0.24 * smoothstep(0.02, 0.20, vShoreWet), 0.0, 1.0);
          float combinedWet = max(uWetness, organicShoreWet);
          float wetDark = mix(1.0 - combinedWet * 0.23, 1.0 - uWetness * 0.05, snowMask);
          wetDark *= 1.0 - organicShoreWet * 0.14 * (1.0 - snowMask);
          diffuseColor.rgb *= albedo * wetDark;`
        )
        .replace(
          '#include <roughnessmap_fragment>',
          `#include <roughnessmap_fragment>
          float roughMacro = epochNoise2(vWorldMeters * 0.042 + vec2(31.7, 14.2));
          roughnessFactor = clamp(roughnessFactor + (roughMacro - 0.5) * 0.16, 0.24, 0.99);
          // Subtle glistening damp-stone gloss rim near the waterline fading into dry matte cobbles
          float organicShoreWetR = clamp(vShoreWet + (roughMacro - 0.5) * 0.22 * smoothstep(0.02, 0.20, vShoreWet), 0.0, 1.0);
          roughnessFactor = mix(roughnessFactor, 0.48, organicShoreWetR * 0.58);`
        );
    };
    this.terrainMaterial.customProgramCacheKey = () => 'epoch-terrain-array-v6';

    // Heavy slightly flattened Valheim granite slabs & flush embedded mineral pockets (4 InstancedMesh draw calls)
    this.rockGeos = [
      createFacetedRockGeometry(101, 2.35, 0.72, 1.18, 0.96),
      createFacetedRockGeometry(207, 1.72, 0.68, 0.95, 1.16),
      createFacetedRockGeometry(313, 1.32, 0.78, 1.1, 0.9),
    ];
    this.oreShardGeo = new THREE.IcosahedronGeometry(0.42, 0);
    this.oreShardGeo.scale(1.12, 0.48, 0.84);
    this.oreShardGeo.computeVertexNormals();

    this.rockMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: textures.rockColor,
      bumpMap: textures.rockBump,
      bumpScale: 0.14,
      roughness: 0.86,
      metalness: 0.04,
      flatShading: true,
    });

    const rockSnowRef = this.rockSnowUniform;
    this.rockMat.onBeforeCompile = (shader) => {
      shader.uniforms.uWetness = wetnessRef;
      shader.uniforms.uRockSnow = rockSnowRef;
      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          varying vec3 vRockWorldPos;
          varying vec3 vRockWorldNormal;`
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          vec4 rockWp = vec4(transformed, 1.0);
          vec3 rockWn = objectNormal;
          #ifdef USE_INSTANCING
            rockWp = instanceMatrix * rockWp;
            rockWn = mat3(instanceMatrix) * rockWn;
          #endif
          rockWp = modelMatrix * rockWp;
          rockWn = normalize(mat3(modelMatrix) * rockWn);
          vRockWorldPos = rockWp.xyz;
          vRockWorldNormal = rockWn;`
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform float uWetness;
          uniform float uRockSnow;
          varying vec3 vRockWorldPos;
          varying vec3 vRockWorldNormal;`
        )
        .replace(
          '#include <map_fragment>',
          `#ifdef USE_MAP
            vec3 triN = normalize(vRockWorldNormal);
            vec3 triW = pow(abs(triN), vec3(4.0));
            triW /= max(0.0001, triW.x + triW.y + triW.z);
            vec3 pScale = vRockWorldPos * 0.36;
            vec3 sx = texture2D(map, pScale.zy).rgb;
            vec3 sy = texture2D(map, pScale.xz).rgb;
            vec3 sz = texture2D(map, pScale.xy).rgb;
            vec3 stoneCol = sx * triW.x + sy * triW.y + sz * triW.z;
            float upMask = smoothstep(0.56, 0.88, triN.y);
            vec3 mossTint = vec3(0.41, 0.46, 0.36);
            vec3 snowTint = vec3(0.84, 0.88, 0.92);
            vec3 topCol = mix(mossTint, snowTint, uRockSnow);
            float topStrength = mix(0.28, 0.72, uRockSnow);
            stoneCol = mix(stoneCol, topCol, upMask * topStrength);
            float rockWet = 1.0 - uWetness * mix(0.18, 0.04, uRockSnow * upMask);
            diffuseColor.rgb *= stoneCol * rockWet;
          #endif`
        );
    };
    this.rockMat.customProgramCacheKey = () => 'epoch-rock-triplanar-v1';

    this.oreMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: textures.oreVeinColor,
      roughness: 0.38,
      metalness: 0.54,
      flatShading: true,
    });

    this.rockInstanced = this.rockGeos.map((geo) => {
      const im = new THREE.InstancedMesh(geo, this.rockMat, MAX_ROCK_INSTANCES);
      im.count = 0;
      im.castShadow = !isSoftwareGl;
      im.receiveShadow = true;
      im.frustumCulled = false;
      this.group.add(im);
      return im;
    });

    this.oreInstanced = new THREE.InstancedMesh(this.oreShardGeo, this.oreMat, MAX_ORE_INSTANCES);
    this.oreInstanced.count = 0;
    this.oreInstanced.castShadow = false;
    this.oreInstanced.receiveShadow = true;
    this.oreInstanced.frustumCulled = false;
    this.group.add(this.oreInstanced);

    // 1. Valheim-style 3D rolling Gerstner ocean material
    this.oceanMat = new THREE.ShaderMaterial({
      uniforms: THREE.UniformsUtils.merge([
        THREE.UniformsLib.fog,
        {
          uRippleMap: { value: textures.waterNormalMap },
          uRippleOffsetA: { value: new THREE.Vector2(0, 0) },
          uRippleOffsetB: { value: new THREE.Vector2(0, 0) },
          uTime: { value: 0 },
          uWindVec: { value: new THREE.Vector2(6, 0) },
          uStorminess: { value: 0 },
          uSunDir: { value: new THREE.Vector3(0.5, 0.7, 0.4) },
          uSunColor: { value: new THREE.Color(0xfff1d6) },
          uSkyColor: { value: new THREE.Color(0x6e9bc4) },
          uDayFactor: { value: 1.0 },
        },
      ]),
      vertexShader: OCEAN_VERTEX_SHADER,
      fragmentShader: OCEAN_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: true,
      fog: true,
    });

    // 2. Level downhill carved river material
    this.riverMat = new THREE.ShaderMaterial({
      uniforms: THREE.UniformsUtils.merge([
        THREE.UniformsLib.fog,
        {
          uRippleMap: { value: textures.waterNormalMap },
          uTime: { value: 0 },
          uWindVec: { value: new THREE.Vector2(6, 0) },
          uStorminess: { value: 0 },
          uSunDir: { value: new THREE.Vector3(0.5, 0.7, 0.4) },
          uSunColor: { value: new THREE.Color(0xfff1d6) },
          uSkyColor: { value: new THREE.Color(0x6e9bc4) },
          uDayFactor: { value: 1.0 },
          uIsLake: { value: 0.0 },
        },
      ]),
      vertexShader: INLAND_WATER_VERTEX_SHADER,
      fragmentShader: INLAND_WATER_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      fog: true,
      polygonOffset: true,
      polygonOffsetFactor: -1,
    });

    // 3. Calm glassy inland lake material (distinct from rivers and ocean swells)
    this.lakeMat = new THREE.ShaderMaterial({
      uniforms: THREE.UniformsUtils.merge([
        THREE.UniformsLib.fog,
        {
          uRippleMap: { value: textures.waterNormalMap },
          uTime: { value: 0 },
          uWindVec: { value: new THREE.Vector2(6, 0) },
          uStorminess: { value: 0 },
          uSunDir: { value: new THREE.Vector3(0.5, 0.7, 0.4) },
          uSunColor: { value: new THREE.Color(0xfff1d6) },
          uSkyColor: { value: new THREE.Color(0x6e9bc4) },
          uDayFactor: { value: 1.0 },
          uIsLake: { value: 1.0 },
        },
      ]),
      vertexShader: INLAND_WATER_VERTEX_SHADER,
      fragmentShader: INLAND_WATER_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      fog: true,
      polygonOffset: true,
      polygonOffsetFactor: -1,
    });

    // Inner 96x96 high-resolution wave grid (384m wide, 4m exact spacing)
    const oceanInnerGeo = new THREE.PlaneGeometry(
      OCEAN_INNER_SIZE,
      OCEAN_INNER_SIZE,
      OCEAN_INNER_SEGS,
      OCEAN_INNER_SEGS
    );
    oceanInnerGeo.rotateX(-Math.PI / 2);
    const innerGroundY = new Float32Array(oceanInnerGeo.attributes.position.count);
    innerGroundY.fill(-12.0);
    oceanInnerGeo.setAttribute('aGroundY', new THREE.BufferAttribute(innerGroundY, 1));
    this.oceanInnerMesh = new THREE.Mesh(oceanInnerGeo, this.oceanMat);
    this.oceanInnerMesh.position.y = 0;
    this.oceanInnerMesh.renderOrder = 1;
    this.oceanInnerMesh.frustumCulled = false;
    this.group.add(this.oceanInnerMesh);

    // Seamless outer horizon skirt surrounding the inner wave grid out to +/-860m
    const oceanSkirtGeo = createOceanSkirtGeometry(
      OCEAN_INNER_SIZE * 0.5,
      OCEAN_OUTER_HALF,
      OCEAN_INNER_SEGS
    );
    this.oceanSkirtMesh = new THREE.Mesh(oceanSkirtGeo, this.oceanMat);
    this.oceanSkirtMesh.position.y = 0;
    this.oceanSkirtMesh.renderOrder = 1;
    this.oceanSkirtMesh.frustumCulled = false;
    this.group.add(this.oceanSkirtMesh);

    const retGeo = new THREE.BufferGeometry();
    retGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(RETICLE_SEGMENTS * 3), 3));
    this.reticleMat = new THREE.LineBasicMaterial({
      color: 0xf59e0b,
      transparent: true,
      opacity: 0.95,
      depthTest: false,
    });
    this.reticleLine = new THREE.LineLoop(retGeo, this.reticleMat);
    this.reticleLine.visible = false;
    this.reticleLine.renderOrder = 20;
    this.group.add(this.reticleLine);

    const innerGeo = new THREE.BufferGeometry();
    innerGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(RETICLE_SEGMENTS * 3), 3));
    this.reticleInner = new THREE.LineLoop(
      innerGeo,
      new THREE.LineBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0.65,
        depthTest: false,
      })
    );
    this.reticleInner.visible = false;
    this.reticleInner.renderOrder = 21;
    this.group.add(this.reticleInner);

    // Pooled pixelated sculpt dirt/dust burst particles (1 draw call only when active)
    this.dustPos = new Float32Array(DUST_POOL_SIZE * 3);
    this.dustCol = new Float32Array(DUST_POOL_SIZE * 3);
    this.dustVel = new Float32Array(DUST_POOL_SIZE * 3);
    this.dustAge = new Float32Array(DUST_POOL_SIZE);
    this.dustLife = new Float32Array(DUST_POOL_SIZE);
    for (let i = 0; i < DUST_POOL_SIZE; i++) {
      this.dustAge[i] = 1;
      this.dustLife[i] = 0;
      this.dustPos[i * 3 + 1] = -9999;
    }
    const dustGeo = new THREE.BufferGeometry();
    dustGeo.setAttribute('position', new THREE.BufferAttribute(this.dustPos, 3));
    dustGeo.setAttribute('color', new THREE.BufferAttribute(this.dustCol, 3));
    this.dustMat = new THREE.PointsMaterial({
      map: textures.dustTexture,
      size: 0.22,
      sizeAttenuation: true,
      vertexColors: true,
      transparent: true,
      opacity: 0.78,
      alphaTest: 0.18,
      depthWrite: false,
    });
    this.dustPoints = new THREE.Points(dustGeo, this.dustMat);
    this.dustPoints.frustumCulled = false;
    this.dustPoints.visible = false;
    this.dustPoints.renderOrder = 15;
    this.group.add(this.dustPoints);
  }

  public setWetness(wetness: number, snowDepthCm = 0): void {
    this.wetnessUniform.value = wetness;
    this.rockSnowUniform.value = smoothstep(2.0, 16.0, snowDepthCm);
    this.terrainMaterial.roughness = 0.94 - wetness * 0.42;
    this.rockMat.roughness = 0.86 - wetness * 0.3;
  }

  public markOceanGroundDirty(): void {
    this.oceanGroundDirty = true;
  }

  private refreshOceanGroundElevations(snapX: number, snapZ: number): void {
    const world = this.sim.world;
    const innerPos = this.oceanInnerMesh.geometry.attributes.position as THREE.BufferAttribute;
    const innerGround = this.oceanInnerMesh.geometry.attributes.aGroundY as THREE.BufferAttribute;
    for (let i = 0; i < innerPos.count; i++) {
      const wx = snapX + innerPos.getX(i);
      const wz = snapZ + innerPos.getZ(i);
      innerGround.setX(i, sampleTerrainHeight(world, this.edits, wx, wz));
    }
    innerGround.needsUpdate = true;

    const skirtPos = this.oceanSkirtMesh.geometry.attributes.position as THREE.BufferAttribute;
    const skirtGround = this.oceanSkirtMesh.geometry.attributes.aGroundY as THREE.BufferAttribute;
    for (let i = 0; i < skirtPos.count; i++) {
      const wx = snapX + skirtPos.getX(i);
      const wz = snapZ + skirtPos.getZ(i);
      // Sample exact terrain along inner seam & coarse macro elevation on far horizon
      if (i % 2 === 0) {
        skirtGround.setX(i, sampleTerrainHeight(world, this.edits, wx, wz));
      } else {
        const gx = clamp(wx / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        const gz = clamp(wz / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        skirtGround.setX(i, bilerp(world.elevation, GRID_SIZE, gx, gz));
      }
    }
    skirtGround.needsUpdate = true;
    this.oceanGroundDirty = false;
  }

  public updateWaterScroll(
    dt: number,
    cameraPos: THREE.Vector3,
    windVx: number,
    windVz: number,
    sunLight: THREE.DirectionalLight,
    skyColor: THREE.Color,
    dayFactor: number,
    storminess: number
  ): void {
    this.waterElapsed += dt;

    // Snap inner wave grid & horizon skirt to fixed 16m world increments (4x vertex spacing)
    const snapX = Math.round(cameraPos.x / OCEAN_SNAP_STEP) * OCEAN_SNAP_STEP;
    const snapZ = Math.round(cameraPos.z / OCEAN_SNAP_STEP) * OCEAN_SNAP_STEP;
    if (snapX !== this.lastOceanSnapX || snapZ !== this.lastOceanSnapZ || this.oceanGroundDirty) {
      this.lastOceanSnapX = snapX;
      this.lastOceanSnapZ = snapZ;
      this.oceanInnerMesh.position.x = snapX;
      this.oceanInnerMesh.position.z = snapZ;
      this.oceanSkirtMesh.position.x = snapX;
      this.oceanSkirtMesh.position.z = snapZ;
      this.refreshOceanGroundElevations(snapX, snapZ);
    }

    const windSpeed = Math.hypot(windVx, windVz);
    const dirX = windSpeed > 0.1 ? windVx / windSpeed : 1.0;
    const dirZ = windSpeed > 0.1 ? windVz / windSpeed : 0.0;
    const speedScale = 0.026 + windSpeed * 0.0044;

    _sunDir.subVectors(sunLight.position, sunLight.target.position).normalize();

    const ou = this.oceanMat.uniforms;
    ou.uTime.value = this.waterElapsed;
    ou.uWindVec.value.set(windVx, windVz);
    ou.uRippleOffsetA.value.x = (ou.uRippleOffsetA.value.x + dirX * speedScale * dt) % 100.0;
    ou.uRippleOffsetA.value.y = (ou.uRippleOffsetA.value.y + dirZ * speedScale * dt) % 100.0;
    ou.uRippleOffsetB.value.x =
      (ou.uRippleOffsetB.value.x + (-dirZ * 0.65 + dirX * 0.35) * speedScale * 0.78 * dt) % 100.0;
    ou.uRippleOffsetB.value.y =
      (ou.uRippleOffsetB.value.y + (dirX * 0.65 + dirZ * 0.35) * speedScale * 0.78 * dt) % 100.0;
    ou.uStorminess.value = storminess;
    ou.uSunDir.value.copy(_sunDir);
    ou.uSunColor.value.copy(sunLight.color);
    ou.uSkyColor.value.copy(skyColor);
    ou.uDayFactor.value = dayFactor;

    const ru = this.riverMat.uniforms;
    ru.uTime.value = this.waterElapsed;
    ru.uWindVec.value.set(windVx, windVz);
    ru.uStorminess.value = storminess;
    ru.uSunDir.value.copy(_sunDir);
    ru.uSunColor.value.copy(sunLight.color);
    ru.uSkyColor.value.copy(skyColor);
    ru.uDayFactor.value = dayFactor;

    const lu = this.lakeMat.uniforms;
    lu.uTime.value = this.waterElapsed;
    lu.uWindVec.value.set(windVx, windVz);
    lu.uStorminess.value = storminess;
    lu.uSunDir.value.copy(_sunDir);
    lu.uSunColor.value.copy(sunLight.color);
    lu.uSkyColor.value.copy(skyColor);
    lu.uDayFactor.value = dayFactor;
  }

  public spawnSculptDust(worldX: number, worldY: number, worldZ: number, tool: SculptTool): void {
    const burst = 9;
    for (let k = 0; k < burst; k++) {
      const i = this.dustCursor;
      this.dustCursor = (this.dustCursor + 1) % DUST_POOL_SIZE;

      const angle = Math.random() * Math.PI * 2;
      const r = Math.random() * 2.1;
      this.dustPos[i * 3] = worldX + Math.cos(angle) * r;
      this.dustPos[i * 3 + 1] = worldY + 0.1 + Math.random() * 0.3;
      this.dustPos[i * 3 + 2] = worldZ + Math.sin(angle) * r;

      const horizSpeed = 0.9 + Math.random() * 1.9;
      this.dustVel[i * 3] = Math.cos(angle) * horizSpeed;
      this.dustVel[i * 3 + 1] = 2.0 + Math.random() * 2.1;
      this.dustVel[i * 3 + 2] = Math.sin(angle) * horizSpeed;

      this.dustAge[i] = 0;
      this.dustLife[i] = 0.36 + Math.random() * 0.28;

      const shade = 0.52 + Math.random() * 0.32;
      if (tool === 'dig') {
        this.dustCol[i * 3] = 0.32 * shade;
        this.dustCol[i * 3 + 1] = 0.22 * shade;
        this.dustCol[i * 3 + 2] = 0.15 * shade;
      } else if (tool === 'raise') {
        this.dustCol[i * 3] = 0.42 * shade;
        this.dustCol[i * 3 + 1] = 0.34 * shade;
        this.dustCol[i * 3 + 2] = 0.24 * shade;
      } else {
        this.dustCol[i * 3] = 0.44 * shade;
        this.dustCol[i * 3 + 1] = 0.4 * shade;
        this.dustCol[i * 3 + 2] = 0.34 * shade;
      }
    }
    this.dustPoints.visible = true;
    (this.dustPoints.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    (this.dustPoints.geometry.attributes.color as THREE.BufferAttribute).needsUpdate = true;
  }

  public updateSculptDust(dt: number): void {
    if (!this.dustPoints.visible) return;
    let alive = 0;
    for (let i = 0; i < DUST_POOL_SIZE; i++) {
      const life = this.dustLife[i];
      if (life <= 0) continue;
      this.dustAge[i] += dt;
      if (this.dustAge[i] >= life) {
        this.dustLife[i] = 0;
        this.dustPos[i * 3 + 1] = -9999;
        continue;
      }
      alive++;
      this.dustVel[i * 3 + 1] -= 13.5 * dt;
      this.dustPos[i * 3] += this.dustVel[i * 3] * dt;
      this.dustPos[i * 3 + 1] += this.dustVel[i * 3 + 1] * dt;
      this.dustPos[i * 3 + 2] += this.dustVel[i * 3 + 2] * dt;
    }
    if (alive === 0) {
      this.dustPoints.visible = false;
    } else {
      (this.dustPoints.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    }
  }

  public resolveBoulderCollision(
    x: number,
    feetY: number,
    z: number,
    playerRadius: number
  ): { x: number; z: number; collided: boolean } {
    const cx = Math.floor(x / CHUNK_SIZE);
    const cz = Math.floor(z / CHUNK_SIZE);
    let outX = x;
    let outZ = z;
    let collided = false;
    const playerHeadY = feetY + 1.85;

    for (let dz = -1; dz <= 1; dz++) {
      for (let dx = -1; dx <= 1; dx++) {
        const chunk = this.chunks.get(chunkKey(cx + dx, cz + dz));
        if (!chunk || chunk.colliders.length === 0) continue;
        for (let i = 0; i < chunk.colliders.length; i++) {
          const c = chunk.colliders[i];
          if (playerHeadY < c.y - c.radius * 0.9 || feetY > c.y + c.radius * 0.85) continue;
          const vx = outX - c.x;
          const vz = outZ - c.z;
          const minDist = c.radius + playerRadius;
          const distSq = vx * vx + vz * vz;
          if (distSq < minDist * minDist) {
            const dist = Math.sqrt(distSq);
            if (dist > 0.0001) {
              const push = minDist - dist;
              outX += (vx / dist) * push;
              outZ += (vz / dist) * push;
            } else {
              outX += minDist;
            }
            collided = true;
          }
        }
      }
    }

    return { x: outX, z: outZ, collided };
  }

  public updateStreaming(worldX: number, worldZ: number): void {
    const cx = Math.floor(worldX / CHUNK_SIZE);
    const cz = Math.floor(worldZ / CHUNK_SIZE);
    if (cx === this.lastCenterCx && cz === this.lastCenterCz) return;
    this.lastCenterCx = cx;
    this.lastCenterCz = cz;

    const needed = new Set<string>();
    for (let dz = -CHUNK_RADIUS; dz <= CHUNK_RADIUS; dz++) {
      for (let dx = -CHUNK_RADIUS; dx <= CHUNK_RADIUS; dx++) {
        needed.add(chunkKey(cx + dx, cz + dz));
      }
    }

    for (const [key, chunk] of this.chunks.entries()) {
      if (!needed.has(key)) {
        this.disposeChunk(chunk);
        this.chunks.delete(key);
      }
    }

    for (let dz = -CHUNK_RADIUS; dz <= CHUNK_RADIUS; dz++) {
      for (let dx = -CHUNK_RADIUS; dx <= CHUNK_RADIUS; dx++) {
        const ncx = cx + dx;
        const ncz = cz + dz;
        const key = chunkKey(ncx, ncz);
        if (!this.chunks.has(key)) {
          const chunk = this.createChunk(ncx, ncz);
          this.chunks.set(key, chunk);
        }
      }
    }

    this.rebuildMeshList();
    this.rebuildInstancedDeposits();
  }

  public refreshDirtyChunks(dirtyKeys: Set<string>): void {
    let anyUpdated = false;
    for (const key of dirtyKeys) {
      const chunk = this.chunks.get(key);
      if (chunk) {
        this.populateChunkGeometry(chunk, true);
        if (chunk.riverMesh) {
          this.rebuildChunkRiver(chunk);
        }
        if (chunk.lakeMesh) {
          this.rebuildChunkLake(chunk);
        }
        anyUpdated = true;
      }
    }
    if (anyUpdated) {
      this.oceanGroundDirty = true;
    }
  }

  public refreshClimateSlice(count = 2): void {
    const list = Array.from(this.chunks.values());
    if (list.length === 0) return;
    for (let k = 0; k < count; k++) {
      const chunk = list[this.climateRefreshCursor % list.length];
      this.climateRefreshCursor++;
      this.populateChunkGeometry(chunk, false);
      if (chunk.riverMesh) {
        this.rebuildChunkRiver(chunk);
      }
      if (chunk.lakeMesh) {
        this.rebuildChunkLake(chunk);
      }
    }
  }

  public updateReticle(
    visible: boolean,
    tool: SculptTool,
    worldX: number,
    worldZ: number,
    radius: number
  ): void {
    if (!visible || tool === 'explore') {
      this.reticleLine.visible = false;
      this.reticleInner.visible = false;
      return;
    }
    this.reticleLine.visible = true;
    this.reticleInner.visible = true;
    this.reticleMat.color.setHex(TOOL_COLORS[tool]);

    const outerPos = this.reticleLine.geometry.attributes.position as THREE.BufferAttribute;
    const innerPos = this.reticleInner.geometry.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < RETICLE_SEGMENTS; i++) {
      const a = (i / RETICLE_SEGMENTS) * Math.PI * 2;
      const ca = Math.cos(a);
      const sa = Math.sin(a);

      const ox = worldX + ca * radius;
      const oz = worldZ + sa * radius;
      const oy = sampleTerrainHeight(this.sim.world, this.edits, ox, oz) + 0.16;
      outerPos.setXYZ(i, ox, oy, oz);

      const ix = worldX + ca * 0.45;
      const iz = worldZ + sa * 0.45;
      const iy = sampleTerrainHeight(this.sim.world, this.edits, ix, iz) + 0.22;
      innerPos.setXYZ(i, ix, iy, iz);
    }
    outerPos.needsUpdate = true;
    innerPos.needsUpdate = true;
  }

  private createChunk(cx: number, cz: number): TerrainChunk {
    const geometry = new THREE.BufferGeometry();
    geometry.setIndex(this.sharedIndices);
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(VERT_COUNT * 3), 3));
    geometry.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(VERT_COUNT * 2), 2));
    geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(VERT_COUNT * 3), 3));
    geometry.setAttribute('aW0', new THREE.BufferAttribute(new Float32Array(VERT_COUNT * 4), 4));
    geometry.setAttribute('aW1', new THREE.BufferAttribute(new Float32Array(VERT_COUNT * 4), 4));
    geometry.setAttribute('aShoreWet', new THREE.BufferAttribute(new Float32Array(VERT_COUNT), 1));

    const mesh = new THREE.Mesh(geometry, this.terrainMaterial);
    mesh.receiveShadow = true;
    mesh.castShadow = !this.isSoftwareGl;
    mesh.layers.enable(1);
    this.group.add(mesh);

    const { deposits, colliders } = this.generateChunkDeposits(cx, cz);

    const chunk: TerrainChunk = {
      cx,
      cz,
      key: chunkKey(cx, cz),
      mesh,
      geometry,
      deposits,
      colliders,
      riverMesh: null,
      lakeMesh: null,
    };

    this.populateChunkGeometry(chunk, true);
    chunk.riverMesh = this.buildChunkRiverSurface(cx, cz);
    if (chunk.riverMesh) {
      this.group.add(chunk.riverMesh);
    }
    chunk.lakeMesh = this.buildChunkLakeSurface(cx, cz);
    if (chunk.lakeMesh) {
      this.group.add(chunk.lakeMesh);
    }

    return chunk;
  }

  private rebuildChunkRiver(chunk: TerrainChunk): void {
    if (chunk.riverMesh) {
      this.group.remove(chunk.riverMesh);
      chunk.riverMesh.geometry.dispose();
      chunk.riverMesh = null;
    }
    chunk.riverMesh = this.buildChunkRiverSurface(chunk.cx, chunk.cz);
    if (chunk.riverMesh) {
      this.group.add(chunk.riverMesh);
    }
  }

  private rebuildChunkLake(chunk: TerrainChunk): void {
    if (chunk.lakeMesh) {
      this.group.remove(chunk.lakeMesh);
      chunk.lakeMesh.geometry.dispose();
      chunk.lakeMesh = null;
    }
    chunk.lakeMesh = this.buildChunkLakeSurface(chunk.cx, chunk.cz);
    if (chunk.lakeMesh) {
      this.group.add(chunk.lakeMesh);
    }
  }

  private populateChunkGeometry(chunk: TerrainChunk, updatePositions: boolean): void {
    const { cx, cz, geometry } = chunk;
    const world = this.sim.world;
    const pos = geometry.attributes.position as THREE.BufferAttribute;
    const uv = geometry.attributes.uv as THREE.BufferAttribute;
    const col = geometry.attributes.color as THREE.BufferAttribute;
    const aW0 = geometry.attributes.aW0 as THREE.BufferAttribute;
    const aW1 = geometry.attributes.aW1 as THREE.BufferAttribute;
    const aShoreWet = geometry.attributes.aShoreWet as THREE.BufferAttribute;

    const baseVx = cx * CHUNK_SEGMENTS;
    const baseVz = cz * CHUNK_SEGMENTS;
    const uvScale = 1 / 3.2;

    let ptr = 0;
    for (let iz = 0; iz < VERTS_PER_SIDE; iz++) {
      const vz = baseVz + iz;
      const wz = vz * VERTEX_SPACING;
      const gz = clamp(wz / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);

      for (let ix = 0; ix < VERTS_PER_SIDE; ix++) {
        const vx = baseVx + ix;
        const wx = vx * VERTEX_SPACING;
        const gx = clamp(wx / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);

        const natY = sampleNaturalHeight(world, wx, wz);
        const deltaY = this.edits.getDeltaAtVertex(vx, vz);
        const y = natY + deltaY;

        if (updatePositions) {
          pos.setXYZ(ptr, wx, y, wz);
          uv.setXY(ptr, wx * uvScale, wz * uvScale);
        }

        const macroSlope = bilerp(world.slope, GRID_SIZE, gx, gz);
        const snowCm = bilerp(this.sim.snowDepthCm, GRID_SIZE, gx, gz);
        const rc = sampleRiverChannel(world, wx, wz);
        const lb = sampleLakeBasin(world, wx, wz, 22.0);

        // Organic noise-warped 4-cell bilinear biome blend (eliminates hard 128m grid-square borders)
        const bWarpLowX = world.microNoise.fbm(wx * 0.0048 + 41.2, wz * 0.0048 - 17.6, 2) * 32.0;
        const bWarpLowZ = world.microNoise.fbm(wx * 0.0048 - 29.8, wz * 0.0048 + 53.1, 2) * 32.0;
        const bWarpMedX = world.microNoise.sample(wx * 0.022 + 9.4, wz * 0.022 + 3.1) * 8.0;
        const bWarpMedZ = world.microNoise.sample(wx * 0.022 - 14.7, wz * 0.022 - 8.2) * 8.0;
        const bgx = clamp((wx + bWarpLowX + bWarpMedX) / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        const bgz = clamp((wz + bWarpLowZ + bWarpMedZ) / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);

        const bx0 = Math.floor(bgx);
        const bz0 = Math.floor(bgz);
        const bx1 = Math.min(bx0 + 1, GRID_SIZE - 1);
        const bz1 = Math.min(bz0 + 1, GRID_SIZE - 1);
        const sx = smoothstep(0, 1, bgx - bx0);
        const sz = smoothstep(0, 1, bgz - bz0);

        const p00 = BIOME_SPLAT_PROFILES[this.sim.biomes[idx(bx0, bz0)]] ?? DEFAULT_BIOME_PROFILE;
        const p10 = BIOME_SPLAT_PROFILES[this.sim.biomes[idx(bx1, bz0)]] ?? DEFAULT_BIOME_PROFILE;
        const p01 = BIOME_SPLAT_PROFILES[this.sim.biomes[idx(bx0, bz1)]] ?? DEFAULT_BIOME_PROFILE;
        const p11 = BIOME_SPLAT_PROFILES[this.sim.biomes[idx(bx1, bz1)]] ?? DEFAULT_BIOME_PROFILE;

        let bw00 = (1 - sx) * (1 - sz);
        let bw10 = sx * (1 - sz);
        let bw01 = (1 - sx) * sz;
        let bw11 = sx * sz;

        // Prevent coastal ocean cells pulled inward by domain warp from dumping pebbles onto upland hills
        if (y > 9.0) {
          const landSum =
            (p00.isOcean ? 0 : bw00) +
            (p10.isOcean ? 0 : bw10) +
            (p01.isOcean ? 0 : bw01) +
            (p11.isOcean ? 0 : bw11);
          if (landSum > 0.001) {
            const inv = 1.0 / landSum;
            bw00 = p00.isOcean ? 0 : bw00 * inv;
            bw10 = p10.isOcean ? 0 : bw10 * inv;
            bw01 = p01.isOcean ? 0 : bw01 * inv;
            bw11 = p11.isOcean ? 0 : bw11 * inv;
          }
        }

        let wMoss = p00.moss * bw00 + p10.moss * bw10 + p01.moss * bw01 + p11.moss * bw11;
        let wLoam = p00.loam * bw00 + p10.loam * bw10 + p01.loam * bw01 + p11.loam * bw11;
        let wGran = p00.gran * bw00 + p10.gran * bw10 + p01.gran * bw01 + p11.gran * bw11;
        let wStep = p00.step * bw00 + p10.step * bw10 + p01.step * bw01 + p11.step * bw11;
        let wSnow = p00.snow * bw00 + p10.snow * bw10 + p01.snow * bw01 + p11.snow * bw11;
        let wPebb = p00.pebb * bw00 + p10.pebb * bw10 + p01.pebb * bw01 + p11.pebb * bw11;
        let wSub = p00.sub * bw00 + p10.sub * bw10 + p01.sub * bw01 + p11.sub * bw11;
        let wArid = p00.arid * bw00 + p10.arid * bw10 + p01.arid * bw01 + p11.arid * bw11;

        let cr = p00.cr * bw00 + p10.cr * bw10 + p01.cr * bw01 + p11.cr * bw11;
        let cg = p00.cg * bw00 + p10.cg * bw10 + p01.cg * bw01 + p11.cg * bw11;
        let cb = p00.cb * bw00 + p10.cb * bw10 + p01.cb * bw01 + p11.cb * bw11;

        const shoreNoise = world.microNoise.sample(wx * 0.088, wz * 0.088);

        let oceanShore = 0;
        let shoreWet = 0;
        if (y < 8.0) {
          const effElev = y + shoreNoise * 1.1;
          oceanShore = 1.0 - smoothstep(0.8, 7.2, Math.abs(effElev - 1.2));
          wPebb += smoothstep(7.4, 0.8, effElev) * 2.2;
          shoreWet = Math.max(shoreWet, 1.0 - smoothstep(0.0, 1.2, Math.max(0, y)));
        }

        // 1. River Shore: distinct variegated river cobbles & flint-grey gravel bars along banks
        let riverShore = 0;
        let riverBedSubmerged = 0;
        if (rc && rc.waterY > 0.08 && rc.dist < rc.halfWidth * 2.95 && (!lb || lb.signedDist > -1.0)) {
          const effDist = rc.dist + shoreNoise * (rc.halfWidth * 0.34);
          riverShore = 1.0 - smoothstep(rc.halfWidth * 0.85, rc.halfWidth * 2.65, effDist);
          riverBedSubmerged = 1.0 - smoothstep(rc.halfWidth * 0.55, rc.halfWidth * 1.12, rc.dist);
          wPebb += riverShore * 4.6 + riverBedSubmerged * 2.4;
          wSub += riverShore * 0.22;
          const hAboveRiver = y - rc.waterY;
          if (riverShore > 0.04 || riverBedSubmerged > 0.04) {
            const rWet = (1.0 - smoothstep(0.0, 1.15, Math.max(0, hAboveRiver))) * Math.max(riverShore, riverBedSubmerged);
            shoreWet = Math.max(shoreWet, rWet);
          }
        }

        // 2. Lake Shore: unmistakable pebbly beach & damp pale gravel/sand shelf (~8m-15m perimeter)
        let lakeShore = 0;
        let lakeBedSubmerged = 0;
        if (lb && lb.signedDist < 17.0) {
          const effSigned = lb.signedDist + shoreNoise * 3.0;
          lakeShore = 1.0 - smoothstep(0.5, 14.5, Math.max(0, effSigned));
          lakeBedSubmerged = 1.0 - smoothstep(-2.4, 0.45, lb.signedDist);
          wPebb += lakeShore * 4.2 + lakeBedSubmerged * 2.2;
          wStep += lakeShore * 0.55;
          wArid += lakeShore * 0.28;
          const hAboveLake = y - lb.waterY;
          if (lakeShore > 0.04 || lakeBedSubmerged > 0.04) {
            const lWet = (1.0 - smoothstep(0.0, 1.15, Math.max(0, hAboveLake))) * Math.max(lakeShore, lakeBedSubmerged);
            shoreWet = Math.max(shoreWet, lWet);
          }
        }

        // Suppress cliff-granite override on gentle river, lake & ocean shores so cobbles read cleanly
        const shoreMask = Math.max(riverShore, lakeShore, oceanShore * 0.85);
        const cliffGranite = smoothstep(0.24, 0.52, macroSlope) * 2.2 * (1.0 - shoreMask * 0.90);
        wGran = wGran * (1.0 - shoreMask * 0.72) + cliffGranite;

        const snowCoverage =
          smoothstep(1.5, 14.0, snowCm) *
          (1 - smoothstep(0.55, 0.9, macroSlope) * 0.75) *
          (1 - shoreMask * 0.84);
        wSnow += snowCoverage * 3.2;

        const editMag = Math.abs(deltaY);
        if (editMag > 0.06) {
          const subT = smoothstep(0.06, 0.65, editMag);
          wSub += subT * 4.5;
          wSnow *= 1 - subT * 0.85;
        }

        aW0.setXYZW(ptr, wMoss, wLoam, wGran, wStep);
        aW1.setXYZW(ptr, wSnow, wPebb, wSub, wArid);
        aShoreWet.setX(ptr, clamp(shoreWet, 0, 1));

        // Keep dry upper-bank cobbles bright & readable against both dark mud and desert sand;
        // wet waterline darkening + gloss rim is handled organically by aShoreWet in the shader
        if (riverShore > 0.01) {
          const dryRim = (riverShore - riverBedSubmerged) * 0.06;
          const bedDark = riverBedSubmerged * 0.12;
          const f = 1.0 + dryRim - bedDark;
          cr *= f;
          cg *= f * 1.01;
          cb *= f * 1.02;
        }
        if (lakeShore > 0.01) {
          const dryRim = (lakeShore - lakeBedSubmerged) * 0.07;
          const bedDark = lakeBedSubmerged * 0.12;
          const f = 1.0 + dryRim - bedDark;
          cr *= f * 1.02;
          cg *= f * 1.01;
          cb *= f;
        }
        if (deltaY < -0.1) {
          const pitAo = 1 - smoothstep(0, 3.8, -deltaY) * 0.26;
          cr *= pitAo;
          cg *= pitAo;
          cb *= pitAo;
        }
        const patch = 0.93 + world.microNoise.sample(wx * 0.025, wz * 0.025) * 0.08;
        col.setXYZ(ptr, cr * patch, cg * patch, cb * patch);

        ptr++;
      }
    }

    if (updatePositions) {
      pos.needsUpdate = true;
      uv.needsUpdate = true;
      geometry.computeBoundingBox();
      geometry.computeBoundingSphere();
      geometry.computeVertexNormals();
    }
    col.needsUpdate = true;
    aW0.needsUpdate = true;
    aW1.needsUpdate = true;
    aShoreWet.needsUpdate = true;
  }

  /**
   * Computes deterministic composite boulder + ore deposit transforms and bounding-sphere
   * colliders per chunk, keeping instanced boulders clear of active river centres so outcrops
   * sit naturally grounded along stony banks.
   */
  private generateChunkDeposits(
    cx: number,
    cz: number
  ): { deposits: InstanceRecord[]; colliders: BoulderCollider[] } {
    const deposits: InstanceRecord[] = [];
    const colliders: BoulderCollider[] = [];
    const world = this.sim.world;
    const seed = world.seedInt;
    const centerX = (cx + 0.5) * CHUNK_SIZE;
    const centerZ = (cz + 0.5) * CHUNK_SIZE;
    if (centerX < 0 || centerX >= WORLD_SIZE || centerZ < 0 || centerZ >= WORLD_SIZE) {
      return { deposits, colliders };
    }

    const cellX = clamp(Math.floor(centerX / CELL_SIZE), 0, GRID_SIZE - 1);
    const cellZ = clamp(Math.floor(centerZ / CELL_SIZE), 0, GRID_SIZE - 1);
    const ci = idx(cellX, cellZ);
    const biome = this.sim.biomes[ci] as BiomeId;
    const density = BIOMES[biome]?.boulderDensity ?? 0.35;
    const isRockyOrBank = world.slope[ci] > 0.14 || world.riverFlow[ci] > 0.18;
    const maxAttempts = isRockyOrBank ? 6 : 3;

    const baseRadii = [2.25, 1.65, 1.25];

    const pushPart = (
      variant: number,
      lx: number,
      ly: number,
      lz: number,
      rx: number,
      ry: number,
      rz: number,
      sx: number,
      sy: number,
      sz: number,
      tint: number,
      sc: number,
      addCollider: boolean
    ) => {
      _pos.set(lx, ly, lz);
      _euler.set(rx, ry, rz);
      _quat.setFromEuler(_euler);
      _scale.set(sx, sy, sz);
      _childMat.compose(_pos, _quat, _scale);
      const worldMat = new THREE.Matrix4().multiplyMatrices(_parentMat, _childMat);
      deposits.push({ variant, matrix: worldMat, tint });

      if (addCollider && variant >= 0) {
        const cPos = new THREE.Vector3().setFromMatrixPosition(worldMat);
        const colR = baseRadii[variant] * sc * Math.max(sx, sz) * 0.82;
        colliders.push({ x: cPos.x, y: cPos.y, z: cPos.z, radius: colR });
      }
    };

    for (let k = 0; k < maxAttempts; k++) {
      const roll = hash2D(cx * 13 + k, cz * 29 + k * 7, seed + 555);
      if (roll > density * (isRockyOrBank ? 1.15 : 0.72)) continue;

      const rx = hash2D(cx * 19 + k, cz * 37, seed + 111);
      const rz = hash2D(cx * 41, cz * 17 + k, seed + 222);
      const wx = cx * CHUNK_SIZE + 5 + rx * (CHUNK_SIZE - 10);
      const wz = cz * CHUNK_SIZE + 5 + rz * (CHUNK_SIZE - 10);

      // Keep boulders out of active river water centres & inland lake bowls
      const rc = sampleRiverChannel(world, wx, wz);
      if (rc && rc.dist < rc.halfWidth * 0.95) continue;
      const lb = sampleLakeBasin(world, wx, wz);
      if (lb && lb.signedDist < 1.8) continue;

      const natY = sampleNaturalHeight(world, wx, wz);
      if (natY < 2.2) continue;

      const sc = 0.8 + hash2D(cx + k * 3, cz - k * 5, seed + 333) * 0.95;
      const yaw = hash2D(cx, cz + k, seed + 444) * Math.PI * 2;
      const tint = 0.84 + hash2D(cx * 5 + k, cz * 9, seed + 612) * 0.28;
      const isOreRich = hash2D(cx * 7 + k, cz * 11, seed + 777) > 0.36;

      _pos.set(wx, natY - 0.92 * sc, wz);
      _euler.set(0, yaw, 0);
      _quat.setFromEuler(_euler);
      _scale.setScalar(sc);
      _parentMat.compose(_pos, _quat, _scale);

      pushPart(k % 3, 0, 0, 0, 0, 0, 0, 1, 1, 1, tint, sc, true);
      pushPart((k + 1) % 3, 1.25, -0.36, 0.48, 0.18, 1.1, -0.16, 0.86, 0.88, 0.84, tint * 0.94, sc, true);
      pushPart((k + 2) % 3, -1.08, -0.44, -0.66, -0.16, 2.4, 0.24, 0.8, 0.84, 0.88, tint * 0.91, sc, true);

      if (isOreRich) {
        const primaryR = baseRadii[k % 3] * 0.48;
        pushPart(-1, primaryR * 0.55, primaryR * 0.42, -primaryR * 0.28, 0.35, 0.8, -0.42, 0.92, 0.85, 0.9, 1.0, sc, false);
        pushPart(-1, -primaryR * 0.58, -primaryR * 0.34, primaryR * 0.52, -0.42, 1.9, 0.48, 1.05, 0.92, 1.0, 0.96, sc, false);
      }
    }

    return { deposits, colliders };
  }

  private rebuildInstancedDeposits(): void {
    const rockCounts = [0, 0, 0];
    let oreCount = 0;

    for (const chunk of this.chunks.values()) {
      for (const rec of chunk.deposits) {
        if (rec.variant === -1) {
          if (oreCount < MAX_ORE_INSTANCES) {
            this.oreInstanced.setMatrixAt(oreCount, rec.matrix);
            _color.setScalar(rec.tint);
            this.oreInstanced.setColorAt(oreCount, _color);
            oreCount++;
          }
        } else {
          const v = rec.variant;
          if (rockCounts[v] < MAX_ROCK_INSTANCES) {
            this.rockInstanced[v].setMatrixAt(rockCounts[v], rec.matrix);
            _color.setScalar(rec.tint);
            this.rockInstanced[v].setColorAt(rockCounts[v], _color);
            rockCounts[v]++;
          }
        }
      }
    }

    for (let v = 0; v < 3; v++) {
      this.rockInstanced[v].count = rockCounts[v];
      this.rockInstanced[v].instanceMatrix.needsUpdate = true;
      const ic = this.rockInstanced[v].instanceColor;
      if (ic) {
        ic.needsUpdate = true;
      }
    }
    this.oreInstanced.count = oreCount;
    this.oreInstanced.instanceMatrix.needsUpdate = true;
    const oreIc = this.oreInstanced.instanceColor;
    if (oreIc) {
      oreIc.needsUpdate = true;
    }
  }

  /**
   * Builds a 2m terrain-matching resolution river ribbon strictly inside carved river channels
   * (dist < halfWidth * 1.25), setting every vertex strictly to cross-sectionally flat downhill
   * waterY nudged by live simulated runoff stage.
   */
  private buildChunkRiverSurface(cx: number, cz: number): THREE.Mesh | null {
    const world = this.sim.world;
    const baseWx = cx * CHUNK_SIZE;
    const baseWz = cz * CHUNK_SIZE;

    // Fast macro reject: check 3x3 cells around chunk centre for any active river segment
    const mcx = Math.floor((baseWx + CHUNK_SIZE * 0.5) / CELL_SIZE);
    const mcz = Math.floor((baseWz + CHUNK_SIZE * 0.5) / CELL_SIZE);
    let hasNearbyRiver = false;
    for (let dz = -1; dz <= 1 && !hasNearbyRiver; dz++) {
      const z = mcz + dz;
      if (z < 0 || z >= GRID_SIZE) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const x = mcx + dx;
        if (x < 0 || x >= GRID_SIZE) continue;
        if (world.riverFlow[idx(x, z)] >= 0.28) {
          hasNearbyRiver = true;
          break;
        }
      }
    }
    if (!hasNearbyRiver) return null;

    // Sample exact channel on 33x33 (2m spacing) grid matching terrain vertices,
    // strictly excluding vertices inside inland lake basins or at/below sea level
    const samples: (RiverChannelSample | null)[] = new Array(VERT_COUNT);
    const lakeSamples: (LakeBasinSample | null)[] = new Array(VERT_COUNT);
    const macroHeights = new Float32Array(VERT_COUNT);
    const inChannel = new Uint8Array(VERT_COUNT);
    const deepInBasin = new Uint8Array(VERT_COUNT);
    let anyActive = false;

    for (let iz = 0; iz < VERTS_PER_SIDE; iz++) {
      const wz = baseWz + iz * VERTEX_SPACING;
      const vgz = clamp(wz / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
      for (let ix = 0; ix < VERTS_PER_SIDE; ix++) {
        const wx = baseWx + ix * VERTEX_SPACING;
        const vgx = clamp(wx / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        const vi = iz * VERTS_PER_SIDE + ix;
        const rc = sampleRiverChannel(world, wx, wz);
        const lb = sampleLakeBasin(world, wx, wz, 34.0);
        const macroH = bilerp(world.elevation, GRID_SIZE, vgx, vgz);
        samples[vi] = rc;
        lakeSamples[vi] = lb;
        macroHeights[vi] = macroH;

        const insideLake = lb !== null && lb.signedDist <= 0.0;
        const inSea = macroH <= 0.1 || !rc || rc.waterY <= 0.04;
        if ((lb !== null && lb.signedDist < -0.5) || macroH <= -0.4) {
          deepInBasin[vi] = 1;
        }
        if (rc && !insideLake && !inSea && rc.dist < rc.halfWidth * 1.2) {
          inChannel[vi] = 1;
          anyActive = true;
        }
      }
    }
    if (!anyActive) return null;

    // Emit strictly triangles outside lake footprints and sea level (zero floating sheets or dark wedges)
    const vertMap = new Int32Array(VERT_COUNT).fill(-1);
    const positions: number[] = [];
    const depths: number[] = [];
    const flowDirs: number[] = [];
    const rapids: number[] = [];
    const flowSpeeds: number[] = [];
    const junctionFades: number[] = [];
    const indices: number[] = [];

    const ensureVertex = (vi: number): number => {
      const existing = vertMap[vi];
      if (existing >= 0) return existing;

      const iz = Math.floor(vi / VERTS_PER_SIDE);
      const ix = vi - iz * VERTS_PER_SIDE;
      const wx = baseWx + ix * VERTEX_SPACING;
      const wz = baseWz + iz * VERTEX_SPACING;
      const rc = samples[vi];
      const lb = lakeSamples[vi];
      const macroH = macroHeights[vi];

      const vgx = clamp(wx / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
      const vgz = clamp(wz / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
      const liveRunoff = bilerp(this.sim.runoff, GRID_SIZE, vgx, vgz);
      const riverStageNudge = clamp((liveRunoff - 0.85) * 0.26, -0.3, 0.34);
      const lakeStageNudge = clamp((liveRunoff - 0.85) * 0.14, -0.14, 0.16);

      const terrainY = sampleTerrainHeight(world, this.edits, wx, wz);
      let waterY = rc
        ? Math.max(0.0, rc.waterY + riverStageNudge * smoothstep(0.0, 0.8, rc.waterY))
        : terrainY - 0.5;

      // Smoothly align elevation, ease ripple speed, and fade alpha to 0 over the final ~12m-14m
      // before entering a lake basin or ocean waterline
      let lakeFade = 1.0;
      let speedEase = 1.0;
      let rapidEase = 1.0;
      if (lb && lb.signedDist < 32.0) {
        const lakeSurfaceY = Math.max(0.2, lb.waterY + lakeStageNudge);
        const yAlignT = smoothstep(0.0, 22.0, Math.max(0, lb.signedDist));
        waterY = lerp(lakeSurfaceY, Math.min(waterY, lakeSurfaceY + 0.55 * yAlignT), yAlignT);
        if (lb.signedDist <= 3.0) {
          waterY = Math.min(waterY, lakeSurfaceY);
        }
        lakeFade = smoothstep(0.0, 13.5, lb.signedDist);
        speedEase *= 0.25 + 0.75 * smoothstep(0.0, 28.0, lb.signedDist);
        rapidEase *= smoothstep(6.0, 30.0, lb.signedDist);
      }

      const oceanFade = rc
        ? smoothstep(0.04, 1.35, rc.waterY) * smoothstep(0.15, 3.2, macroH)
        : 0.0;
      speedEase *= 0.32 + 0.68 * oceanFade;
      rapidEase *= oceanFade;

      const bankFade = rc
        ? 1.0 - smoothstep(rc.halfWidth * 0.94, rc.halfWidth * 1.16, rc.dist)
        : 0.0;
      const junctionFade = clamp(lakeFade * oceanFade * bankFade, 0.0, 1.0);

      const waterDepth = rc && rc.waterY > 0.04 && junctionFade > 0.001
        ? Math.max(0.0, waterY - terrainY)
        : 0.0;
      const rapid = rc ? smoothstep(0.035, 0.14, rc.gradient) * rapidEase : 0;
      const speed = rc
        ? clamp((0.28 + smoothstep(0.28, 1.8, rc.flow) * 0.24 + rapid * 0.44) * speedEase, 0.12, 0.96)
        : 0.2;

      const outIdx = positions.length / 3;
      vertMap[vi] = outIdx;
      positions.push(wx, waterY, wz);
      depths.push(waterDepth);
      flowDirs.push(rc ? rc.dirX : 1, rc ? rc.dirZ : 0);
      rapids.push(rapid);
      flowSpeeds.push(speed);
      junctionFades.push(junctionFade);
      return outIdx;
    };

    const emitTri = (v0: number, v1: number, v2: number): void => {
      if (!inChannel[v0] && !inChannel[v1] && !inChannel[v2]) return;
      if (deepInBasin[v0] || deepInBasin[v1] || deepInBasin[v2]) return;
      if (!samples[v0] || !samples[v1] || !samples[v2]) return;
      indices.push(ensureVertex(v0), ensureVertex(v1), ensureVertex(v2));
    };

    for (let iz = 0; iz < CHUNK_SEGMENTS; iz++) {
      for (let ix = 0; ix < CHUNK_SEGMENTS; ix++) {
        const a = iz * VERTS_PER_SIDE + ix;
        const b = a + 1;
        const c = a + VERTS_PER_SIDE;
        const d = c + 1;
        emitTri(a, c, b);
        emitTri(b, c, d);
      }
    }

    if (indices.length === 0) return null;

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('aWaterDepth', new THREE.Float32BufferAttribute(depths, 1));
    geo.setAttribute('aFlowDir', new THREE.Float32BufferAttribute(flowDirs, 2));
    geo.setAttribute('aRapid', new THREE.Float32BufferAttribute(rapids, 1));
    geo.setAttribute('aFlowSpeed', new THREE.Float32BufferAttribute(flowSpeeds, 1));
    geo.setAttribute('aJunctionFade', new THREE.Float32BufferAttribute(junctionFades, 1));
    geo.setIndex(indices);
    geo.computeBoundingSphere();

    const mesh = new THREE.Mesh(geo, this.riverMat);
    mesh.renderOrder = 2;
    return mesh;
  }

  /**
   * Builds a flat, calm 2m-resolution water surface strictly over natural inland lakes
   * intersecting this chunk, feathering seamlessly onto gravel beaches and cross-fading
   * cleanly into carved river mouths with zero overlap seams.
   */
  private buildChunkLakeSurface(cx: number, cz: number): THREE.Mesh | null {
    const world = this.sim.world;
    if (world.lakes.length === 0) return null;

    const baseWx = cx * CHUNK_SIZE;
    const baseWz = cz * CHUNK_SIZE;
    const chunkMidX = baseWx + CHUNK_SIZE * 0.5;
    const chunkMidZ = baseWz + CHUNK_SIZE * 0.5;

    // Fast chunk-level reject against all detected inland lakes
    let intersectsAnyLake = false;
    for (let i = 0; i < world.lakes.length; i++) {
      const lake = world.lakes[i];
      const maxReach = Math.max(lake.radiusX, lake.radiusZ) * 1.35 + CHUNK_SIZE * 0.72 + 22.0;
      if (Math.abs(chunkMidX - lake.x) <= maxReach && Math.abs(chunkMidZ - lake.z) <= maxReach) {
        intersectsAnyLake = true;
        break;
      }
    }
    if (!intersectsAnyLake) return null;

    const samples: (LakeBasinSample | null)[] = new Array(VERT_COUNT);
    const terrainYs = new Float32Array(VERT_COUNT);
    const inLake = new Uint8Array(VERT_COUNT);
    let anyActive = false;

    for (let iz = 0; iz < VERTS_PER_SIDE; iz++) {
      const wz = baseWz + iz * VERTEX_SPACING;
      for (let ix = 0; ix < VERTS_PER_SIDE; ix++) {
        const wx = baseWx + ix * VERTEX_SPACING;
        const vi = iz * VERTS_PER_SIDE + ix;
        const lb = sampleLakeBasin(world, wx, wz, 24.0);
        samples[vi] = lb;
        if (lb && lb.signedDist < 15.0) {
          const ty = sampleTerrainHeight(world, this.edits, wx, wz);
          terrainYs[vi] = ty;
          // Inside the lake basin (<3m) OR inside a flooded river mouth opening onto the lake (<14m & bed below waterline)
          if (lb.signedDist < 3.0 || ty < lb.waterY + 0.16) {
            inLake[vi] = 1;
            anyActive = true;
          }
        }
      }
    }
    if (!anyActive) return null;

    const vertMap = new Int32Array(VERT_COUNT).fill(-1);
    const positions: number[] = [];
    const depths: number[] = [];
    const flowDirs: number[] = [];
    const rapids: number[] = [];
    const flowSpeeds: number[] = [];
    const junctionFades: number[] = [];
    const indices: number[] = [];

    const ensureVertex = (vi: number): number => {
      const existing = vertMap[vi];
      if (existing >= 0) return existing;

      const iz = Math.floor(vi / VERTS_PER_SIDE);
      const ix = vi - iz * VERTS_PER_SIDE;
      const wx = baseWx + ix * VERTEX_SPACING;
      const wz = baseWz + iz * VERTEX_SPACING;
      const lb = samples[vi];

      const vgx = clamp(wx / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
      const vgz = clamp(wz / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
      const liveRunoff = bilerp(this.sim.runoff, GRID_SIZE, vgx, vgz);
      const stageNudge = clamp((liveRunoff - 0.85) * 0.14, -0.14, 0.16);

      const terrainY = inLake[vi] ? terrainYs[vi] : sampleTerrainHeight(world, this.edits, wx, wz);
      const waterY = lb ? Math.max(0.2, lb.waterY + stageNudge) : terrainY - 0.5;
      const waterDepth = lb ? Math.max(0.0, waterY - terrainY) : 0.0;
      // Full opacity across entire lake; smoothly fades out up carved river mouths (1.5m..13.5m)
      // to cross-fade cleanly with the incoming/outgoing river surface
      const mouthFade = lb ? 1.0 - smoothstep(1.5, 13.5, Math.max(0, lb.signedDist)) : 0.0;

      const outIdx = positions.length / 3;
      vertMap[vi] = outIdx;
      positions.push(wx, waterY, wz);
      depths.push(waterDepth);
      flowDirs.push(1, 0);
      rapids.push(0);
      flowSpeeds.push(0);
      junctionFades.push(mouthFade);
      return outIdx;
    };

    for (let iz = 0; iz < CHUNK_SEGMENTS; iz++) {
      for (let ix = 0; ix < CHUNK_SEGMENTS; ix++) {
        const a = iz * VERTS_PER_SIDE + ix;
        const b = a + 1;
        const c = a + VERTS_PER_SIDE;
        const d = c + 1;
        if (!inLake[a] && !inLake[b] && !inLake[c] && !inLake[d]) continue;
        if (!samples[a] || !samples[b] || !samples[c] || !samples[d]) continue;

        const ia = ensureVertex(a);
        const ib = ensureVertex(b);
        const ic = ensureVertex(c);
        const id = ensureVertex(d);
        indices.push(ia, ic, ib, ib, ic, id);
      }
    }

    if (indices.length === 0) return null;

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('aWaterDepth', new THREE.Float32BufferAttribute(depths, 1));
    geo.setAttribute('aFlowDir', new THREE.Float32BufferAttribute(flowDirs, 2));
    geo.setAttribute('aRapid', new THREE.Float32BufferAttribute(rapids, 1));
    geo.setAttribute('aFlowSpeed', new THREE.Float32BufferAttribute(flowSpeeds, 1));
    geo.setAttribute('aJunctionFade', new THREE.Float32BufferAttribute(junctionFades, 1));
    geo.setIndex(indices);
    geo.computeBoundingSphere();

    const mesh = new THREE.Mesh(geo, this.lakeMat);
    mesh.renderOrder = 2;
    return mesh;
  }

  private rebuildMeshList(): void {
    this.terrainMeshes.length = 0;
    for (const chunk of this.chunks.values()) {
      this.terrainMeshes.push(chunk.mesh);
    }
  }

  private disposeChunk(chunk: TerrainChunk): void {
    this.group.remove(chunk.mesh);
    chunk.geometry.dispose();
    if (chunk.riverMesh) {
      this.group.remove(chunk.riverMesh);
      chunk.riverMesh.geometry.dispose();
    }
    if (chunk.lakeMesh) {
      this.group.remove(chunk.lakeMesh);
      chunk.lakeMesh.geometry.dispose();
    }
  }

  public dispose(): void {
    for (const chunk of this.chunks.values()) {
      this.disposeChunk(chunk);
    }
    this.chunks.clear();
    this.terrainMeshes.length = 0;
    this.terrainMaterial.dispose();
    for (const im of this.rockInstanced) {
      this.group.remove(im);
      im.dispose();
    }
    this.group.remove(this.oreInstanced);
    this.oreInstanced.dispose();
    for (const g of this.rockGeos) g.dispose();
    this.oreShardGeo.dispose();
    this.rockMat.dispose();
    this.oreMat.dispose();
    this.group.remove(this.oceanInnerMesh);
    this.oceanInnerMesh.geometry.dispose();
    this.group.remove(this.oceanSkirtMesh);
    this.oceanSkirtMesh.geometry.dispose();
    this.oceanMat.dispose();
    this.riverMat.dispose();
    this.lakeMat.dispose();
    this.reticleLine.geometry.dispose();
    this.reticleMat.dispose();
    this.reticleInner.geometry.dispose();
    (this.reticleInner.material as THREE.Material).dispose();
    this.group.remove(this.dustPoints);
    this.dustPoints.geometry.dispose();
    this.dustMat.dispose();
  }
}
