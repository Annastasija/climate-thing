// Streams a 7x7 ring of angular low-poly 64m 3D terrain chunks around the ground camera.
// - WebGL2 sampler2DArray mipmapped 8-layer terrain splatting with anti-tiling noise rotation
//   and 20m-60m macro organic albedo/roughness variation
// - True carved 3D river channels with cross-sectionally flat downhill water, flow-aligned
//   ripples, true depth tinting, and rapid whitewater strictly on steep gradient drops
// - Valheim-style 3D rolling Gerstner ocean waves (96x96 inner wave grid + seamless horizon
//   skirt) with exact per-vertex ground elevation and dynamic animated washing swash foam
// - 4-draw-call InstancedMesh Valheim granite slabs (kept clear of active river centres)
//   with triplanar stone detail, solid collision spheres, and pooled sculpt dust bursts
// - 2-draw-call InstancedMesh Broadleaf Plantain (Plantago major) basal rosettes & stalks
//   driven by live FloraSim cover, phenological stage, snow burial, and wind sway
// - 1-draw-call InstancedMesh alpha-cutout 3D grass tufts (meadow, tundra, dune, steppe)
//   paired with a smooth noise-broken terrain turf carpet and strict plantain clearance.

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
  sampleCoastalSandFactor,
  sampleLakeBasin,
  sampleNaturalHeight,
  sampleRiverChannel,
  sampleTerrainHeight,
} from '../sim/worldQuery';
import { ProceduralTextureSet } from './ProceduralTextures';
import { PlantainFloraRenderer, PlantainSlot } from './PlantainFlora';
import { GrassTuftRenderer, GrassTuftSlot } from './GrassTufts';
import { CattailFloraRenderer, CattailSlot } from './CattailFlora';

const CHUNK_FULL_RADIUS = 3; // 7x7 = 49 full-detail 2m chunks (448m x 448m, +/-224m)
const CHUNK_MID_RADIUS = 7;  // 15x15 total span (960m x 960m, +/-480m) with 176 batched 8m mid-LOD chunks in 1 draw call
const VERTS_PER_SIDE = CHUNK_SEGMENTS + 1; // 33
const VERT_COUNT = VERTS_PER_SIDE * VERTS_PER_SIDE; // 1089
const MID_CHUNK_SEGMENTS = 8; // 8m spacing (exact 4x step of 2m full chunks -> watertight edge stitch)
const MID_VERTS_PER_SIDE = MID_CHUNK_SEGMENTS + 1; // 9
const MID_VERT_COUNT = MID_VERTS_PER_SIDE * MID_VERTS_PER_SIDE; // 81
const MID_STEP_VERTS = CHUNK_SEGMENTS / MID_CHUNK_SEGMENTS; // 4
const MAX_MID_CHUNKS =
  (CHUNK_MID_RADIUS * 2 + 1) * (CHUNK_MID_RADIUS * 2 + 1) -
  (CHUNK_FULL_RADIUS * 2 + 1) * (CHUNK_FULL_RADIUS * 2 + 1); // 176
const RETICLE_SEGMENTS = 36;
const MAX_ROCK_INSTANCES = 1800;
const MAX_ORE_INSTANCES = 900;
const DUST_POOL_SIZE = 96;

// High-resolution inner ocean wave grid (448m / 112 = 4.0m vertex spacing) + 3.7km circular outer horizon skirt
const OCEAN_INNER_SIZE = 448;
const OCEAN_INNER_RADIUS = OCEAN_INNER_SIZE * 0.5; // 224m
const OCEAN_INNER_SEGS = 112;
const OCEAN_SKIRT_RINGS = [OCEAN_INNER_RADIUS, 420, 760, 1340, 2280, 3700];
const OCEAN_SNAP_STEP = 16; // exact 4x multiple of 4m vertex spacing

// Single-draw-call distant circular horizon LOD skirt tucked cleanly beneath the 15x15 (+/-480m) chunk rim out to 3.65km
const HORIZON_SEGS_PER_SIDE = 64;
const HORIZON_RING_RADII = [466, 536, 630, 755, 910, 1110, 1350, 1650, 2010, 2440, 2940, 3650];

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
  plantainSlots: PlantainSlot[];
  tuftSlots: GrassTuftSlot[];
  cattailSlots: CattailSlot[];
  riverMesh: THREE.Mesh | null;
  lakeMesh: THREE.Mesh | null;
  stitchMask: number;
  hasCoastalDune: boolean;
  duneSyncVersion: number;
}

interface MidWaterData {
  positions: number[];
  depths: number[];
  flowDirs: number[];
  rapids: number[];
  flowSpeeds: number[];
  junctionFades: number[];
  indices: number[];
}

interface MidChunkData {
  cx: number;
  cz: number;
  key: string;
  pos: Float32Array;
  norm: Float32Array;
  uv: Float32Array;
  col: Float32Array;
  w0: Float32Array;
  w1: Float32Array;
  shoreWet: Float32Array;
  beachSand: Float32Array;
  turf: Float32Array;
  turfVit: Float32Array;
  scar: Float32Array;
  lakeWater: MidWaterData | null;
  riverWater: MidWaterData | null;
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
 * Builds a seamless multi-ring square perimeter skirt from ringRadii[0] out to ringRadii[last]
 * whose inner ring matches the exact vertex spacing of the 96x96 inner wave grid
 * so zero cracks appear at the wave-grid boundary while accurately tracking coastlines out to 3.6km.
 */
function createOceanSkirtGeometry(
  ringRadii: number[],
  segs: number
): THREE.BufferGeometry {
  const ringCount = ringRadii.length;
  const ringVerts = segs * 4;
  const totalVerts = ringCount * ringVerts;
  const positions = new Float32Array(totalVerts * 3);
  const groundYs = new Float32Array(totalVerts);
  const indices: number[] = [];

  for (let r = 0; r < ringCount; r++) {
    const rad = ringRadii[r];
    // Morph smoothly from square inner seam (r=0) to circular horizon (r>=2) so zero box corners appear
    const roundness = smoothstep(0, 2, r);
    for (let s = 0; s < ringVerts; s++) {
      const side = Math.floor(s / segs);
      const t = (s - side * segs) / segs;
      let sx = 0;
      let sz = 0;
      if (side === 0) {
        sx = lerp(-rad, rad, t);
        sz = -rad;
      } else if (side === 1) {
        sx = rad;
        sz = lerp(-rad, rad, t);
      } else if (side === 2) {
        sx = lerp(rad, -rad, t);
        sz = rad;
      } else {
        sx = -rad;
        sz = lerp(rad, -rad, t);
      }
      const len = Math.hypot(sx, sz) || 1;
      const x = lerp(sx, (sx / len) * rad, roundness);
      const z = lerp(sz, (sz / len) * rad, roundness);
      const vi = r * ringVerts + s;
      positions[vi * 3] = x;
      positions[vi * 3 + 1] = 0;
      positions[vi * 3 + 2] = z;
      groundYs[vi] = -24.0;
    }
  }

  for (let r = 0; r < ringCount - 1; r++) {
    const base = r * ringVerts;
    const next = (r + 1) * ringVerts;
    for (let s = 0; s < ringVerts; s++) {
      const sNext = (s + 1) % ringVerts;
      const a = base + s;
      const b = base + sNext;
      const c = next + s;
      const d = next + sNext;
      indices.push(a, b, c, b, d, c);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('aGroundY', new THREE.BufferAttribute(groundYs, 1));
  geo.setIndex(indices);
  return geo;
}

/**
 * Builds a single-draw-call concentric horizon LOD terrain skirt (272m -> 3.36km)
 * surrounding the 9x9 high-detail terrain ring so distant mountain ranges, valleys,
 * snow-capped peaks, and coastlines silhouette cleanly on the horizon.
 */
function createHorizonTerrainGeometry(
  ringRadii: number[],
  segsPerSide: number
): { geometry: THREE.BufferGeometry; localXZ: Float32Array; ringIndices: Uint8Array } {
  const ringCount = ringRadii.length;
  const ringVerts = segsPerSide * 4;
  const totalVerts = ringCount * ringVerts;
  const positions = new Float32Array(totalVerts * 3);
  const colors = new Float32Array(totalVerts * 3);
  const localXZ = new Float32Array(totalVerts * 2);
  const ringIndices = new Uint8Array(totalVerts);
  const indices: number[] = [];

  for (let r = 0; r < ringCount; r++) {
    const rad = ringRadii[r];
    // Square on ring 0 (hugs 9x9 chunk rim), smoothly morphing into a clean circular skyline by ring 4
    const roundness = smoothstep(0, 4, r);
    for (let s = 0; s < ringVerts; s++) {
      const side = Math.floor(s / segsPerSide);
      const t = (s - side * segsPerSide) / segsPerSide;
      let sx = 0;
      let sz = 0;
      if (side === 0) {
        sx = lerp(-rad, rad, t);
        sz = -rad;
      } else if (side === 1) {
        sx = rad;
        sz = lerp(-rad, rad, t);
      } else if (side === 2) {
        sx = lerp(rad, -rad, t);
        sz = rad;
      } else {
        sx = -rad;
        sz = lerp(rad, -rad, t);
      }
      const len = Math.hypot(sx, sz) || 1;
      const x = lerp(sx, (sx / len) * rad, roundness);
      const z = lerp(sz, (sz / len) * rad, roundness);
      const vi = r * ringVerts + s;
      positions[vi * 3] = x;
      positions[vi * 3 + 1] = -20;
      positions[vi * 3 + 2] = z;
      localXZ[vi * 2] = x;
      localXZ[vi * 2 + 1] = z;
      ringIndices[vi] = r;
    }
  }

  for (let r = 0; r < ringCount - 1; r++) {
    const base = r * ringVerts;
    const next = (r + 1) * ringVerts;
    for (let s = 0; s < ringVerts; s++) {
      const sNext = (s + 1) % ringVerts;
      const a = base + s;
      const b = base + sNext;
      const c = next + s;
      const d = next + sNext;
      indices.push(a, b, c, b, d, c);
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.setIndex(indices);
  return { geometry, localXZ, ringIndices };
}

// =========================================================================
// 1. VALHEIM-STYLE 3D ROLLING GERSTNER OCEAN SHADERS
// =========================================================================
const OCEAN_VERTEX_SHADER = /* glsl */ `
  #include <common>
  #include <fog_pars_vertex>

  attribute float aGroundY;

  uniform float uRippleTime;
  uniform vec2 uWavePhase;
  uniform vec2 uWindVec;
  uniform float uStorminess;
  uniform vec2 uOceanCenter;
  uniform float uInnerRadius;

  varying vec3 vWorldPos;
  varying vec2 vWorldXZ;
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
    // Phase uses strictly fixed world-space wave directions + steady scalar uRippleTime
    // + incrementally accumulated wind-advected uWavePhase (zero uTime*wind or rotating dot(dir, 10km) jumps)
    float f = k * (dot(dir, xz) - c * uRippleTime - dot(dir, uWavePhase));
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
    // True world-space XZ (independent of camera-following ocean grid snap or local UVs)
    vec2 xz = worldPos.xz;
    vWorldXZ = xz;

    // Smooth radial fade tapers 3D Gerstner swells seamlessly to y=0.0 well inside the square inner perimeter
    float radialDist = length(xz - uOceanCenter);
    float radialWaveFade = 1.0 - smoothstep(uInnerRadius * 0.58, uInnerRadius * 0.94, radialDist);

    // Smoothly lerped wind vector modulates only wave amplitude/energy (never phase or direction rotation)
    float windSpd = length(uWindVec);
    vec2 wDir = windSpd > 0.12 ? uWindVec / windSpd : vec2(0.92, 0.39);
    float energy = clamp(0.26 + windSpd * 0.055 + uStorminess * 0.68, 0.26, 1.55);

    // Full swells in deep water; gentle surging swash crests running up sloping beaches
    float deepMask = smoothstep(-0.25, 3.6, -aGroundY);
    float swashRunup = smoothstep(-1.15, 0.55, -aGroundY) * (1.0 - deepMask) * 0.36;
    float ampMask = (deepMask + swashRunup) * radialWaveFade;
    float horizMask = deepMask * 0.85 * radialWaveFade;

    vec3 disp = vec3(0.0);
    vec3 tanX = vec3(1.0, 0.0, 0.0);
    vec3 tanZ = vec3(0.0, 0.0, 1.0);

    if (radialWaveFade > 0.001) {
      // 4 fixed world-space directional swell axes anchored strictly to continuous worldPos.xz
      const vec2 d1 = vec2(0.9207, 0.3902);
      const vec2 d2 = vec2(0.6815, -0.7318);
      const vec2 d3 = vec2(0.8412, 0.5407);
      const vec2 d4 = vec2(0.3193, 0.9477);

      float a1 = 0.74 + 0.26 * max(0.0, dot(d1, wDir));
      float a2 = 0.74 + 0.26 * max(0.0, dot(d2, wDir));
      float a3 = 0.74 + 0.26 * max(0.0, dot(d3, wDir));
      float a4 = 0.74 + 0.26 * max(0.0, dot(d4, wDir));

      addGerstner(xz, d1, 38.0, 0.48 * a1 * energy * ampMask, 0.42, 0.86, horizMask, disp, tanX, tanZ);
      addGerstner(xz, d2, 23.0, 0.28 * a2 * energy * ampMask, 0.38, 0.96, horizMask, disp, tanX, tanZ);
      addGerstner(xz, d3, 13.5, 0.16 * a3 * energy * ampMask, 0.34, 1.05, horizMask, disp, tanX, tanZ);
      addGerstner(xz, d4, 7.8,  0.08 * a4 * energy * deepMask * radialWaveFade, 0.28, 1.12, horizMask, disp, tanX, tanZ);
    }

    worldPos.xyz += disp;

    vWorldPos = worldPos.xyz;
    vWaveNormal = normalize(cross(tanZ, tanX));
    vGroundY = aGroundY;
    vWaterDepth = worldPos.y - aGroundY;
    vWaveCrest = clamp(disp.y / max(0.25, energy * 0.85), -1.0, 1.2) * radialWaveFade;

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
  uniform float uRippleTime;
  uniform float uStorminess;
  uniform vec3 uSunDir;
  uniform vec3 uSunColor;
  uniform vec3 uSkyZenith;
  uniform vec3 uSkyHorizon;
  uniform float uSunVis;
  uniform float uGoldenFactor;
  uniform float uDayFactor;

  varying vec3 vWorldPos;
  varying vec2 vWorldXZ;
  varying vec3 vWaveNormal;
  varying float vGroundY;
  varying float vWaterDepth;
  varying float vWaveCrest;

  void main() {
    // Physical moving waterline: dry beach above the wave crest is cleanly discarded
    if (vGroundY > 1.85 || vWaterDepth <= 0.002) discard;

    // Continuous true world-space multi-directional micro-ripples (never local UVs or camera-relative coords)
    vec2 uvA = vWorldXZ * 0.056 - uRippleOffsetA;
    vec2 uvB = vWorldXZ * 0.094 * vec2(0.84, -0.91) - uRippleOffsetB;
    vec2 uvC = vWorldXZ * 0.029 * vec2(-0.62, 0.78) + uRippleOffsetA * 0.42;

    vec4 sA = texture2D(uRippleMap, uvA);
    vec4 sB = texture2D(uRippleMap, uvB);
    vec4 sC = texture2D(uRippleMap, uvC);

    vec3 nA = sA.rgb * 2.0 - 1.0;
    vec3 nB = sB.rgb * 2.0 - 1.0;
    vec3 nC = sC.rgb * 2.0 - 1.0;

    float chop = 0.34 + uStorminess * 0.56;
    vec2 tilt = (nA.xy * 0.45 + nB.xy * 0.35 + nC.xy * 0.20) * 0.46 * chop;
    vec3 baseN = normalize(vWaveNormal);
    vec3 N = normalize(vec3(baseN.x + tilt.x, max(0.25, baseN.y), baseN.z + tilt.y));
    float crestNoise = sA.a * 0.45 + sB.a * 0.35 + sC.a * 0.20;

    // Smooth Beer-Lambert exponential depth absorption for glassier shoreline clarity
    float depth = max(0.0, vWaterDepth);
    float depthT = 1.0 - exp(-depth * 0.26);

    vec3 shallowCol = vec3(0.14, 0.35, 0.39);
    vec3 deepCol = vec3(0.028, 0.095, 0.165);
    vec3 waterBase = mix(shallowCol, deepCol, depthT);

    // Subtle emerald-teal subsurface glow through translucent storm wave crests
    float sss = clamp(vWaveCrest, 0.0, 1.0) * (0.18 + 0.32 * uDayFactor) * depthT;
    waterBase += vec3(0.03, 0.15, 0.15) * sss;

    float lightFloor = mix(0.24, 1.0, uDayFactor);
    waterBase *= mix(vec3(0.56, 0.66, 0.78), vec3(1.0), uDayFactor);

    vec3 V = normalize(cameraPosition - vWorldPos);
    vec3 L = normalize(uSunDir);
    vec3 H = normalize(L + V);
    vec3 R = reflect(-V, N);

    float ndotl = max(dot(N, L), 0.0);
    float ndotv = max(dot(N, V), 0.0);

    // Physical Schlick Fresnel (water F0 = 0.025): steep down reveals submerged seabed,
    // low grazing angles mirror live sky gradient & warm golden-hour horizon
    float fresnel = 0.025 + 0.975 * pow(1.0 - ndotv, 5.0);
    float reflElev = pow(clamp(max(R.y, 0.0), 0.0, 1.0), 0.56);
    vec3 reflSky = mix(uSkyHorizon, uSkyZenith, reflElev);
    float sunAzAlign = pow(
      max(dot(normalize(vec3(R.x, 0.0, R.z) + vec3(0.0001)), normalize(vec3(L.x, 0.0, L.z) + vec3(0.0001))), 0.0),
      3.5
    );
    vec3 horizonGlareCol = mix(uSunColor, vec3(1.0, 0.58, 0.28), uGoldenFactor * 0.80);
    reflSky += horizonGlareCol * sunAzAlign * (1.0 - reflElev) * (0.16 + 0.44 * uGoldenFactor) * (0.30 + 0.70 * uSunVis);

    // Shimmering wind-broken sun specular glitter path (dimmed cleanly when overcast)
    float ndoth = max(dot(N, H), 0.0);
    float broadSheen = pow(ndoth, mix(78.0, 34.0, uStorminess)) * 0.55;
    float facetSparkle = pow(ndoth, mix(420.0, 180.0, uStorminess)) * (0.45 + 1.35 * smoothstep(0.42, 0.82, crestNoise));
    float glitterMask = uSunVis * mix(1.0, 0.24, uStorminess) * mix(0.25, 1.15, uDayFactor);
    vec3 sunGlitter = mix(uSunColor, vec3(1.0, 0.82, 0.52), uGoldenFactor * 0.65) * (broadSheen + facetSparkle * 1.45) * glitterMask;

    vec3 col = waterBase * (0.58 + 0.42 * ndotl) * lightFloor;
    col = mix(col, reflSky, clamp(fresnel * 0.90, 0.0, 0.88));
    col += sunGlitter;

    // Dynamic animated washing swash foam: narrow lacy surf rings trailing the moving waterline
    float beachFade = smoothstep(0.0, 0.28, depth);
    float laceNoise = sA.a * 0.55 + sB.a * 0.45;
    float edgeLip = smoothstep(0.01, 0.09, depth) * (1.0 - smoothstep(0.12, 0.34, depth));
    float swashRing = smoothstep(0.06, 0.24, depth) * (1.0 - smoothstep(0.34, 0.74, depth));
    float surfWave = sin(depth * 7.5 - uRippleTime * 2.4 + sC.a * 5.0) * 0.5 + 0.5;
    float swashFoam = smoothstep(
      0.48,
      0.74,
      edgeLip * (0.52 + laceNoise * 0.82) + swashRing * (0.36 + laceNoise * 0.56 + surfWave * 0.32)
    ) * 0.80;

    // Offshore whitecaps strictly on steep upper wave crests in wind/storms
    float whitecap =
      smoothstep(0.36, 0.92, vWaveCrest) *
      smoothstep(0.56 - uStorminess * 0.14, 0.84 - uStorminess * 0.08, crestNoise) *
      (0.24 + uStorminess * 0.76) *
      smoothstep(1.0, 3.5, depth);

    float foamMask = clamp(max(swashFoam, whitecap * 0.74), 0.0, 0.84);
    vec3 foamCol = mix(vec3(0.54, 0.62, 0.70), vec3(0.92, 0.95, 0.98), uDayFactor);
    col = mix(col, foamCol, foamMask);

    float alpha = beachFade * clamp(mix(0.36, 0.96, depthT) + fresnel * 0.32 + foamMask * 0.22, 0.0, 0.98);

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
  uniform vec3 uSkyZenith;
  uniform vec3 uSkyHorizon;
  uniform float uSunVis;
  uniform float uGoldenFactor;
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

  vec3 sampleWaterSkyReflection(vec3 R, vec3 L) {
    float reflElev = pow(clamp(max(R.y, 0.0), 0.0, 1.0), 0.56);
    vec3 reflSky = mix(uSkyHorizon, uSkyZenith, reflElev);
    float sunAzAlign = pow(
      max(dot(normalize(vec3(R.x, 0.0, R.z) + vec3(0.0001)), normalize(vec3(L.x, 0.0, L.z) + vec3(0.0001))), 0.0),
      3.5
    );
    vec3 horizonGlareCol = mix(uSunColor, vec3(1.0, 0.58, 0.28), uGoldenFactor * 0.80);
    reflSky += horizonGlareCol * sunAzAlign * (1.0 - reflElev) * (0.16 + 0.44 * uGoldenFactor) * (0.30 + 0.70 * uSunVis);
    return reflSky;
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
    float glitterMask = uSunVis * mix(1.0, 0.22, uStorminess) * mix(0.25, 1.15, uDayFactor);
    vec3 glitterCol = mix(uSunColor, vec3(1.0, 0.82, 0.52), uGoldenFactor * 0.65);

    if (uIsLake > 0.5) {
      // Calm, glassy wind-kissed inland lake surface with crisp Schlick Fresnel & sun glitter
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

      float chop = 0.10 + uStorminess * 0.16;
      vec2 tilt = (nA.xy * 0.56 + nB.xy * 0.44) * chop;
      vec3 N = normalize(vec3(tilt.x, 1.0, tilt.y));
      float crest = sA.a * 0.55 + sB.a * 0.45;

      // Beer-Lambert depth absorption reveals submerged lake pebbles near shore cleanly
      float depthT = 1.0 - exp(-depth * 0.88);
      vec3 shallowCol = vec3(0.11, 0.22, 0.23);
      vec3 deepCol = vec3(0.022, 0.082, 0.140);
      vec3 waterBase = mix(shallowCol, deepCol, depthT) * dayTint;

      float ndotl = max(dot(N, L), 0.0);
      float ndotv = max(dot(N, V), 0.0);
      float ndoth = max(dot(N, H), 0.0);
      float fresnel = 0.025 + 0.975 * pow(1.0 - ndotv, 5.0);
      vec3 reflSky = sampleWaterSkyReflection(reflect(-V, N), L);

      // Strong crisp sun-glitter reflection path across calm lake ripples
      float broadSheen = pow(ndoth, mix(110.0, 48.0, uStorminess)) * 0.48;
      float sparkle = pow(ndoth, mix(540.0, 220.0, uStorminess)) * (0.55 + 1.45 * smoothstep(0.38, 0.78, crest));

      vec3 col = waterBase * (0.64 + 0.36 * ndotl) * lightFloor;
      col = mix(col, reflSky, clamp(fresnel * 0.94, 0.0, 0.92));
      col += glitterCol * (broadSheen + sparkle * 1.55) * glitterMask;

      // Delicate broken lapping sheen right at the gravel waterline
      float edgeLip = smoothstep(0.015, 0.06, depth) * (1.0 - smoothstep(0.08, 0.22, depth));
      float edgeSheen = edgeLip * smoothstep(0.46, 0.78, crest) * 0.20;
      vec3 sheenCol = mix(vec3(0.56, 0.64, 0.72), vec3(0.88, 0.92, 0.96), uDayFactor);
      col = mix(col, sheenCol, edgeSheen);

      float edgeFade = smoothstep(0.0, 0.38, depth);
      float alpha = edgeFade * clamp(mix(0.16, 0.88, depthT) + fresnel * 0.36 + edgeSheen * 0.12, 0.0, 0.92) * vJunctionFade;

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
    vec4 sA = sampleRiverFlowLayer(vWorldPos.xz, fDir, fPerp, 0.46, 0.082, flowSpeed * 0.65);
    vec4 sB = sampleRiverFlowLayer(vWorldPos.xz + vec2(7.3, -4.1), fDir, fPerp, 0.68, 0.118, flowSpeed * 0.96);

    vec3 nA = sA.rgb * 2.0 - 1.0;
    vec3 nB = sB.rgb * 2.0 - 1.0;
    float chop = 0.22 + vRapid * 0.22 + uStorminess * 0.10;
    vec2 localTilt = (nA.xy * 0.58 + nB.xy * 0.42) * chop;
    vec2 worldTilt = fPerp * (localTilt.x * 1.15) + fDir * (localTilt.y * 0.45);
    vec3 N = normalize(vec3(worldTilt.x, 1.0, worldTilt.y));
    float crest = sA.a * 0.56 + sB.a * 0.44;

    float depthT = 1.0 - exp(-depth * 0.98);
    vec3 shallowCol = vec3(0.10, 0.205, 0.22);
    vec3 deepCol = vec3(0.024, 0.092, 0.148);
    vec3 waterBase = mix(shallowCol, deepCol, depthT) * dayTint;

    float ndotl = max(dot(N, L), 0.0);
    float ndotv = max(dot(N, V), 0.0);
    float ndoth = max(dot(N, H), 0.0);
    float fresnel = 0.025 + 0.975 * pow(1.0 - ndotv, 5.0);
    vec3 reflSky = sampleWaterSkyReflection(reflect(-V, N), L);

    float broadSheen = pow(ndoth, mix(88.0, 46.0, vRapid)) * 0.46;
    float sparkle = pow(ndoth, mix(380.0, 180.0, vRapid)) * (0.45 + 1.25 * smoothstep(0.42, 0.80, crest));

    vec3 col = waterBase * (0.62 + 0.38 * ndotl) * lightFloor;
    col = mix(col, reflSky, clamp(fresnel * 0.86, 0.0, 0.84));
    col += glitterCol * (broadSheen + sparkle * 1.25) * glitterMask;

    // Wispy, organic lengthwise downstream foam ribbons strictly on steep rapids (zero zebra stripes)
    float rapidMask = smoothstep(0.20, 0.60, vRapid);
    float streakFoam = 0.0;
    if (rapidMask > 0.01) {
      vec4 fLayer = sampleRiverFlowLayer(vWorldPos.xz + vec2(-3.7, 5.9), fDir, fPerp, 0.58, 0.072, flowSpeed * 1.18);
      float ribbon = fLayer.a * 0.62 + crest * 0.38;
      streakFoam = rapidMask * smoothstep(0.56, 0.82, ribbon) * smoothstep(0.16, 0.58, depth) * 0.44;
    }

    // Very fine broken sunlit lapping shimmer along shallow pebble banks
    float bankLip = smoothstep(0.015, 0.055, depth) * (1.0 - smoothstep(0.075, 0.17, depth));
    float bankShimmer = bankLip * smoothstep(0.50, 0.82, crest) * 0.22;

    float foamMask = clamp(max(streakFoam, bankShimmer), 0.0, 0.48);
    vec3 foamCol = mix(vec3(0.56, 0.64, 0.72), vec3(0.90, 0.94, 0.97), uDayFactor);
    col = mix(col, foamCol, foamMask);

    // Glassy feathered bank alpha letting submerged river cobbles read clearly through shallows
    float edgeFade = smoothstep(0.0, 0.35, depth);
    float alpha = edgeFade * clamp(mix(0.20, 0.87, depthT) + fresnel * 0.30 + foamMask * 0.24, 0.0, 0.92) * vJunctionFade;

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
  private readonly midChunks = new Map<string, MidChunkData>();
  private readonly midTerrainMaterial: THREE.MeshStandardMaterial;
  private readonly midLodMesh: THREE.Mesh;
  private readonly midLakeMesh: THREE.Mesh;
  private readonly midRiverMesh: THREE.Mesh;
  private lastCenterCx = Number.NaN;
  private lastCenterCz = Number.NaN;
  private climateRefreshCursor = 0;
  private midClimateCursor = 0;

  // InstancedMesh pools for buried boulder & ore deposits (4 draw calls total)
  private readonly rockGeos: THREE.BufferGeometry[];
  private readonly oreShardGeo: THREE.BufferGeometry;
  private readonly rockMat: THREE.MeshStandardMaterial;
  private readonly oreMat: THREE.MeshStandardMaterial;
  private readonly rockInstanced: THREE.InstancedMesh[];
  private readonly oreInstanced: THREE.InstancedMesh;

  // InstancedMesh Broadleaf Plantain (2 draw calls), 3D grass tufts (1 draw call), & emergent cattails (1 draw call)
  private readonly plantainFlora: PlantainFloraRenderer;
  private readonly grassTufts: GrassTuftRenderer;
  private readonly cattailFlora: CattailFloraRenderer;
  private lastFloraVersion = -1;
  private lastTuftCamX = Number.NaN;
  private lastTuftCamZ = Number.NaN;

  // Single-draw-call distant circular horizon LOD skirt (466m -> 3.65km) with procedural rocky mottling
  private readonly horizonMesh: THREE.Mesh;
  private readonly horizonMat: THREE.MeshStandardMaterial;
  private readonly horizonLocalXZ: Float32Array;
  private readonly horizonRingIndices: Uint8Array;
  private lastHorizonCenterX = Number.NaN;
  private lastHorizonCenterZ = Number.NaN;
  private horizonRefreshCounter = 0;

  // 3D rolling Gerstner ocean (inner high-res wave grid + 3.7km circular horizon skirt), rivers, and calm lakes
  private readonly oceanInnerMesh: THREE.Mesh;
  private readonly oceanSkirtMesh: THREE.Mesh;
  private readonly oceanMat: THREE.ShaderMaterial;
  private readonly riverMat: THREE.ShaderMaterial;
  private readonly lakeMat: THREE.ShaderMaterial;
  private lastOceanSnapX = Number.NaN;
  private lastOceanSnapZ = Number.NaN;
  private oceanGroundDirty = true;
  private waterElapsed = 0;
  private oceanRippleTime = 0;
  private oceanWavePhaseX = 0;
  private oceanWavePhaseZ = 0;
  private smoothOceanWindX = 5.0;
  private smoothOceanWindZ = 1.2;
  private smoothOceanStorminess = 0;
  private oceanWindInitialized = false;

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
  private readonly terrainTimeUniform = { value: 0.0 };
  private readonly terrainWindUniform = { value: new THREE.Vector3(0.92, 0.39, 5.0) };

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

    // Terrain material sampling WebGL2 mipmapped 9-layer DataArrayTexture (with warm coastal beach sand)
    const createSplattedTerrainMat = (flatShading: boolean): THREE.MeshStandardMaterial => {
      const mat = new THREE.MeshStandardMaterial({
        color: 0xffffff,
        bumpMap: textures.terrainBump,
        bumpScale: flatShading ? 0.11 : 0.14,
        roughnessMap: textures.terrainRoughness,
        roughness: 0.92,
        metalness: 0.02,
        vertexColors: true,
        flatShading,
      });
      return mat;
    };

    this.terrainMaterial = createSplattedTerrainMat(false);
    this.midTerrainMaterial = createSplattedTerrainMat(false);

    const wetnessRef = this.wetnessUniform;
    const terrainTimeRef = this.terrainTimeUniform;
    const terrainWindRef = this.terrainWindUniform;
    const atlasTex = textures.terrainAtlas;
    const applyTerrainShader = (mat: THREE.MeshStandardMaterial, cacheKey: string) => {
      mat.onBeforeCompile = (shader) => {
        shader.uniforms.uWetness = wetnessRef;
        shader.uniforms.uTerrainTime = terrainTimeRef;
        shader.uniforms.uTerrainWind = terrainWindRef;
        shader.uniforms.uTerrainAtlas = { value: atlasTex };
      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          attribute vec4 aW0;
          attribute vec4 aW1;
          attribute float aShoreWet;
          attribute float aBeachSand;
          attribute vec4 aTurf;
          attribute float aTurfVitality;
          attribute float aScar;
          varying vec4 vW0;
          varying vec4 vW1;
          varying float vShoreWet;
          varying float vBeachSand;
          varying vec4 vTurf;
          varying float vTurfVit;
          varying float vScar;
          varying vec2 vWorldXZ;
          varying vec2 vWorldMeters;`
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          vW0 = aW0;
          vW1 = aW1;
          vShoreWet = aShoreWet;
          vBeachSand = aBeachSand;
          vTurf = aTurf;
          vTurfVit = aTurfVitality;
          vScar = aScar;
          vWorldXZ = uv;
          vWorldMeters = position.xz;`
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform highp sampler2DArray uTerrainAtlas;
          uniform float uWetness;
          uniform float uTerrainTime;
          uniform vec3 uTerrainWind;
          varying vec4 vW0;
          varying vec4 vW1;
          varying float vShoreWet;
          varying float vBeachSand;
          varying vec4 vTurf;
          varying float vTurfVit;
          varying float vScar;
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

          // Sub-metre organic feathering on pebble cobbles, coastal sand, and dirt/biome splat edges
          float shoreBreak = epochNoise2(vWorldMeters * 0.20) * 0.62 + epochNoise2(vWorldMeters * 0.52 + vec2(9.4, -5.2)) * 0.38;
          float dirtBreak = epochNoise2(vWorldMeters * 0.14 + vec2(7.3, -4.1)) * 0.58 + epochNoise2(vWorldMeters * 0.44 - vec2(11.2, 19.6)) * 0.42;

          float wMossF = max(0.0, vW0.x + (dirtBreak - 0.5) * 0.22 * smoothstep(0.02, 0.35, vW0.x) * (1.0 - smoothstep(0.70, 1.0, vW0.x)));
          float wLoamF = max(0.0, vW0.y + (0.5 - dirtBreak) * 0.22 * smoothstep(0.02, 0.35, vW0.y) * (1.0 - smoothstep(0.70, 1.0, vW0.y)));
          float wGranF = vW0.z;
          float wStepF = max(0.0, vW0.w + (dirtBreak - 0.5) * 0.20 * smoothstep(0.02, 0.35, vW0.w) * (1.0 - smoothstep(0.70, 1.0, vW0.w)));

          float pebbW = vW1.y;
          if (pebbW > 0.01 && pebbW < 2.6) {
            float edgeZone = smoothstep(0.01, 0.55, pebbW) * (1.0 - smoothstep(1.35, 2.6, pebbW));
            pebbW = max(0.0, pebbW + (shoreBreak - 0.5) * 1.15 * edgeZone);
          }
          float sandW = vBeachSand;
          if (sandW > 0.01 && sandW < 3.4) {
            float sEdgeZone = smoothstep(0.01, 0.65, sandW) * (1.0 - smoothstep(1.6, 3.4, sandW));
            sandW = max(0.0, sandW + (shoreBreak - 0.5) * 1.10 * sEdgeZone);
          }

          // Noise-broken organic edge-inward healing for sculpted dirt scars
          float scarNoise = epochNoise2(vWorldMeters * 0.34 + vec2(6.2, -14.7)) * 0.56
            + epochNoise2(vWorldMeters * 0.92 - vec2(19.4, 8.3)) * 0.44;
          float activeScar = vScar > 0.005
            ? smoothstep(0.08, 0.56, vScar + (scarNoise - 0.5) * 0.54 * smoothstep(0.02, 0.28, vScar))
            : 0.0;
          float subW = vW1.z + activeScar * 4.4;

          vec3 cSum = vec3(0.0);
          float wSum = 0.0001;
          if (wMossF > 0.01) { cSum += sampleAntiTile(0.0, vWorldXZ, vWorldMeters, macroLarge) * wMossF; wSum += wMossF; }
          if (wLoamF > 0.01) { cSum += sampleAntiTile(1.0, vWorldXZ, vWorldMeters, macroLarge) * wLoamF; wSum += wLoamF; }
          if (wGranF > 0.01) { cSum += sampleAntiTile(2.0, vWorldXZ, vWorldMeters, macroLarge) * wGranF; wSum += wGranF; }
          if (wStepF > 0.01) { cSum += sampleAntiTile(3.0, vWorldXZ, vWorldMeters, macroLarge) * wStepF; wSum += wStepF; }
          if (vW1.x > 0.01) { cSum += sampleAntiTile(4.0, vWorldXZ, vWorldMeters, macroLarge) * vW1.x; wSum += vW1.x; }
          if (pebbW > 0.01) { cSum += sampleAntiTile(5.0, vWorldXZ * 1.18, vWorldMeters, macroLarge) * pebbW; wSum += pebbW; }
          if (subW > 0.01) { cSum += sampleAntiTile(6.0, vWorldXZ, vWorldMeters, macroLarge) * subW; wSum += subW; }
          if (vW1.w > 0.01) { cSum += sampleAntiTile(7.0, vWorldXZ, vWorldMeters, macroLarge) * vW1.w; wSum += vW1.w; }
          if (sandW > 0.01) { cSum += sampleAntiTile(8.0, vWorldXZ * 1.12, vWorldMeters, macroLarge) * sandW; wSum += sandW; }

          vec3 albedo = cSum / wSum;
          float snowMask = clamp(vW1.x / wSum, 0.0, 1.0);
          float pebbMask = clamp(pebbW / wSum, 0.0, 1.0);
          float subMask = clamp(subW / wSum, 0.0, 1.0);
          float sandMask = clamp(sandW / wSum, 0.0, 1.0);
          vec3 earthMacro = mix(vec3(0.90, 0.89, 0.86), vec3(1.09, 1.07, 1.01), macroVar);
          albedo *= mix(earthMacro, vec3(1.0), snowMask * 0.78);

          // Organic wet shoreline darkening right near the waterline (positive vShoreWet)
          // and active wind-scoured coastal blowout hollows (negative vShoreWet)
          float shoreWetPos = max(0.0, vShoreWet);
          float blowoutMask = clamp(-vShoreWet, 0.0, 1.0);
          float organicShoreWet = clamp(shoreWetPos + (macroMid - 0.5) * 0.24 * smoothstep(0.02, 0.20, shoreWetPos), 0.0, 1.0);

          // Smooth, multi-octave noise-broken living ground-cover turf overlay (muted earthy palette so
          // richer emerald Broadleaf Plantain rosettes stay clearly legible)
          float turfTotal = vTurf.x + vTurf.y + vTurf.z + vTurf.w;
          if (turfTotal > 0.015) {
            vec2 turfWarp = vec2(
              epochNoise2(vWorldMeters * 0.09 + vec2(12.4, -7.1)) - 0.5,
              epochNoise2(vWorldMeters * 0.09 + vec2(-18.2, 5.6)) - 0.5
            ) * 2.8;
            vec2 tw = vWorldMeters + turfWarp;
            float tPatchA = epochNoise2(tw * 0.048 + vec2(3.1, -9.4));
            float tPatchB = epochNoise2(tw * 0.19 + vec2(-14.7, 21.3));
            float tPatchC = epochNoise2(tw * 0.62 + vec2(27.1, 8.9));
            float turfBreak = tPatchA * 0.44 + tPatchB * 0.36 + tPatchC * 0.20;

            // Crisp multi-frequency grass-blade, moss, and humus micro-grain so close-up turf is tactile, never blurry
            vec2 bladeP = vWorldMeters + vec2(tPatchB - 0.5, tPatchC - 0.5) * 0.55;
            float bladeFine = epochNoise2(bladeP * 3.6 + vec2(5.2, -13.1)) * 0.45
              + epochNoise2(bladeP * 8.8 - vec2(9.7, 4.3)) * 0.35
              + epochNoise2(bladeP * 18.5 + vec2(14.1, 6.7)) * 0.20;
            float mossSpeck = epochNoise2(bladeP * 5.4 + vec2(-3.8, 17.5));
            float soilGrain = clamp(dot(albedo, vec3(0.30, 0.59, 0.11)) / 0.19, 0.74, 1.26);

            float vit = clamp(vTurfVit, 0.0, 1.0);
            // Linear earthy ground-carpet pigments (muted relative to richer emerald Broadleaf Plantain)
            vec3 cMeadow = mix(vec3(0.24, 0.17, 0.065), vec3(0.105, 0.165, 0.050), vit);
            vec3 cTundra = mix(vec3(0.19, 0.13, 0.072), vec3(0.13, 0.155, 0.078), vit);
            vec3 cDune   = mix(vec3(0.34, 0.27, 0.135), vec3(0.23, 0.22, 0.105), vit);
            vec3 cSteppe = mix(vec3(0.27, 0.18, 0.068), vec3(0.19, 0.175, 0.065), vit);

            vec3 turfCol = (cMeadow * vTurf.x + cTundra * vTurf.y + cDune * vTurf.z + cSteppe * vTurf.w) / turfTotal;
            float bladeShade = mix(0.74, 1.28, bladeFine);
            float mossAccent = mix(0.90, 1.12, mossSpeck);
            turfCol *= bladeShade * mossAccent * mix(1.0, soilGrain, 0.42) * mix(0.90, 1.12, macroVar);

            // Fade turf cleanly back to bare soil patches, wet cobbles, fresh sculpt subsoil, blowout hollows, and snowpack
            float duneShare = vTurf.z / turfTotal;
            float sandSuppress = sandMask * (1.0 - duneShare * 0.78);
            float bareMask = (1.0 - smoothstep(0.18, 0.62, snowMask))
              * (1.0 - smoothstep(0.20, 0.58, pebbMask))
              * (1.0 - smoothstep(0.14, 0.48, subMask))
              * (1.0 - smoothstep(0.06, 0.48, activeScar))
              * (1.0 - smoothstep(0.12, 0.65, blowoutMask))
              * (1.0 - smoothstep(0.32, 0.85, sandSuppress))
              * (1.0 - smoothstep(0.16, 0.55, organicShoreWet));

            float rawCov = clamp(turfTotal, 0.0, 1.0);
            float organicCov = smoothstep(0.14, 0.86, rawCov + (turfBreak - 0.5) * 0.52);
            float turfBlend = clamp(organicCov * bareMask * 0.84, 0.0, 0.86);
            albedo = mix(albedo, turfCol, turfBlend);
          }

          // Active coastal wind-blowout hollows: lighter pale loose sand + subtle windblown sand-drift shimmer
          if (blowoutMask > 0.02 && snowMask < 0.35) {
            float windSpd = uTerrainWind.z;
            vec2 wDir = uTerrainWind.xy;
            vec2 wPerp = vec2(-wDir.y, wDir.x);
            float driftAlong = dot(vWorldMeters, wDir) * 0.65 - uTerrainTime * (2.2 + windSpd * 0.32);
            float driftCross = dot(vWorldMeters, wPerp) * 0.24 + uTerrainTime * 0.22;
            float driftWisp = smoothstep(0.50, 0.88, epochNoise2(vec2(driftAlong, driftCross)))
              * smoothstep(4.5, 11.5, windSpd);
            vec3 blowoutSand = vec3(0.62, 0.53, 0.34);
            albedo = mix(albedo, blowoutSand, blowoutMask * (0.24 + driftWisp * 0.24) * (1.0 - snowMask));
          }

          float combinedWet = max(uWetness, organicShoreWet);
          float wetDark = mix(1.0 - combinedWet * 0.23, 1.0 - uWetness * 0.05, snowMask);
          wetDark *= 1.0 - organicShoreWet * (0.14 + sandMask * 0.16) * (1.0 - snowMask);
          vec3 wetSandTint = mix(vec3(1.0), vec3(0.93, 0.88, 0.79), organicShoreWet * sandMask * 0.72);
          diffuseColor.rgb *= albedo * wetSandTint * wetDark;`
        )
        .replace(
          '#include <roughnessmap_fragment>',
          `#include <roughnessmap_fragment>
          float roughMacro = epochNoise2(vWorldMeters * 0.042 + vec2(31.7, 14.2));
          roughnessFactor = clamp(roughnessFactor + (roughMacro - 0.5) * 0.14, 0.30, 0.99);
          // Velvety matte roughness on living grass/moss turf so sunlit meadows never show plastic specular glare
          float turfRoughMask = clamp(vTurf.x + vTurf.y + vTurf.z + vTurf.w, 0.0, 1.0);
          roughnessFactor = mix(roughnessFactor, clamp(0.95 - uWetness * 0.14, 0.78, 0.98), turfRoughMask * 0.85);
          // Subtle glistening damp-stone & wet-sand gloss rim near the waterline fading into dry matte beaches
          float shoreWetPosR = max(0.0, vShoreWet);
          float organicShoreWetR = clamp(shoreWetPosR + (roughMacro - 0.5) * 0.22 * smoothstep(0.02, 0.20, shoreWetPosR), 0.0, 1.0);
          float sandMaskR = clamp(vBeachSand / max(0.01, vW0.x + vW0.y + vW0.z + vW0.w + vW1.x + vW1.y + vW1.z + vW1.w + vBeachSand), 0.0, 1.0);
          float wetTargetRough = mix(0.48, 0.36, sandMaskR);
          roughnessFactor = mix(roughnessFactor, wetTargetRough, organicShoreWetR * mix(0.58, 0.74, sandMaskR));`
        );
      };
      mat.customProgramCacheKey = () => cacheKey;
    };
    applyTerrainShader(this.terrainMaterial, 'epoch-terrain-array-v11');
    applyTerrainShader(this.midTerrainMaterial, 'epoch-terrain-array-smooth-v11');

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

    this.plantainFlora = new PlantainFloraRenderer(isSoftwareGl);
    this.group.add(this.plantainFlora.group);

    this.grassTufts = new GrassTuftRenderer(textures, isSoftwareGl);
    this.group.add(this.grassTufts.group);

    this.cattailFlora = new CattailFloraRenderer(textures, isSoftwareGl);
    this.group.add(this.cattailFlora.group);

    // 0a. Single-draw-call batched Mid-LOD Chunk Ring (dist 4..7 = 176 chunks out to +/-480m, 8m spacing)
    // Uses smooth analytical heightfield normals & non-flat-shaded splatted material so distant slopes never look faceted
    const maxMidVerts = MAX_MID_CHUNKS * MID_VERT_COUNT;
    const maxMidIndices = MAX_MID_CHUNKS * MID_CHUNK_SEGMENTS * MID_CHUNK_SEGMENTS * 6;
    const midGeo = new THREE.BufferGeometry();
    midGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(maxMidVerts * 3), 3));
    midGeo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(maxMidVerts * 3), 3));
    midGeo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(maxMidVerts * 2), 2));
    midGeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(maxMidVerts * 3), 3));
    midGeo.setAttribute('aW0', new THREE.BufferAttribute(new Float32Array(maxMidVerts * 4), 4));
    midGeo.setAttribute('aW1', new THREE.BufferAttribute(new Float32Array(maxMidVerts * 4), 4));
    midGeo.setAttribute('aShoreWet', new THREE.BufferAttribute(new Float32Array(maxMidVerts), 1));
    midGeo.setAttribute('aBeachSand', new THREE.BufferAttribute(new Float32Array(maxMidVerts), 1));
    midGeo.setAttribute('aTurf', new THREE.BufferAttribute(new Float32Array(maxMidVerts * 4), 4));
    midGeo.setAttribute('aTurfVitality', new THREE.BufferAttribute(new Float32Array(maxMidVerts), 1));
    midGeo.setAttribute('aScar', new THREE.BufferAttribute(new Float32Array(maxMidVerts), 1));
    midGeo.setIndex(new THREE.BufferAttribute(new Uint16Array(maxMidIndices), 1));
    midGeo.setDrawRange(0, 0);
    this.midLodMesh = new THREE.Mesh(midGeo, this.midTerrainMaterial);
    this.midLodMesh.castShadow = false;
    this.midLodMesh.receiveShadow = true;
    this.midLodMesh.frustumCulled = false;
    this.group.add(this.midLodMesh);

    // 0b. Distant Circular Horizon LOD Skirt (1 draw call, 466m -> 3.65km) with procedural rocky/earthy mottling & relief
    const horizonBuilt = createHorizonTerrainGeometry(HORIZON_RING_RADII, HORIZON_SEGS_PER_SIDE);
    this.horizonLocalXZ = horizonBuilt.localXZ;
    this.horizonRingIndices = horizonBuilt.ringIndices;
    this.horizonMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.93,
      metalness: 0.0,
      flatShading: false,
    });
    this.horizonMat.onBeforeCompile = (shader) => {
      shader.uniforms.uWetness = wetnessRef;
      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          varying vec3 vHorizWorldPos;
          varying vec3 vHorizWorldNormal;`
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          vHorizWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;
          vHorizWorldNormal = normalize(mat3(modelMatrix) * objectNormal);`
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform float uWetness;
          varying vec3 vHorizWorldPos;
          varying vec3 vHorizWorldNormal;

          float hHash2(vec2 p) {
            vec3 p3 = fract(vec3(p.xyx) * 0.1031);
            p3 += dot(p3, p3.yzx + 33.33);
            return fract((p3.x + p3.y) * p3.z);
          }

          float hNoise2(vec2 p) {
            vec2 i = floor(p);
            vec2 f = fract(p);
            vec2 u = f * f * (3.0 - 2.0 * f);
            return mix(
              mix(hHash2(i + vec2(0.0, 0.0)), hHash2(i + vec2(1.0, 0.0)), u.x),
              mix(hHash2(i + vec2(0.0, 1.0)), hHash2(i + vec2(1.0, 1.0)), u.x),
              u.y
            );
          }

          float hReliefField(vec2 p) {
            return hNoise2(p * 0.024 + vec2(4.1, -9.3)) * 0.56
              + hNoise2(p * 0.068 + vec2(-13.7, 17.9)) * 0.30
              + hNoise2(p * 0.16 + vec2(23.5, 8.2)) * 0.14;
          }`
        )
        .replace(
          '#include <color_fragment>',
          `#include <color_fragment>
          // Rich multi-scale world-space rocky/earthy mottling & cliff strata matching real Valheim terrain
          vec2 hp = vHorizWorldPos.xz;
          float mBroad = hNoise2(hp * 0.0085 + vec2(3.7, -8.2));
          float mMid = hNoise2(hp * 0.026 + vec2(-14.1, 21.4));
          float mFine = hNoise2(hp * 0.078 + vec2(27.3, 11.9));
          float mGrain = hNoise2(hp * 0.19 + vec2(-6.4, 33.1));
          float mottle = mBroad * 0.34 + mMid * 0.32 + mFine * 0.22 + mGrain * 0.12;

          float hSlope = 1.0 - clamp(vHorizWorldNormal.y, 0.0, 1.0);
          float strata = sin(vHorizWorldPos.y * 0.18 + mBroad * 5.8 + mMid * 2.4) * 0.5 + 0.5;
          float cragMask = smoothstep(0.055, 0.28, hSlope) * smoothstep(8.0, 75.0, vHorizWorldPos.y);

          // Organic earthy/mineral variation strong enough to read crisply through distant aerial haze
          vec3 earthDark = vec3(0.74, 0.72, 0.67);
          vec3 earthWarm = vec3(1.20, 1.15, 1.04);
          vec3 earthPatch = mix(earthDark, earthWarm, smoothstep(0.18, 0.84, mottle));
          float snowLike = smoothstep(0.56, 0.80, min(diffuseColor.r, min(diffuseColor.g, diffuseColor.b)));
          diffuseColor.rgb *= mix(earthPatch, vec3(0.92 + mMid * 0.14), snowLike * 0.75);

          // Exposed weathered granite cliff ribs & scree bands along mountain walls and headlands
          vec3 cragDark = vec3(0.11, 0.12, 0.135);
          vec3 cragLight = vec3(0.28, 0.29, 0.31);
          vec3 cragStone = mix(cragDark, cragLight, strata * 0.58 + mFine * 0.42);
          diffuseColor.rgb = mix(diffuseColor.rgb, cragStone, cragMask * (0.42 + 0.38 * mFine) * (1.0 - snowLike * 0.62));

          // Subtle dry pebble/earth speckles on coastal lowlands
          float coastSpeck = (1.0 - smoothstep(4.0, 35.0, vHorizWorldPos.y)) * (mGrain - 0.5) * 0.18;
          diffuseColor.rgb *= 1.0 + coastSpeck;

          // Match terrain wetness darkening across distant hills during storms
          diffuseColor.rgb *= mix(1.0 - uWetness * 0.22, 1.0 - uWetness * 0.05, snowLike);`
        )
        .replace(
          '#include <normal_fragment_maps>',
          `#include <normal_fragment_maps>
          // Analytical world-space normal micro-relief so distant hills catch crisp sunlight like real rocky terrain
          float camDistH = length(cameraPosition.xz - vHorizWorldPos.xz);
          float reliefFade = 1.0 - smoothstep(1150.0, 2900.0, camDistH);
          if (reliefFade > 0.01) {
            float epsH = 4.5;
            float rC = hReliefField(vHorizWorldPos.xz);
            float rX = hReliefField(vHorizWorldPos.xz + vec2(epsH, 0.0));
            float rZ = hReliefField(vHorizWorldPos.xz + vec2(0.0, epsH));
            vec3 worldPerturb = vec3((rC - rX) * 2.4, 0.0, (rC - rZ) * 2.4) * reliefFade;
            vec3 viewPerturb = (viewMatrix * vec4(worldPerturb, 0.0)).xyz;
            normal = normalize(normal + viewPerturb * 0.34);
          }`
        )
        .replace(
          '#include <roughnessmap_fragment>',
          `#include <roughnessmap_fragment>
          float hRoughN = hNoise2(vHorizWorldPos.xz * 0.032 + vec2(19.2, -7.4));
          roughnessFactor = clamp(roughnessFactor + (hRoughN - 0.5) * 0.20 - uWetness * 0.14, 0.56, 0.99);`
        );
    };
    this.horizonMat.customProgramCacheKey = () => 'epoch-horizon-mottle-v2';
    this.horizonMesh = new THREE.Mesh(horizonBuilt.geometry, this.horizonMat);
    this.horizonMesh.castShadow = false;
    this.horizonMesh.receiveShadow = false;
    this.horizonMesh.frustumCulled = false;
    this.group.add(this.horizonMesh);

    // 1. Valheim-style 3D rolling Gerstner ocean material with radial wave fade, Schlick Fresnel & sun glitter
    this.oceanMat = new THREE.ShaderMaterial({
      uniforms: THREE.UniformsUtils.merge([
        THREE.UniformsLib.fog,
        {
          uRippleMap: { value: textures.waterNormalMap },
          uRippleOffsetA: { value: new THREE.Vector2(0, 0) },
          uRippleOffsetB: { value: new THREE.Vector2(0, 0) },
          uRippleTime: { value: 0 },
          uWavePhase: { value: new THREE.Vector2(0, 0) },
          uWindVec: { value: new THREE.Vector2(6, 0) },
          uStorminess: { value: 0 },
          uOceanCenter: { value: new THREE.Vector2(0, 0) },
          uInnerRadius: { value: OCEAN_INNER_RADIUS },
          uSunDir: { value: new THREE.Vector3(0.5, 0.7, 0.4) },
          uSunColor: { value: new THREE.Color(0xfff5e0) },
          uSkyZenith: { value: new THREE.Color(0x2862a8) },
          uSkyHorizon: { value: new THREE.Color(0x9bc4e6) },
          uSunVis: { value: 1.0 },
          uGoldenFactor: { value: 0.0 },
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
          uSunColor: { value: new THREE.Color(0xfff5e0) },
          uSkyZenith: { value: new THREE.Color(0x2862a8) },
          uSkyHorizon: { value: new THREE.Color(0x9bc4e6) },
          uSunVis: { value: 1.0 },
          uGoldenFactor: { value: 0.0 },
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
          uSunColor: { value: new THREE.Color(0xfff5e0) },
          uSkyZenith: { value: new THREE.Color(0x2862a8) },
          uSkyHorizon: { value: new THREE.Color(0x9bc4e6) },
          uSunVis: { value: 1.0 },
          uGoldenFactor: { value: 0.0 },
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

    // Batched mid-LOD lake & river water meshes (keeping distant lakes & rivers shimmering out to 480m)
    this.midLakeMesh = new THREE.Mesh(new THREE.BufferGeometry(), this.lakeMat);
    this.midLakeMesh.renderOrder = 2;
    this.midLakeMesh.visible = false;
    this.midLakeMesh.frustumCulled = false;
    this.group.add(this.midLakeMesh);

    this.midRiverMesh = new THREE.Mesh(new THREE.BufferGeometry(), this.riverMat);
    this.midRiverMesh.renderOrder = 2;
    this.midRiverMesh.visible = false;
    this.midRiverMesh.frustumCulled = false;
    this.group.add(this.midRiverMesh);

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

    // Seamless multi-ring outer ocean skirt extending out to +/-3.6km
    const oceanSkirtGeo = createOceanSkirtGeometry(OCEAN_SKIRT_RINGS, OCEAN_INNER_SEGS);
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
    this.terrainMaterial.roughness = 0.95 - wetness * 0.26;
    this.rockMat.roughness = 0.88 - wetness * 0.24;
    this.plantainFlora.setWetness(wetness);
    this.grassTufts.setWetness(wetness);
    this.cattailFlora.setWetness(wetness);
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
    const innerRingVerts = OCEAN_INNER_SEGS * 4;
    for (let i = 0; i < skirtPos.count; i++) {
      const wx = snapX + skirtPos.getX(i);
      const wz = snapZ + skirtPos.getZ(i);
      // Ring 0 matches inner ocean perimeter ground height identically; outer rings supply deep-ocean
      // depth (>= 40m) across open sea while tracking distant coastlines cleanly
      if (i < innerRingVerts) {
        const g = sampleTerrainHeight(world, this.edits, wx, wz);
        skirtGround.setX(i, g < -8.0 ? Math.min(g, -42.0) : g);
      } else if (wx < 0 || wx >= WORLD_SIZE || wz < 0 || wz >= WORLD_SIZE) {
        skirtGround.setX(i, -48.0);
      } else {
        const gx = clamp(wx / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        const gz = clamp(wz / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        const macroH = bilerp(world.elevation, GRID_SIZE, gx, gz);
        skirtGround.setX(i, macroH < -2.5 ? Math.min(macroH, -45.0) : macroH);
      }
    }
    skirtGround.needsUpdate = true;
    this.oceanGroundDirty = false;
  }

  /**
   * Refreshes the single-draw-call distant circular horizon LOD skirt (466m -> 3.65km)
   * tucked cleanly beneath the 15x15 outer chunk rim, sampling macro elevation, 4-cell
   * biome colors, warm coastal sandy bays, alpine granite cliffs, and live snowpack.
   */
  private refreshHorizonMesh(centerWx: number, centerWz: number, updateHeights: boolean): void {
    const world = this.sim.world;
    const geo = this.horizonMesh.geometry;
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const col = geo.attributes.color as THREE.BufferAttribute;
    const count = pos.count;

    if (updateHeights) {
      this.horizonMesh.position.set(centerWx, 0, centerWz);
      this.lastHorizonCenterX = centerWx;
      this.lastHorizonCenterZ = centerWz;
    }

    for (let i = 0; i < count; i++) {
      const lx = this.horizonLocalXZ[i * 2];
      const lz = this.horizonLocalXZ[i * 2 + 1];
      const wx = centerWx + lx;
      const wz = centerWz + lz;
      const ringIdx = this.horizonRingIndices[i];

      let h = -30.0;
      let rLin = 0.08;
      let gLin = 0.11;
      let bLin = 0.13;

      if (wx >= 0 && wx < WORLD_SIZE && wz >= 0 && wz < WORLD_SIZE) {
        const gx = clamp(wx / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        const gz = clamp(wz / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        const macroH = bilerp(world.elevation, GRID_SIZE, gx, gz);

        if (updateHeights) {
          if (macroH > 0.2) {
            // Seam rings 0..1 match sampleNaturalHeight smoothly and tuck cleanly beneath the 15x15 chunk rim
            let baseH = macroH;
            if (ringIdx <= 1) {
              const natH = sampleNaturalHeight(world, wx, wz);
              baseH = lerp(natH, macroH, ringIdx === 0 ? 0.15 : 0.65);
            }
            const seamTuck = ringIdx === 0 ? -2.2 : ringIdx === 1 ? -0.55 : 0.0;
            h = baseH + seamTuck;
          } else {
            h = Math.min(macroH, -3.5);
          }
          pos.setXYZ(i, lx, h, lz);
        }

        // 4-cell smooth biome ground color + warm sandy coves + granite slope tint + live snowpack
        const bx0 = Math.floor(gx);
        const bz0 = Math.floor(gz);
        const bx1 = Math.min(GRID_SIZE - 1, bx0 + 1);
        const bz1 = Math.min(GRID_SIZE - 1, bz0 + 1);
        const tx = gx - bx0;
        const tz = gz - bz0;
        const w00 = (1 - tx) * (1 - tz);
        const w10 = tx * (1 - tz);
        const w01 = (1 - tx) * tz;
        const w11 = tx * tz;

        const b00 = BIOMES[this.sim.biomes[idx(bx0, bz0)] as BiomeId]?.groundColor ?? [94, 88, 66];
        const b10 = BIOMES[this.sim.biomes[idx(bx1, bz0)] as BiomeId]?.groundColor ?? [94, 88, 66];
        const b01 = BIOMES[this.sim.biomes[idx(bx0, bz1)] as BiomeId]?.groundColor ?? [94, 88, 66];
        const b11 = BIOMES[this.sim.biomes[idx(bx1, bz1)] as BiomeId]?.groundColor ?? [94, 88, 66];

        let sr = (b00[0] * w00 + b10[0] * w10 + b01[0] * w01 + b11[0] * w11) / 255;
        let sg = (b00[1] * w00 + b10[1] * w10 + b01[1] * w01 + b11[1] * w11) / 255;
        let sb = (b00[2] * w00 + b10[2] * w10 + b01[2] * w01 + b11[2] * w11) / 255;

        const slopeVal = bilerp(world.slope, GRID_SIZE, gx, gz);

        // Subtle living ground-cover turf tint across distant hills so the horizon skirt matches the 15x15 turf carpet
        const fl = this.sim.flora;
        const hm = bilerp(fl.meadowTurf, GRID_SIZE, gx, gz);
        const ht = bilerp(fl.tundraTurf, GRID_SIZE, gx, gz);
        const hd = bilerp(fl.duneTurf, GRID_SIZE, gx, gz);
        const hs = bilerp(fl.steppeTurf, GRID_SIZE, gx, gz);
        const hTot = hm + ht + hd + hs;
        if (hTot > 0.04 && macroH > 1.2) {
          const hv = bilerp(fl.turfVitality, GRID_SIZE, gx, gz);
          const tr = (lerp(0.51, 0.34, hv) * hm + lerp(0.45, 0.37, hv) * ht + lerp(0.61, 0.51, hv) * hd + lerp(0.55, 0.46, hv) * hs) / hTot;
          const tg = (lerp(0.44, 0.42, hv) * hm + lerp(0.38, 0.40, hv) * ht + lerp(0.56, 0.50, hv) * hd + lerp(0.45, 0.44, hv) * hs) / hTot;
          const tb = (lerp(0.26, 0.23, hv) * hm + lerp(0.27, 0.28, hv) * ht + lerp(0.39, 0.35, hv) * hd + lerp(0.27, 0.26, hv) * hs) / hTot;
          const blend = clamp(hTot * 0.72 * (1.0 - smoothstep(0.24, 0.48, slopeVal)), 0, 0.72);
          sr = lerp(sr, tr, blend);
          sg = lerp(sg, tg, blend);
          sb = lerp(sb, tb, blend);
        }

        // Warm coastal sand along gentle distant beaches so distant bays match mid-ground sandy coves
        if (macroH > -1.0 && macroH < 6.2 && slopeVal < 0.24) {
          const sandT = sampleCoastalSandFactor(world, wx, wz, macroH, slopeVal, null, null);
          if (sandT > 0.01) {
            sr = lerp(sr, 0.80, sandT * 0.82);
            sg = lerp(sg, 0.73, sandT * 0.82);
            sb = lerp(sb, 0.58, sandT * 0.82);
          }
        }

        // Exposed granite cliff rock on steep distant mountain slopes
        const rockMix = smoothstep(0.22, 0.52, slopeVal) * smoothstep(22, 165, macroH);
        sr = lerp(sr, 0.42, rockMix * 0.72);
        sg = lerp(sg, 0.43, rockMix * 0.72);
        sb = lerp(sb, 0.44, rockMix * 0.72);

        // Live snowpack & high glacial peaks gleaming cleanly across the skyline
        const snowCm = bilerp(this.sim.snowDepthCm, GRID_SIZE, gx, gz);
        const snowCover = clamp(
          Math.max(smoothstep(1.8, 18.0, snowCm), smoothstep(1450, 1780, macroH)) * (1.0 - rockMix * 0.55),
          0,
          1
        );
        sr = lerp(sr, 0.87, snowCover);
        sg = lerp(sg, 0.90, snowCover);
        sb = lerp(sb, 0.94, snowCover);

        // Convert sRGB palette to linear for Three.js vertexColors
        _color.setRGB(sr, sg, sb).convertSRGBToLinear();
        rLin = _color.r;
        gLin = _color.g;
        bLin = _color.b;
      } else if (updateHeights) {
        pos.setXYZ(i, lx, -32.0, lz);
      }

      col.setXYZ(i, rLin, gLin, bLin);
    }

    if (updateHeights) {
      pos.needsUpdate = true;
      geo.computeVertexNormals();
    }
    col.needsUpdate = true;
  }

  public updateWaterScroll(
    dt: number,
    cameraPos: THREE.Vector3,
    windVx: number,
    windVz: number,
    sunLight: THREE.DirectionalLight,
    skyZenith: THREE.Color,
    skyHorizon: THREE.Color,
    sunVis: number,
    goldenFactor: number,
    dayFactor: number,
    storminess: number
  ): void {
    const safeDt = clamp(dt, 0, 0.1);
    this.waterElapsed += dt;

    // Snap inner wave grid & 3.7km circular horizon skirt to fixed 16m world increments (4x vertex spacing)
    const snapX = Math.round(cameraPos.x / OCEAN_SNAP_STEP) * OCEAN_SNAP_STEP;
    const snapZ = Math.round(cameraPos.z / OCEAN_SNAP_STEP) * OCEAN_SNAP_STEP;
    if (snapX !== this.lastOceanSnapX || snapZ !== this.lastOceanSnapZ || this.oceanGroundDirty) {
      this.lastOceanSnapX = snapX;
      this.lastOceanSnapZ = snapZ;
      this.oceanInnerMesh.position.x = snapX;
      this.oceanInnerMesh.position.z = snapZ;
      this.oceanSkirtMesh.position.x = snapX;
      this.oceanSkirtMesh.position.z = snapZ;
      this.oceanMat.uniforms.uOceanCenter.value.set(snapX, snapZ);
      this.refreshOceanGroundElevations(snapX, snapZ);
    }

    // Smoothly lerp the ocean wind & storminess in TypeScript so moving across varying wind zones
    // never jerks wave height or ripple speed; integrate phase strictly incrementally every frame
    if (!this.oceanWindInitialized) {
      this.smoothOceanWindX = windVx;
      this.smoothOceanWindZ = windVz;
      this.smoothOceanStorminess = storminess;
      this.oceanWindInitialized = true;
    } else {
      const windLerp = 1 - Math.exp(-safeDt * 0.55);
      this.smoothOceanWindX = lerp(this.smoothOceanWindX, windVx, windLerp);
      this.smoothOceanWindZ = lerp(this.smoothOceanWindZ, windVz, windLerp);
      this.smoothOceanStorminess = lerp(this.smoothOceanStorminess, storminess, windLerp);
    }

    const smoothWindSpeed = Math.hypot(this.smoothOceanWindX, this.smoothOceanWindZ);
    const smoothDirX = smoothWindSpeed > 0.1 ? this.smoothOceanWindX / smoothWindSpeed : 0.92;
    const smoothDirZ = smoothWindSpeed > 0.1 ? this.smoothOceanWindZ / smoothWindSpeed : 0.39;
    const rippleScrollSpeed = clamp(0.026 + smoothWindSpeed * 0.004, 0.024, 0.095);

    this.oceanRippleTime += safeDt;
    const waveAdvectScale = 0.16;
    this.oceanWavePhaseX += this.smoothOceanWindX * waveAdvectScale * safeDt;
    this.oceanWavePhaseZ += this.smoothOceanWindZ * waveAdvectScale * safeDt;

    _sunDir.subVectors(sunLight.position, sunLight.target.position).normalize();

    const wrapRepeat = (v: number): number => ((v % 10.0) + 10.0) % 10.0;
    const ou = this.oceanMat.uniforms;
    ou.uRippleTime.value = this.oceanRippleTime;
    ou.uWavePhase.value.set(this.oceanWavePhaseX, this.oceanWavePhaseZ);
    ou.uWindVec.value.set(this.smoothOceanWindX, this.smoothOceanWindZ);
    ou.uRippleOffsetA.value.x = wrapRepeat(ou.uRippleOffsetA.value.x + smoothDirX * rippleScrollSpeed * safeDt);
    ou.uRippleOffsetA.value.y = wrapRepeat(ou.uRippleOffsetA.value.y + smoothDirZ * rippleScrollSpeed * safeDt);
    ou.uRippleOffsetB.value.x = wrapRepeat(
      ou.uRippleOffsetB.value.x + (-smoothDirZ * 0.65 + smoothDirX * 0.35) * rippleScrollSpeed * 0.78 * safeDt
    );
    ou.uRippleOffsetB.value.y = wrapRepeat(
      ou.uRippleOffsetB.value.y + (smoothDirX * 0.65 + smoothDirZ * 0.35) * rippleScrollSpeed * 0.78 * safeDt
    );
    ou.uStorminess.value = this.smoothOceanStorminess;
    ou.uSunDir.value.copy(_sunDir);
    ou.uSunColor.value.copy(sunLight.color);
    ou.uSkyZenith.value.copy(skyZenith);
    ou.uSkyHorizon.value.copy(skyHorizon);
    ou.uSunVis.value = sunVis;
    ou.uGoldenFactor.value = goldenFactor;
    ou.uDayFactor.value = dayFactor;

    const ru = this.riverMat.uniforms;
    ru.uTime.value = this.waterElapsed;
    ru.uWindVec.value.set(windVx, windVz);
    ru.uStorminess.value = storminess;
    ru.uSunDir.value.copy(_sunDir);
    ru.uSunColor.value.copy(sunLight.color);
    ru.uSkyZenith.value.copy(skyZenith);
    ru.uSkyHorizon.value.copy(skyHorizon);
    ru.uSunVis.value = sunVis;
    ru.uGoldenFactor.value = goldenFactor;
    ru.uDayFactor.value = dayFactor;

    const lu = this.lakeMat.uniforms;
    lu.uTime.value = this.waterElapsed;
    lu.uWindVec.value.set(windVx, windVz);
    lu.uStorminess.value = storminess;
    lu.uSunDir.value.copy(_sunDir);
    lu.uSunColor.value.copy(sunLight.color);
    lu.uSkyZenith.value.copy(skyZenith);
    lu.uSkyHorizon.value.copy(skyHorizon);
    lu.uSunVis.value = sunVis;
    lu.uGoldenFactor.value = goldenFactor;
    lu.uDayFactor.value = dayFactor;

    // Smooth travelling wind sway, blowout sand-drift shimmer, camera-driven thinning & live flora sync
    this.terrainTimeUniform.value += safeDt;
    const twSpd = Math.hypot(this.smoothOceanWindX, this.smoothOceanWindZ);
    const twDx = twSpd > 0.2 ? this.smoothOceanWindX / twSpd : 0.92;
    const twDz = twSpd > 0.2 ? this.smoothOceanWindZ / twSpd : 0.39;
    this.terrainWindUniform.value.set(twDx, twDz, twSpd);

    this.plantainFlora.updateWind(safeDt, windVx, windVz);
    this.grassTufts.updateEnvironment(
      safeDt,
      cameraPos,
      windVx,
      windVz,
      _sunDir,
      sunLight.color,
      sunVis,
      goldenFactor
    );
    this.cattailFlora.updateEnvironment(
      safeDt,
      cameraPos,
      windVx,
      windVz,
      _sunDir,
      sunLight.color,
      dayFactor
    );
    if (this.sim.flora.version !== this.lastFloraVersion && this.chunks.size > 0) {
      this.lastTuftCamX = cameraPos.x;
      this.lastTuftCamZ = cameraPos.z;
      this.rebuildFloraInstances();
    } else if (this.chunks.size > 0) {
      const dxT = cameraPos.x - this.lastTuftCamX;
      const dzT = cameraPos.z - this.lastTuftCamZ;
      if (!Number.isFinite(this.lastTuftCamX) || dxT * dxT + dzT * dzT > 100) {
        this.rebuildGrassTuftsOnly(cameraPos.x, cameraPos.z);
      }
    }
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

  private computeStitchMask(ncx: number, ncz: number, centerCx: number, centerCz: number): number {
    let mask = 0;
    if (ncx - centerCx === -CHUNK_FULL_RADIUS) mask |= 1; // -X edge meets mid-LOD
    if (ncx - centerCx === CHUNK_FULL_RADIUS) mask |= 2;  // +X edge meets mid-LOD
    if (ncz - centerCz === -CHUNK_FULL_RADIUS) mask |= 4; // -Z edge meets mid-LOD
    if (ncz - centerCz === CHUNK_FULL_RADIUS) mask |= 8;  // +Z edge meets mid-LOD
    return mask;
  }

  public updateStreaming(worldX: number, worldZ: number): void {
    const cx = Math.floor(worldX / CHUNK_SIZE);
    const cz = Math.floor(worldZ / CHUNK_SIZE);
    if (cx === this.lastCenterCx && cz === this.lastCenterCz) return;
    this.lastCenterCx = cx;
    this.lastCenterCz = cz;

    // 1. Maintain inner 7x7 full-detail 2m chunks (sculptable, colliders, boulders, full rivers/lakes)
    const neededFull = new Set<string>();
    for (let dz = -CHUNK_FULL_RADIUS; dz <= CHUNK_FULL_RADIUS; dz++) {
      for (let dx = -CHUNK_FULL_RADIUS; dx <= CHUNK_FULL_RADIUS; dx++) {
        neededFull.add(chunkKey(cx + dx, cz + dz));
      }
    }

    for (const [key, chunk] of this.chunks.entries()) {
      if (!neededFull.has(key)) {
        this.disposeChunk(chunk);
        this.chunks.delete(key);
      }
    }

    for (let dz = -CHUNK_FULL_RADIUS; dz <= CHUNK_FULL_RADIUS; dz++) {
      for (let dx = -CHUNK_FULL_RADIUS; dx <= CHUNK_FULL_RADIUS; dx++) {
        const ncx = cx + dx;
        const ncz = cz + dz;
        const key = chunkKey(ncx, ncz);
        const stitchMask = this.computeStitchMask(ncx, ncz, cx, cz);
        const existing = this.chunks.get(key);
        if (!existing) {
          const chunk = this.createChunk(ncx, ncz, stitchMask);
          this.chunks.set(key, chunk);
        } else if (existing.stitchMask !== stitchMask) {
          existing.stitchMask = stitchMask;
          this.populateChunkGeometry(existing, true);
        }
      }
    }

    // 2. Maintain outer 15x15 mid-LOD ring (Chebyshev dist 4..7 = 176 chunks out to +/-480m, 1 draw call!)
    const neededMid = new Set<string>();
    for (let dz = -CHUNK_MID_RADIUS; dz <= CHUNK_MID_RADIUS; dz++) {
      for (let dx = -CHUNK_MID_RADIUS; dx <= CHUNK_MID_RADIUS; dx++) {
        if (Math.abs(dx) <= CHUNK_FULL_RADIUS && Math.abs(dz) <= CHUNK_FULL_RADIUS) continue;
        neededMid.add(chunkKey(cx + dx, cz + dz));
      }
    }

    for (const key of Array.from(this.midChunks.keys())) {
      if (!neededMid.has(key)) {
        this.midChunks.delete(key);
      }
    }

    for (let dz = -CHUNK_MID_RADIUS; dz <= CHUNK_MID_RADIUS; dz++) {
      for (let dx = -CHUNK_MID_RADIUS; dx <= CHUNK_MID_RADIUS; dx++) {
        if (Math.abs(dx) <= CHUNK_FULL_RADIUS && Math.abs(dz) <= CHUNK_FULL_RADIUS) continue;
        const ncx = cx + dx;
        const ncz = cz + dz;
        const key = chunkKey(ncx, ncz);
        if (!this.midChunks.has(key)) {
          this.midChunks.set(key, this.buildMidChunkData(ncx, ncz));
        }
      }
    }

    this.packMidLodMeshes(true);
    this.rebuildMeshList();
    this.rebuildInstancedDeposits();
    this.lastTuftCamX = worldX;
    this.lastTuftCamZ = worldZ;
    this.rebuildFloraInstances();
    this.refreshHorizonMesh((cx + 0.5) * CHUNK_SIZE, (cz + 0.5) * CHUNK_SIZE, true);
  }

  public refreshDirtyChunks(dirtyKeys: Set<string>): void {
    let anyUpdated = false;
    let fullUpdated = false;
    let midDirty = false;
    for (const key of dirtyKeys) {
      const chunk = this.chunks.get(key);
      if (chunk) {
        this.populateChunkGeometry(chunk, true);
        chunk.plantainSlots = this.plantainFlora.generateChunkSlots(
          this.sim,
          this.edits,
          chunk.cx,
          chunk.cz,
          CHUNK_SIZE,
          chunk.colliders
        );
        chunk.tuftSlots = this.grassTufts.generateChunkSlots(
          this.sim,
          this.edits,
          chunk.cx,
          chunk.cz,
          CHUNK_SIZE,
          chunk.colliders,
          chunk.plantainSlots
        );
        chunk.cattailSlots = this.cattailFlora.generateChunkSlots(
          this.sim,
          this.edits,
          chunk.cx,
          chunk.cz,
          CHUNK_SIZE,
          chunk.colliders
        );
        if (chunk.riverMesh) {
          this.rebuildChunkRiver(chunk);
        }
        if (chunk.lakeMesh) {
          this.rebuildChunkLake(chunk);
        }
        fullUpdated = true;
        anyUpdated = true;
      }
      const mid = this.midChunks.get(key);
      if (mid) {
        this.midChunks.set(key, this.buildMidChunkData(mid.cx, mid.cz));
        midDirty = true;
        anyUpdated = true;
      }
    }
    if (midDirty) {
      this.packMidLodMeshes(true);
    }
    if (fullUpdated) {
      this.rebuildFloraInstances();
    }
    if (anyUpdated) {
      this.oceanGroundDirty = true;
    }
  }

  /**
   * Lightweight attribute-only refresh for active chunks whose sculpt dirt scars
   * healed over simulated growing time (updates terrain scar/turf attributes and
   * grass-tuft sprouting without rebuilding chunk geometry or rivers/lakes).
   */
  public refreshScarHealing(dirtyKeys: Set<string>): void {
    let fullUpdated = false;
    let midUpdated = false;
    for (const key of dirtyKeys) {
      const chunk = this.chunks.get(key);
      if (chunk) {
        this.populateChunkGeometry(chunk, false);
        fullUpdated = true;
      }
      const mid = this.midChunks.get(key);
      if (mid) {
        this.populateMidChunkAttrs(mid, false);
        midUpdated = true;
      }
    }
    if (midUpdated) {
      this.packMidLodMeshes(false);
    }
    if (fullUpdated) {
      this.rebuildFloraInstances();
    }
  }

  public refreshClimateSlice(count = 2): void {
    const list = Array.from(this.chunks.values());
    if (list.length === 0) return;
    const curDuneVer = this.sim.flora.duneVersion;
    let dunePositionRebuilt = false;
    for (let k = 0; k < count; k++) {
      const chunk = list[this.climateRefreshCursor % list.length];
      this.climateRefreshCursor++;
      const needsDunePos = !dunePositionRebuilt && chunk.hasCoastalDune && chunk.duneSyncVersion !== curDuneVer;
      this.populateChunkGeometry(chunk, needsDunePos);
      if (needsDunePos) {
        chunk.duneSyncVersion = curDuneVer;
        chunk.tuftSlots = this.grassTufts.generateChunkSlots(
          this.sim,
          this.edits,
          chunk.cx,
          chunk.cz,
          CHUNK_SIZE,
          chunk.colliders,
          chunk.plantainSlots
        );
        dunePositionRebuilt = true;
        this.oceanGroundDirty = true;
      }
      if (chunk.riverMesh) {
        this.rebuildChunkRiver(chunk);
      }
      if (chunk.lakeMesh) {
        this.rebuildChunkLake(chunk);
      }
    }
    if (dunePositionRebuilt) {
      this.rebuildFloraInstances();
    }

    // Incrementally refresh mid-LOD snowpack & seasonal biome weights across the 15x15 ring
    const midList = Array.from(this.midChunks.values());
    if (midList.length > 0) {
      const midBatch = Math.min(6, midList.length);
      for (let k = 0; k < midBatch; k++) {
        const mc = midList[this.midClimateCursor % midList.length];
        this.midClimateCursor++;
        this.populateMidChunkAttrs(mc, false);
      }
      this.packMidLodMeshes(false);
    }

    this.horizonRefreshCounter++;
    if (this.horizonRefreshCounter >= 12 && !Number.isNaN(this.lastHorizonCenterX)) {
      this.horizonRefreshCounter = 0;
      this.refreshHorizonMesh(this.lastHorizonCenterX, this.lastHorizonCenterZ, false);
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

  private createChunk(cx: number, cz: number, stitchMask: number): TerrainChunk {
    const geometry = new THREE.BufferGeometry();
    geometry.setIndex(this.sharedIndices);
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(VERT_COUNT * 3), 3));
    geometry.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(VERT_COUNT * 2), 2));
    geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(VERT_COUNT * 3), 3));
    geometry.setAttribute('aW0', new THREE.BufferAttribute(new Float32Array(VERT_COUNT * 4), 4));
    geometry.setAttribute('aW1', new THREE.BufferAttribute(new Float32Array(VERT_COUNT * 4), 4));
    geometry.setAttribute('aShoreWet', new THREE.BufferAttribute(new Float32Array(VERT_COUNT), 1));
    geometry.setAttribute('aBeachSand', new THREE.BufferAttribute(new Float32Array(VERT_COUNT), 1));
    geometry.setAttribute('aTurf', new THREE.BufferAttribute(new Float32Array(VERT_COUNT * 4), 4));
    geometry.setAttribute('aTurfVitality', new THREE.BufferAttribute(new Float32Array(VERT_COUNT), 1));
    geometry.setAttribute('aScar', new THREE.BufferAttribute(new Float32Array(VERT_COUNT), 1));

    const mesh = new THREE.Mesh(geometry, this.terrainMaterial);
    mesh.receiveShadow = true;
    mesh.castShadow = !this.isSoftwareGl;
    mesh.layers.enable(1);
    this.group.add(mesh);

    const { deposits, colliders } = this.generateChunkDeposits(cx, cz);
    const plantainSlots = this.plantainFlora.generateChunkSlots(
      this.sim,
      this.edits,
      cx,
      cz,
      CHUNK_SIZE,
      colliders
    );
    const tuftSlots = this.grassTufts.generateChunkSlots(
      this.sim,
      this.edits,
      cx,
      cz,
      CHUNK_SIZE,
      colliders,
      plantainSlots
    );
    const cattailSlots = this.cattailFlora.generateChunkSlots(
      this.sim,
      this.edits,
      cx,
      cz,
      CHUNK_SIZE,
      colliders
    );

    // Flag coastal chunks (0.2m..20m) so throttled duneSandOffset height updates skip inland mountains
    const baseWx = cx * CHUNK_SIZE;
    const baseWz = cz * CHUNK_SIZE;
    let hasCoastalDune = false;
    const probeOffsets = [0, CHUNK_SIZE * 0.5, CHUNK_SIZE];
    for (let pz = 0; pz < probeOffsets.length && !hasCoastalDune; pz++) {
      for (let px = 0; px < probeOffsets.length; px++) {
        const pgx = clamp((baseWx + probeOffsets[px]) / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        const pgz = clamp((baseWz + probeOffsets[pz]) / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        const mh = bilerp(this.sim.world.elevation, GRID_SIZE, pgx, pgz);
        if (mh > -1.0 && mh < 22.0) {
          hasCoastalDune = true;
          break;
        }
      }
    }

    const chunk: TerrainChunk = {
      cx,
      cz,
      key: chunkKey(cx, cz),
      mesh,
      geometry,
      deposits,
      colliders,
      plantainSlots,
      tuftSlots,
      cattailSlots,
      riverMesh: null,
      lakeMesh: null,
      stitchMask,
      hasCoastalDune,
      duneSyncVersion: this.sim.flora.duneVersion,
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

  /**
   * Computes exact 9-layer terrain splat weights (including warm coastal beach sand vs rocky headlands
   * and unmistakable river/lake pebble cobble shores), vertex tint, and organic shoreline wetness
   * for any terrain vertex in either full-detail or mid-LOD chunks.
   */
  private writeTerrainVertexAttributes(
    ptr: number,
    vx: number,
    vz: number,
    wx: number,
    y: number,
    wz: number,
    deltaY: number,
    colArr: Float32Array,
    w0Arr: Float32Array,
    w1Arr: Float32Array,
    shoreWetArr: Float32Array,
    beachSandArr: Float32Array,
    turfArr: Float32Array,
    turfVitArr: Float32Array,
    scarArr: Float32Array
  ): void {
    const world = this.sim.world;
    const gx = clamp(wx / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
    const gz = clamp(wz / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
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
    let wSand = 0;

    let cr = p00.cr * bw00 + p10.cr * bw10 + p01.cr * bw01 + p11.cr * bw11;
    let cg = p00.cg * bw00 + p10.cg * bw10 + p01.cg * bw01 + p11.cg * bw11;
    let cb = p00.cb * bw00 + p10.cb * bw10 + p01.cb * bw01 + p11.cb * bw11;

    const shoreNoise = world.microNoise.sample(wx * 0.088, wz * 0.088);

    // 0. Ocean Coastline: warm sandy beaches in gentle coves/bays vs rugged gravel/granite headlands
    let oceanShore = 0;
    let beachSand = 0;
    let shoreWet = 0;
    if (y < 8.0) {
      const effElev = y + shoreNoise * 1.1;
      oceanShore = 1.0 - smoothstep(0.8, 7.2, Math.abs(effElev - 1.2));
      beachSand = sampleCoastalSandFactor(world, wx, wz, y, macroSlope, rc, lb);
      if (beachSand > 0.01) {
        wSand = beachSand * 5.2;
        // Replace generic coastal gravel with clean warm beach sand across gentle coves
        wPebb = wPebb * (1.0 - beachSand * 0.82) + smoothstep(7.2, 0.8, effElev) * 1.85 * (1.0 - beachSand * 0.90);
      } else {
        // Steeper exposed headlands stay rugged grey cobble & cliff granite
        wPebb += smoothstep(7.4, 0.8, effElev) * 2.2;
      }
      shoreWet = Math.max(shoreWet, 1.0 - smoothstep(0.0, 1.35, Math.max(0, y)));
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
      wSand *= 1.0 - Math.max(riverShore, riverBedSubmerged) * 0.92;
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
      wSand = 0; // Inland lakes stay distinct cobble/pebble shores
      const hAboveLake = y - lb.waterY;
      if (lakeShore > 0.04 || lakeBedSubmerged > 0.04) {
        const lWet = (1.0 - smoothstep(0.0, 1.15, Math.max(0, hAboveLake))) * Math.max(lakeShore, lakeBedSubmerged);
        shoreWet = Math.max(shoreWet, lWet);
      }
    }

    // Suppress cliff-granite override on gentle sandy coves, river & lake shores while keeping steep headlands rocky
    const shoreMask = Math.max(riverShore, lakeShore, beachSand * 0.95, oceanShore * 0.55);
    const cliffGranite = smoothstep(0.22, 0.50, macroSlope) * 2.3 * (1.0 - shoreMask * 0.90);
    wGran = wGran * (1.0 - shoreMask * 0.72) + cliffGranite;

    const snowCoverage =
      smoothstep(1.5, 14.0, snowCm) *
      (1 - smoothstep(0.55, 0.9, macroSlope) * 0.75) *
      (1 - shoreMask * 0.84);
    wSnow += snowCoverage * 3.2;

    const editMag = Math.abs(deltaY);
    let effectiveScar = this.edits.getScarAtVertex(vx, vz);
    // Preserve sheer dug cliff walls as exposed raw earth/rock even after gentle bowls/rims regrow
    if (editMag > 0.22) {
      const dL = this.edits.getDeltaAtVertex(vx - 1, vz);
      const dR = this.edits.getDeltaAtVertex(vx + 1, vz);
      const dD = this.edits.getDeltaAtVertex(vx, vz - 1);
      const dU = this.edits.getDeltaAtVertex(vx, vz + 1);
      const editSlope = Math.hypot(dR - dL, dU - dD) / (VERTEX_SPACING * 2);
      const sheerWall = smoothstep(0.60, 0.94, Math.max(macroSlope, editSlope)) * smoothstep(0.22, 0.65, editMag);
      effectiveScar = Math.max(effectiveScar, sheerWall * 0.86);
    }
    effectiveScar = clamp(effectiveScar, 0, 1);

    if (effectiveScar > 0.01) {
      wSnow *= 1 - effectiveScar * 0.85;
      wSand *= 1 - effectiveScar * 0.78;
    }

    const i4 = ptr * 4;
    w0Arr[i4] = wMoss;
    w0Arr[i4 + 1] = wLoam;
    w0Arr[i4 + 2] = wGran;
    w0Arr[i4 + 3] = wStep;

    w1Arr[i4] = wSnow;
    w1Arr[i4 + 1] = wPebb;
    w1Arr[i4 + 2] = wSub;
    w1Arr[i4 + 3] = wArid;

    const duneOff = bilerp(world.duneSandOffset, GRID_SIZE, gx, gz);
    const blowoutIntensity =
      duneOff < -0.05 && beachSand > 0.08 && shoreWet < 0.08
        ? clamp(smoothstep(-0.05, -0.78, duneOff) * smoothstep(0.08, 0.42, beachSand), 0, 1)
        : 0;
    const effectiveSandW = blowoutIntensity > 0.02 ? Math.max(wSand, blowoutIntensity * 3.1) : wSand;

    shoreWetArr[ptr] = blowoutIntensity > 0.02 ? -blowoutIntensity : clamp(shoreWet, 0, 1);
    beachSandArr[ptr] = effectiveSandW;
    scarArr[ptr] = effectiveScar;

    // Sample living ground-cover turf guilds using smooth domain-warped bilinear coordinates
    // matching GrassTufts.ts so 3D grass tufts and terrain turf carpet align organically
    const flora = this.sim.flora;
    const tWarpX = world.microNoise.sample(wx * 0.012 + 19.4, wz * 0.012 - 7.3) * 0.34;
    const tWarpZ = world.microNoise.sample(wx * 0.012 - 23.1, wz * 0.012 + 15.8) * 0.34;
    const tgx = clamp(gx + tWarpX, 0, GRID_SIZE - 1.0001);
    const tgz = clamp(gz + tWarpZ, 0, GRID_SIZE - 1.0001);

    const slopeClear = 1.0 - smoothstep(0.24, 0.46, macroSlope);
    const waterClear =
      smoothstep(0.75, 2.2, y) *
      (1.0 - Math.max(riverShore * 0.92, riverBedSubmerged, lakeShore * 0.90, lakeBedSubmerged));
    const snowClear = 1.0 - smoothstep(0.15, 0.72, snowCoverage);
    // Keep underlying turf weights intact across healing scars so fragment shader activeScar
    // reveals organic noise-broken edge-inward turf regrowth cleanly
    const baseTurfMask = slopeClear * waterClear * snowClear;

    const mTurf = bilerp(flora.meadowTurf, GRID_SIZE, tgx, tgz) * baseTurfMask * (1.0 - beachSand * 0.85);
    const tTurf = bilerp(flora.tundraTurf, GRID_SIZE, tgx, tgz) * baseTurfMask * (1.0 - beachSand * 0.85);
    // Coastal dune grass stays lush across dry upper beach sand rims (>= 1.5m)
    const duneWaterClear = smoothstep(1.15, 2.5, y) * (1.0 - Math.max(riverBedSubmerged, lakeBedSubmerged));
    const dTurf = bilerp(flora.duneTurf, GRID_SIZE, tgx, tgz) * slopeClear * duneWaterClear * snowClear;
    const sTurf = bilerp(flora.steppeTurf, GRID_SIZE, tgx, tgz) * baseTurfMask * (1.0 - beachSand * 0.85);

    turfArr[i4] = clamp(mTurf, 0, 1);
    turfArr[i4 + 1] = clamp(tTurf, 0, 1);
    turfArr[i4 + 2] = clamp(dTurf, 0, 1);
    turfArr[i4 + 3] = clamp(sTurf, 0, 1);
    // Deepen late-summer straw/thatch tones on drying meadow & steppe turf
    const rawVit = clamp(bilerp(flora.turfVitality, GRID_SIZE, tgx, tgz), 0, 1);
    const dryThatch = clamp(bilerp(flora.dryThatch, GRID_SIZE, tgx, tgz), 0, 1);
    turfVitArr[ptr] = clamp(rawVit * (1.0 - dryThatch * 0.62), 0, 1);

    // Subtle vertex luminance lift on sunlit sandy coves and dry river/lake cobble rims
    if (beachSand > 0.02) {
      cr = lerp(cr, 1.03, beachSand * 0.65);
      cg = lerp(cg, 1.01, beachSand * 0.65);
      cb = lerp(cb, 0.96, beachSand * 0.65);
    }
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
      const pitAo = 1 - smoothstep(0, 3.8, -deltaY) * (0.14 + effectiveScar * 0.14);
      cr *= pitAo;
      cg *= pitAo;
      cb *= pitAo;
    }
    const patch = 0.93 + world.microNoise.sample(wx * 0.025, wz * 0.025) * 0.08;
    const i3 = ptr * 3;
    colArr[i3] = cr * patch;
    colArr[i3 + 1] = cg * patch;
    colArr[i3 + 2] = cb * patch;
  }

  private populateChunkGeometry(chunk: TerrainChunk, updatePositions: boolean): void {
    const { cx, cz, geometry, stitchMask } = chunk;
    const world = this.sim.world;
    const pos = geometry.attributes.position as THREE.BufferAttribute;
    const uv = geometry.attributes.uv as THREE.BufferAttribute;
    const col = geometry.attributes.color as THREE.BufferAttribute;
    const aW0 = geometry.attributes.aW0 as THREE.BufferAttribute;
    const aW1 = geometry.attributes.aW1 as THREE.BufferAttribute;
    const aShoreWet = geometry.attributes.aShoreWet as THREE.BufferAttribute;
    const aBeachSand = geometry.attributes.aBeachSand as THREE.BufferAttribute;
    const aTurf = geometry.attributes.aTurf as THREE.BufferAttribute;
    const aTurfVit = geometry.attributes.aTurfVitality as THREE.BufferAttribute;
    const aScar = geometry.attributes.aScar as THREE.BufferAttribute;

    const posArr = pos.array as Float32Array;
    const uvArr = uv.array as Float32Array;
    const colArr = col.array as Float32Array;
    const w0Arr = aW0.array as Float32Array;
    const w1Arr = aW1.array as Float32Array;
    const shoreWetArr = aShoreWet.array as Float32Array;
    const beachSandArr = aBeachSand.array as Float32Array;
    const turfArr = aTurf.array as Float32Array;
    const turfVitArr = aTurfVit.array as Float32Array;
    const scarArr = aScar.array as Float32Array;

    const baseVx = cx * CHUNK_SEGMENTS;
    const baseVz = cz * CHUNK_SEGMENTS;
    const uvScale = 1 / 3.2;

    let ptr = 0;
    for (let iz = 0; iz < VERTS_PER_SIDE; iz++) {
      const vz = baseVz + iz;
      const wz = vz * VERTEX_SPACING;

      for (let ix = 0; ix < VERTS_PER_SIDE; ix++) {
        const vx = baseVx + ix;
        const wx = vx * VERTEX_SPACING;

        const natY = sampleNaturalHeight(world, wx, wz);
        const deltaY = this.edits.getDeltaAtVertex(vx, vz);
        const y = natY + deltaY;

        if (updatePositions) {
          posArr[ptr * 3] = wx;
          posArr[ptr * 3 + 1] = y;
          posArr[ptr * 3 + 2] = wz;
          uvArr[ptr * 2] = wx * uvScale;
          uvArr[ptr * 2 + 1] = wz * uvScale;
        }

        this.writeTerrainVertexAttributes(
          ptr,
          vx,
          vz,
          wx,
          y,
          wz,
          deltaY,
          colArr,
          w0Arr,
          w1Arr,
          shoreWetArr,
          beachSandArr,
          turfArr,
          turfVitArr,
          scarArr
        );

        ptr++;
      }
    }

    // Watertight edge stitching on outer borders meeting the 8m mid-LOD ring (zero T-junction pinholes)
    if (updatePositions && stitchMask !== 0) {
      const stitchRow = (iz: number) => {
        for (let ix = 0; ix < CHUNK_SEGMENTS; ix += MID_STEP_VERTS) {
          const y0 = posArr[(iz * VERTS_PER_SIDE + ix) * 3 + 1];
          const y1 = posArr[(iz * VERTS_PER_SIDE + ix + MID_STEP_VERTS) * 3 + 1];
          for (let s = 1; s < MID_STEP_VERTS; s++) {
            const t = s / MID_STEP_VERTS;
            posArr[(iz * VERTS_PER_SIDE + ix + s) * 3 + 1] = lerp(y0, y1, t);
          }
        }
      };
      const stitchCol = (ix: number) => {
        for (let iz = 0; iz < CHUNK_SEGMENTS; iz += MID_STEP_VERTS) {
          const y0 = posArr[(iz * VERTS_PER_SIDE + ix) * 3 + 1];
          const y1 = posArr[((iz + MID_STEP_VERTS) * VERTS_PER_SIDE + ix) * 3 + 1];
          for (let s = 1; s < MID_STEP_VERTS; s++) {
            const t = s / MID_STEP_VERTS;
            posArr[((iz + s) * VERTS_PER_SIDE + ix) * 3 + 1] = lerp(y0, y1, t);
          }
        }
      };
      if (stitchMask & 1) stitchCol(0);
      if (stitchMask & 2) stitchCol(CHUNK_SEGMENTS);
      if (stitchMask & 4) stitchRow(0);
      if (stitchMask & 8) stitchRow(CHUNK_SEGMENTS);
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
    aBeachSand.needsUpdate = true;
    aTurf.needsUpdate = true;
    aTurfVit.needsUpdate = true;
    aScar.needsUpdate = true;
  }

  private buildMidChunkData(cx: number, cz: number): MidChunkData {
    const data: MidChunkData = {
      cx,
      cz,
      key: chunkKey(cx, cz),
      pos: new Float32Array(MID_VERT_COUNT * 3),
      norm: new Float32Array(MID_VERT_COUNT * 3),
      uv: new Float32Array(MID_VERT_COUNT * 2),
      col: new Float32Array(MID_VERT_COUNT * 3),
      w0: new Float32Array(MID_VERT_COUNT * 4),
      w1: new Float32Array(MID_VERT_COUNT * 4),
      shoreWet: new Float32Array(MID_VERT_COUNT),
      beachSand: new Float32Array(MID_VERT_COUNT),
      turf: new Float32Array(MID_VERT_COUNT * 4),
      turfVit: new Float32Array(MID_VERT_COUNT),
      scar: new Float32Array(MID_VERT_COUNT),
      lakeWater: null,
      riverWater: null,
    };
    this.populateMidChunkAttrs(data, true);
    data.lakeWater = this.buildMidChunkWater(cx, cz, true);
    data.riverWater = this.buildMidChunkWater(cx, cz, false);
    return data;
  }

  private populateMidChunkAttrs(mc: MidChunkData, updatePositions: boolean): void {
    const world = this.sim.world;
    const baseVx = mc.cx * CHUNK_SEGMENTS;
    const baseVz = mc.cz * CHUNK_SEGMENTS;
    const uvScale = 1 / 3.2;
    const normStep = 4.0;

    let ptr = 0;
    for (let iz = 0; iz < MID_VERTS_PER_SIDE; iz++) {
      const vz = baseVz + iz * MID_STEP_VERTS;
      const wz = vz * VERTEX_SPACING;
      for (let ix = 0; ix < MID_VERTS_PER_SIDE; ix++) {
        const vx = baseVx + ix * MID_STEP_VERTS;
        const wx = vx * VERTEX_SPACING;
        const natY = sampleNaturalHeight(world, wx, wz);
        const deltaY = this.edits.getDeltaAtVertex(vx, vz);
        const y = natY + deltaY;

        if (updatePositions) {
          mc.pos[ptr * 3] = wx;
          mc.pos[ptr * 3 + 1] = y;
          mc.pos[ptr * 3 + 2] = wz;
          mc.uv[ptr * 2] = wx * uvScale;
          mc.uv[ptr * 2 + 1] = wz * uvScale;

          // Smooth continuous analytical normal across chunk borders (zero 8m faceting or border seams)
          const hL = sampleTerrainHeight(world, this.edits, wx - normStep, wz);
          const hR = sampleTerrainHeight(world, this.edits, wx + normStep, wz);
          const hD = sampleTerrainHeight(world, this.edits, wx, wz - normStep);
          const hU = sampleTerrainHeight(world, this.edits, wx, wz + normStep);
          const nx = hL - hR;
          const ny = normStep * 2.0;
          const nz = hD - hU;
          const invLen = 1.0 / Math.hypot(nx, ny, nz);
          mc.norm[ptr * 3] = nx * invLen;
          mc.norm[ptr * 3 + 1] = ny * invLen;
          mc.norm[ptr * 3 + 2] = nz * invLen;
        }

        this.writeTerrainVertexAttributes(
          ptr,
          vx,
          vz,
          wx,
          y,
          wz,
          deltaY,
          mc.col,
          mc.w0,
          mc.w1,
          mc.shoreWet,
          mc.beachSand,
          mc.turf,
          mc.turfVit,
          mc.scar
        );
        ptr++;
      }
    }
  }

  private buildMidChunkWater(cx: number, cz: number, isLake: boolean): MidWaterData | null {
    const world = this.sim.world;
    const baseVx = cx * CHUNK_SEGMENTS;
    const baseVz = cz * CHUNK_SEGMENTS;
    const n = MID_VERT_COUNT;

    const ys = new Float32Array(n);
    const waters = new Float32Array(n);
    const dirX = new Float32Array(n);
    const dirZ = new Float32Array(n);
    const rapids = new Float32Array(n);
    const speeds = new Float32Array(n);
    const fades = new Float32Array(n);
    const active = new Uint8Array(n);
    let anyActive = false;

    for (let iz = 0; iz < MID_VERTS_PER_SIDE; iz++) {
      const vz = baseVz + iz * MID_STEP_VERTS;
      const wz = vz * VERTEX_SPACING;
      for (let ix = 0; ix < MID_VERTS_PER_SIDE; ix++) {
        const vx = baseVx + ix * MID_STEP_VERTS;
        const wx = vx * VERTEX_SPACING;
        const vi = iz * MID_VERTS_PER_SIDE + ix;
        const ty = sampleTerrainHeight(world, this.edits, wx, wz);
        ys[vi] = ty;

        if (isLake) {
          const lb = sampleLakeBasin(world, wx, wz, 10.0);
          if (lb && lb.waterY - ty > 0.015 && lb.waterY > 0.15) {
            waters[vi] = lb.waterY;
            dirX[vi] = 1;
            dirZ[vi] = 0;
            rapids[vi] = 0;
            speeds[vi] = 0.08;
            fades[vi] = 1.0;
            active[vi] = 1;
            anyActive = true;
          }
        } else {
          const rc = sampleRiverChannel(world, wx, wz);
          const lb = sampleLakeBasin(world, wx, wz, 6.0);
          if (rc && rc.waterY > 0.12 && rc.dist <= rc.halfWidth * 1.45 && (!lb || lb.signedDist > -2.0)) {
            const depth = rc.waterY - ty;
            if (depth > 0.02) {
              waters[vi] = rc.waterY;
              dirX[vi] = rc.dirX;
              dirZ[vi] = rc.dirZ;
              rapids[vi] = smoothstep(0.045, 0.135, rc.gradient);
              speeds[vi] = clamp(0.11 + rc.flow * 0.03 + rc.gradient * 1.2, 0.11, 0.42);
              const lakeFade = lb ? smoothstep(-1.5, 4.5, lb.signedDist) : 1.0;
              fades[vi] = lakeFade * smoothstep(0.12, 0.6, rc.waterY);
              if (fades[vi] > 0.02) {
                active[vi] = 1;
                anyActive = true;
              }
            }
          }
        }
      }
    }

    if (!anyActive) return null;

    const positions: number[] = [];
    const depths: number[] = [];
    const flowDirs: number[] = [];
    const rapidArr: number[] = [];
    const flowSpeeds: number[] = [];
    const junctionFades: number[] = [];
    const indices: number[] = [];
    const remap = new Int32Array(n).fill(-1);

    const ensureV = (vi: number, fallbackWaterY: number): number => {
      if (remap[vi] >= 0) return remap[vi];
      const iz = Math.floor(vi / MID_VERTS_PER_SIDE);
      const ix = vi - iz * MID_VERTS_PER_SIDE;
      const wx = (baseVx + ix * MID_STEP_VERTS) * VERTEX_SPACING;
      const wz = (baseVz + iz * MID_STEP_VERTS) * VERTEX_SPACING;
      const wy = active[vi] ? waters[vi] : fallbackWaterY;
      const depth = active[vi] ? Math.max(0.0, wy - ys[vi]) : 0.0;
      const out = positions.length / 3;
      remap[vi] = out;
      positions.push(wx, wy + (isLake ? 0.02 : 0.03), wz);
      depths.push(depth);
      flowDirs.push(active[vi] ? dirX[vi] : 1, active[vi] ? dirZ[vi] : 0);
      rapidArr.push(active[vi] ? rapids[vi] : 0);
      flowSpeeds.push(active[vi] ? speeds[vi] : 0.12);
      junctionFades.push(active[vi] ? fades[vi] : 0.0);
      return out;
    };

    for (let iz = 0; iz < MID_CHUNK_SEGMENTS; iz++) {
      for (let ix = 0; ix < MID_CHUNK_SEGMENTS; ix++) {
        const a = iz * MID_VERTS_PER_SIDE + ix;
        const b = a + 1;
        const c = a + MID_VERTS_PER_SIDE;
        const d = c + 1;
        if (!active[a] && !active[b] && !active[c] && !active[d]) continue;
        const refY = active[a] ? waters[a] : active[b] ? waters[b] : active[c] ? waters[c] : waters[d];
        const ia = ensureV(a, refY);
        const ib = ensureV(b, refY);
        const ic = ensureV(c, refY);
        const id = ensureV(d, refY);
        indices.push(ia, ic, ib, ib, ic, id);
      }
    }

    if (indices.length === 0) return null;
    return {
      positions,
      depths,
      flowDirs,
      rapids: rapidArr,
      flowSpeeds,
      junctionFades,
      indices,
    };
  }

  private packMidLodMeshes(updateGeometryAndWater: boolean): void {
    const geo = this.midLodMesh.geometry;
    const posAttr = geo.attributes.position as THREE.BufferAttribute;
    const normAttr = geo.attributes.normal as THREE.BufferAttribute;
    const uvAttr = geo.attributes.uv as THREE.BufferAttribute;
    const colAttr = geo.attributes.color as THREE.BufferAttribute;
    const w0Attr = geo.attributes.aW0 as THREE.BufferAttribute;
    const w1Attr = geo.attributes.aW1 as THREE.BufferAttribute;
    const wetAttr = geo.attributes.aShoreWet as THREE.BufferAttribute;
    const sandAttr = geo.attributes.aBeachSand as THREE.BufferAttribute;
    const turfAttr = geo.attributes.aTurf as THREE.BufferAttribute;
    const turfVitAttr = geo.attributes.aTurfVitality as THREE.BufferAttribute;
    const scarAttr = geo.attributes.aScar as THREE.BufferAttribute;
    const idxAttr = geo.index as THREE.BufferAttribute;

    const posArr = posAttr.array as Float32Array;
    const normArr = normAttr.array as Float32Array;
    const uvArr = uvAttr.array as Float32Array;
    const colArr = colAttr.array as Float32Array;
    const w0Arr = w0Attr.array as Float32Array;
    const w1Arr = w1Attr.array as Float32Array;
    const wetArr = wetAttr.array as Float32Array;
    const sandArr = sandAttr.array as Float32Array;
    const turfArr = turfAttr.array as Float32Array;
    const turfVitArr = turfVitAttr.array as Float32Array;
    const scarArr = scarAttr.array as Float32Array;
    const idxArr = idxAttr.array as Uint16Array;

    let chunkIdx = 0;
    let idxPtr = 0;
    for (const mc of this.midChunks.values()) {
      if (chunkIdx >= MAX_MID_CHUNKS) break;
      const vBase = chunkIdx * MID_VERT_COUNT;

      if (updateGeometryAndWater) {
        posArr.set(mc.pos, vBase * 3);
        normArr.set(mc.norm, vBase * 3);
        uvArr.set(mc.uv, vBase * 2);
        for (let iz = 0; iz < MID_CHUNK_SEGMENTS; iz++) {
          for (let ix = 0; ix < MID_CHUNK_SEGMENTS; ix++) {
            const a = vBase + iz * MID_VERTS_PER_SIDE + ix;
            const b = a + 1;
            const c = a + MID_VERTS_PER_SIDE;
            const d = c + 1;
            if ((ix + iz) % 2 === 0) {
              idxArr[idxPtr++] = a;
              idxArr[idxPtr++] = c;
              idxArr[idxPtr++] = b;
              idxArr[idxPtr++] = b;
              idxArr[idxPtr++] = c;
              idxArr[idxPtr++] = d;
            } else {
              idxArr[idxPtr++] = a;
              idxArr[idxPtr++] = c;
              idxArr[idxPtr++] = d;
              idxArr[idxPtr++] = a;
              idxArr[idxPtr++] = d;
              idxArr[idxPtr++] = b;
            }
          }
        }
      }

      colArr.set(mc.col, vBase * 3);
      w0Arr.set(mc.w0, vBase * 4);
      w1Arr.set(mc.w1, vBase * 4);
      wetArr.set(mc.shoreWet, vBase);
      sandArr.set(mc.beachSand, vBase);
      turfArr.set(mc.turf, vBase * 4);
      turfVitArr.set(mc.turfVit, vBase);
      scarArr.set(mc.scar, vBase);
      chunkIdx++;
    }

    if (updateGeometryAndWater) {
      posAttr.needsUpdate = true;
      normAttr.needsUpdate = true;
      uvAttr.needsUpdate = true;
      idxAttr.needsUpdate = true;
      geo.setDrawRange(0, idxPtr);
      this.rebuildMergedMidWater(this.midLakeMesh, true);
      this.rebuildMergedMidWater(this.midRiverMesh, false);
    }
    colAttr.needsUpdate = true;
    w0Attr.needsUpdate = true;
    w1Attr.needsUpdate = true;
    wetAttr.needsUpdate = true;
    sandAttr.needsUpdate = true;
    turfAttr.needsUpdate = true;
    turfVitAttr.needsUpdate = true;
    scarAttr.needsUpdate = true;
  }

  private rebuildMergedMidWater(targetMesh: THREE.Mesh, isLake: boolean): void {
    const positions: number[] = [];
    const depths: number[] = [];
    const flowDirs: number[] = [];
    const rapids: number[] = [];
    const flowSpeeds: number[] = [];
    const junctionFades: number[] = [];
    const indices: number[] = [];

    for (const mc of this.midChunks.values()) {
      const w = isLake ? mc.lakeWater : mc.riverWater;
      if (!w) continue;
      const vOffset = positions.length / 3;
      for (let i = 0; i < w.positions.length; i++) positions.push(w.positions[i]);
      for (let i = 0; i < w.depths.length; i++) depths.push(w.depths[i]);
      for (let i = 0; i < w.flowDirs.length; i++) flowDirs.push(w.flowDirs[i]);
      for (let i = 0; i < w.rapids.length; i++) rapids.push(w.rapids[i]);
      for (let i = 0; i < w.flowSpeeds.length; i++) flowSpeeds.push(w.flowSpeeds[i]);
      for (let i = 0; i < w.junctionFades.length; i++) junctionFades.push(w.junctionFades[i]);
      for (let i = 0; i < w.indices.length; i++) indices.push(w.indices[i] + vOffset);
    }

    targetMesh.geometry.dispose();
    if (indices.length === 0) {
      targetMesh.geometry = new THREE.BufferGeometry();
      targetMesh.visible = false;
      return;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('aWaterDepth', new THREE.Float32BufferAttribute(depths, 1));
    geo.setAttribute('aFlowDir', new THREE.Float32BufferAttribute(flowDirs, 2));
    geo.setAttribute('aRapid', new THREE.Float32BufferAttribute(rapids, 1));
    geo.setAttribute('aFlowSpeed', new THREE.Float32BufferAttribute(flowSpeeds, 1));
    geo.setAttribute('aJunctionFade', new THREE.Float32BufferAttribute(junctionFades, 1));
    geo.setIndex(indices);
    geo.computeBoundingSphere();
    targetMesh.geometry = geo;
    targetMesh.visible = true;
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

    const pushGroundedLobe = (
      variant: number,
      lobeX: number,
      lobeZ: number,
      baseSink: number,
      rx: number,
      ry: number,
      rz: number,
      sx: number,
      sy: number,
      sz: number,
      tint: number,
      sc: number,
      isSecondary: boolean
    ): THREE.Matrix4 | null => {
      if (isSecondary) {
        const rcL = sampleRiverChannel(world, lobeX, lobeZ);
        if (rcL && rcL.dist < rcL.halfWidth * 0.96) return null;
        const lbL = sampleLakeBasin(world, lobeX, lobeZ);
        if (lbL && lbL.signedDist < 1.4) return null;
      }

      const probeR = baseRadii[variant] * sc * Math.max(sx, sz) * 0.62;
      const centerY = sampleNaturalHeight(world, lobeX, lobeZ);
      const minEdgeY = Math.min(
        centerY,
        sampleNaturalHeight(world, lobeX + probeR, lobeZ),
        sampleNaturalHeight(world, lobeX - probeR, lobeZ),
        sampleNaturalHeight(world, lobeX, lobeZ + probeR),
        sampleNaturalHeight(world, lobeX, lobeZ - probeR)
      );
      const slopeDrop = centerY - minEdgeY;
      if (minEdgeY < 1.2 || slopeDrop > 2.4 * sc) return null;

      // Anchor below the lowest footprint perimeter point so sloped boulder edges never hover
      const sink = (baseSink + clamp(slopeDrop * 0.35, 0, 0.72)) * sc;
      _pos.set(lobeX, minEdgeY - sink, lobeZ);
      _euler.set(rx, ry, rz);
      _quat.setFromEuler(_euler);
      _scale.set(sx * sc, sy * sc, sz * sc);
      const worldMat = new THREE.Matrix4().compose(_pos, _quat, _scale);
      deposits.push({ variant, matrix: worldMat, tint });

      const colR = baseRadii[variant] * sc * Math.max(sx, sz) * 0.82;
      colliders.push({ x: lobeX, y: minEdgeY - sink, z: lobeZ, radius: colR });
      return worldMat;
    };

    const pushOreChild = (
      parentMat: THREE.Matrix4,
      lx: number,
      ly: number,
      lz: number,
      rx: number,
      ry: number,
      rz: number,
      sx: number,
      sy: number,
      sz: number,
      tint: number
    ) => {
      _pos.set(lx, ly, lz);
      _euler.set(rx, ry, rz);
      _quat.setFromEuler(_euler);
      _scale.set(sx, sy, sz);
      _childMat.compose(_pos, _quat, _scale);
      const worldMat = new THREE.Matrix4().multiplyMatrices(parentMat, _childMat);
      deposits.push({ variant: -1, matrix: worldMat, tint });
    };

    for (let k = 0; k < maxAttempts; k++) {
      const roll = hash2D(cx * 13 + k, cz * 29 + k * 7, seed + 555);
      if (roll > density * (isRockyOrBank ? 1.15 : 0.72)) continue;

      const rx = hash2D(cx * 19 + k, cz * 37, seed + 111);
      const rz = hash2D(cx * 41, cz * 17 + k, seed + 222);
      const wx = cx * CHUNK_SIZE + 5 + rx * (CHUNK_SIZE - 10);
      const wz = cz * CHUNK_SIZE + 5 + rz * (CHUNK_SIZE - 10);

      // Probe local slope around candidate centre so boulders skip steep carved bank shoulders & cliffs
      const natY = sampleNaturalHeight(world, wx, wz);
      if (natY < 2.2) continue;
      const hXP = sampleNaturalHeight(world, wx + 2.4, wz);
      const hXM = sampleNaturalHeight(world, wx - 2.4, wz);
      const hZP = sampleNaturalHeight(world, wx, wz + 2.4);
      const hZM = sampleNaturalHeight(world, wx, wz - 2.4);
      const localSlope = Math.hypot((hXP - hXM) / 4.8, (hZP - hZM) / 4.8);
      if (localSlope > 0.78) continue;

      // Keep boulders out of active river channels, steep river bank shoulders, and inland lake bowls
      const rc = sampleRiverChannel(world, wx, wz);
      if (rc && (rc.dist < rc.halfWidth * 1.10 || (rc.dist < rc.halfWidth * 1.65 && localSlope > 0.28))) continue;
      const lb = sampleLakeBasin(world, wx, wz);
      if (lb && (lb.signedDist < 2.4 || (lb.signedDist < 5.8 && localSlope > 0.28))) continue;

      const sc = 0.8 + hash2D(cx + k * 3, cz - k * 5, seed + 333) * 0.95;
      const yaw = hash2D(cx, cz + k, seed + 444) * Math.PI * 2;
      const cosY = Math.cos(yaw);
      const sinY = Math.sin(yaw);
      const tint = 0.84 + hash2D(cx * 5 + k, cz * 9, seed + 612) * 0.28;
      const isOreRich = hash2D(cx * 7 + k, cz * 11, seed + 777) > 0.36;

      // Ground primary lobe directly to its footprint terrain height
      const primaryMat = pushGroundedLobe(k % 3, wx, wz, 0.56, 0, yaw, 0, 1, 1, 1, tint, sc, false);
      if (!primaryMat) continue;

      // Ground each flanking lobe independently at its exact rotated world (wx, wz)
      const l1x = wx + (1.25 * cosY + 0.48 * sinY) * sc;
      const l1z = wz + (-1.25 * sinY + 0.48 * cosY) * sc;
      pushGroundedLobe((k + 1) % 3, l1x, l1z, 0.62, 0.18, yaw + 1.1, -0.16, 0.86, 0.88, 0.84, tint * 0.94, sc, true);

      const l2x = wx + (-1.08 * cosY - 0.66 * sinY) * sc;
      const l2z = wz + (1.08 * sinY - 0.66 * cosY) * sc;
      pushGroundedLobe((k + 2) % 3, l2x, l2z, 0.64, -0.16, yaw + 2.4, 0.24, 0.8, 0.84, 0.88, tint * 0.91, sc, true);

      if (isOreRich) {
        const primaryR = baseRadii[k % 3] * 0.48;
        pushOreChild(primaryMat, primaryR * 0.55, primaryR * 0.42, -primaryR * 0.28, 0.35, 0.8, -0.42, 0.92, 0.85, 0.9, 1.0);
        pushOreChild(primaryMat, -primaryR * 0.58, -primaryR * 0.34, primaryR * 0.52, -0.42, 1.9, 0.48, 1.05, 0.92, 1.0, 0.96);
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

  private rebuildGrassTuftsOnly(camX: number, camZ: number): void {
    this.lastTuftCamX = camX;
    this.lastTuftCamZ = camZ;
    const nearTufts: Array<{ dist2: number; slots: GrassTuftSlot[] }> = [];
    const nearCattails: Array<{ dist2: number; slots: CattailSlot[] }> = [];
    for (const chunk of this.chunks.values()) {
      const chunkCenterX = (chunk.cx + 0.5) * CHUNK_SIZE;
      const chunkCenterZ = (chunk.cz + 0.5) * CHUNK_SIZE;
      const dx = chunkCenterX - camX;
      const dz = chunkCenterZ - camZ;
      const dist2 = dx * dx + dz * dz;
      // Cover inner 74m grass radius cleanly (chunk centre within ~122m of camera)
      if (chunk.tuftSlots.length > 0 && Math.abs(dx) <= 122 && Math.abs(dz) <= 122) {
        nearTufts.push({ dist2, slots: chunk.tuftSlots });
      }
      // Cover inner 114m emergent cattail radius cleanly (chunk centre within ~156m of camera)
      if (chunk.cattailSlots.length > 0 && Math.abs(dx) <= 156 && Math.abs(dz) <= 156) {
        nearCattails.push({ dist2, slots: chunk.cattailSlots });
      }
    }
    nearTufts.sort((a, b) => a.dist2 - b.dist2);
    this.grassTufts.rebuildInstances(
      this.sim,
      this.edits,
      nearTufts.map((c) => c.slots),
      camX,
      camZ
    );
    nearCattails.sort((a, b) => a.dist2 - b.dist2);
    this.cattailFlora.rebuildInstances(
      this.sim,
      nearCattails.map((c) => c.slots),
      camX,
      camZ
    );
  }

  private rebuildFloraInstances(): void {
    const camX = Number.isFinite(this.lastTuftCamX)
      ? this.lastTuftCamX
      : (this.lastCenterCx + 0.5) * CHUNK_SIZE;
    const camZ = Number.isFinite(this.lastTuftCamZ)
      ? this.lastTuftCamZ
      : (this.lastCenterCz + 0.5) * CHUNK_SIZE;

    const nearPlantains: Array<{ dist2: number; slots: PlantainSlot[] }> = [];
    for (const chunk of this.chunks.values()) {
      const dx = chunk.cx - this.lastCenterCx;
      const dz = chunk.cz - this.lastCenterCz;
      const dist2 = dx * dx + dz * dz;
      // Crisp 3D plantains across inner 5x5 chunks (+/-160m)
      if (Math.abs(dx) <= 2 && Math.abs(dz) <= 2 && chunk.plantainSlots.length > 0) {
        nearPlantains.push({ dist2, slots: chunk.plantainSlots });
      }
    }
    nearPlantains.sort((a, b) => a.dist2 - b.dist2);
    this.plantainFlora.rebuildInstances(
      this.sim,
      nearPlantains.map((c) => c.slots),
      this.edits
    );
    this.rebuildGrassTuftsOnly(camX, camZ);
    this.lastFloraVersion = this.sim.flora.version;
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
    this.midChunks.clear();
    this.terrainMeshes.length = 0;
    this.group.remove(this.midLodMesh);
    this.midLodMesh.geometry.dispose();
    this.group.remove(this.midLakeMesh);
    this.midLakeMesh.geometry.dispose();
    this.group.remove(this.midRiverMesh);
    this.midRiverMesh.geometry.dispose();
    this.terrainMaterial.dispose();
    this.midTerrainMaterial.dispose();
    for (const im of this.rockInstanced) {
      this.group.remove(im);
      im.dispose();
    }
    this.group.remove(this.oreInstanced);
    this.oreInstanced.dispose();
    this.group.remove(this.plantainFlora.group);
    this.plantainFlora.dispose();
    this.group.remove(this.grassTufts.group);
    this.grassTufts.dispose();
    this.group.remove(this.cattailFlora.group);
    this.cattailFlora.dispose();
    for (const g of this.rockGeos) g.dispose();
    this.oreShardGeo.dispose();
    this.rockMat.dispose();
    this.oreMat.dispose();
    this.group.remove(this.horizonMesh);
    this.horizonMesh.geometry.dispose();
    this.horizonMat.dispose();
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
