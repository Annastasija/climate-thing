// Lightweight InstancedMesh renderer for Broadleaf Plantain (Plantago major).
// Renders basal rosettes (6 cupped, parallel-ribbed oval leaves) + central flower/seed stalks
// in just 2 draw calls total, firmly grounded to terrain slope normals with vertex-shader wind sway.

import * as THREE from 'three';
import { ClimateSim, bilerp } from '../sim/climateSim';
import { PlantainStage } from '../sim/floraSim';
import { clamp, hash2D, lerp } from '../sim/noise';
import { TerrainEditStore, VERTEX_SPACING } from '../sim/terrainEdits';
import { CELL_SIZE, GRID_SIZE, WORLD_SIZE, idx } from '../sim/worldGen';
import {
  sampleCoastalSandFactor,
  sampleLakeBasin,
  sampleRiverChannel,
  sampleTerrainHeight,
} from '../sim/worldQuery';

const MAX_ROSETTE_INSTANCES = 9600;
const MAX_STALK_INSTANCES = 7200;

/**
 * Samples the exact rendered height on ChunkedTerrain's 2m vertex grid (matching its
 * deterministic diagonal triangle split) so ground-hugging rosettes sit 100% flush
 * on the 3D terrain mesh without sinking under convex ridges or hovering in troughs.
 */
export function sampleMeshTriangleHeight(
  sim: ClimateSim,
  edits: TerrainEditStore,
  wx: number,
  wz: number
): number {
  const world = sim.world;
  const gx = Math.floor(wx / VERTEX_SPACING);
  const gz = Math.floor(wz / VERTEX_SPACING);
  const x0 = gx * VERTEX_SPACING;
  const z0 = gz * VERTEX_SPACING;
  const u = clamp((wx - x0) / VERTEX_SPACING, 0, 1);
  const v = clamp((wz - z0) / VERTEX_SPACING, 0, 1);

  const h00 = sampleTerrainHeight(world, edits, x0, z0);
  const h10 = sampleTerrainHeight(world, edits, x0 + VERTEX_SPACING, z0);
  const h01 = sampleTerrainHeight(world, edits, x0, z0 + VERTEX_SPACING);
  const h11 = sampleTerrainHeight(world, edits, x0 + VERTEX_SPACING, z0 + VERTEX_SPACING);

  // Match createSharedChunkIndices checkerboard diagonal parity
  if (((gx + gz) & 1) === 0) {
    // Diagonal (0,1)-(1,0): tri (00,01,10) when u + v <= 1, else tri (10,01,11)
    if (u + v <= 1.0) {
      return h00 + (h10 - h00) * u + (h01 - h00) * v;
    }
    return h11 + (h01 - h11) * (1 - u) + (h10 - h11) * (1 - v);
  }
  // Diagonal (0,0)-(1,1): tri (00,01,11) when u <= v, else tri (00,11,10)
  if (u <= v) {
    return h00 + (h11 - h01) * u + (h01 - h00) * v;
  }
  return h00 + (h10 - h00) * u + (h11 - h10) * v;
}

export interface PlantainSlot {
  x: number;
  y: number;
  z: number;
  nx: number;
  ny: number;
  nz: number;
  yaw: number;
  baseScale: number;
  jitter: number;
  /** Threshold (0..1) so sparse cover renders only core colony plants while lush cover fills out patches */
  densityThreshold: number;
  cellIdx: number;
  gx: number;
  gz: number;
}

export interface BoulderAvoid {
  x: number;
  z: number;
  radius: number;
}

const _up = new THREE.Vector3(0, 1, 0);
const _norm = new THREE.Vector3();
const _stalkUp = new THREE.Vector3();
const _pos = new THREE.Vector3();
const _scale = new THREE.Vector3();
const _qSlope = new THREE.Quaternion();
const _qYaw = new THREE.Quaternion();
const _qTilt = new THREE.Quaternion();
const _qFinal = new THREE.Quaternion();
const _mat = new THREE.Matrix4();
const _col = new THREE.Color();
const _tiltAxis = new THREE.Vector3(1, 0, 0);

/**
 * Generates a crisp 64x64 procedural botanical leaf texture with the signature 5-7 parallel
 * arcuate longitudinal ribs of Broadleaf Plantain (Plantago major).
 */
function createPlantainLeafTexture(): THREE.CanvasTexture {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const d = img.data;

  for (let y = 0; y < size; y++) {
    const v = y / (size - 1); // 0 = base petiole, 1 = leaf tip
    for (let x = 0; x < size; x++) {
      const u = (x / (size - 1)) * 2 - 1; // -1..+1 across leaf width
      // Characteristic arcuate parallel ribs converging at base and tip
      const ribWave = Math.cos(u * Math.PI * 5.0);
      const ribCrest = Math.pow(Math.max(0, ribWave), 2.0);
      const midrib = Math.exp(-u * u * 30.0);
      const grain = (hash2D(x * 3, y * 5, 731) - 0.5) * 0.07;
      // Deeper shade at petiole crown, luminous blade center, distinct light-green parallel ribs
      const lengthShade = lerp(0.70, 1.08, Math.sin(v * Math.PI * 0.80));
      const edgeShade = 1.0 - Math.pow(Math.abs(u), 2.8) * 0.18;
      const ribShade = 0.86 + ribCrest * 0.22 - midrib * 0.10;
      const val = clamp((lengthShade * edgeShade * ribShade + grain) * 242, 110, 255);

      const p = (y * size + x) * 4;
      d[p] = clamp(Math.round(val * 0.94), 0, 255);
      d[p + 1] = clamp(Math.round(val), 0, 255);
      d[p + 2] = clamp(Math.round(val * 0.86), 0, 255);
      d[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Builds a low-poly botanical basal rosette of 6 broad, slightly cupped oval leaves with
 * parallel rib shading and per-vertex aSwayWeight (0 at crown root, 1 at outer leaf tips).
 */
function createPlantainRosetteGeometry(): THREE.BufferGeometry {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const colors: number[] = [];
  const swayWeights: number[] = [];
  const indices: number[] = [];

  // 4 broad ground-hugging outer leaves + 2 slightly steeper inner leaves in phyllotaxis spiral
  const leaves = [
    { angle: 0.12, length: 0.42, width: 0.26, pitch: 0.28, arch: 0.072, yOff: 0.022 },
    { angle: 1.68, length: 0.40, width: 0.25, pitch: 0.26, arch: 0.066, yOff: 0.024 },
    { angle: 3.24, length: 0.43, width: 0.27, pitch: 0.25, arch: 0.068, yOff: 0.020 },
    { angle: 4.82, length: 0.39, width: 0.24, pitch: 0.30, arch: 0.074, yOff: 0.026 },
    { angle: 0.94, length: 0.31, width: 0.20, pitch: 0.52, arch: 0.056, yOff: 0.032 },
    { angle: 3.98, length: 0.30, width: 0.19, pitch: 0.56, arch: 0.054, yOff: 0.034 },
  ];

  // Longitudinal stations along leaf blade (narrow petiole -> broad oval -> rounded tip)
  const tStops = [0.0, 0.22, 0.56, 0.84, 1.0];
  const wStops = [0.15, 0.82, 1.0, 0.70, 0.20];
  const uStops = [-1.0, -0.5, 0.0, 0.5, 1.0];

  const rows = tStops.length;
  const cols = uStops.length;

  for (let l = 0; l < leaves.length; l++) {
    const lf = leaves[l];
    const cosA = Math.cos(lf.angle);
    const sinA = Math.sin(lf.angle);
    const baseVert = positions.length / 3;
    const leafTone = l >= 4 ? 1.08 : 0.93 + (l % 2) * 0.07;

    for (let r = 0; r < rows; r++) {
      const t = tStops[r];
      const halfW = lf.width * 0.5 * wStops[r];
      const forward = 0.02 + t * lf.length;
      // Gently rising petiole that arches smoothly outward across the blade
      const archY = lf.yOff + Math.sin(t * Math.PI * 0.82) * lf.arch + t * Math.sin(lf.pitch) * lf.length * 0.45;

      for (let c = 0; c < cols; c++) {
        const u = uStops[c];
        const lat = u * halfW;
        // Authentic cupped cross-section: blade edges curve gently upward relative to midrib
        const cupY = (u * u) * 0.032 * wStops[r];
        const localY = archY + cupY;

        const wx = forward * cosA - lat * sinA;
        const wz = forward * sinA + lat * cosA;
        positions.push(wx, localY, wz);
        normals.push(0, 1, 0); // recomputed smoothly below
        uvs.push(u * 0.5 + 0.5, t);

        // Parallel vein shading + deeper crown shadow
        const rib = c === 2 ? 0.86 : c === 1 || c === 3 ? 1.06 : 0.94;
        const crownFade = lerp(0.70, 1.06, Math.pow(t, 0.55));
        const shade = clamp(leafTone * rib * crownFade, 0.52, 1.16);
        colors.push(shade, shade, shade);

        // Crown stays anchored to soil (0), outer blade tips sway gently in gusts
        swayWeights.push(clamp(t * t * 0.85 + Math.abs(u) * t * 0.15, 0, 1));
      }
    }

    // Counter-clockwise top-face winding so computed vertex normals face strictly +Y (sunlit top)
    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const a = baseVert + r * cols + c;
        const b = a + 1;
        const d = a + cols;
        const e = d + 1;
        indices.push(a, b, d, b, e, d);
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geo.setAttribute('aSwayWeight', new THREE.Float32BufferAttribute(swayWeights, 1));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds a slender pair of upright Broadleaf Plantain flower/seed spikes (scapes)
 * with narrow cylindrical spike heads rising from the basal rosette crown.
 */
function createPlantainStalkGeometry(): THREE.BufferGeometry {
  const positions: number[] = [];
  const colors: number[] = [];
  const swayWeights: number[] = [];
  const indices: number[] = [];

  const scapes = [
    { ox: 0.018, oz: -0.012, leanX: 0.036, leanZ: 0.022, height: 0.56, radius: 0.013 },
    { ox: -0.025, oz: 0.018, leanX: -0.062, leanZ: 0.038, height: 0.43, radius: 0.011 },
  ];

  // Height rings: slender stem base -> spike base -> dense bumpy spike head -> tapered tip
  const hFrac = [0.0, 0.38, 0.46, 0.64, 0.84, 1.0];
  const rMult = [1.05, 0.72, 1.55, 1.72, 1.38, 0.25];
  const cMult = [0.74, 0.84, 1.05, 1.12, 1.04, 0.92];
  const sides = 4;

  for (let s = 0; s < scapes.length; s++) {
    const sc = scapes[s];
    const baseVert = positions.length / 3;

    for (let r = 0; r < hFrac.length; r++) {
      const t = hFrac[r];
      const y = t * sc.height;
      const cx = sc.ox + sc.leanX * t * t;
      const cz = sc.oz + sc.leanZ * t * t;
      const rad = sc.radius * rMult[r];
      const shade = cMult[r] * (s === 0 ? 1.0 : 0.93);
      const sway = Math.pow(t, 1.55);

      for (let k = 0; k < sides; k++) {
        const ang = (k / sides) * Math.PI * 2 + r * 0.35;
        positions.push(cx + Math.cos(ang) * rad, y, cz + Math.sin(ang) * rad);
        colors.push(shade, shade, shade);
        swayWeights.push(sway);
      }
    }

    for (let r = 0; r < hFrac.length - 1; r++) {
      const rowA = baseVert + r * sides;
      const rowB = rowA + sides;
      for (let k = 0; k < sides; k++) {
        const kNext = (k + 1) % sides;
        indices.push(rowA + k, rowB + k, rowA + kNext, rowA + kNext, rowB + k, rowB + kNext);
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geo.setAttribute('aSwayWeight', new THREE.Float32BufferAttribute(swayWeights, 1));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Patches a MeshStandardMaterial with world-space travelling wind sway (driven by smoothly
 * lerped uWindVec and steadily accumulated uWindTime) plus rain wetness darkening.
 */
function applyFloraWindShader(
  mat: THREE.MeshStandardMaterial,
  windVecUniform: { value: THREE.Vector2 },
  windTimeUniform: { value: number },
  wetnessUniform: { value: number },
  swayAmplitude: number,
  cacheKey: string
): void {
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uWindVec = windVecUniform;
    shader.uniforms.uWindTime = windTimeUniform;
    shader.uniforms.uWetness = wetnessUniform;
    shader.uniforms.uSwayAmp = { value: swayAmplitude };

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        attribute float aSwayWeight;
        uniform vec2 uWindVec;
        uniform float uWindTime;
        uniform float uSwayAmp;`
      )
      .replace(
        '#include <project_vertex>',
        `vec4 mvPosition = vec4( transformed, 1.0 );
        #ifdef USE_INSTANCING
          mvPosition = instanceMatrix * mvPosition;
          vec2 instXZ = vec2(instanceMatrix[3][0], instanceMatrix[3][2]);
        #else
          vec2 instXZ = vec2(0.0);
        #endif

        float windSpd = length(uWindVec);
        vec2 windDir = windSpd > 0.15 ? uWindVec / windSpd : vec2(0.92, 0.39);
        float gustStrength = clamp(0.18 + windSpd * 0.085, 0.18, 1.65);
        float wavePhase = dot(instXZ, windDir) * 0.24 - uWindTime * 2.35;
        float gust = sin(wavePhase) * 0.62 + sin(wavePhase * 1.93 + instXZ.x * 0.17 - instXZ.y * 0.13) * 0.38;
        float flutter = sin(uWindTime * 3.8 + instXZ.x * 0.81 + instXZ.y * 0.67) * 0.22;

        float bend = aSwayWeight * uSwayAmp * gustStrength;
        vec2 horizDisp = windDir * (0.38 + gust * 0.62) * bend + vec2(-windDir.y, windDir.x) * flutter * bend;
        mvPosition.x += horizDisp.x;
        mvPosition.z += horizDisp.y;
        mvPosition.y -= length(horizDisp) * 0.16;

        mvPosition = modelViewMatrix * mvPosition;
        gl_Position = projectionMatrix * mvPosition;`
      );

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform float uWetness;`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        diffuseColor.rgb *= 1.0 - uWetness * 0.18;`
      );
  };
  mat.customProgramCacheKey = () => cacheKey;
}

export class PlantainFloraRenderer {
  public readonly group = new THREE.Group();

  private readonly rosetteGeo: THREE.BufferGeometry;
  private readonly stalkGeo: THREE.BufferGeometry;
  private readonly leafTex: THREE.CanvasTexture;
  private readonly rosetteMat: THREE.MeshStandardMaterial;
  private readonly stalkMat: THREE.MeshStandardMaterial;
  private readonly rosetteMesh: THREE.InstancedMesh;
  private readonly stalkMesh: THREE.InstancedMesh;

  private readonly windVecUniform = { value: new THREE.Vector2(4, 1) };
  private readonly windTimeUniform = { value: 0 };
  private readonly wetnessUniform = { value: 0 };

  private smoothWindX = 4.0;
  private smoothWindZ = 1.0;
  private windInitialized = false;

  constructor(isSoftwareGl: boolean) {
    this.rosetteGeo = createPlantainRosetteGeometry();
    this.stalkGeo = createPlantainStalkGeometry();
    this.leafTex = createPlantainLeafTexture();

    this.rosetteMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: this.leafTex,
      vertexColors: true,
      roughness: 0.86,
      metalness: 0.0,
      side: THREE.DoubleSide,
    });
    applyFloraWindShader(
      this.rosetteMat,
      this.windVecUniform,
      this.windTimeUniform,
      this.wetnessUniform,
      0.045,
      'epoch-plantain-rosette-v1'
    );

    this.stalkMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.88,
      metalness: 0.0,
    });
    applyFloraWindShader(
      this.stalkMat,
      this.windVecUniform,
      this.windTimeUniform,
      this.wetnessUniform,
      0.115,
      'epoch-plantain-stalk-v1'
    );

    this.rosetteMesh = new THREE.InstancedMesh(
      this.rosetteGeo,
      this.rosetteMat,
      MAX_ROSETTE_INSTANCES
    );
    this.rosetteMesh.count = 0;
    this.rosetteMesh.castShadow = false;
    this.rosetteMesh.receiveShadow = !isSoftwareGl;
    this.rosetteMesh.frustumCulled = false;
    this.group.add(this.rosetteMesh);

    this.stalkMesh = new THREE.InstancedMesh(this.stalkGeo, this.stalkMat, MAX_STALK_INSTANCES);
    this.stalkMesh.count = 0;
    this.stalkMesh.castShadow = false;
    this.stalkMesh.receiveShadow = !isSoftwareGl;
    this.stalkMesh.frustumCulled = false;
    this.group.add(this.stalkMesh);
  }

  public setWetness(wetness: number): void {
    this.wetnessUniform.value = wetness;
    this.rosetteMat.roughness = 0.88 - wetness * 0.22;
    this.stalkMat.roughness = 0.90 - wetness * 0.16;
  }

  public updateWind(dt: number, windVx: number, windVz: number): void {
    const safeDt = clamp(dt, 0, 0.1);
    if (!this.windInitialized) {
      this.smoothWindX = windVx;
      this.smoothWindZ = windVz;
      this.windInitialized = true;
    } else {
      const alpha = 1 - Math.exp(-safeDt * 1.4);
      this.smoothWindX = lerp(this.smoothWindX, windVx, alpha);
      this.smoothWindZ = lerp(this.smoothWindZ, windVz, alpha);
    }
    this.windTimeUniform.value += safeDt;
    this.windVecUniform.value.set(this.smoothWindX, this.smoothWindZ);
  }

  /**
   * Generates deterministic, naturally clumped candidate Broadleaf Plantain ground slots
   * for a 64m high-detail chunk, grounded firmly to terrain elevation & slope normal and
   * excluding river beds, lakes, sandy beaches, steep rock cliffs, and boulders.
   */
  public generateChunkSlots(
    sim: ClimateSim,
    edits: TerrainEditStore,
    cx: number,
    cz: number,
    chunkSize: number,
    boulders: BoulderAvoid[]
  ): PlantainSlot[] {
    const world = sim.world;
    const seed = world.seedInt;
    const baseWx = cx * chunkSize;
    const baseWz = cz * chunkSize;

    // Fast reject if chunk is entirely outside world bounds or entirely offshore/high alpine
    if (
      baseWx + chunkSize < 0 ||
      baseWx >= WORLD_SIZE ||
      baseWz + chunkSize < 0 ||
      baseWz >= WORLD_SIZE
    ) {
      return [];
    }

    const centerCellX = clamp(Math.floor((baseWx + chunkSize * 0.5) / CELL_SIZE), 0, GRID_SIZE - 1);
    const centerCellZ = clamp(Math.floor((baseWz + chunkSize * 0.5) / CELL_SIZE), 0, GRID_SIZE - 1);
    const centerElev = world.elevation[idx(centerCellX, centerCellZ)];
    if (centerElev < -18 || centerElev > 1220) return [];

    const slots: PlantainSlot[] = [];
    const clusterCount = 17;
    const eps = 0.75;

    for (let cl = 0; cl < clusterCount; cl++) {
      const crx = hash2D(cx * 31 + cl * 7, cz * 47 + cl * 13, seed + 8101);
      const crz = hash2D(cx * 53 + cl * 11, cz * 23 + cl * 17, seed + 8209);
      const clX = baseWx + 2.5 + crx * (chunkSize - 5.0);
      const clZ = baseWz + 2.5 + crz * (chunkSize - 5.0);

      // Cluster size: 5..11 rosettes nestled organically in clearings, riverbanks & disturbed pockets
      const countInCluster = 5 + Math.floor(hash2D(cx + cl * 19, cz - cl * 29, seed + 8317) * 7);
      const clusterRadius = 1.5 + hash2D(cx * 7 - cl, cz * 13 + cl, seed + 8423) * 3.0;

      for (let p = 0; p < countInCluster; p++) {
        const u1 = hash2D(cx * 41 + cl * 17 + p * 3, cz * 19 + cl * 31 + p * 5, seed + 8539);
        const u2 = hash2D(cx * 29 + cl * 23 + p * 7, cz * 61 + cl * 11 + p * 11, seed + 8647);
        const ang = u1 * Math.PI * 2;
        const rad = Math.sqrt(u2) * clusterRadius;
        const wx = clamp(clX + Math.cos(ang) * rad, 1, WORLD_SIZE - 2);
        const wz = clamp(clZ + Math.sin(ang) * rad, 1, WORLD_SIZE - 2);

        const y = sampleMeshTriangleHeight(sim, edits, wx, wz);
        if (y < 2.2 || y > 1100.0) continue;

        // Exclude river water channels and inland lake bowls
        const rc = sampleRiverChannel(world, wx, wz);
        if (rc && rc.dist < rc.halfWidth * 1.02) continue;
        const lb = sampleLakeBasin(world, wx, wz, 22.0);
        if (lb && lb.signedDist < 0.85) continue;

        // Compute exact micro terrain slope normal for firm grounding (zero floating edges)
        const hL = sampleTerrainHeight(world, edits, wx - eps, wz);
        const hR = sampleTerrainHeight(world, edits, wx + eps, wz);
        const hD = sampleTerrainHeight(world, edits, wx, wz - eps);
        const hU = sampleTerrainHeight(world, edits, wx, wz + eps);
        const nxRaw = hL - hR;
        const nyRaw = eps * 2.0;
        const nzRaw = hD - hU;
        const nLen = Math.hypot(nxRaw, nyRaw, nzRaw);
        const nx = nxRaw / nLen;
        const ny = nyRaw / nLen;
        const nz = nzRaw / nLen;

        // Skip steep rocky cliffs/embankments
        if (ny < 0.78) continue;

        // Exclude sandy ocean beaches (Broadleaf Plantain fails in coastal sand/salt spray)
        const localSlope = Math.hypot(nx, nz) / Math.max(0.1, ny);
        if (y < 7.8 && sampleCoastalSandFactor(world, wx, wz, y, localSlope, rc, lb) > 0.25) {
          continue;
        }

        // Keep clear of grounded boulders
        let blocked = false;
        for (let b = 0; b < boulders.length; b++) {
          const bo = boulders[b];
          const dx = wx - bo.x;
          const dz = wz - bo.z;
          const minR = bo.radius + 0.45;
          if (dx * dx + dz * dz < minR * minR) {
            blocked = true;
            break;
          }
        }
        if (blocked) continue;

        const gx = clamp(wx / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        const gz = clamp(wz / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        const cellX = clamp(Math.floor(wx / CELL_SIZE), 0, GRID_SIZE - 1);
        const cellZ = clamp(Math.floor(wz / CELL_SIZE), 0, GRID_SIZE - 1);

        const jitter = hash2D(cx * 73 + cl * 5 + p * 13, cz * 37 + cl * 7 + p * 17, seed + 8753);
        const yaw = hash2D(cx * 17 + p * 23, cz * 59 + cl * 19, seed + 8861) * Math.PI * 2;
        const baseScale = 0.80 + jitter * 0.46;
        // Core cluster members appear even at low cover; outer fringe fills in as cover rises
        const radialNorm = clamp(rad / Math.max(0.1, clusterRadius), 0, 1);
        const densityThreshold = clamp(radialNorm * 0.52 + jitter * 0.42, 0.03, 0.94);

        slots.push({
          x: wx,
          y,
          z: wz,
          nx,
          ny,
          nz,
          yaw,
          baseScale,
          jitter,
          densityThreshold,
          cellIdx: idx(cellX, cellZ),
          gx,
          gz,
        });
      }
    }

    return slots;
  }

  /**
   * Rebuilds the two InstancedMesh buffers (basal rosettes + central flower/seed stalks)
   * across active inner high-detail chunks based on live FloraSim cover, stage, and snowpack.
   */
  public rebuildInstances(
    sim: ClimateSim,
    chunkSlots: Iterable<PlantainSlot[]>,
    edits?: TerrainEditStore
  ): void {
    const flora = sim.flora;
    const coverArr = flora.plantainCover;
    const stageArr = flora.plantainStage;
    const snowArr = sim.snowDepthCm;

    let rosetteCount = 0;
    let stalkCount = 0;

    for (const slots of chunkSlots) {
      for (let i = 0; i < slots.length; i++) {
        if (rosetteCount >= MAX_ROSETTE_INSTANCES) break;
        const s = slots[i];

        // Vanish cleanly under snowpack
        const snow = bilerp(snowArr, GRID_SIZE, s.gx, s.gz);
        if (snow > 2.0) continue;

        const stage = stageArr[s.cellIdx] as PlantainStage;
        if (stage === PlantainStage.Dormant) continue;

        const cover = bilerp(coverArr, GRID_SIZE, s.gx, s.gz);
        if (cover < 0.035) continue;

        // Pioneer advantage: mowed patches or healing disturbed soil let more rosettes emerge,
        // while dense mature meadows keep plantain as authentic scattered foraging pockets
        let pioneerBoost = 0;
        if (edits) {
          const mow = edits.getMowFactor(s.x, s.z);
          const scar = edits.getScar(s.x, s.z);
          if (mow < 0.65) pioneerBoost += (0.65 - mow) * 0.32;
          if (scar > 0.05 && scar < 0.55) pioneerBoost += 0.16;
        }
        const effCover = clamp(cover * 0.92 + pioneerBoost, 0, 1);
        if (s.densityThreshold > effCover) continue;

        // Determine per-stage botanical scale, leaf tint, and stalk presence
        let sxz = s.baseScale;
        let sy = s.baseScale;
        let lr = 0.28;
        let lg = 0.54;
        let lb = 0.22;

        let hasStalk = false;
        let stalkScaleXZ = s.baseScale;
        let stalkScaleY = s.baseScale;
        let stalkTilt = 0;
        let sr = 0.55;
        let sg = 0.62;
        let sb = 0.36;

        const toneVar = 0.90 + s.jitter * 0.20;

        if (stage === PlantainStage.Sprout) {
          // Stage 1: Small, tender bright-green rosettes
          sxz *= 0.48 + s.jitter * 0.14;
          sy *= 0.52 + s.jitter * 0.14;
          lr = 0.46 * toneVar;
          lg = 0.74 * toneVar;
          lb = 0.28 * toneVar;
        } else if (stage === PlantainStage.MatureRosette) {
          // Stage 2: Full, deep-green broad leaf clusters
          sxz *= 0.96 + s.jitter * 0.18;
          sy *= 0.95 + s.jitter * 0.18;
          lr = 0.24 * toneVar;
          lg = 0.48 * toneVar;
          lb = 0.19 * toneVar;
        } else if (stage === PlantainStage.Flowering) {
          // Stage 3: Full green rosette + upright slender greenish-tan flower spikes
          sxz *= 1.02 + s.jitter * 0.18;
          sy *= 1.04 + s.jitter * 0.18;
          lr = 0.23 * toneVar;
          lg = 0.46 * toneVar;
          lb = 0.19 * toneVar;
          hasStalk = s.jitter > 0.14;
          stalkScaleY *= 0.88 + s.jitter * 0.26;
          sr = 0.54 * toneVar;
          sg = 0.60 * toneVar;
          sb = 0.34 * toneVar;
        } else if (stage === PlantainStage.Seeding) {
          // Stage 4: Slightly darker leaves + tall dry brown seed stalks
          sxz *= 0.98 + s.jitter * 0.16;
          sy *= 0.94 + s.jitter * 0.15;
          lr = 0.20 * toneVar;
          lg = 0.37 * toneVar;
          lb = 0.17 * toneVar;
          hasStalk = s.jitter > 0.10;
          stalkScaleY *= 1.06 + s.jitter * 0.28;
          stalkScaleXZ *= 1.06;
          sr = 0.48 * toneVar;
          sg = 0.33 * toneVar;
          sb = 0.20 * toneVar;
        } else if (stage === PlantainStage.Senescent) {
          // Stage 5: Yellowing/olive-ochre drooping leaves + dry broken-looking tilted brown stalks
          sxz *= 0.86 + s.jitter * 0.14;
          sy *= 0.56 + s.jitter * 0.12;
          lr = (0.58 + s.jitter * 0.12) * toneVar;
          lg = (0.50 - s.jitter * 0.06) * toneVar;
          lb = 0.20 * toneVar;
          hasStalk = s.jitter > 0.28;
          stalkScaleY *= 0.72 + s.jitter * 0.24;
          stalkTilt = 0.36 + s.jitter * 0.42; // 21..45 degrees crooked/broken lean
          sr = 0.39 * toneVar;
          sg = 0.30 * toneVar;
          sb = 0.21 * toneVar;
        } else if (stage === PlantainStage.Withered) {
          // Stage 6: Shrivelled, flattened muted brown litter before vanishing
          sxz *= 0.68 + s.jitter * 0.14;
          sy *= 0.24 + s.jitter * 0.08;
          lr = 0.34 * toneVar;
          lg = 0.27 * toneVar;
          lb = 0.20 * toneVar;
        }

        // Ground rosette firmly to terrain height & align cleanly to slope normal
        _norm.set(s.nx, s.ny, s.nz);
        _qSlope.setFromUnitVectors(_up, _norm);
        _qYaw.setFromAxisAngle(_up, s.yaw);
        _qFinal.multiplyQuaternions(_qSlope, _qYaw);

        _pos.set(s.x, s.y - 0.004, s.z);
        _scale.set(sxz, sy, sxz);
        _mat.compose(_pos, _qFinal, _scale);
        this.rosetteMesh.setMatrixAt(rosetteCount, _mat);

        _col.setRGB(clamp(lr, 0, 1), clamp(lg, 0, 1), clamp(lb, 0, 1)).convertSRGBToLinear();
        this.rosetteMesh.setColorAt(rosetteCount, _col);
        rosetteCount++;

        // Emit upright (geotropic) central flower/seed stalks for stages 3..5
        if (hasStalk && stalkCount < MAX_STALK_INSTANCES) {
          // Blend 72% vertical + 28% terrain normal so stalks grow upward toward sky even on slopes
          _stalkUp.set(s.nx * 0.28, 0.72 + s.ny * 0.28, s.nz * 0.28).normalize();
          _qSlope.setFromUnitVectors(_up, _stalkUp);
          _qFinal.multiplyQuaternions(_qSlope, _qYaw);
          if (stalkTilt > 0.01) {
            _qTilt.setFromAxisAngle(_tiltAxis, stalkTilt);
            _qFinal.multiply(_qTilt);
          }

          _pos.set(s.x, s.y - 0.01, s.z);
          _scale.set(stalkScaleXZ, stalkScaleY, stalkScaleXZ);
          _mat.compose(_pos, _qFinal, _scale);
          this.stalkMesh.setMatrixAt(stalkCount, _mat);

          _col.setRGB(clamp(sr, 0, 1), clamp(sg, 0, 1), clamp(sb, 0, 1)).convertSRGBToLinear();
          this.stalkMesh.setColorAt(stalkCount, _col);
          stalkCount++;
        }
      }
    }

    this.rosetteMesh.count = rosetteCount;
    this.rosetteMesh.instanceMatrix.needsUpdate = true;
    if (this.rosetteMesh.instanceColor) {
      this.rosetteMesh.instanceColor.needsUpdate = true;
    }

    this.stalkMesh.count = stalkCount;
    this.stalkMesh.instanceMatrix.needsUpdate = true;
    if (this.stalkMesh.instanceColor) {
      this.stalkMesh.instanceColor.needsUpdate = true;
    }
  }

  public dispose(): void {
    this.group.remove(this.rosetteMesh);
    this.group.remove(this.stalkMesh);
    this.rosetteMesh.dispose();
    this.stalkMesh.dispose();
    this.rosetteGeo.dispose();
    this.stalkGeo.dispose();
    this.leafTex.dispose();
    this.rosetteMat.dispose();
    this.stalkMat.dispose();
  }
}
