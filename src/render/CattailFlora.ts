// Single-draw-call InstancedMesh renderer for emergent Cattails / Reedmace (Typha latifolia).
// - Wading shoreline placement along inland freshwater lakes, ponds, marshes, and slow wide rivers
//   from shallow submerged beds (~0.48m below waterY) up to soggy mud banks (~0.38m above waterY),
//   strictly excluding deep open lake centres, dry hillsides, steep rocky cliffs, and saltwater beaches.
// - Deterministic world-space domain-warped noise groups stalks into thick organic reedbeds with
//   natural open coves and shoreline gaps (never a uniform picket fence).
// - Alpha-cutout 6-stage x 2-variant sprite atlas (alphaTest + alphaToCoverage, NEVER transparent:true),
//   upward-biased unflipped normals, waterline/mud root darkening, and heavier rhythmic reed wind sway.

import * as THREE from 'three';
import { ClimateSim, bilerp } from '../sim/climateSim';
import { CattailStage } from '../sim/floraSim';
import { clamp, hash2D, lerp, smoothstep } from '../sim/noise';
import { TerrainEditStore } from '../sim/terrainEdits';
import { CELL_SIZE, GRID_SIZE, WORLD_SIZE, idx } from '../sim/worldGen';
import {
  sampleCoastalSandFactor,
  sampleLakeBasin,
  sampleRiverChannel,
  sampleTerrainHeight,
} from '../sim/worldQuery';
import { BoulderAvoid, sampleMeshTriangleHeight } from './PlantainFlora';
import { ProceduralTextureSet } from './ProceduralTextures';

const MAX_CATTAIL_INSTANCES = 9600;
const CATTAIL_FADE_START = 68.0;
const CATTAIL_FADE_END = 114.0;

export interface CattailSlot {
  x: number;
  y: number;
  z: number;
  waterY: number;
  nx: number;
  ny: number;
  nz: number;
  yaw: number;
  widthRand: number;
  heightRand: number;
  jitter: number;
  variantRand: number;
  reedClump: number;
  densityThreshold: number;
  cellIdx: number;
  gx: number;
  gz: number;
}

const _up = new THREE.Vector3(0, 1, 0);
const _reedUp = new THREE.Vector3();
const _pos = new THREE.Vector3();
const _scale = new THREE.Vector3();
const _qSlope = new THREE.Quaternion();
const _qYaw = new THREE.Quaternion();
const _qFinal = new THREE.Quaternion();
const _mat = new THREE.Matrix4();
const _col = new THREE.Color();

/**
 * Builds a crossed 3-plane vertical reed cluster star (0°, 60°, 120°) with 5 height segments
 * so tall emergent cattails bow smoothly in gusts and show full volume from every camera angle.
 */
function createCattailClusterGeometry(): THREE.BufferGeometry {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const heightFracs: number[] = [];
  const indices: number[] = [];

  const planes = [0, Math.PI / 3, (Math.PI * 2) / 3];
  const segsY = 5;
  const halfW = 0.50;

  for (let p = 0; p < planes.length; p++) {
    const ang = planes[p];
    const cosA = Math.cos(ang);
    const sinA = Math.sin(ang);
    // Soft upward-biased normals prevent harsh directional crease shadows across crossed cards
    const pnx = -sinA * 0.24;
    const pnz = cosA * 0.24;
    const pny = 0.94;
    const nLen = Math.hypot(pnx, pny, pnz);
    const baseVert = positions.length / 3;

    for (let r = 0; r <= segsY; r++) {
      const v = r / segsY; // 0 = rooted bed/mud base, 1 = top of stalks/blades
      // Slight gentle splay toward top so crossed cards look fuller and more organic
      const splay = 1.0 + v * 0.08;
      for (let c = 0; c <= 1; c++) {
        const u = c;
        const xLocal = (c === 0 ? -halfW : halfW) * splay;
        positions.push(xLocal * cosA, v, xLocal * sinA);
        normals.push(pnx / nLen, pny / nLen, pnz / nLen);
        uvs.push(u, v);
        heightFracs.push(v);
      }
    }

    for (let r = 0; r < segsY; r++) {
      const rowA = baseVert + r * 2;
      const rowB = rowA + 2;
      indices.push(rowA, rowA + 1, rowB, rowA + 1, rowB + 1, rowB);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aHeightFrac', new THREE.Float32BufferAttribute(heightFracs, 1));
  geo.setIndex(indices);
  return geo;
}

export class CattailFloraRenderer {
  public readonly group = new THREE.Group();

  private readonly geo: THREE.BufferGeometry;
  private readonly mat: THREE.MeshStandardMaterial;
  private readonly mesh: THREE.InstancedMesh;

  private readonly uvRectData = new Float32Array(MAX_CATTAIL_INSTANCES * 4);
  private readonly metaData = new Float32Array(MAX_CATTAIL_INSTANCES * 3);
  private readonly slopeData = new Float32Array(MAX_CATTAIL_INSTANCES * 3);

  private readonly uvRectAttr: THREE.InstancedBufferAttribute;
  private readonly metaAttr: THREE.InstancedBufferAttribute;
  private readonly slopeAttr: THREE.InstancedBufferAttribute;

  private readonly windVecUniform = { value: new THREE.Vector2(4, 1) };
  private readonly windTimeUniform = { value: 0 };
  private readonly wetnessUniform = { value: 0 };
  private readonly sunDirUniform = { value: new THREE.Vector3(0.5, 0.7, 0.4) };
  private readonly sunColorUniform = { value: new THREE.Color(0xfff4dd) };

  private smoothWindX = 4.0;
  private smoothWindZ = 1.0;
  private windInitialized = false;

  constructor(textures: ProceduralTextureSet, isSoftwareGl: boolean) {
    this.geo = createCattailClusterGeometry();

    this.uvRectAttr = new THREE.InstancedBufferAttribute(this.uvRectData, 4);
    this.uvRectAttr.setUsage(THREE.DynamicDrawUsage);
    this.metaAttr = new THREE.InstancedBufferAttribute(this.metaData, 3);
    this.metaAttr.setUsage(THREE.DynamicDrawUsage);
    this.slopeAttr = new THREE.InstancedBufferAttribute(this.slopeData, 3);
    this.slopeAttr.setUsage(THREE.DynamicDrawUsage);

    this.geo.setAttribute('aReedUvRect', this.uvRectAttr);
    this.geo.setAttribute('aReedMeta', this.metaAttr);
    this.geo.setAttribute('aSlopeNormal', this.slopeAttr);

    this.mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: textures.cattailAtlas,
      alphaTest: 0.40,
      alphaToCoverage: !isSoftwareGl,
      transparent: false,
      roughness: 0.85,
      metalness: 0.0,
      side: THREE.DoubleSide,
    });

    const windVecRef = this.windVecUniform;
    const windTimeRef = this.windTimeUniform;
    const wetnessRef = this.wetnessUniform;
    const sunDirRef = this.sunDirUniform;
    const sunColRef = this.sunColorUniform;

    this.mat.onBeforeCompile = (shader) => {
      shader.uniforms.uWindVec = windVecRef;
      shader.uniforms.uWindTime = windTimeRef;
      shader.uniforms.uWetness = wetnessRef;
      shader.uniforms.uSunDir = sunDirRef;
      shader.uniforms.uSunColor = sunColRef;

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          attribute float aHeightFrac;
          attribute vec4 aReedUvRect;
          attribute vec3 aReedMeta;
          attribute vec3 aSlopeNormal;
          uniform vec2 uWindVec;
          uniform float uWindTime;
          uniform vec3 uSunDir;
          varying float vHeightFrac;
          varying float vWaterFrac;
          varying float vHillLit;
          varying vec3 vReedWorldPos;
          varying vec3 vSlopeNormal;`
        )
        .replace(
          '#include <uv_vertex>',
          `#include <uv_vertex>
          #ifdef USE_MAP
            vMapUv = aReedUvRect.xy + uv * aReedUvRect.zw;
          #endif
          vHeightFrac = aHeightFrac;
          vWaterFrac = aReedMeta.z;
          vHillLit = smoothstep(-0.08, 0.42, dot(normalize(aSlopeNormal), normalize(uSunDir)));`
        )
        .replace(
          '#include <beginnormal_vertex>',
          `vec3 objectNormal = normalize(mix(vec3(0.0, 1.0, 0.0), aSlopeNormal, 0.35));`
        )
        .replace(
          '#include <project_vertex>',
          `vec4 reedWorld = vec4(transformed, 1.0);
          #ifdef USE_INSTANCING
            vec3 instBase = vec3(instanceMatrix[3][0], instanceMatrix[3][1], instanceMatrix[3][2]);
            float camDistR = length(cameraPosition.xz - instBase.xz);
            float distScale = 1.0 - smoothstep(${CATTAIL_FADE_START.toFixed(1)}, ${CATTAIL_FADE_END.toFixed(1)}, camDistR);
            reedWorld.xyz *= distScale;
            reedWorld = instanceMatrix * reedWorld;
          #else
            vec3 instBase = vec3(0.0);
          #endif

          // Heavier, lower-frequency rhythmic wind sway suited to tall stiff reed stalks & seed heads
          float wSpd = length(uWindVec);
          vec2 wDir = wSpd > 0.12 ? uWindVec / wSpd : vec2(0.90, 0.43);
          float gustAmt = clamp(0.10 + wSpd * 0.068, 0.10, 1.25);
          float reedFlex = aReedMeta.y;
          float phaseBase = dot(instBase.xz, wDir) * 0.16 - uWindTime * (1.08 + wSpd * 0.055);
          float swellWave = sin(phaseBase + aReedMeta.x * 4.2) * 0.68
            + sin(phaseBase * 1.72 + instBase.x * 0.11 - instBase.z * 0.09) * 0.32;
          float topNod = sin(uWindTime * 2.15 + instBase.x * 0.55 + instBase.z * 0.47) * 0.16;

          // Rooted solidly in submerged bed/mud, bending gracefully through the upper two-thirds
          float bendCurve = pow(aHeightFrac, 2.2) * reedFlex * gustAmt;
          vec2 dispXZ = wDir * (0.30 + swellWave * 0.70) * bendCurve
            + vec2(-wDir.y, wDir.x) * topNod * bendCurve;
          reedWorld.x += dispXZ.x;
          reedWorld.z += dispXZ.y;
          reedWorld.y -= length(dispXZ) * 0.18;

          vReedWorldPos = reedWorld.xyz;
          vSlopeNormal = aSlopeNormal;

          vec4 mvPosition = modelViewMatrix * reedWorld;
          gl_Position = projectionMatrix * mvPosition;`
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform float uWetness;
          uniform vec3 uSunDir;
          uniform vec3 uSunColor;
          varying float vHeightFrac;
          varying float vWaterFrac;
          varying float vHillLit;
          varying vec3 vReedWorldPos;
          varying vec3 vSlopeNormal;`
        )
        .replace(
          '#include <normal_fragment_begin>',
          `// Keep skyward soft normals unflipped on backfaces so crossed reed cards never crease harshly
          vec3 normal = normalize(vNormal);
          vec3 nonPerturbedNormal = normal;`
        )
        .replace(
          '#include <color_fragment>',
          `#include <color_fragment>
          // Damp submerged & waterline stalk darkening where stems emerge from lake mud/water
          float rootZone = max(0.24, vWaterFrac + 0.16);
          float rootAO = mix(0.40, 1.0, smoothstep(0.0, rootZone, vHeightFrac));
          float hillShade = mix(0.74, 1.0, vHillLit);
          diffuseColor.rgb *= rootAO * hillShade * (1.0 - uWetness * 0.16);`
        )
        .replace(
          '#include <lights_fragment_end>',
          `#include <lights_fragment_end>
          // Gate direct sunlight by hillside slope illumination so shaded lake shores never glow brightly
          reflectedLight.directDiffuse *= mix(0.26, 1.0, vHillLit);
          // Subtle warm backlit translucency through sunlit reed blades & cottony fluff
          vec3 viewDirR = normalize(cameraPosition - vReedWorldPos);
          vec3 sunDirR = normalize(uSunDir);
          float backLit = pow(max(0.0, dot(viewDirR, -sunDirR)), 3.2);
          float sunUp = smoothstep(0.05, 0.32, sunDirR.y);
          float bladeTrans = smoothstep(0.32, 0.92, vHeightFrac) * (0.14 + backLit * 0.86) * sunUp * mix(0.15, 1.0, vHillLit);
          reflectedLight.directDiffuse += diffuseColor.rgb * uSunColor * bladeTrans * 0.09;`
        );
    };
    this.mat.customProgramCacheKey = () => 'epoch-cattail-flora-v2';

    this.mesh = new THREE.InstancedMesh(this.geo, this.mat, MAX_CATTAIL_INSTANCES);
    this.mesh.count = 0;
    this.mesh.castShadow = false;
    this.mesh.receiveShadow = !isSoftwareGl;
    this.mesh.frustumCulled = false;
    this.group.add(this.mesh);
  }

  public setWetness(wetness: number): void {
    this.wetnessUniform.value = wetness;
    this.mat.roughness = 0.87 - wetness * 0.18;
  }

  public updateEnvironment(
    dt: number,
    windVx: number,
    windVz: number,
    sunDir: THREE.Vector3,
    sunColor: THREE.Color
  ): void {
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
    this.sunDirUniform.value.copy(sunDir);
    this.sunColorUniform.value.copy(sunColor);
  }

  /**
   * Generates deterministic, organically clumped emergent Cattail slots along freshwater lake
   * shorelines, pond margins, marshes, and slow wide river banks.
   * Wades from shallow submerged beds (-0.48m below waterY) up to muddy banks (+0.38m above waterY).
   */
  public generateChunkSlots(
    sim: ClimateSim,
    edits: TerrainEditStore,
    cx: number,
    cz: number,
    chunkSize: number,
    boulders: BoulderAvoid[]
  ): CattailSlot[] {
    const world = sim.world;
    const seed = world.seedInt;
    const baseWx = cx * chunkSize;
    const baseWz = cz * chunkSize;

    if (
      baseWx + chunkSize < 0 ||
      baseWx >= WORLD_SIZE ||
      baseWz + chunkSize < 0 ||
      baseWz >= WORLD_SIZE
    ) {
      return [];
    }

    // Fast macro reject: check 3x3 macro cells around chunk for any freshwater wetland mask, river, or inland lake
    const mcx = Math.floor((baseWx + chunkSize * 0.5) / CELL_SIZE);
    const mcz = Math.floor((baseWz + chunkSize * 0.5) / CELL_SIZE);
    let hasWetland = false;
    for (let dz = -1; dz <= 1 && !hasWetland; dz++) {
      const z = mcz + dz;
      if (z < 0 || z >= GRID_SIZE) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const x = mcx + dx;
        if (x < 0 || x >= GRID_SIZE) continue;
        const ci = idx(x, z);
        if (sim.flora.freshwaterWetlandMask[ci] > 0.08 || world.riverFlow[ci] >= 0.25) {
          hasWetland = true;
          break;
        }
      }
    }
    if (!hasWetland) {
      const cMidX = baseWx + chunkSize * 0.5;
      const cMidZ = baseWz + chunkSize * 0.5;
      for (let k = 0; k < world.lakes.length; k++) {
        const lk = world.lakes[k];
        if (lk.waterY <= 2.2) continue;
        const maxR = Math.max(lk.radiusX, lk.radiusZ) * 1.45 + chunkSize;
        if (Math.abs(cMidX - lk.x) <= maxR && Math.abs(cMidZ - lk.z) <= maxR) {
          hasWetland = true;
          break;
        }
      }
    }
    if (!hasWetland) return [];

    const slots: CattailSlot[] = [];
    const eps = 0.75;
    const gridN = 50;
    const step = chunkSize / gridN;

    const tryPushSlot = (
      wx: number,
      wz: number,
      reedClump: number,
      widthRand: number,
      heightRand: number,
      jitter: number,
      variantRand: number,
      yaw: number,
      isCompanion: boolean
    ) => {
      if (wx < 1 || wx > WORLD_SIZE - 2 || wz < 1 || wz > WORLD_SIZE - 2) return;

      const lb = sampleLakeBasin(world, wx, wz, 22.0);
      const rc = sampleRiverChannel(world, wx, wz);

      // Must sit along a genuine freshwater lake/pond margin or gentle slow/wide river margin
      let waterY = -1;
      let shoreAffinity = 0;
      if (lb && lb.waterY > 2.2 && lb.signedDist >= -18.0 && lb.signedDist <= 14.0) {
        waterY = lb.waterY;
        // Strongest right along shallow wading margin (-8m..+5m from organic waterline)
        shoreAffinity = Math.max(
          shoreAffinity,
          smoothstep(-18.0, -3.5, lb.signedDist) * (1.0 - smoothstep(4.5, 14.0, lb.signedDist))
        );
      }
      if (
        rc &&
        rc.waterY > 2.2 &&
        rc.flow >= 0.25 &&
        rc.gradient < 0.045 &&
        rc.dist >= rc.halfWidth * 0.36 &&
        rc.dist <= rc.halfWidth * 1.95
      ) {
        waterY = waterY > 0 ? Math.min(waterY, rc.waterY) : rc.waterY;
        const innerFade = smoothstep(rc.halfWidth * 0.36, rc.halfWidth * 0.72, rc.dist);
        const outerFade = 1.0 - smoothstep(rc.halfWidth * 1.25, rc.halfWidth * 1.95, rc.dist);
        const slowness = 1.0 - smoothstep(0.018, 0.045, rc.gradient);
        shoreAffinity = Math.max(shoreAffinity, innerFade * outerFade * slowness);
      }

      if (waterY <= 2.2 || shoreAffinity < 0.10) return;

      const bedY = sampleMeshTriangleHeight(sim, edits, wx, wz);
      if (bedY < 1.8 || bedY > 1350.0) return;

      // Strict wading emergent depth zone:
      // -0.48m (shallow submerged lake/river bed) .. +0.38m (soggy muddy shoreline bank)
      const relToWater = bedY - waterY;
      if (relToWater < -0.48 || relToWater > 0.38) return;

      // Slope normal check (cattails need gentle silt/mud shelves, never vertical rock banks)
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
      if (ny < 0.78) return;

      // Strictly exclude saltwater coastal beaches & dunes
      const localSlope = Math.hypot(nx, nz) / Math.max(0.1, ny);
      if (bedY < 9.0 && sampleCoastalSandFactor(world, wx, wz, bedY, localSlope, rc, lb) > 0.22) {
        return;
      }

      // Keep clear of grounded granite boulders
      for (let b = 0; b < boulders.length; b++) {
        const bo = boulders[b];
        const dx = wx - bo.x;
        const dz = wz - bo.z;
        const minR = bo.radius + 0.38;
        if (dx * dx + dz * dz < minR * minR) return;
      }

      const gx = clamp(wx / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
      const gz = clamp(wz / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
      const cellX = clamp(Math.floor(wx / CELL_SIZE), 0, GRID_SIZE - 1);
      const cellZ = clamp(Math.floor(wz / CELL_SIZE), 0, GRID_SIZE - 1);

      // Core reedbed clusters emerge even at low cattailCover; fringe & companion stalks fill out dense stands
      const edgePenalty =
        relToWater < -0.34
          ? smoothstep(-0.34, -0.48, relToWater) * 0.28
          : relToWater > 0.22
            ? smoothstep(0.22, 0.38, relToWater) * 0.30
            : 0.0;
      const clumpBonus = (1.0 - reedClump) * 0.42;
      const densityThreshold = clamp(
        (isCompanion ? 0.22 : 0.03) + clumpBonus + edgePenalty + jitter * 0.28,
        0.03,
        0.95
      );

      slots.push({
        x: wx,
        y: bedY,
        z: wz,
        waterY,
        nx,
        ny,
        nz,
        yaw,
        widthRand,
        heightRand,
        jitter,
        variantRand,
        reedClump,
        densityThreshold,
        cellIdx: idx(cellX, cellZ),
        gx,
        gz,
      });
    };

    for (let iz = 0; iz < gridN; iz++) {
      for (let ix = 0; ix < gridN; ix++) {
        const jx = hash2D(cx * 47 + ix * 11, cz * 31 + iz * 17, seed + 14107);
        const jz = hash2D(cx * 29 + ix * 19, cz * 59 + iz * 7, seed + 14221);
        const wx = baseWx + (ix - 0.25 + jx * 1.50) * step;
        const wz = baseWz + (iz - 0.25 + jz * 1.50) * step;

        // Domain-warped world-space noise breaks shorelines into lush reedbeds + open water coves
        const warpX = world.microNoise.sample(wx * 0.034 + 7.2, wz * 0.034 - 14.8) * 6.5;
        const warpZ = world.microNoise.sample(wx * 0.034 - 18.4, wz * 0.034 + 11.3) * 6.5;
        const clumpA = world.microNoise.fbm((wx + warpX) * 0.068 - 22.1, (wz + warpZ) * 0.068 + 9.4, 2);
        const clumpB = world.microNoise.sample(wx * 0.17 + 5.1, wz * 0.17 - 3.7);
        const reedClump = smoothstep(0.28, 0.64, clumpA * 0.74 + clumpB * 0.26);

        // Leave natural open sandy/muddy landing coves where reedClump is low
        const loneStray = hash2D(cx * 71 + ix * 5, cz * 83 + iz * 13, seed + 14341);
        if (reedClump < 0.12 && loneStray > 0.10) continue;

        const widthRand = hash2D(cx * 17 + ix * 23, cz * 43 + iz * 19, seed + 14449);
        const heightRand = hash2D(cx * 61 + ix * 13, cz * 19 + iz * 29, seed + 14563);
        const jitter = hash2D(cx * 37 + ix * 29, cz * 73 + iz * 11, seed + 14677);
        const variantRand = hash2D(cx * 89 + ix * 3, cz * 41 + iz * 23, seed + 14783);
        const yaw = hash2D(cx * 13 + ix * 31, cz * 53 + iz * 17, seed + 14897) * Math.PI * 2;

        tryPushSlot(wx, wz, reedClump, widthRand, heightRand, jitter, variantRand, yaw, false);

        // Tight overlapping companion stalk clusters inside rich reedbed cores
        if (reedClump > 0.36) {
          const compCount = reedClump > 0.68 ? 3 : 2;
          for (let c = 0; c < compCount; c++) {
            const ca = hash2D(cx * 59 + ix * 13 + c * 37, cz * 23 + iz * 31 + c * 19, seed + 15013) * Math.PI * 2;
            const cr = 0.26 + hash2D(cx * 41 + ix * 7 + c * 29, cz * 67 + iz * 17 + c * 11, seed + 15121) * 0.56;
            const cwx = wx + Math.cos(ca) * cr;
            const cwz = wz + Math.sin(ca) * cr;
            const cW = hash2D(cx * 19 + ix * 5 + c * 43, cz * 37 + iz * 23 + c * 13, seed + 15233);
            const cH = hash2D(cx * 73 + ix * 17 + c * 7, cz * 11 + iz * 41 + c * 31, seed + 15349);
            const cJ = hash2D(cx * 29 + ix * 37 + c * 17, cz * 83 + iz * 5 + c * 23, seed + 15461);
            const cV = hash2D(cx * 97 + ix * 11 + c * 13, cz * 29 + iz * 47 + c * 7, seed + 15583);
            const cYaw = hash2D(cx * 53 + ix * 19 + c * 23, cz * 61 + iz * 7 + c * 41, seed + 15683) * Math.PI * 2;
            tryPushSlot(cwx, cwz, reedClump, cW, cH, cJ, cV, cYaw, true);
          }
        }
      }
    }

    return slots;
  }

  /**
   * Rebuilds the single Cattail InstancedMesh across active near chunks using live
   * FloraSim cattailCover, cattailStage (1..6), and snowDepthCm.
   */
  public rebuildInstances(
    sim: ClimateSim,
    chunkSlots: Iterable<CattailSlot[]>,
    camX: number,
    camZ: number
  ): void {
    const flora = sim.flora;
    const coverArr = flora.cattailCover;
    const stageArr = flora.cattailStage;
    const snowArr = sim.snowDepthCm;

    const maxDistSq = (CATTAIL_FADE_END + 6.0) * (CATTAIL_FADE_END + 6.0);
    const colSpan = 1.0 / 6.0;
    const rowSpan = 1.0 / 2.0;
    const padU = 1.5 / 768.0;
    const padV = 1.5 / 256.0;

    let count = 0;

    for (const slots of chunkSlots) {
      for (let i = 0; i < slots.length; i++) {
        if (count >= MAX_CATTAIL_INSTANCES) break;
        const s = slots[i];

        const dx = s.x - camX;
        const dz = s.z - camZ;
        if (dx * dx + dz * dz > maxDistSq) continue;

        const stage = stageArr[s.cellIdx] as CattailStage;
        if (stage === CattailStage.Dormant) continue;

        // Standing Winter Reeds stay boldly visible poking above winter snowpack up to ~55cm;
        // green growing stages vanish under deep snow cover
        const snow = bilerp(snowArr, GRID_SIZE, s.gx, s.gz);
        if (stage === CattailStage.WinterReeds) {
          if (snow > 55.0) continue;
        } else if (snow > 4.0) {
          continue;
        }

        const cover = bilerp(coverArr, GRID_SIZE, s.gx, s.gz);
        if (cover < 0.04) continue;

        const effCover = clamp(cover * 1.15, 0, 1);
        if (s.densityThreshold > effCover) continue;

        // Emergent height above waterline/mud by phenological stage (~1.2m-2.1m for mature reeds)
        let emergentH: number;
        let widthM: number;
        let bendFlex: number;
        if (stage === CattailStage.SpringShoots) {
          emergentH = lerp(0.55, 0.98, s.heightRand);
          widthM = lerp(0.56, 0.82, s.widthRand);
          bendFlex = 0.09;
        } else if (stage === CattailStage.TallBlades) {
          emergentH = lerp(1.25, 1.88, s.heightRand);
          widthM = lerp(0.76, 1.14, s.widthRand);
          bendFlex = 0.16;
        } else if (stage === CattailStage.PollenSpike) {
          emergentH = lerp(1.38, 2.04, s.heightRand);
          widthM = lerp(0.80, 1.18, s.widthRand);
          bendFlex = 0.15;
        } else if (stage === CattailStage.BrownHead) {
          emergentH = lerp(1.44, 2.12, s.heightRand);
          widthM = lerp(0.82, 1.22, s.widthRand);
          bendFlex = 0.14;
        } else if (stage === CattailStage.BurstingFluff) {
          emergentH = lerp(1.38, 2.02, s.heightRand);
          widthM = lerp(0.80, 1.18, s.widthRand);
          bendFlex = 0.15;
        } else {
          // Stage 6: StandingWinterReeds — stiffer weathered stalks rising out of snow/ice
          emergentH = lerp(1.18, 1.78, s.heightRand);
          widthM = lerp(0.74, 1.08, s.widthRand);
          bendFlex = 0.10;
        }

        // Core reedbed interiors grow slightly taller and fuller than outer fringe stalks
        const clumpBoost = lerp(0.86, 1.08, s.reedClump);
        emergentH *= clumpBoost;
        widthM *= lerp(0.88, 1.10, s.reedClump);

        // Anchor base 0.08m firmly into submerged lake/river bed or shoreline mud
        const rootY = s.y - 0.08;
        const submergedDepth = Math.max(0, s.waterY - rootY);
        const totalH = emergentH + submergedDepth;
        const waterFrac = clamp(submergedDepth / Math.max(0.25, totalH), 0, 0.55);

        // Geotropic upright growth (92% vertical, 8% terrain slope)
        _reedUp.set(s.nx * 0.08, 0.92 + s.ny * 0.08, s.nz * 0.08).normalize();
        _qSlope.setFromUnitVectors(_up, _reedUp);
        _qYaw.setFromAxisAngle(_up, s.yaw);
        _qFinal.multiplyQuaternions(_qSlope, _qYaw);

        _pos.set(s.x, rootY, s.z);
        _scale.set(widthM, totalH, widthM);
        _mat.compose(_pos, _qFinal, _scale);
        this.mesh.setMatrixAt(count, _mat);

        // Balanced per-clump albedo multiplier matching Valheim grass & terrain richness
        const tone = lerp(0.74, 0.90, s.jitter);
        const warmShift = lerp(0.95, 1.05, s.variantRand);
        _col.setRGB(
          clamp(tone * warmShift, 0, 1),
          clamp(tone, 0, 1),
          clamp(tone * (2.0 - warmShift), 0, 1)
        ).convertSRGBToLinear();
        this.mesh.setColorAt(count, _col);

        // Atlas UV sub-rect: col = stage - 1 (0..5), row = 0 or 1 (canvas top row maps to V 0.5..1.0)
        const col = clamp(stage - 1, 0, 5);
        const row = s.variantRand < 0.5 ? 0 : 1;
        const u0 = col * colSpan + padU;
        const v0 = (1 - row) * rowSpan + padV;
        const u4 = count * 4;
        this.uvRectData[u4] = u0;
        this.uvRectData[u4 + 1] = v0;
        this.uvRectData[u4 + 2] = colSpan - padU * 2;
        this.uvRectData[u4 + 3] = rowSpan - padV * 2;

        const m3 = count * 3;
        this.metaData[m3] = s.jitter;
        this.metaData[m3 + 1] = bendFlex;
        this.metaData[m3 + 2] = waterFrac;

        this.slopeData[m3] = s.nx;
        this.slopeData[m3 + 1] = s.ny;
        this.slopeData[m3 + 2] = s.nz;

        count++;
      }
    }

    this.mesh.count = count;
    this.mesh.instanceMatrix.needsUpdate = true;
    if (this.mesh.instanceColor) {
      this.mesh.instanceColor.needsUpdate = true;
    }
    this.uvRectAttr.needsUpdate = true;
    this.metaAttr.needsUpdate = true;
    this.slopeAttr.needsUpdate = true;
  }

  public dispose(): void {
    this.group.remove(this.mesh);
    this.mesh.dispose();
    this.geo.dispose();
    this.mat.dispose();
  }
}
