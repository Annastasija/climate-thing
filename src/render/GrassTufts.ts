// Single-draw-call alpha-cutout 3D Grass-Tuft & Sea-Oat InstancedMesh renderer for all 4 turf guilds:
// - Dense overlapping near-field banks & drifts (0-42m) that cleanly leave bare-sand winding paths
//   and short-turf clearings, while smoothly thinning and scaling down past ~45m into the terrain
//   turf shader for lean draw calls and high frame rates.
// - Multi-tier heights driven by live weather-based FloraSim.grassMaturity, harvest/mow stubble
//   clipping, soil moisture, and drift-core noise: low understory (0.12m-0.34m), knee-high drifts
//   (0.42m-0.82m), and chest-high tallgrass & dune banks (0.95m-1.45m).
// - Strict Broadleaf Plantain visibility: 0.55m clear pocket + 0.90m gently tapered halo that
//   suppresses taller tiers around every Plantain rosette.
// - Seamless root-to-ground colour blending (aGroundColor) across the bottom 20-30% paired with
//   soft root AO, unflipped skyward normals, warm sun-backlit translucency, and sweeping gusts.

import * as THREE from 'three';
import { ClimateSim, bilerp } from '../sim/climateSim';
import { clamp, hash2D, lerp, smoothstep } from '../sim/noise';
import { TerrainEditStore } from '../sim/terrainEdits';
import { CELL_SIZE, GRID_SIZE, WORLD_SIZE } from '../sim/worldGen';
import {
  sampleLakeBasin,
  sampleRiverChannel,
  sampleTerrainHeight,
} from '../sim/worldQuery';
import { BoulderAvoid, PlantainSlot, sampleMeshTriangleHeight } from './PlantainFlora';
import { ProceduralTextureSet } from './ProceduralTextures';

const MAX_TUFT_INSTANCES = 32000;
const PLANTAIN_CULL_RADIUS = 0.40; // Intimate short-turf clear pocket around every Broadleaf Plantain rosette
const PLANTAIN_HALO_RADIUS = 0.72; // Taper height down gently around rosettes without carving bald swaths
const NEAR_DENSE_RADIUS = 42.0;    // Full overlapping near-field density radius (metres)
const FAR_THIN_RADIUS = 74.0;      // Smoothly thin & scale into terrain turf shader by this radius

export interface GrassTuftSlot {
  x: number;
  y: number;
  z: number;
  nx: number;
  ny: number;
  nz: number;
  yaw: number;
  jitter: number;
  variantRand: number;
  tierRand: number;
  widthRand: number;
  heightRand: number;
  colorRand: number;
  /** Deterministic 0..1 LOD priority: low values survive into midground (42-74m), high values fill near-field */
  lodRank: number;
  /** World-space billowy/ridged coastal dune bank density (0 = open sand path, 1 = dense hummock core) */
  duneBank: number;
  /** World-space inland swale/drift density (0 = open short-turf clearing, 1 = rich clumpy drift) */
  inlandDrift: number;
  /** 1.0 in open turf, reduced softly near Broadleaf Plantain rosettes (0.55m..0.90m halo) */
  haloScale: number;
  gx: number;
  gz: number;
}

const _up = new THREE.Vector3(0, 1, 0);
const _tuftUp = new THREE.Vector3();
const _pos = new THREE.Vector3();
const _scale = new THREE.Vector3();
const _qSlope = new THREE.Quaternion();
const _qYaw = new THREE.Quaternion();
const _qFinal = new THREE.Quaternion();
const _mat = new THREE.Matrix4();
const _col = new THREE.Color();

// 4x3 sprite atlas cell UVs (CanvasTexture flipY=true -> row 0 top is v=2/3..1, row 1 is 1/3..2/3, row 2 is 0..1/3)
const U_STEP = 0.25;
const V_STEP = 1 / 3;
const ATLAS_CELLS: ReadonlyArray<[number, number]> = [
  // Row 0 (Coastal Dunes): 0=Marram A, 1=Marram B, 2=Sleek Sea-Oat Plume, 3=Sparse Sand-Edge Shoot
  [0 * U_STEP, 2 * V_STEP],
  [1 * U_STEP, 2 * V_STEP],
  [2 * U_STEP, 2 * V_STEP],
  [3 * U_STEP, 2 * V_STEP],
  // Row 1 (Meadow + Tundra A): 4=Meadow Tussock A, 5=Meadow Fan B, 6=Meadow Seedhead C, 7=Tundra Cushion A
  [0 * U_STEP, 1 * V_STEP],
  [1 * U_STEP, 1 * V_STEP],
  [2 * U_STEP, 1 * V_STEP],
  [3 * U_STEP, 1 * V_STEP],
  // Row 2 (Tundra B + Steppe): 8=Tundra Sedge B, 9=Steppe Bunch A, 10=Steppe Feather B, 11=Steppe Sparse C
  [0 * U_STEP, 0 * V_STEP],
  [1 * U_STEP, 0 * V_STEP],
  [2 * U_STEP, 0 * V_STEP],
  [3 * U_STEP, 0 * V_STEP],
];

/**
 * Builds a lightweight 3-card crossed star tuft (width 1.0, height 1.0) with 3 height segments
 * per card for fluid arching wind waves and skyward-bent vertex normals.
 */
function createCrossedTuftGeometry(): THREE.BufferGeometry {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const heightFracs: number[] = [];
  const indices: number[] = [];

  const cardAngles = [0, Math.PI / 3, (Math.PI * 2) / 3];
  const yStops = [0.0, 0.50, 1.0];

  for (let c = 0; c < cardAngles.length; c++) {
    const ang = cardAngles[c];
    const cosA = Math.cos(ang);
    const sinA = Math.sin(ang);
    const outX = -sinA;
    const outZ = cosA;
    const baseVert = positions.length / 3;

    for (let r = 0; r < yStops.length; r++) {
      const h = yStops[r];
      // Slight graceful outward arch toward the top of each blade fan
      const halfW = 0.50 * (1.0 + h * 0.16);
      const tiltOut = h * h * 0.065;

      for (let side = 0; side < 2; side++) {
        const s = side === 0 ? -1 : 1;
        const px = cosA * s * halfW + outX * tiltOut;
        const py = h;
        const pz = sinA * s * halfW + outZ * tiltOut;
        positions.push(px, py, pz);

        // Skyward-bent normals catch soft overhead sky + sun uniformly across crossed cards
        const nx = cosA * s * 0.15 + outX * 0.12;
        const ny = 0.96;
        const nz = sinA * s * 0.15 + outZ * 0.12;
        const nLen = Math.hypot(nx, ny, nz);
        normals.push(nx / nLen, ny / nLen, nz / nLen);

        // Inset slightly inside cell bounds (0.025..0.975) to guarantee zero cross-cell mipmap bleed
        uvs.push(side === 0 ? 0.025 : 0.975, clamp(h * 0.95 + 0.025, 0.025, 0.975));
        heightFracs.push(h);
      }
    }

    for (let r = 0; r < yStops.length - 1; r++) {
      const a = baseVert + r * 2;
      const b = a + 1;
      const d = a + 2;
      const e = d + 1;
      indices.push(a, b, d, b, e, d);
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

export class GrassTuftRenderer {
  public readonly group = new THREE.Group();

  private readonly geo: THREE.BufferGeometry;
  private readonly mat: THREE.MeshStandardMaterial;
  private readonly mesh: THREE.InstancedMesh;
  private readonly uvRectAttr: THREE.InstancedBufferAttribute;
  private readonly metaAttr: THREE.InstancedBufferAttribute;
  private readonly groundColorAttr: THREE.InstancedBufferAttribute;
  private readonly slopeNormalAttr: THREE.InstancedBufferAttribute;

  private readonly camPosUniform = { value: new THREE.Vector3(0, 0, 0) };
  private readonly windVecUniform = { value: new THREE.Vector2(4, 1) };
  private readonly windTimeUniform = { value: 0 };
  private readonly wetnessUniform = { value: 0 };
  private readonly sunDirUniform = { value: new THREE.Vector3(0.45, 0.72, 0.52) };
  private readonly sunColorUniform = { value: new THREE.Color(0xfff4dc) };
  private readonly sunVisUniform = { value: 1.0 };
  private readonly goldenUniform = { value: 0.0 };

  private smoothWindX = 4.0;
  private smoothWindZ = 1.0;
  private windInitialized = false;

  constructor(textures: ProceduralTextureSet, isSoftwareGl: boolean) {
    this.geo = createCrossedTuftGeometry();

    // Per-instance UV rect, animation/lighting meta, ground root colour, and terrain slope normal for hillside shading
    this.uvRectAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_TUFT_INSTANCES * 4), 4);
    this.metaAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_TUFT_INSTANCES * 3), 3);
    this.groundColorAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_TUFT_INSTANCES * 3), 3);
    this.slopeNormalAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_TUFT_INSTANCES * 3), 3);
    this.geo.setAttribute('aTuftUvRect', this.uvRectAttr);
    this.geo.setAttribute('aTuftMeta', this.metaAttr);
    this.geo.setAttribute('aGroundColor', this.groundColorAttr);
    this.geo.setAttribute('aSlopeNormal', this.slopeNormalAttr);

    this.mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: textures.grassTuftAtlas,
      alphaTest: 0.42,
      alphaToCoverage: !isSoftwareGl,
      transparent: false,
      side: THREE.DoubleSide,
      roughness: 0.88,
      metalness: 0.0,
    });

    const camPosRef = this.camPosUniform;
    const windVecRef = this.windVecUniform;
    const windTimeRef = this.windTimeUniform;
    const wetRef = this.wetnessUniform;
    const sunDirRef = this.sunDirUniform;
    const sunColorRef = this.sunColorUniform;
    const sunVisRef = this.sunVisUniform;
    const goldenRef = this.goldenUniform;

    this.mat.onBeforeCompile = (shader) => {
      shader.uniforms.uCamPos = camPosRef;
      shader.uniforms.uWindVec = windVecRef;
      shader.uniforms.uWindTime = windTimeRef;
      shader.uniforms.uWetness = wetRef;
      shader.uniforms.uSunDir = sunDirRef;
      shader.uniforms.uSunColor = sunColorRef;
      shader.uniforms.uSunVis = sunVisRef;
      shader.uniforms.uGolden = goldenRef;

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          attribute float aHeightFrac;
          attribute vec4 aTuftUvRect;
          attribute vec3 aTuftMeta;
          attribute vec3 aGroundColor;
          attribute vec3 aSlopeNormal;
          uniform vec3 uCamPos;
          uniform vec2 uWindVec;
          uniform float uWindTime;
          uniform vec3 uSunDir;
          varying float vHeightFrac;
          varying float vPlumeGlow;
          varying float vHillLit;
          varying float vCamDist;
          varying vec3 vGroundColor;
          varying vec3 vTuftWorldPos;`
        )
        .replace(
          '#include <uv_vertex>',
          `#include <uv_vertex>
          #ifdef USE_MAP
            vMapUv = vMapUv * aTuftUvRect.zw + aTuftUvRect.xy;
          #endif
          vHeightFrac = aHeightFrac;
          vPlumeGlow = aTuftMeta.z;
          vGroundColor = aGroundColor;
          vHillLit = smoothstep(-0.08, 0.42, dot(normalize(aSlopeNormal), uSunDir));`
        )
        .replace(
          '#include <project_vertex>',
          `#ifdef USE_INSTANCING
            vec2 tuftXZ = vec2(instanceMatrix[3][0], instanceMatrix[3][2]);
          #else
            vec2 tuftXZ = vec2(0.0);
          #endif

          // Smooth distance scale-down past 45m so distant tufts blend seamlessly into terrain turf
          float camDist = length(tuftXZ - uCamPos.xz);
          vCamDist = camDist;
          float distFade = 1.0 - smoothstep(45.0, 74.0, camDist);
          vec3 fadedLocal = vec3(
            transformed.x * mix(0.72, 1.0, distFade),
            transformed.y * distFade,
            transformed.z * mix(0.72, 1.0, distFade)
          );

          vec4 mvPosition = vec4( fadedLocal, 1.0 );
          #ifdef USE_INSTANCING
            mvPosition = instanceMatrix * mvPosition;
          #endif

          // Sweeping world-space wind waves & graceful root-to-tip bowing scaled by per-variant flexibility
          float tuftPhase = aTuftMeta.x;
          float bendFlex = aTuftMeta.y;
          float wSpd = length(uWindVec);
          vec2 wDir = wSpd > 0.15 ? uWindVec / wSpd : vec2(0.92, 0.39);
          float gustAmp = clamp(0.048 + wSpd * 0.020, 0.048, 0.40) * bendFlex * distFade;

          // Broad travelling gust wave + secondary cross-ripple + fine individual tip flutter
          float waveA = dot(tuftXZ, wDir) * 0.14 - uWindTime * (1.85 + wSpd * 0.09) + tuftPhase * 0.55;
          float waveB = dot(tuftXZ, vec2(-wDir.y, wDir.x)) * 0.23 - uWindTime * 2.55 + tuftPhase * 1.4;
          float gust = sin(waveA) * 0.65 + sin(waveA * 1.92 + waveB * 0.55) * 0.35;
          float flutter = sin(uWindTime * 4.4 + tuftPhase * 6.283) * 0.18;

          float bendCurve = pow(max(0.0001, aHeightFrac), 1.75);
          vec2 disp = wDir * (0.42 + gust * 0.58) * gustAmp * bendCurve
            + vec2(-wDir.y, wDir.x) * flutter * gustAmp * bendCurve;
          mvPosition.x += disp.x;
          mvPosition.z += disp.y;
          mvPosition.y -= length(disp) * 0.24;

          vTuftWorldPos = (modelMatrix * mvPosition).xyz;
          mvPosition = modelViewMatrix * mvPosition;
          gl_Position = projectionMatrix * mvPosition;`
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform float uWetness;
          uniform vec3 uSunDir;
          uniform vec3 uSunColor;
          uniform float uSunVis;
          uniform float uGolden;
          varying float vHeightFrac;
          varying float vPlumeGlow;
          varying float vHillLit;
          varying float vCamDist;
          varying vec3 vGroundColor;
          varying vec3 vTuftWorldPos;`
        )
        .replace(
          '#include <normal_fragment_begin>',
          `#include <normal_fragment_begin>
          // Keep skyward-bent foliage normals unflipped on backfaces so DoubleSide cards never invert downward or show X seams
          normal = normalize( vNormal );`
        )
        .replace(
          '#include <color_fragment>',
          `#include <color_fragment>
          // Seamless root-to-ground colour blending across bottom 30% + soft distant turf harmonization
          float groundBlend = 1.0 - smoothstep(0.0, 0.30, vHeightFrac);
          float distGroundBlend = smoothstep(26.0, 68.0, vCamDist) * 0.34;
          diffuseColor.rgb = mix(diffuseColor.rgb, vGroundColor * 0.96, max(groundBlend * 0.84, distGroundBlend));
          float rootShadow = mix(0.48, 1.0, smoothstep(0.0, 0.28, vHeightFrac));
          float tipLift = mix(0.94, 1.08, smoothstep(0.26, 0.94, vHeightFrac));
          float hillShade = mix(0.74, 1.0, vHillLit);
          diffuseColor.rgb *= rootShadow * tipLift * hillShade * (1.0 - uWetness * 0.16);`
        )
        .replace(
          '#include <lights_fragment_end>',
          `#include <lights_fragment_end>
          // Gate direct sunlight by hillside slope illumination so grass on shaded slopes never glows above dark shaded turf
          reflectedLight.directDiffuse *= mix(0.24, 1.0, vHillLit);
          // Warm sun-backlit translucency tempered on shaded & low-sun hillsides
          vec3 viewDirW = normalize(cameraPosition - vTuftWorldPos);
          float backDot = pow(clamp(dot(-viewDirW, uSunDir), 0.0, 1.0), 2.8);
          float sunElevGate = smoothstep(0.08, 0.40, uSunDir.y);
          float grazeSun = clamp(uSunDir.y * 1.22 + 0.14, 0.0, 1.0);
          float upperMask = smoothstep(0.32, 0.95, vHeightFrac);
          vec3 transTint = mix(vec3(1.0, 0.92, 0.58), vec3(1.0, 0.70, 0.28), uGolden);
          float hillGate = mix(0.08, 1.0, vHillLit) * mix(0.38, 1.0, sunElevGate);
          float transAmt = (backDot * 0.42 + 0.028) * upperMask * vPlumeGlow * uSunVis * grazeSun * hillGate;
          reflectedLight.directDiffuse += diffuseColor.rgb * uSunColor * transTint * transAmt;`
        );
    };
    this.mat.customProgramCacheKey = () => 'epoch-grass-tufts-v6';

    this.mesh = new THREE.InstancedMesh(this.geo, this.mat, MAX_TUFT_INSTANCES);
    this.mesh.count = 0;
    this.mesh.castShadow = false;
    this.mesh.receiveShadow = !isSoftwareGl;
    this.mesh.frustumCulled = false;
    this.group.add(this.mesh);
  }

  public setWetness(wetness: number): void {
    this.wetnessUniform.value = wetness;
    this.mat.roughness = 0.88 - wetness * 0.18;
  }

  public updateEnvironment(
    dt: number,
    camPos: THREE.Vector3,
    windVx: number,
    windVz: number,
    sunDir: THREE.Vector3,
    sunColor: THREE.Color,
    sunVis: number,
    goldenFactor: number
  ): void {
    const safeDt = clamp(dt, 0, 0.1);
    if (!this.windInitialized) {
      this.smoothWindX = windVx;
      this.smoothWindZ = windVz;
      this.windInitialized = true;
    } else {
      const k = 1 - Math.exp(-safeDt * 0.85);
      this.smoothWindX = lerp(this.smoothWindX, windVx, k);
      this.smoothWindZ = lerp(this.smoothWindZ, windVz, k);
    }
    this.camPosUniform.value.copy(camPos);
    this.windTimeUniform.value += safeDt;
    this.windVecUniform.value.set(this.smoothWindX, this.smoothWindZ);
    this.sunDirUniform.value.copy(sunDir);
    this.sunColorUniform.value.copy(sunColor);
    this.sunVisUniform.value = sunVis;
    this.goldenUniform.value = goldenFactor;
  }

  /**
   * Generates deterministic world-space grass candidate slots for a 64m full-detail chunk.
   * Uses a dense jittered lattice plus tight clustered companion slots inside noise-driven
   * dune banks and inland drifts so blades overlap into continuous thick banks rather than
   * isolated potted tufts, while leaving bare-sand paths and short-turf clearings clean.
   */
  public generateChunkSlots(
    sim: ClimateSim,
    edits: TerrainEditStore,
    cx: number,
    cz: number,
    chunkSize: number,
    boulders: BoulderAvoid[],
    plantains: PlantainSlot[]
  ): GrassTuftSlot[] {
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

    const slots: GrassTuftSlot[] = [];
    const eps = 0.75;
    const cullSq = PLANTAIN_CULL_RADIUS * PLANTAIN_CULL_RADIUS;
    const haloSq = PLANTAIN_HALO_RADIUS * PLANTAIN_HALO_RADIUS;

    const checkClearance = (wx: number, wz: number): number => {
      for (let b = 0; b < boulders.length; b++) {
        const bo = boulders[b];
        const dx = wx - bo.x;
        const dz = wz - bo.z;
        const minR = bo.radius + 0.30;
        if (dx * dx + dz * dz < minR * minR) return -1;
      }
      let haloScale = 1.0;
      for (let k = 0; k < plantains.length; k++) {
        const pl = plantains[k];
        const dx = wx - pl.x;
        const dz = wz - pl.z;
        const dSq = dx * dx + dz * dz;
        if (dSq < cullSq) return -1;
        if (dSq < haloSq) {
          const t = smoothstep(PLANTAIN_CULL_RADIUS, PLANTAIN_HALO_RADIUS, Math.sqrt(dSq));
          haloScale = Math.min(haloScale, lerp(0.50, 0.96, t));
        }
      }
      return haloScale;
    };

    // 64x64 organic lattice (~1.0m spacing) + tight clustered companion tufts inside dense banks/drifts
    // yields 3-4x denser overlapping near-field grass without touching open sand paths or short-turf clearings
    const gridN = 64;
    const step = chunkSize / gridN;

    for (let iz = 0; iz < gridN; iz++) {
      for (let ix = 0; ix < gridN; ix++) {
        // Strong overlapping deterministic X/Z jitter + world-space micro-warp breaks up all
        // faint row/column grid alignment even from high-altitude flyovers
        const jx = hash2D(cx * 53 + ix * 7, cz * 29 + iz * 13, seed + 9103);
        const jz = hash2D(cx * 37 + ix * 11, cz * 67 + iz * 5, seed + 9209);
        const rawX = baseWx + (ix - 0.38 + jx * 1.76) * step;
        const rawZ = baseWz + (iz - 0.38 + jz * 1.76) * step;
        const jWarpX = world.microNoise.sample(rawX * 0.19 + 4.7, rawZ * 0.19 - 8.3) * 0.48;
        const jWarpZ = world.microNoise.sample(rawX * 0.19 - 11.2, rawZ * 0.19 + 6.9) * 0.48;
        const wx = clamp(rawX + jWarpX, 1, WORLD_SIZE - 2);
        const wz = clamp(rawZ + jWarpZ, 1, WORLD_SIZE - 2);

        // Multi-scale world-space noise fields (seamless across chunk borders)
        const dWarpX = world.microNoise.sample(wx * 0.026 + 14.3, wz * 0.026 - 9.7) * 9.5;
        const dWarpZ = world.microNoise.sample(wx * 0.026 - 22.1, wz * 0.026 + 17.4) * 9.5;
        const rawBankA = world.microNoise.fbm((wx + dWarpX) * 0.046 + 31.2, (wz + dWarpZ) * 0.046 - 18.5, 2);
        const rawBankB = world.microNoise.sample(wx * 0.13 - 6.4, wz * 0.13 + 11.8);
        const duneBank = clamp((rawBankA * 0.5 + 0.5) * 0.78 + (rawBankB * 0.5 + 0.5) * 0.22, 0, 1);

        const iWarpX = world.microNoise.sample(wx * 0.022 - 8.1, wz * 0.022 + 23.6) * 10.0;
        const iWarpZ = world.microNoise.sample(wx * 0.022 + 19.4, wz * 0.022 - 12.2) * 10.0;
        const rawDriftA = world.microNoise.fbm((wx + iWarpX) * 0.038 - 4.8, (wz + iWarpZ) * 0.038 + 27.3, 2);
        const rawDriftB = world.microNoise.sample(wx * 0.115 + 15.2, wz * 0.115 - 19.4);
        const microClump = world.microNoise.sample(wx * 0.27 - 3.3, wz * 0.27 + 8.7);
        const inlandDrift = clamp(
          (rawDriftA * 0.5 + 0.5) * 0.58 + (rawDriftB * 0.5 + 0.5) * 0.26 + (microClump * 0.5 + 0.5) * 0.16,
          0,
          1
        );

        // Early reject bare clearings & winding sand paths before height/water checks
        if (duneBank < 0.37 && inlandDrift < 0.41) continue;

        const y = sampleMeshTriangleHeight(sim, edits, wx, wz);
        if (y < 1.15 || y > 2050.0) continue;

        // Exclude active river beds and inland lake basins
        const rc = sampleRiverChannel(world, wx, wz);
        if (rc && rc.dist < rc.halfWidth * 1.06) continue;
        const lb = sampleLakeBasin(world, wx, wz, 20.0);
        if (lb && lb.signedDist < 1.10) continue;

        // Terrain normal for grounding & sheer cliff exclusion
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
        if (ny < 0.65) continue;

        const haloScale = checkClearance(wx, wz);
        if (haloScale < 0) continue;

        const gx = clamp(wx / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        const gz = clamp(wz / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);

        const jitter = hash2D(cx * 71 + ix * 17, cz * 43 + iz * 19, seed + 9733);
        const variantRand = hash2D(cx * 47 + ix * 23, cz * 89 + iz * 7, seed + 9781);
        const tierRand = hash2D(cx * 101 + ix * 29, cz * 31 + iz * 37, seed + 9811);
        const yaw = hash2D(cx * 29 + ix * 31, cz * 59 + iz * 13, seed + 9839) * Math.PI * 2;
        const widthRand = hash2D(cx * 19 + ix * 13, cz * 83 + iz * 11, seed + 9901);
        const heightRand = hash2D(cx * 89 + ix * 7, cz * 17 + iz * 29, seed + 9949);
        const colorRand = hash2D(cx * 61 + ix * 19, cz * 41 + iz * 23, seed + 9973);
        const lodRank = hash2D(cx * 13 + ix * 41, cz * 73 + iz * 17, seed + 10007) * 0.64;

        slots.push({
          x: wx,
          y,
          z: wz,
          nx,
          ny,
          nz,
          yaw,
          jitter,
          variantRand,
          tierRand,
          widthRand,
          heightRand,
          colorRand,
          lodRank,
          duneBank,
          inlandDrift,
          haloScale,
          gx,
          gz,
        });

        // Emit tight overlapping companion tufts inside strong dune banks and inland drift interiors
        // so cards weave together into continuous billowing banks in the 0-42m near-field
        const extraCount =
          duneBank > 0.59 || inlandDrift > 0.60 ? 2 : duneBank > 0.50 || inlandDrift > 0.52 ? 1 : 0;

        for (let k = 0; k < extraCount; k++) {
          const ang = hash2D(cx * 31 + ix * 19 + k * 7, cz * 53 + iz * 23 + k * 11, seed + 10133) * Math.PI * 2;
          const dist = lerp(0.24, 0.54, hash2D(cx * 43 + ix * 11 + k * 13, cz * 19 + iz * 29 + k * 5, seed + 10247));
          const cx2 = clamp(wx + Math.cos(ang) * dist, 1, WORLD_SIZE - 2);
          const cz2 = clamp(wz + Math.sin(ang) * dist, 1, WORLD_SIZE - 2);
          const cHalo = checkClearance(cx2, cz2);
          if (cHalo < 0) continue;

          const cy2 = sampleMeshTriangleHeight(sim, edits, cx2, cz2);
          if (cy2 < 1.15 || cy2 > 2050.0) continue;

          const cJitter = hash2D(cx * 79 + ix * 23 + k * 17, cz * 37 + iz * 13 + k * 31, seed + 10357);
          const cVar = hash2D(cx * 23 + ix * 37 + k * 19, cz * 83 + iz * 11 + k * 7, seed + 10429);
          const cTier = hash2D(cx * 97 + ix * 13 + k * 29, cz * 41 + iz * 19 + k * 3, seed + 10513);
          const cYaw = hash2D(cx * 59 + ix * 7 + k * 23, cz * 17 + iz * 31 + k * 11, seed + 10601) * Math.PI * 2;
          const cWidth = hash2D(cx * 67 + ix * 17 + k * 5, cz * 29 + iz * 37 + k * 13, seed + 10687);
          const cHeight = hash2D(cx * 41 + ix * 29 + k * 11, cz * 71 + iz * 7 + k * 19, seed + 10753);
          const cColor = hash2D(cx * 83 + ix * 11 + k * 3, cz * 61 + iz * 23 + k * 17, seed + 10831);
          // Companion overlaps sit strictly in near-to-midground LOD rank so distant ground stays fast
          const cLod = 0.56 + hash2D(cx * 17 + ix * 31 + k * 13, cz * 89 + iz * 7 + k * 23, seed + 10903) * 0.44;

          slots.push({
            x: cx2,
            y: cy2,
            z: cz2,
            nx,
            ny,
            nz,
            yaw: cYaw,
            jitter: cJitter,
            variantRand: cVar,
            tierRand: cTier,
            widthRand: cWidth,
            heightRand: cHeight,
            colorRand: cColor,
            lodRank: cLod,
            duneBank,
            inlandDrift,
            haloScale: cHalo,
            gx: clamp(cx2 / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001),
            gz: clamp(cz2 / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001),
          });
        }
      }
    }

    return slots;
  }

  /**
   * Rebuilds the single InstancedMesh buffer around the camera based on live FloraSim turf
   * guild densities, weather-driven grassMaturity, harvest/mow stubble clipping, seasonal
   * turfVitality, snowpack burial, live wind lean, and organic scar regrowth.
   */
  public rebuildInstances(
    sim: ClimateSim,
    edits: TerrainEditStore,
    chunkSlots: Iterable<GrassTuftSlot[]>,
    camX: number,
    camZ: number
  ): void {
    const flora = sim.flora;
    const mArr = flora.meadowTurf;
    const tArr = flora.tundraTurf;
    const dArr = flora.duneTurf;
    const sArr = flora.steppeTurf;
    const vitArr = flora.turfVitality;
    const matArr = flora.grassMaturity;
    const thatchArr = flora.dryThatch;
    const moistArr = sim.soilMoisture;
    const snowArr = sim.snowDepthCm;
    const windVxArr = sim.windVx;
    const windVzArr = sim.windVz;
    const world = sim.world;
    const rFlowArr = world.riverFlow;

    const uvRectData = this.uvRectAttr.array as Float32Array;
    const metaData = this.metaAttr.array as Float32Array;
    const groundColData = this.groundColorAttr.array as Float32Array;
    const slopeNormData = this.slopeNormalAttr.array as Float32Array;
    const farSq = FAR_THIN_RADIUS * FAR_THIN_RADIUS;
    const nearSq = NEAR_DENSE_RADIUS * NEAR_DENSE_RADIUS;
    let count = 0;

    for (const slots of chunkSlots) {
      for (let i = 0; i < slots.length; i++) {
        if (count >= MAX_TUFT_INSTANCES) break;
        const s = slots[i];

        // Camera-driven near-field packing & smooth midground thinning (terrain turf shader owns >74m)
        const dxCam = s.x - camX;
        const dzCam = s.z - camZ;
        const distSq = dxCam * dxCam + dzCam * dzCam;
        if (distSq > farSq) continue;
        if (distSq > nearSq) {
          const dist = Math.sqrt(distSq);
          const maxRank = lerp(1.0, 0.14, smoothstep(NEAR_DENSE_RADIUS, FAR_THIN_RADIUS, dist));
          if (s.lodRank > maxRank) continue;
        }

        // Hide cleanly under winter snowpack
        const snow = bilerp(snowArr, GRID_SIZE, s.gx, s.gz);
        if (snow > 2.2) continue;

        // Organic scar-gated regrowth: freshly dug dirt stays bare, then patchy shoots sprout back as scar heals
        const scar = edits.getScar(s.x, s.z);
        let regrowthScale = 1.0;
        if (scar > 0.04) {
          const scarMask = scar + (s.jitter - 0.5) * 0.44;
          if (scarMask > 0.34) continue;
          regrowthScale = lerp(0.55, 1.0, smoothstep(0.34, 0.05, scarMask));
        }

        // Domain-warped turf sampling matches terrain shader so 3D tufts align seamlessly with turf carpet
        const warpX = world.microNoise.sample(s.x * 0.012 + 19.4, s.z * 0.012 - 7.3) * 0.34;
        const warpZ = world.microNoise.sample(s.x * 0.012 - 23.1, s.z * 0.012 + 15.8) * 0.34;
        const sgx = clamp(s.gx + warpX, 0, GRID_SIZE - 1.0001);
        const sgz = clamp(s.gz + warpZ, 0, GRID_SIZE - 1.0001);

        const mVal = bilerp(mArr, GRID_SIZE, sgx, sgz);
        const tVal = bilerp(tArr, GRID_SIZE, sgx, sgz);
        const dVal = bilerp(dArr, GRID_SIZE, sgx, sgz);
        const sVal = bilerp(sArr, GRID_SIZE, sgx, sgz);

        // Pick dominant climate turf guild
        let guild = 0;
        let dom = mVal;
        if (tVal > dom) {
          dom = tVal;
          guild = 1;
        }
        if (dVal > dom) {
          dom = dVal;
          guild = 2;
        }
        if (sVal > dom) {
          dom = sVal;
          guild = 3;
        }
        if (dom < 0.13) continue;

        // Guild-specific noise clustering: pack tightly inside banks/drifts, leave bare-sand paths & clearings open
        let clusterFill = 0;
        if (guild === 2) {
          const bankStrength = smoothstep(0.43, 0.62, s.duneBank);
          const edgeChance = smoothstep(0.37, 0.48, s.duneBank) * 0.22;
          const keepProb = clamp(Math.max(bankStrength * 1.24, edgeChance) * clamp(dom * 1.30, 0.45, 1.0), 0, 1);
          if (s.jitter > keepProb) continue;
          clusterFill = bankStrength;
        } else {
          // Inland drifts: sharp contrast between clean short-turf clearings (<0.43) and thick continuous carpets (>0.56)
          const driftStrength = smoothstep(0.43, 0.58, s.inlandDrift);
          const keepProb = clamp(driftStrength * 1.32 * clamp(dom * 1.35, 0.45, 1.0), 0, 1);
          if (s.jitter > keepProb) continue;
          clusterFill = driftStrength;
        }

        const rawVit = bilerp(vitArr, GRID_SIZE, sgx, sgz);
        const dryThatch = clamp(bilerp(thatchArr, GRID_SIZE, sgx, sgz), 0, 1);
        const vit = clamp(rawVit * (1.0 - dryThatch * 0.62), 0, 1);
        const maturity = bilerp(matArr, GRID_SIZE, sgx, sgz);
        const mowFactor = edits.getMowFactor(s.x, s.z);
        const soilMoist = bilerp(moistArr, GRID_SIZE, sgx, sgz);
        const rFlow = bilerp(rFlowArr, GRID_SIZE, sgx, sgz);
        const wvx = bilerp(windVxArr, GRID_SIZE, s.gx, s.gz);
        const wvz = bilerp(windVzArr, GRID_SIZE, s.gx, s.gz);
        const wSpd = Math.hypot(wvx, wvz);
        const wDirX = wSpd > 0.2 ? wvx / wSpd : 0.92;
        const wDirZ = wSpd > 0.2 ? wvz / wSpd : 0.39;

        // Per-tuft subtle colour variation (sunlit olive, fresh sage, sun-bleached straw/ochre)
        const warmShift = (s.colorRand - 0.5) * 0.13;
        const lumVar = 0.91 + s.jitter * 0.18;

        // Matching linear ground colour from ChunkedTerrain turf shader for seamless root blending
        let gR = 0.16;
        let gG = 0.17;
        let gB = 0.06;

        let cellIdx = 4;
        let heightM = 0.24;
        let widthM = 0.48;
        let bendFlex = 0.95;
        let plumeGlow = 0.85;
        let windLeanAmt = 0.10;
        let instanceYaw = s.yaw;
        let r = 0.45;
        let g = 0.52;
        let b = 0.32;

        if (guild === 2) {
          // --- COASTAL DUNE GUILD (thick overlapping marram banks + sleek anchored sea-oat grain plumes) ---
          const duneTurfR = lerp(0.34, 0.23, vit);
          const duneTurfG = lerp(0.27, 0.22, vit);
          const duneTurfB = lerp(0.135, 0.105, vit);
          // Blend toward warm pale coastal beach sand along outer sand rims
          const sandMix = clamp((1.0 - clusterFill) * 0.65 + (1.0 - dom) * 0.35, 0.08, 0.78);
          gR = lerp(duneTurfR, 0.48, sandMix);
          gG = lerp(duneTurfG, 0.40, sandMix);
          gB = lerp(duneTurfB, 0.25, sandMix);

          const seasonH = lerp(0.34, 1.0, maturity) * mowFactor * regrowthScale;
          const isEdgeShoot = clusterFill < 0.18;
          // Sea-oat grain stalks spawn STRICTLY anchored deep inside dense marram banks (never solo on sand/rock)
          const isSeaOatPlume =
            !isEdgeShoot &&
            clusterFill > 0.56 &&
            dom > 0.36 &&
            s.ny > 0.80 &&
            s.haloScale > 0.98 &&
            mowFactor > 0.65 &&
            s.variantRand > 0.77;

          if (isSeaOatPlume) {
            // Sleek downwind-bowing coastal grain stalks (0.98m-1.46m at full maturity)
            cellIdx = 2;
            heightM = lerp(0.98, 1.46, s.heightRand) * lerp(0.90, 1.06, clusterFill) * seasonH;
            widthM = lerp(0.84, 1.24, s.widthRand) * regrowthScale;
            bendFlex = 1.65;
            plumeGlow = 1.38;
            windLeanAmt = clamp(0.19 + wSpd * 0.014, 0.19, 0.38);
            instanceYaw = Math.atan2(-wDirZ, wDirX) + (s.jitter - 0.5) * 0.95;
            r = clamp((lerp(0.98, 0.90, vit) + warmShift * 0.55) * lumVar, 0.55, 1.0);
            g = clamp((lerp(0.92, 0.89, vit) + warmShift * 0.3) * lumVar, 0.50, 1.0);
            b = clamp((lerp(0.76, 0.73, vit) - warmShift * 0.4) * lumVar, 0.38, 0.94);
          } else if (isEdgeShoot) {
            // Sparse lone edge shoots feathering dune banks into open pale sand (tall enough to read as blades, not specks)
            cellIdx = 3;
            heightM = lerp(0.36, 0.62, s.heightRand) * lerp(0.56, 1.0, maturity) * mowFactor * regrowthScale;
            widthM = lerp(0.52, 0.80, s.widthRand) * regrowthScale;
            bendFlex = 1.18;
            plumeGlow = 1.02;
            windLeanAmt = clamp(0.15 + wSpd * 0.012, 0.15, 0.34);
            r = clamp((lerp(0.98, 0.90, vit) + warmShift) * lumVar, 0.52, 1.0);
            g = clamp((lerp(0.92, 0.90, vit) + warmShift * 0.4) * lumVar, 0.50, 1.0);
            b = clamp((lerp(0.75, 0.72, vit) - warmShift * 0.45) * lumVar, 0.36, 0.92);
          } else if (s.tierRand < 0.34) {
            // Low dense marram understory filling bases & edges of dune banks
            cellIdx = s.variantRand < 0.52 ? 0 : 1;
            heightM = lerp(0.26, 0.52, s.heightRand) * lerp(0.48, 1.0, maturity) * mowFactor * regrowthScale;
            widthM = lerp(0.76, 1.18, s.widthRand) * regrowthScale;
            bendFlex = 1.05;
            plumeGlow = 1.05;
            windLeanAmt = clamp(0.13 + wSpd * 0.010, 0.13, 0.30);
            r = clamp((lerp(0.96, 0.85, vit) + warmShift) * lumVar, 0.46, 1.0);
            g = clamp((lerp(0.91, 0.90, vit) + warmShift * 0.35) * lumVar, 0.46, 1.0);
            b = clamp((lerp(0.71, 0.69, vit) - warmShift * 0.45) * lumVar, 0.33, 0.92);
          } else {
            // Thick overlapping knee-to-chest marram dune banks (0.58m-1.22m)
            cellIdx = s.variantRand < 0.50 ? 0 : 1;
            heightM = lerp(0.58, 1.18, s.heightRand) * lerp(0.86, 1.10, clusterFill) * seasonH;
            widthM = lerp(0.94, 1.52, s.widthRand) * lerp(0.90, 1.14, clusterFill) * regrowthScale;
            bendFlex = 1.38;
            plumeGlow = 1.18;
            windLeanAmt = clamp(0.16 + wSpd * 0.012, 0.16, 0.35);
            r = clamp((lerp(0.97, 0.86, vit) + warmShift) * lumVar, 0.48, 1.0);
            g = clamp((lerp(0.92, 0.91, vit) + warmShift * 0.35) * lumVar, 0.48, 1.0);
            b = clamp((lerp(0.72, 0.70, vit) - warmShift * 0.45) * lumVar, 0.34, 0.94);
          }
        } else if (guild === 0) {
          // --- MEADOW & FERTILE VALLEY GUILD (multi-tier: low understory -> knee-high -> chest-high tallgrass) ---
          gR = lerp(0.24, 0.105, vit);
          gG = lerp(0.17, 0.165, vit);
          gB = lerp(0.065, 0.050, vit);

          const valleyFert = clamp(
            smoothstep(0.30, 0.72, soilMoist) * 0.76 + smoothstep(0.04, 0.36, rFlow) * 0.55,
            0,
            1
          );
          const nearPlantain = s.haloScale < 0.98;

          if (!nearPlantain && clusterFill > 0.52 && valleyFert > 0.34 && s.tierRand > 0.76) {
            // Tier 3: Chest-high tallgrass stands (0.95m-1.44m) in rich damp valley/meadow drift cores
            cellIdx = s.variantRand > 0.46 ? 6 : 5;
            heightM =
              lerp(0.95, 1.44, s.heightRand) *
              lerp(0.88, 1.06, valleyFert) *
              lerp(0.30, 1.0, maturity) *
              mowFactor *
              regrowthScale;
            widthM = lerp(0.92, 1.38, s.widthRand) * regrowthScale;
            bendFlex = 1.46;
            plumeGlow = 1.26;
            windLeanAmt = clamp(0.11 + wSpd * 0.009, 0.11, 0.28);
          } else if (!nearPlantain && clusterFill > 0.32 && s.tierRand > 0.36) {
            // Tier 2: Knee-high overlapping drifts (0.44m-0.82m) across hillsides, temperate slopes & meadow swells
            cellIdx = s.variantRand > 0.66 ? 6 : 5;
            heightM =
              lerp(0.44, 0.82, s.heightRand) *
              lerp(0.86, 1.06, clusterFill) *
              lerp(0.38, 1.0, maturity) *
              mowFactor *
              regrowthScale;
            widthM = lerp(0.78, 1.22, s.widthRand) * regrowthScale;
            bendFlex = 1.16;
            plumeGlow = 1.04;
            windLeanAmt = clamp(0.08 + wSpd * 0.007, 0.08, 0.22);
          } else {
            // Tier 1: Dense overlapping low understory (0.14m-0.34m) filling edges, clearings & Plantain halos
            cellIdx = s.variantRand > 0.56 ? 5 : 4;
            heightM =
              lerp(0.14, 0.34, s.heightRand) *
              s.haloScale *
              lerp(0.56, 1.0, maturity) *
              mowFactor *
              regrowthScale;
            widthM = lerp(0.64, 1.02, s.widthRand) * regrowthScale;
            bendFlex = 0.84;
            plumeGlow = 0.84;
            windLeanAmt = clamp(0.06 + wSpd * 0.006, 0.06, 0.17);
          }
          // Cohesive deep olive-sage blending seamlessly into meadow turf (keeping emerald Broadleaf Plantain distinct)
          r = clamp((lerp(0.78, 0.48, vit) + warmShift * 0.85) * lumVar, 0.32, 0.86);
          g = clamp((lerp(0.70, 0.61, vit) + warmShift * 0.22) * lumVar, 0.36, 0.80);
          b = clamp((lerp(0.40, 0.34, vit) - warmShift * 0.30) * lumVar, 0.20, 0.62);
        } else if (guild === 1) {
          // --- TUNDRA GUILD (compact mossy sedge understory, 0.12m-0.30m) ---
          gR = lerp(0.19, 0.13, vit);
          gG = lerp(0.13, 0.155, vit);
          gB = lerp(0.072, 0.078, vit);

          cellIdx = s.variantRand < 0.56 ? 7 : 8;
          heightM =
            lerp(0.12, 0.30, s.heightRand) *
            s.haloScale *
            lerp(0.58, 1.0, maturity) *
            mowFactor *
            regrowthScale;
          widthM = lerp(0.38, 0.66, s.widthRand) * regrowthScale;
          bendFlex = 0.55;
          plumeGlow = 0.78;
          windLeanAmt = clamp(0.10 + wSpd * 0.008, 0.10, 0.24);
          r = clamp((lerp(0.82, 0.62, vit) + warmShift) * lumVar, 0.36, 0.90);
          g = clamp((lerp(0.72, 0.68, vit) + warmShift * 0.22) * lumVar, 0.38, 0.86);
          b = clamp((lerp(0.52, 0.50, vit) - warmShift * 0.28) * lumVar, 0.28, 0.76);
        } else {
          // --- STEPPE GUILD (low scrub understory + knee-high bunchgrass/feather-grass pockets) ---
          gR = lerp(0.27, 0.19, vit);
          gG = lerp(0.18, 0.175, vit);
          gB = lerp(0.068, 0.065, vit);

          const nearPlantain = s.haloScale < 0.98;
          if (!nearPlantain && clusterFill > 0.36 && s.tierRand > 0.52) {
            // Knee-high steppe feather-grass & bunchgrass pockets (0.42m-0.76m)
            cellIdx = s.variantRand > 0.52 ? 10 : 9;
            heightM =
              lerp(0.42, 0.76, s.heightRand) *
              lerp(0.42, 1.0, maturity) *
              mowFactor *
              regrowthScale;
            widthM = lerp(0.52, 0.88, s.widthRand) * regrowthScale;
            bendFlex = 1.08;
            plumeGlow = 1.18;
          } else {
            // Low dry bunchgrass & sparse tussock understory (0.15m-0.33m)
            cellIdx = s.variantRand > 0.40 ? 9 : 11;
            heightM =
              lerp(0.15, 0.33, s.heightRand) *
              s.haloScale *
              lerp(0.56, 1.0, maturity) *
              mowFactor *
              regrowthScale;
            widthM = lerp(0.38, 0.66, s.widthRand) * regrowthScale;
            bendFlex = 0.78;
            plumeGlow = 0.92;
          }
          windLeanAmt = clamp(0.08 + wSpd * 0.007, 0.08, 0.22);
          r = clamp((lerp(0.98, 0.88, vit) + warmShift) * lumVar, 0.54, 1.0);
          g = clamp((lerp(0.88, 0.86, vit) + warmShift * 0.35) * lumVar, 0.52, 1.0);
          b = clamp((lerp(0.60, 0.60, vit) - warmShift * 0.4) * lumVar, 0.36, 0.88);
        }

        // Clamp minimum visible stubble height so mowed/winter grass never collapses into degenerate zero matrices
        heightM = Math.max(0.08, heightM);
        widthM = Math.max(0.24, widthM);

        // Grow predominantly upright + partial slope normal + subtle downwind lean
        _tuftUp
          .set(
            s.nx * 0.26 + wDirX * windLeanAmt,
            0.74 + s.ny * 0.26,
            s.nz * 0.26 + wDirZ * windLeanAmt
          )
          .normalize();
        _qSlope.setFromUnitVectors(_up, _tuftUp);
        _qYaw.setFromAxisAngle(_up, instanceYaw);
        _qFinal.multiplyQuaternions(_qSlope, _qYaw);

        // Seat roots deeper on sloped riverbanks & hillsides so wide cards never float along outer edges
        const slopeSink = 0.045 + (1.0 - s.ny) * widthM * 0.48;
        _pos.set(s.x, s.y - slopeSink, s.z);
        _scale.set(widthM, heightM, widthM);
        _mat.compose(_pos, _qFinal, _scale);
        this.mesh.setMatrixAt(count, _mat);

        _col.setRGB(r, g, b).convertSRGBToLinear();
        this.mesh.setColorAt(count, _col);

        const uvOff = ATLAS_CELLS[cellIdx];
        const i4 = count * 4;
        uvRectData[i4] = uvOff[0];
        uvRectData[i4 + 1] = uvOff[1];
        uvRectData[i4 + 2] = U_STEP;
        uvRectData[i4 + 3] = V_STEP;

        const i3 = count * 3;
        metaData[i3] = s.jitter;
        metaData[i3 + 1] = bendFlex;
        metaData[i3 + 2] = plumeGlow;

        groundColData[i3] = gR;
        groundColData[i3 + 1] = gG;
        groundColData[i3 + 2] = gB;

        slopeNormData[i3] = s.nx;
        slopeNormData[i3 + 1] = s.ny;
        slopeNormData[i3 + 2] = s.nz;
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
    this.groundColorAttr.needsUpdate = true;
    this.slopeNormalAttr.needsUpdate = true;
  }

  public dispose(): void {
    this.group.remove(this.mesh);
    this.mesh.dispose();
    this.geo.dispose();
    this.mat.dispose();
  }
}
