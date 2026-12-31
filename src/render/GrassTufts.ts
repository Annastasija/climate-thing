// Single-draw-call alpha-cutout 3D Grass-Tuft & Sea-Oat InstancedMesh renderer for all 4 turf guilds:
// - Coastal Dunes: lush overlapping arching marram banks (0.45m-0.90m) separated by winding bare-sand
//   paths, dramatic downwind-bowing sea-oat seed plumes (0.85m-1.45m), and sparse sand-edge shoots
// - Meadow, Tundra & Steppe: multi-variant silhouettes gathered into noise-driven swales & drifts
//   (disciplined 0.14m-0.38m inland heights) leaving open short-turf clearings and strict 0.58m
//   clearance around every Broadleaf Plantain rosette
// - Lighting: unflipped skyward normals (zero black backfaces/X-seams), deep root AO grounding
//   dense dune banks into sand, warm sun-backlit translucency on upper tips/plumes, and sweeping gusts.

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

const MAX_TUFT_INSTANCES = 24000;
const PLANTAIN_CULL_RADIUS = 0.58; // Strict clear pocket around every Broadleaf Plantain rosette
const PLANTAIN_HALO_RADIUS = 0.90; // Softly trim grass tufts just outside the plantain pocket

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
  widthRand: number;
  heightRand: number;
  colorRand: number;
  /** World-space billowy/ridged coastal dune bank density (0 = open sand path, 1 = dense hummock core) */
  duneBank: number;
  /** World-space inland swale/drift density (0 = open short-turf clearing, 1 = rich clumpy drift) */
  inlandDrift: number;
  /** 1.0 in open turf, reduced softly near Broadleaf Plantain rosettes (0.58m..0.90m halo) */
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
  // Row 0 (Coastal Dunes): 0=Marram A, 1=Marram B, 2=Tall Sea-Oat Plume, 3=Sparse Sand-Edge Shoot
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
  const yStops = [0.0, 0.34, 0.68, 1.0];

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

    // Per-instance UV rect (uOff, vOff, uScale, vScale) & animation/lighting meta (phase, bendFlex, plumeGlow)
    this.uvRectAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_TUFT_INSTANCES * 4), 4);
    this.metaAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_TUFT_INSTANCES * 3), 3);
    this.geo.setAttribute('aTuftUvRect', this.uvRectAttr);
    this.geo.setAttribute('aTuftMeta', this.metaAttr);

    this.mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: textures.grassTuftAtlas,
      alphaTest: 0.44,
      alphaToCoverage: !isSoftwareGl,
      transparent: false,
      side: THREE.DoubleSide,
      roughness: 0.88,
      metalness: 0.0,
    });

    const windVecRef = this.windVecUniform;
    const windTimeRef = this.windTimeUniform;
    const wetRef = this.wetnessUniform;
    const sunDirRef = this.sunDirUniform;
    const sunColorRef = this.sunColorUniform;
    const sunVisRef = this.sunVisUniform;
    const goldenRef = this.goldenUniform;

    this.mat.onBeforeCompile = (shader) => {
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
          uniform vec2 uWindVec;
          uniform float uWindTime;
          varying float vHeightFrac;
          varying float vPlumeGlow;
          varying vec3 vTuftWorldPos;`
        )
        .replace(
          '#include <uv_vertex>',
          `#include <uv_vertex>
          #ifdef USE_MAP
            vMapUv = vMapUv * aTuftUvRect.zw + aTuftUvRect.xy;
          #endif
          vHeightFrac = aHeightFrac;
          vPlumeGlow = aTuftMeta.z;`
        )
        .replace(
          '#include <project_vertex>',
          `vec4 mvPosition = vec4( transformed, 1.0 );
          #ifdef USE_INSTANCING
            mvPosition = instanceMatrix * mvPosition;
            vec2 tuftXZ = vec2(instanceMatrix[3][0], instanceMatrix[3][2]);
          #else
            vec2 tuftXZ = vec2(0.0);
          #endif

          // Sweeping world-space wind waves & graceful root-to-tip bowing scaled by per-variant flexibility
          float tuftPhase = aTuftMeta.x;
          float bendFlex = aTuftMeta.y;
          float wSpd = length(uWindVec);
          vec2 wDir = wSpd > 0.15 ? uWindVec / wSpd : vec2(0.92, 0.39);
          float gustAmp = clamp(0.048 + wSpd * 0.020, 0.048, 0.38) * bendFlex;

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
          // Deep root ambient occlusion in the bottom 20-24% anchors dense dune banks into sand like soft ground shadows
          float rootShadow = mix(0.28, 1.0, smoothstep(0.0, 0.24, vHeightFrac));
          float tipLift = mix(0.95, 1.12, smoothstep(0.22, 0.94, vHeightFrac));
          diffuseColor.rgb *= rootShadow * tipLift * (1.0 - uWetness * 0.16);`
        )
        .replace(
          '#include <lights_fragment_end>',
          `#include <lights_fragment_end>
          // Warm sun-backlit translucency through upper grass blades & feathered sea-oat plumes
          vec3 viewDirW = normalize(cameraPosition - vTuftWorldPos);
          float backDot = pow(clamp(dot(-viewDirW, uSunDir), 0.0, 1.0), 2.5);
          float grazeSun = clamp(uSunDir.y * 1.4 + 0.25, 0.0, 1.0);
          float upperMask = smoothstep(0.28, 0.95, vHeightFrac);
          vec3 transTint = mix(vec3(1.0, 0.92, 0.58), vec3(1.0, 0.70, 0.28), uGolden);
          float transAmt = (backDot * 0.72 + 0.08) * upperMask * vPlumeGlow * uSunVis * grazeSun;
          reflectedLight.directDiffuse += diffuseColor.rgb * uSunColor * transTint * transAmt;`
        );
    };
    this.mat.customProgramCacheKey = () => 'epoch-grass-tufts-v3';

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
    this.windTimeUniform.value += safeDt;
    this.windVecUniform.value.set(this.smoothWindX, this.smoothWindZ);
    this.sunDirUniform.value.copy(sunDir);
    this.sunColorUniform.value.copy(sunColor);
    this.sunVisUniform.value = sunVis;
    this.goldenUniform.value = goldenFactor;
  }

  /**
   * Generates deterministic world-space grass candidate slots for a 64m full-detail chunk using
   * multi-scale billowy/ridged noise fields so coastal dunes pack tightly into lush overlapping
   * banks separated by bare pale sand paths, while inland meadows/tundra/steppe gather into
   * organic swales and drifts. Strictly maintains the 0.58m clear pocket around Broadleaf Plantain.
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

    // Dense organic jittered lattice (48x48 = 2,304 candidates per 64m chunk -> ~1.33m average spacing),
    // heavily shaped & culled by multi-scale world-space drift/bank noise so tufts pack tightly inside
    // overlapping banks & drifts while leaving clean open sand paths and short-turf clearings between them!
    const gridN = 48;
    const step = chunkSize / gridN;

    for (let iz = 0; iz < gridN; iz++) {
      for (let ix = 0; ix < gridN; ix++) {
        const jx = hash2D(cx * 53 + ix * 7, cz * 29 + iz * 13, seed + 9103);
        const jz = hash2D(cx * 37 + ix * 11, cz * 67 + iz * 5, seed + 9209);
        // Strong organic jitter breaks up any regular lattice feel completely
        const wx = clamp(baseWx + (ix + 0.08 + jx * 0.84) * step, 1, WORLD_SIZE - 2);
        const wz = clamp(baseWz + (iz + 0.08 + jz * 0.84) * step, 1, WORLD_SIZE - 2);

        // Multi-scale world-space noise fields (continuous seamlessly across chunk borders!)
        // 1. Coastal dune banks: billowy warped waves carve winding open pale-sand paths (<0.42)
        //    between dense, lush overlapping marram hummocks & banks (>0.52)
        const dWarpX = world.microNoise.sample(wx * 0.026 + 14.3, wz * 0.026 - 9.7) * 9.5;
        const dWarpZ = world.microNoise.sample(wx * 0.026 - 22.1, wz * 0.026 + 17.4) * 9.5;
        const rawBankA = world.microNoise.fbm((wx + dWarpX) * 0.046 + 31.2, (wz + dWarpZ) * 0.046 - 18.5, 2);
        const rawBankB = world.microNoise.sample(wx * 0.13 - 6.4, wz * 0.13 + 11.8);
        const duneBank = clamp((rawBankA * 0.5 + 0.5) * 0.78 + (rawBankB * 0.5 + 0.5) * 0.22, 0, 1);

        // 2. Inland drifts/swales: patchy organic groupings (>0.52) leaving natural short-turf clearings (<0.42)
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

        // Early reject candidates sitting in deep bare clearings/paths for BOTH coastal and inland fields
        if (duneBank < 0.37 && inlandDrift < 0.42) continue;

        const y = sampleMeshTriangleHeight(sim, edits, wx, wz);
        if (y < 1.15 || y > 2050.0) continue;

        // Exclude active river beds and inland lake basins
        const rc = sampleRiverChannel(world, wx, wz);
        if (rc && rc.dist < rc.halfWidth * 1.08) continue;
        const lb = sampleLakeBasin(world, wx, wz, 20.0);
        if (lb && lb.signedDist < 1.15) continue;

        // Terrain normal for grounding & cliff exclusion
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

        // Keep clear of grounded boulders
        let blocked = false;
        for (let b = 0; b < boulders.length; b++) {
          const bo = boulders[b];
          const dx = wx - bo.x;
          const dz = wz - bo.z;
          const minR = bo.radius + 0.34;
          if (dx * dx + dz * dz < minR * minR) {
            blocked = true;
            break;
          }
        }
        if (blocked) continue;

        // Broadleaf Plantain clearance: strictly cull within 0.58m, softly trim within 0.58m..0.90m
        let haloScale = 1.0;
        for (let k = 0; k < plantains.length; k++) {
          const pl = plantains[k];
          const dx = wx - pl.x;
          const dz = wz - pl.z;
          const dSq = dx * dx + dz * dz;
          if (dSq < cullSq) {
            blocked = true;
            break;
          }
          if (dSq < haloSq) {
            const t = smoothstep(PLANTAIN_CULL_RADIUS, PLANTAIN_HALO_RADIUS, Math.sqrt(dSq));
            haloScale = Math.min(haloScale, lerp(0.58, 1.0, t));
          }
        }
        if (blocked) continue;

        const gx = clamp(wx / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        const gz = clamp(wz / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);

        const jitter = hash2D(cx * 71 + ix * 17, cz * 43 + iz * 19, seed + 9733);
        const variantRand = hash2D(cx * 47 + ix * 23, cz * 89 + iz * 7, seed + 9781);
        const yaw = hash2D(cx * 29 + ix * 31, cz * 59 + iz * 13, seed + 9839) * Math.PI * 2;
        const widthRand = hash2D(cx * 19 + ix * 13, cz * 83 + iz * 11, seed + 9901);
        const heightRand = hash2D(cx * 89 + ix * 7, cz * 17 + iz * 29, seed + 9949);
        const colorRand = hash2D(cx * 61 + ix * 19, cz * 41 + iz * 23, seed + 9973);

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
          widthRand,
          heightRand,
          colorRand,
          duneBank,
          inlandDrift,
          haloScale,
          gx,
          gz,
        });
      }
    }

    return slots;
  }

  /**
   * Rebuilds the single InstancedMesh buffer across active inner high-detail chunks based on
   * live FloraSim turf guild densities, seasonal turfVitality, snowpack burial, live wind lean,
   * and organic edge-inward regrowth over healing sculpt scars.
   */
  public rebuildInstances(
    sim: ClimateSim,
    edits: TerrainEditStore,
    chunkSlots: Iterable<GrassTuftSlot[]>
  ): void {
    const flora = sim.flora;
    const mArr = flora.meadowTurf;
    const tArr = flora.tundraTurf;
    const dArr = flora.duneTurf;
    const sArr = flora.steppeTurf;
    const vitArr = flora.turfVitality;
    const snowArr = sim.snowDepthCm;
    const windVxArr = sim.windVx;
    const windVzArr = sim.windVz;
    const world = sim.world;

    const uvRectData = this.uvRectAttr.array as Float32Array;
    const metaData = this.metaAttr.array as Float32Array;
    let count = 0;

    for (const slots of chunkSlots) {
      for (let i = 0; i < slots.length; i++) {
        if (count >= MAX_TUFT_INSTANCES) break;
        const s = slots[i];

        // Hide cleanly under winter snowpack
        const snow = bilerp(snowArr, GRID_SIZE, s.gx, s.gz);
        if (snow > 2.2) continue;

        // Organic scar-gated regrowth: freshly dug dirt stays bare, then patchy shoots sprout back as scar heals
        const scar = edits.getScar(s.x, s.z);
        let regrowthScale = 1.0;
        if (scar > 0.04) {
          const scarMask = scar + (s.jitter - 0.5) * 0.44;
          if (scarMask > 0.34) continue;
          // Young pioneering shoots start shorter on newly reclaimed scar margins
          regrowthScale = lerp(0.55, 1.0, smoothstep(0.34, 0.05, scarMask));
        }

        // Domain-warped turf sampling matches the terrain shader so 3D tufts align seamlessly with turf carpet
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

        // Apply guild-specific noise clustering (kills uniform polka-dot spacing!)
        let clusterFill = 0;
        if (guild === 2) {
          // Coastal dunes: lush dense overlapping banks (duneBank >= 0.50), clean winding bare sand paths (< 0.40),
          // and a few sparse lone edge shoots feathering along the sand transition (0.38..0.50)
          const bankStrength = smoothstep(0.44, 0.64, s.duneBank);
          const edgeChance = smoothstep(0.37, 0.48, s.duneBank) * 0.22;
          const keepProb = clamp(Math.max(bankStrength * 1.18, edgeChance) * clamp(dom * 1.25, 0.42, 1.0), 0, 1);
          if (s.jitter > keepProb) continue;
          clusterFill = bankStrength;
        } else {
          // Meadow, Tundra & Steppe: gather into patchy swales & drifts (>0.52) with open short-turf clearings (<0.43)
          const driftStrength = smoothstep(0.43, 0.65, s.inlandDrift);
          const keepProb = clamp(driftStrength * clamp(dom * 1.25, 0.32, 1.0), 0, 1);
          if (s.jitter > keepProb) continue;
          clusterFill = driftStrength;
        }

        const vit = bilerp(vitArr, GRID_SIZE, sgx, sgz);
        const wvx = bilerp(windVxArr, GRID_SIZE, s.gx, s.gz);
        const wvz = bilerp(windVzArr, GRID_SIZE, s.gx, s.gz);
        const wSpd = Math.hypot(wvx, wvz);
        const wDirX = wSpd > 0.2 ? wvx / wSpd : 0.92;
        const wDirZ = wSpd > 0.2 ? wvz / wSpd : 0.39;

        // Per-tuft subtle colour variation (sunlit olive, fresh sage, sun-bleached straw/ochre)
        const warmShift = (s.colorRand - 0.5) * 0.14;
        const lumVar = 0.90 + s.jitter * 0.20;

        let cellIdx = 4;
        let heightM = 0.24;
        let widthM = 0.34;
        let bendFlex = 0.95;
        let plumeGlow = 0.85;
        let windLeanAmt = 0.10;
        let instanceYaw = s.yaw;
        let r = 0.45;
        let g = 0.52;
        let b = 0.32;

        if (guild === 2) {
          // --- COASTAL DUNE GUILD (dramatic overlapping banks + towering arching sea-oat plumes) ---
          const isEdgeShoot = clusterFill < 0.20;
          const isSeaOatPlume = !isEdgeShoot && clusterFill > 0.42 && s.variantRand > 0.76;

          if (isSeaOatPlume) {
            // Tall arching sea-oat / seed-plume stalks (0.88m-1.46m) bowing naturally downwind
            cellIdx = 2;
            heightM = lerp(0.88, 1.46, s.heightRand) * lerp(0.90, 1.05, clusterFill) * regrowthScale;
            widthM = lerp(0.76, 1.16, s.widthRand) * regrowthScale;
            bendFlex = 1.65;
            plumeGlow = 1.45;
            windLeanAmt = clamp(0.18 + wSpd * 0.014, 0.18, 0.38);
            // Align the curved plume card predominantly downwind (+/- 32 deg organic spread)
            instanceYaw = Math.atan2(-wDirZ, wDirX) + (s.jitter - 0.5) * 1.1;
            // Warm sunlit golden-straw plume tint (atlas already embeds warm thatch-to-gold gradient)
            r = clamp((lerp(0.99, 0.92, vit) + warmShift * 0.6) * lumVar, 0.55, 1.0);
            g = clamp((lerp(0.93, 0.90, vit) + warmShift * 0.3) * lumVar, 0.50, 1.0);
            b = clamp((lerp(0.78, 0.74, vit) - warmShift * 0.4) * lumVar, 0.38, 0.96);
          } else if (isEdgeShoot) {
            // Sparse lone leaning edge shoots feathering dune banks into bare pale sand
            cellIdx = 3;
            heightM = lerp(0.34, 0.58, s.heightRand) * regrowthScale;
            widthM = lerp(0.40, 0.64, s.widthRand) * regrowthScale;
            bendFlex = 1.20;
            plumeGlow = 1.0;
            windLeanAmt = clamp(0.16 + wSpd * 0.012, 0.16, 0.34);
            r = clamp((lerp(0.96, 0.86, vit) + warmShift) * lumVar, 0.45, 1.0);
            g = clamp((lerp(0.90, 0.88, vit) + warmShift * 0.4) * lumVar, 0.45, 1.0);
            b = clamp((lerp(0.72, 0.68, vit) - warmShift * 0.5) * lumVar, 0.32, 0.92);
          } else {
            // Wide lush arching marram fans (0.50m-0.94m high, overlapping densely in dune hummocks)
            cellIdx = s.variantRand < 0.52 ? 0 : 1;
            heightM = lerp(0.50, 0.94, s.heightRand) * lerp(0.84, 1.08, clusterFill) * regrowthScale;
            widthM = lerp(0.72, 1.22, s.widthRand) * lerp(0.88, 1.12, clusterFill) * regrowthScale;
            bendFlex = 1.32;
            plumeGlow = 1.18;
            windLeanAmt = clamp(0.15 + wSpd * 0.012, 0.15, 0.34);
            // Atlas already embeds brown thatch base -> olive mid -> pale golden tips; gently modulate by vitality
            r = clamp((lerp(0.98, 0.86, vit) + warmShift) * lumVar, 0.48, 1.0);
            g = clamp((lerp(0.92, 0.91, vit) + warmShift * 0.35) * lumVar, 0.48, 1.0);
            b = clamp((lerp(0.72, 0.70, vit) - warmShift * 0.45) * lumVar, 0.34, 0.94);
          }
        } else if (guild === 0) {
          // --- MEADOW GUILD (3 variants, disciplined 0.16m-0.38m height, natural olive-sage) ---
          if (s.variantRand > 0.76 && clusterFill > 0.32) {
            cellIdx = 6; // Wispy seed-headed meadow blades
            heightM = lerp(0.25, 0.38, s.heightRand) * s.haloScale * regrowthScale;
            widthM = lerp(0.36, 0.56, s.widthRand) * regrowthScale;
            bendFlex = 1.12;
            plumeGlow = 1.15;
          } else if (s.variantRand > 0.36 && clusterFill > 0.28) {
            cellIdx = 5; // Fuller arching meadow fan
            heightM = lerp(0.21, 0.35, s.heightRand) * s.haloScale * regrowthScale;
            widthM = lerp(0.40, 0.62, s.widthRand) * regrowthScale;
            bendFlex = 0.96;
            plumeGlow = 0.95;
          } else {
            cellIdx = 4; // Low tousled meadow tussock
            heightM = lerp(0.16, 0.28, s.heightRand) * s.haloScale * regrowthScale;
            widthM = lerp(0.32, 0.50, s.widthRand) * regrowthScale;
            bendFlex = 0.82;
            plumeGlow = 0.85;
          }
          windLeanAmt = clamp(0.06 + wSpd * 0.006, 0.06, 0.18);
          // Cohesive earthy olive-sage matching living meadow turf (keeping emerald Broadleaf Plantain distinct)
          r = clamp((lerp(0.86, 0.56, vit) + warmShift) * lumVar, 0.36, 0.94);
          g = clamp((lerp(0.75, 0.67, vit) + warmShift * 0.25) * lumVar, 0.40, 0.88);
          b = clamp((lerp(0.46, 0.41, vit) - warmShift * 0.35) * lumVar, 0.24, 0.72);
        } else if (guild === 1) {
          // --- TUNDRA GUILD (2 compact low alpine sedge/moss variants, 0.12m-0.26m) ---
          cellIdx = s.variantRand < 0.56 ? 7 : 8;
          heightM = lerp(0.13, 0.26, s.heightRand) * s.haloScale * regrowthScale;
          widthM = lerp(0.28, 0.46, s.widthRand) * regrowthScale;
          bendFlex = 0.55;
          plumeGlow = 0.75;
          windLeanAmt = clamp(0.10 + wSpd * 0.008, 0.10, 0.24);
          r = clamp((lerp(0.82, 0.62, vit) + warmShift) * lumVar, 0.36, 0.90);
          g = clamp((lerp(0.72, 0.68, vit) + warmShift * 0.22) * lumVar, 0.38, 0.86);
          b = clamp((lerp(0.52, 0.50, vit) - warmShift * 0.28) * lumVar, 0.28, 0.76);
        } else {
          // --- STEPPE GUILD (3 dry-country variants, 0.18m-0.38m) ---
          if (s.variantRand > 0.70 && clusterFill > 0.30) {
            cellIdx = 10; // Arching feather-grass with airy awns
            heightM = lerp(0.25, 0.38, s.heightRand) * s.haloScale * regrowthScale;
            widthM = lerp(0.38, 0.58, s.widthRand) * regrowthScale;
            bendFlex = 1.05;
            plumeGlow = 1.18;
          } else if (s.variantRand > 0.28) {
            cellIdx = 9; // Spiky radiating bunchgrass
            heightM = lerp(0.21, 0.35, s.heightRand) * s.haloScale * regrowthScale;
            widthM = lerp(0.34, 0.54, s.widthRand) * regrowthScale;
            bendFlex = 0.80;
            plumeGlow = 0.95;
          } else {
            cellIdx = 11; // Sparse dry tussock
            heightM = lerp(0.17, 0.29, s.heightRand) * s.haloScale * regrowthScale;
            widthM = lerp(0.28, 0.46, s.widthRand) * regrowthScale;
            bendFlex = 0.72;
            plumeGlow = 0.85;
          }
          windLeanAmt = clamp(0.08 + wSpd * 0.007, 0.08, 0.22);
          r = clamp((lerp(0.98, 0.88, vit) + warmShift) * lumVar, 0.54, 1.0);
          g = clamp((lerp(0.88, 0.86, vit) + warmShift * 0.35) * lumVar, 0.52, 1.0);
          b = clamp((lerp(0.60, 0.60, vit) - warmShift * 0.4) * lumVar, 0.36, 0.88);
        }

        // Grow predominantly upright + partial slope normal + subtle downwind lean (stronger on exposed dunes)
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

        // Seat roots slightly below triangle surface so zero blades float on curved slopes
        _pos.set(s.x, s.y - 0.025, s.z);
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
  }

  public dispose(): void {
    this.group.remove(this.mesh);
    this.mesh.dispose();
    this.geo.dispose();
    this.mat.dispose();
  }
}
