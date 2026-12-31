// Single-draw-call alpha-cutout 3D Grass-Tuft InstancedMesh renderer for all 4 living turf guilds:
// - Meadow grass blades (0.16m-0.34m)
// - Tundra sedge & moss tufts (0.10m-0.22m)
// - Coastal dune / marram grass (0.40m-0.65m)
// - Semi-arid steppe bunchgrass (0.20m-0.36m)
// Crossed 3-card star geometry with skyward-bent normals (zero dark X seams), quadratic root-to-tip
// wind sway driven by live smoothed uWindVec, and strict clearance around Broadleaf Plantain rosettes.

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

const MAX_TUFT_INSTANCES = 18000;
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
  widthRand: number;
  heightRand: number;
  densityThreshold: number;
  /** 1.0 in open turf, reduced softly near Broadleaf Plantain rosettes (0.58m..0.90m halo) */
  haloScale: number;
  gx: number;
  gz: number;
}

const _up = new THREE.Vector3(0, 1, 0);
const _norm = new THREE.Vector3();
const _tuftUp = new THREE.Vector3();
const _pos = new THREE.Vector3();
const _scale = new THREE.Vector3();
const _qSlope = new THREE.Quaternion();
const _qYaw = new THREE.Quaternion();
const _qFinal = new THREE.Quaternion();
const _mat = new THREE.Matrix4();
const _col = new THREE.Color();

// 2x2 atlas quadrant UV offsets (flipY=true -> top row is v=0.5, bottom row is v=0.0)
// Guild 0 = Meadow (top-left), 1 = Tundra (top-right), 2 = Dune (bottom-left), 3 = Steppe (bottom-right)
const GUILD_UV_OFFSETS: ReadonlyArray<[number, number]> = [
  [0.0, 0.5],
  [0.5, 0.5],
  [0.0, 0.0],
  [0.5, 0.0],
];

/**
 * Builds a lightweight 3-card crossed star grass tuft (width 1.0, height 1.0) with 2 height
 * segments per card for graceful quadratic wind bend and skyward-bent vertex normals so
 * crossed cards catch sunlight smoothly without harsh dark X-shaped centre seams.
 */
function createCrossedTuftGeometry(): THREE.BufferGeometry {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const heightFracs: number[] = [];
  const indices: number[] = [];

  const cardAngles = [0, Math.PI / 3, (Math.PI * 2) / 3];
  const yStops = [0.0, 0.52, 1.0];

  for (let c = 0; c < cardAngles.length; c++) {
    const ang = cardAngles[c];
    const cosA = Math.cos(ang);
    const sinA = Math.sin(ang);
    // Slight card-to-card tilt and micro-offset break up artificial star symmetry
    const outX = -sinA;
    const outZ = cosA;
    const baseVert = positions.length / 3;

    for (let r = 0; r < yStops.length; r++) {
      const h = yStops[r];
      // Slight gentle outward splay at top of cards
      const halfW = 0.50 * (1.0 + h * 0.14);
      const tiltOut = h * h * 0.055;

      for (let side = 0; side < 2; side++) {
        const s = side === 0 ? -1 : 1;
        const px = cosA * s * halfW + outX * tiltOut;
        const py = h;
        const pz = sinA * s * halfW + outZ * tiltOut;
        positions.push(px, py, pz);

        // Bend normals predominantly skyward (0.96 Y) with gentle outward radial tilt
        const nx = (cosA * s * 0.14 + outX * 0.12);
        const ny = 0.96;
        const nz = (sinA * s * 0.14 + outZ * 0.12);
        const nLen = Math.hypot(nx, ny, nz);
        normals.push(nx / nLen, ny / nLen, nz / nLen);

        // Local 0.02..0.98 UVs inside quadrant (remapped to 2x2 atlas in vertex shader)
        uvs.push(side === 0 ? 0.02 : 0.98, clamp(h * 0.96 + 0.02, 0.02, 0.98));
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
  private readonly uvOffsetAttr: THREE.InstancedBufferAttribute;
  private readonly phaseAttr: THREE.InstancedBufferAttribute;

  private readonly windVecUniform = { value: new THREE.Vector2(4, 1) };
  private readonly windTimeUniform = { value: 0 };
  private readonly wetnessUniform = { value: 0 };

  private smoothWindX = 4.0;
  private smoothWindZ = 1.0;
  private windInitialized = false;

  constructor(textures: ProceduralTextureSet, isSoftwareGl: boolean) {
    this.geo = createCrossedTuftGeometry();

    const uvOffsets = new Float32Array(MAX_TUFT_INSTANCES * 2);
    const phases = new Float32Array(MAX_TUFT_INSTANCES);
    this.uvOffsetAttr = new THREE.InstancedBufferAttribute(uvOffsets, 2);
    this.phaseAttr = new THREE.InstancedBufferAttribute(phases, 1);
    this.geo.setAttribute('aTuftUv', this.uvOffsetAttr);
    this.geo.setAttribute('aTuftPhase', this.phaseAttr);

    this.mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      map: textures.grassTuftAtlas,
      alphaTest: 0.45,
      alphaToCoverage: !isSoftwareGl,
      transparent: false,
      side: THREE.DoubleSide,
      roughness: 0.88,
      metalness: 0.0,
    });

    const windVecRef = this.windVecUniform;
    const windTimeRef = this.windTimeUniform;
    const wetRef = this.wetnessUniform;

    this.mat.onBeforeCompile = (shader) => {
      shader.uniforms.uWindVec = windVecRef;
      shader.uniforms.uWindTime = windTimeRef;
      shader.uniforms.uWetness = wetRef;

      shader.vertexShader = shader.vertexShader
        .replace(
          '#include <common>',
          `#include <common>
          attribute float aHeightFrac;
          attribute vec2 aTuftUv;
          attribute float aTuftPhase;
          uniform vec2 uWindVec;
          uniform float uWindTime;
          varying float vHeightFrac;`
        )
        .replace(
          '#include <uv_vertex>',
          `#include <uv_vertex>
          #ifdef USE_MAP
            vMapUv = vMapUv * 0.5 + aTuftUv;
          #endif
          vHeightFrac = aHeightFrac;`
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

          // Quadratic root-to-tip wind bend driven smoothly by live smoothed uWindVec & steady uWindTime
          float wSpd = length(uWindVec);
          vec2 wDir = wSpd > 0.15 ? uWindVec / wSpd : vec2(0.92, 0.39);
          float gustAmp = clamp(0.045 + wSpd * 0.017, 0.045, 0.32);
          float wave = dot(tuftXZ, wDir) * 0.22 - uWindTime * 2.45 + aTuftPhase * 0.85;
          float gust = sin(wave) * 0.62 + sin(wave * 1.87 + tuftXZ.x * 0.15 - tuftXZ.y * 0.13) * 0.38;
          float flutter = sin(uWindTime * 4.2 + aTuftPhase * 6.28) * 0.22;

          float quadBend = aHeightFrac * aHeightFrac;
          vec2 disp = wDir * (0.36 + gust * 0.64) * gustAmp * quadBend + vec2(-wDir.y, wDir.x) * flutter * gustAmp * quadBend;
          mvPosition.x += disp.x;
          mvPosition.z += disp.y;
          mvPosition.y -= length(disp) * 0.20;

          mvPosition = modelViewMatrix * mvPosition;
          gl_Position = projectionMatrix * mvPosition;`
        );

      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
          uniform float uWetness;
          varying float vHeightFrac;`
        )
        .replace(
          '#include <normal_fragment_begin>',
          `#include <normal_fragment_begin>
          // Keep skyward-bent vertex normals unflipped on backfaces so DoubleSide cards never invert downward and turn black
          normal = normalize( vNormal );`
        )
        .replace(
          '#include <color_fragment>',
          `#include <color_fragment>
          // Subtle basal AO grounds tuft roots into the turf carpet while sunlit tips stay airy
          float rootAo = mix(0.78, 1.10, smoothstep(0.0, 0.85, vHeightFrac));
          diffuseColor.rgb *= rootAo * (1.0 - uWetness * 0.16);`
        );
    };
    this.mat.customProgramCacheKey = () => 'epoch-grass-tufts-v2';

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
   * Generates deterministic world-space clumpy grass-tuft candidate slots for a 64m full-detail chunk,
   * firmly grounded to the 2m terrain triangle mesh and strictly cleared around Broadleaf Plantain
   * rosettes (culling within 0.58m and softening within 0.90m) so every plantain reads clearly.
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
    // Clumpy organic placement: 115 social clumps x 10..17 tufts (~1,500 candidates per 64m x 64m chunk)
    const clusterCount = 115;
    const eps = 0.75;
    const cullSq = PLANTAIN_CULL_RADIUS * PLANTAIN_CULL_RADIUS;
    const haloSq = PLANTAIN_HALO_RADIUS * PLANTAIN_HALO_RADIUS;

    for (let cl = 0; cl < clusterCount; cl++) {
      const crx = hash2D(cx * 43 + cl * 11, cz * 29 + cl * 17, seed + 9103);
      const crz = hash2D(cx * 61 + cl * 13, cz * 37 + cl * 23, seed + 9209);
      const clX = baseWx + 1.5 + crx * (chunkSize - 3.0);
      const clZ = baseWz + 1.5 + crz * (chunkSize - 3.0);

      const countInCluster = 10 + Math.floor(hash2D(cx * 17 + cl * 7, cz * 31 - cl * 19, seed + 9311) * 8);
      const clusterRadius = 1.05 + hash2D(cx * 13 - cl * 5, cz * 19 + cl * 11, seed + 9419) * 2.65;

      for (let p = 0; p < countInCluster; p++) {
        const u1 = hash2D(cx * 53 + cl * 19 + p * 7, cz * 23 + cl * 41 + p * 3, seed + 9521);
        const u2 = hash2D(cx * 37 + cl * 29 + p * 11, cz * 67 + cl * 13 + p * 5, seed + 9629);
        const ang = u1 * Math.PI * 2;
        const rad = Math.sqrt(u2) * clusterRadius;
        const wx = clamp(clX + Math.cos(ang) * rad, 1, WORLD_SIZE - 2);
        const wz = clamp(clZ + Math.sin(ang) * rad, 1, WORLD_SIZE - 2);

        const y = sampleMeshTriangleHeight(sim, edits, wx, wz);
        if (y < 1.15 || y > 2050.0) continue;

        // Exclude active river beds and inland lake basins
        const rc = sampleRiverChannel(world, wx, wz);
        if (rc && rc.dist < rc.halfWidth * 1.08) continue;
        const lb = sampleLakeBasin(world, wx, wz, 20.0);
        if (lb && lb.signedDist < 1.15) continue;

        // Check slope normal for firm grounding & steep-cliff exclusion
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

        if (ny < 0.66) continue;

        // Keep clear of grounded boulders
        let blocked = false;
        for (let b = 0; b < boulders.length; b++) {
          const bo = boulders[b];
          const dx = wx - bo.x;
          const dz = wz - bo.z;
          const minR = bo.radius + 0.36;
          if (dx * dx + dz * dz < minR * minR) {
            blocked = true;
            break;
          }
        }
        if (blocked) continue;

        // Broadleaf Plantain clearance: strictly cull tufts within 0.58m of any placed plantain rosette
        // and softly trim height in the 0.58m..0.90m halo so rosettes sit cleanly in short-turf pockets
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
            haloScale = Math.min(haloScale, lerp(0.62, 1.0, t));
          }
        }
        if (blocked) continue;

        const gx = clamp(wx / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        const gz = clamp(wz / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);

        const jitter = hash2D(cx * 71 + cl * 7 + p * 17, cz * 43 + cl * 11 + p * 19, seed + 9733);
        const yaw = hash2D(cx * 29 + p * 31, cz * 59 + cl * 23, seed + 9839) * Math.PI * 2;
        const widthRand = hash2D(cx * 19 + cl * 13 + p * 5, cz * 83 + p * 11, seed + 9901);
        const heightRand = hash2D(cx * 89 + p * 7, cz * 17 + cl * 29 + p * 13, seed + 9949);

        const radialNorm = clamp(rad / Math.max(0.1, clusterRadius), 0, 1);
        const densityThreshold = clamp(radialNorm * 0.48 + jitter * 0.46, 0.05, 0.94);

        slots.push({
          x: wx,
          y,
          z: wz,
          nx,
          ny,
          nz,
          yaw,
          jitter,
          widthRand,
          heightRand,
          densityThreshold,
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
   * live FloraSim turf guild densities, seasonal turfVitality, snowpack burial, and sculpt scars.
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
    const world = sim.world;

    const uvData = this.uvOffsetAttr.array as Float32Array;
    const phaseData = this.phaseAttr.array as Float32Array;
    let count = 0;

    for (const slots of chunkSlots) {
      for (let i = 0; i < slots.length; i++) {
        if (count >= MAX_TUFT_INSTANCES) break;
        const s = slots[i];

        // Hide cleanly under winter snowpack or where player sculpting stripped turf to bare soil
        const snow = bilerp(snowArr, GRID_SIZE, s.gx, s.gz);
        if (snow > 2.2) continue;
        if (Math.abs(edits.getDelta(s.x, s.z)) > 0.08) continue;

        // Domain-warped turf sampling matches the terrain shader so 3D tufts align seamlessly with turf carpet edges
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

        if (dom < 0.14) continue;
        const effDensity = clamp(dom * 1.08, 0, 1);
        if (s.densityThreshold > effDensity) continue;

        const vit = bilerp(vitArr, GRID_SIZE, sgx, sgz);
        const toneVar = 0.89 + s.jitter * 0.22;

        // Disciplined per-guild heights & muted earthy palettes so richer emerald Broadleaf Plantain stands out
        let heightM = 0.22;
        let widthM = 0.30;
        let r = 0.42;
        let g = 0.48;
        let b = 0.28;

        if (guild === 0) {
          // Meadow: clumpy, disciplined 0.16m-0.34m, muted olive-sage -> warm golden-tan straw
          heightM = lerp(0.16, 0.34, s.heightRand) * s.haloScale * lerp(0.84, 1.0, dom);
          widthM = lerp(0.24, 0.40, s.widthRand) * lerp(0.86, 1.02, dom);
          r = lerp(0.56, 0.35, vit) * toneVar;
          g = lerp(0.49, 0.46, vit) * toneVar;
          b = lerp(0.27, 0.24, vit) * toneVar;
        } else if (guild === 1) {
          // Tundra: compact low 0.10m-0.22m sedge/moss tufts, russet-sage
          heightM = lerp(0.10, 0.22, s.heightRand) * s.haloScale;
          widthM = lerp(0.22, 0.36, s.widthRand);
          r = lerp(0.48, 0.38, vit) * toneVar;
          g = lerp(0.41, 0.44, vit) * toneVar;
          b = lerp(0.28, 0.29, vit) * toneVar;
        } else if (guild === 2) {
          // Coastal Dune: tall windswept 0.40m-0.65m marram blades on sandy rims (zero plantain here)
          heightM = lerp(0.40, 0.65, s.heightRand) * lerp(0.85, 1.05, dom);
          widthM = lerp(0.36, 0.56, s.widthRand);
          r = lerp(0.68, 0.55, vit) * toneVar;
          g = lerp(0.62, 0.57, vit) * toneVar;
          b = lerp(0.40, 0.37, vit) * toneVar;
        } else {
          // Semi-Arid Steppe: spiky 0.20m-0.36m bunchgrass, warm dry ochre-straw
          heightM = lerp(0.20, 0.36, s.heightRand) * s.haloScale;
          widthM = lerp(0.26, 0.42, s.widthRand);
          r = lerp(0.62, 0.50, vit) * toneVar;
          g = lerp(0.51, 0.48, vit) * toneVar;
          b = lerp(0.28, 0.26, vit) * toneVar;
        }

        // Grow mostly upright (68% vertical + 32% slope normal) with firm root grounding
        _norm.set(s.nx, s.ny, s.nz);
        _tuftUp.set(s.nx * 0.32, 0.68 + s.ny * 0.32, s.nz * 0.32).normalize();
        _qSlope.setFromUnitVectors(_up, _tuftUp);
        _qYaw.setFromAxisAngle(_up, s.yaw);
        _qFinal.multiplyQuaternions(_qSlope, _qYaw);

        _pos.set(s.x, s.y - 0.015, s.z);
        _scale.set(widthM, heightM, widthM);
        _mat.compose(_pos, _qFinal, _scale);
        this.mesh.setMatrixAt(count, _mat);

        _col.setRGB(clamp(r, 0, 1), clamp(g, 0, 1), clamp(b, 0, 1)).convertSRGBToLinear();
        this.mesh.setColorAt(count, _col);

        const uvOff = GUILD_UV_OFFSETS[guild];
        uvData[count * 2] = uvOff[0];
        uvData[count * 2 + 1] = uvOff[1];
        phaseData[count] = s.jitter;
        count++;
      }
    }

    this.mesh.count = count;
    this.mesh.instanceMatrix.needsUpdate = true;
    if (this.mesh.instanceColor) {
      this.mesh.instanceColor.needsUpdate = true;
    }
    this.uvOffsetAttr.needsUpdate = true;
    this.phaseAttr.needsUpdate = true;
  }

  public dispose(): void {
    this.group.remove(this.mesh);
    this.mesh.dispose();
    this.geo.dispose();
    this.mat.dispose();
  }
}
