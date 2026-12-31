// Hybrid InstancedMesh renderer for emergent Cattails / Reedmace (Typha latifolia):
// 1. Alpha-cutout uneven splayed sword-blade cards (1 InstancedMesh draw call, alphaTest + alphaToCoverage)
// 2. Low-poly 3D volumetric stalk + cylindrical/tapered capsule "corndog" seed heads (1 InstancedMesh draw call)
//    with stage-driven vertex morphing & velvety PBR shading across Stages 3-6 and exact synchronised wind sway
// 3. Pooled downwind-drifting cottony seed-fluff particles (1 THREE.Points draw call when Stage 5/windy Stage 6 active)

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
import { CattailFluffParticles } from './CattailFluffParticles';
import { BoulderAvoid, sampleMeshTriangleHeight } from './PlantainFlora';
import { ProceduralTextureSet } from './ProceduralTextures';

const MAX_CATTAIL_INSTANCES = 9600;
const MAX_HEAD_INSTANCES = 14400;
const CATTAIL_FADE_START = 68.0;
const CATTAIL_FADE_END = 114.0;
const HEAD_FADE_START = 56.0;
const HEAD_FADE_END = 98.0;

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
const _stalkUp = new THREE.Vector3();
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
      const v = r / segsY; // 0 = rooted bed/mud base, 1 = top of splayed blades
      // Gentle outward splay toward top so wild sword tips flare naturally
      const splay = 1.0 + v * 0.14;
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

/**
 * Builds a single lightweight low-poly 3D volumetric Cattail stalk + tapered capsule "corndog" head
 * + pointed upper pollen/pin tip (unit height 0..1, real-world radii in metres).
 * Attributes:
 * - aHeightFrac (0..1 root to tip, drives wind sway identical to blade cards)
 * - aPartMask (0 = stem, 1 = volumetric capsule seed head, 2 = pointed upper pollen spike/pin)
 * - aHeadFrac (0..1 along the head/tip length for stage morphing & burst mottling)
 */
function createCattailHeadGeometry(): THREE.BufferGeometry {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const heightFracs: number[] = [];
  const partMasks: number[] = [];
  const headFracs: number[] = [];
  const indices: number[] = [];

  const appendLatheSection = (
    rings: Array<{ y: number; r: number; ny: number; hf: number }>,
    radialSegs: number,
    partMask: number
  ) => {
    const baseVert = positions.length / 3;
    const stride = radialSegs + 1;

    for (let ri = 0; ri < rings.length; ri++) {
      const ring = rings[ri];
      const vCoord = rings.length > 1 ? ri / (rings.length - 1) : 0;
      for (let s = 0; s <= radialSegs; s++) {
        const uCoord = s / radialSegs;
        const theta = uCoord * Math.PI * 2;
        const cosT = Math.cos(theta);
        const sinT = Math.sin(theta);

        positions.push(cosT * ring.r, ring.y, sinT * ring.r);

        // Smooth outward cylindrical/capsule normal
        const horiz = Math.sqrt(Math.max(0.0001, 1.0 - ring.ny * ring.ny));
        normals.push(cosT * horiz, ring.ny, sinT * horiz);

        uvs.push(uCoord, vCoord);
        heightFracs.push(ring.y);
        partMasks.push(partMask);
        headFracs.push(ring.hf);
      }
    }

    for (let ri = 0; ri < rings.length - 1; ri++) {
      const rowA = baseVert + ri * stride;
      const rowB = rowA + stride;
      for (let s = 0; s < radialSegs; s++) {
        indices.push(rowA + s, rowB + s, rowA + s + 1);
        indices.push(rowA + s + 1, rowB + s, rowB + s + 1);
      }
    }
  };

  // Part 1: Slender central stalk from root (y=0.0) up into base of seed head (y=0.73), 6 radial segments
  appendLatheSection(
    [
      { y: 0.0, r: 0.0115, ny: 0.0, hf: 0.0 },
      { y: 0.22, r: 0.0105, ny: 0.0, hf: 0.25 },
      { y: 0.46, r: 0.0095, ny: 0.0, hf: 0.55 },
      { y: 0.64, r: 0.0085, ny: 0.0, hf: 0.82 },
      { y: 0.73, r: 0.0080, ny: 0.0, hf: 1.0 },
    ],
    6,
    0.0
  );

  // Part 2: Plump cylindrical/tapered capsule "corndog" seed head (y=0.70..0.905), 8 radial segments
  appendLatheSection(
    [
      { y: 0.70, r: 0.009, ny: -0.82, hf: 0.0 },
      { y: 0.720, r: 0.032, ny: -0.36, hf: 0.10 },
      { y: 0.760, r: 0.0385, ny: -0.04, hf: 0.30 },
      { y: 0.805, r: 0.0395, ny: 0.0, hf: 0.50 },
      { y: 0.848, r: 0.0385, ny: 0.05, hf: 0.72 },
      { y: 0.885, r: 0.031, ny: 0.38, hf: 0.90 },
      { y: 0.905, r: 0.010, ny: 0.82, hf: 1.0 },
    ],
    8,
    1.0
  );

  // Part 3: Pointed upper male pollen spike / dried spike tip (y=0.90..1.00), 6 radial segments
  appendLatheSection(
    [
      { y: 0.898, r: 0.011, ny: -0.15, hf: 0.0 },
      { y: 0.928, r: 0.0165, ny: 0.04, hf: 0.30 },
      { y: 0.966, r: 0.0115, ny: 0.24, hf: 0.68 },
      { y: 1.0, r: 0.0014, ny: 0.96, hf: 1.0 },
    ],
    6,
    2.0
  );

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setAttribute('aHeightFrac', new THREE.Float32BufferAttribute(heightFracs, 1));
  geo.setAttribute('aPartMask', new THREE.Float32BufferAttribute(partMasks, 1));
  geo.setAttribute('aHeadFrac', new THREE.Float32BufferAttribute(headFracs, 1));
  geo.setIndex(indices);
  return geo;
}

export class CattailFloraRenderer {
  public readonly group = new THREE.Group();

  // 1. Alpha-cutout splayed blade cards (1 draw call)
  private readonly geo: THREE.BufferGeometry;
  private readonly mat: THREE.MeshStandardMaterial;
  private readonly mesh: THREE.InstancedMesh;

  private readonly uvRectData = new Float32Array(MAX_CATTAIL_INSTANCES * 4);
  private readonly metaData = new Float32Array(MAX_CATTAIL_INSTANCES * 3);
  private readonly slopeData = new Float32Array(MAX_CATTAIL_INSTANCES * 3);

  private readonly uvRectAttr: THREE.InstancedBufferAttribute;
  private readonly metaAttr: THREE.InstancedBufferAttribute;
  private readonly slopeAttr: THREE.InstancedBufferAttribute;

  // 2. Volumetric 3D stalks + "corndog" seed heads (1 draw call)
  private readonly headGeo: THREE.BufferGeometry;
  private readonly headMat: THREE.MeshStandardMaterial;
  private readonly headMesh: THREE.InstancedMesh;

  private readonly headMetaData = new Float32Array(MAX_HEAD_INSTANCES * 4);
  private readonly headBaseData = new Float32Array(MAX_HEAD_INSTANCES * 4);
  private readonly headSlopeData = new Float32Array(MAX_HEAD_INSTANCES * 3);

  private readonly headMetaAttr: THREE.InstancedBufferAttribute;
  private readonly headBaseAttr: THREE.InstancedBufferAttribute;
  private readonly headSlopeAttr: THREE.InstancedBufferAttribute;

  // 3. Pooled downwind seed-fluff particles (1 draw call when Stage 5 / windy Stage 6 active)
  private readonly fluffParticles: CattailFluffParticles;

  // Shared synchronised environment uniforms
  private readonly windVecUniform = { value: new THREE.Vector2(4, 1) };
  private readonly windTimeUniform = { value: 0 };
  private readonly wetnessUniform = { value: 0 };
  private readonly sunDirUniform = { value: new THREE.Vector3(0.5, 0.7, 0.4) };
  private readonly sunColorUniform = { value: new THREE.Color(0xfff4dd) };

  private smoothWindX = 4.0;
  private smoothWindZ = 1.0;
  private windInitialized = false;

  constructor(textures: ProceduralTextureSet, isSoftwareGl: boolean) {
    // --- 1. Splayed Blade Cards ---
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

          // Heavier, lower-frequency rhythmic wind sway shared identically with 3D volumetric seed heads
          float wSpd = length(uWindVec);
          vec2 wDir = wSpd > 0.12 ? uWindVec / wSpd : vec2(0.90, 0.43);
          float gustAmt = clamp(0.10 + wSpd * 0.068, 0.10, 1.25);
          float reedFlex = aReedMeta.y;
          float phaseBase = dot(instBase.xz, wDir) * 0.16 - uWindTime * (1.08 + wSpd * 0.055);
          float swellWave = sin(phaseBase + aReedMeta.x * 4.2) * 0.68
            + sin(phaseBase * 1.72 + instBase.x * 0.11 - instBase.z * 0.09) * 0.32;
          float topNod = sin(uWindTime * 2.15 + instBase.x * 0.55 + instBase.z * 0.47) * 0.16;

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
          float rootZone = max(0.24, vWaterFrac + 0.15);
          float rootAO = mix(0.54, 1.0, smoothstep(0.0, rootZone, vHeightFrac));
          float hillShade = mix(0.80, 1.0, vHillLit);
          diffuseColor.rgb *= rootAO * hillShade * (1.0 - uWetness * 0.14);`
        )
        .replace(
          '#include <lights_fragment_end>',
          `#include <lights_fragment_end>
          // Gate direct sunlight by hillside slope illumination so shaded lake shores never glow brightly
          reflectedLight.directDiffuse *= mix(0.26, 1.0, vHillLit);
          // Subtle warm backlit translucency through sunlit reed blades
          vec3 viewDirR = normalize(cameraPosition - vReedWorldPos);
          vec3 sunDirR = normalize(uSunDir);
          float backLit = pow(max(0.0, dot(viewDirR, -sunDirR)), 3.2);
          float sunUp = smoothstep(0.05, 0.32, sunDirR.y);
          float bladeTrans = smoothstep(0.32, 0.92, vHeightFrac) * (0.14 + backLit * 0.86) * sunUp * mix(0.15, 1.0, vHillLit);
          reflectedLight.directDiffuse += diffuseColor.rgb * uSunColor * bladeTrans * 0.09;`
        );
    };
    this.mat.customProgramCacheKey = () => 'epoch-cattail-flora-v3';

    this.mesh = new THREE.InstancedMesh(this.geo, this.mat, MAX_CATTAIL_INSTANCES);
    this.mesh.count = 0;
    this.mesh.castShadow = false;
    this.mesh.receiveShadow = !isSoftwareGl;
    this.mesh.frustumCulled = false;
    this.group.add(this.mesh);

    // --- 2. 3D Volumetric Cattail Stalks & "Corndog" Seed Heads (1 extra draw call) ---
    this.headGeo = createCattailHeadGeometry();

    // aHeadMeta = vec4(clumpJitter, bendFlex, waterFrac, stageFloat)
    this.headMetaAttr = new THREE.InstancedBufferAttribute(this.headMetaData, 4);
    this.headMetaAttr.setUsage(THREE.DynamicDrawUsage);
    // aHeadBase = vec4(clumpBaseX, clumpBaseZ, stalkRandA, stalkRandB)
    this.headBaseAttr = new THREE.InstancedBufferAttribute(this.headBaseData, 4);
    this.headBaseAttr.setUsage(THREE.DynamicDrawUsage);
    this.headSlopeAttr = new THREE.InstancedBufferAttribute(this.headSlopeData, 3);
    this.headSlopeAttr.setUsage(THREE.DynamicDrawUsage);

    this.headGeo.setAttribute('aHeadMeta', this.headMetaAttr);
    this.headGeo.setAttribute('aHeadBase', this.headBaseAttr);
    this.headGeo.setAttribute('aSlopeNormal', this.headSlopeAttr);

    this.headMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.92,
      metalness: 0.0,
    });

    this.headMat.onBeforeCompile = (shader) => {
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
          attribute float aPartMask;
          attribute float aHeadFrac;
          attribute vec4 aHeadMeta;
          attribute vec4 aHeadBase;
          attribute vec3 aSlopeNormal;
          uniform vec2 uWindVec;
          uniform float uWindTime;
          uniform vec3 uSunDir;
          varying float vHeightFrac;
          varying float vPartMask;
          varying float vHeadFrac;
          varying float vWaterFrac;
          varying float vStage;
          varying float vHillLit;
          varying vec2 vHeadUv;
          varying vec2 vStalkSeed;
          varying vec3 vHeadWorldPos;`
        )
        .replace(
          '#include <beginnormal_vertex>',
          `#include <beginnormal_vertex>
          // Compensate normal Y slightly for tall Y-scaled stalk matrices so rounded capsule caps light naturally
          objectNormal = normalize(vec3(objectNormal.x, objectNormal.y * 0.55, objectNormal.z));`
        )
        .replace(
          '#include <begin_vertex>',
          `#include <begin_vertex>
          float st = aHeadMeta.w;
          float angleRad = uv.x * 6.2831853;

          // Stage-driven 3D morphological sculpting:
          // Stage 3 (PollenSpike): slender olive lower cylinder + plump tall golden upper pollen spike
          // Stage 4 (BrownHead): plump velvety chocolate-brown corndog + thin crisp dried upper pin
          // Stage 5 (BurstingFluff): swollen ragged cottony lumpy cylinder bursting open with fluff
          // Stage 6 (WinterReeds): thinner eroded weathered winter stub on dry stalk
          if (aPartMask > 0.5 && aPartMask < 1.5) {
            float radScale = 1.0;
            if (st < 3.5) {
              radScale = 0.60;
            } else if (st < 4.5) {
              radScale = 1.28;
            } else if (st < 5.5) {
              float bulgeA = sin(angleRad * 3.0 + aHeadFrac * 13.0 + aHeadBase.z * 18.0);
              float bulgeB = cos(angleRad * 2.0 - aHeadFrac * 9.5 + aHeadBase.w * 15.0);
              float splitBump = max(0.0, bulgeA * 0.58 + bulgeB * 0.42);
              radScale = 1.36 + splitBump * 0.64 * sin(aHeadFrac * 3.14159);
            } else {
              float erode = 0.56 + 0.18 * sin(angleRad * 2.0 + aHeadFrac * 11.0 + aHeadBase.z * 12.0);
              radScale = mix(0.76, 0.46, aHeadFrac) * (0.86 + erode * 0.35);
            }
            transformed.xz *= radScale;
          } else if (aPartMask >= 1.5) {
            float tipScale = 1.0;
            if (st < 3.5) {
              tipScale = 1.55;
              transformed.y = 0.90 + (transformed.y - 0.90) * 1.35;
            } else if (st < 4.5) {
              tipScale = 0.36;
            } else if (st < 5.5) {
              tipScale = 0.34;
            } else {
              tipScale = 0.24;
              transformed.y = 0.90 + (transformed.y - 0.90) * 0.55;
            }
            transformed.xz *= tipScale;
          } else {
            // Subtle stalk thickness adjustment by stage
            float stemScale = st > 5.5 ? 0.88 : 1.0;
            transformed.xz *= stemScale;
          }

          vHeightFrac = aHeightFrac;
          vPartMask = aPartMask;
          vHeadFrac = aHeadFrac;
          vWaterFrac = aHeadMeta.z;
          vStage = st;
          vHeadUv = uv;
          vStalkSeed = aHeadBase.zw;
          vHillLit = smoothstep(-0.08, 0.42, dot(normalize(aSlopeNormal), normalize(uSunDir)));`
        )
        .replace(
          '#include <project_vertex>',
          `vec4 headWorld = vec4(transformed, 1.0);
          #ifdef USE_INSTANCING
            vec2 clumpXZ = aHeadBase.xy;
            float camDistH = length(cameraPosition.xz - clumpXZ);
            float distScaleH = 1.0 - smoothstep(${HEAD_FADE_START.toFixed(1)}, ${HEAD_FADE_END.toFixed(1)}, camDistH);
            headWorld.xyz *= distScaleH;
            headWorld = instanceMatrix * headWorld;
          #else
            vec2 clumpXZ = vec2(0.0);
          #endif

          // EXACT same world-space wind phase & height-squared bend formula as cattail blade cards
          // so 3D volumetric corndog heads stay perfectly attached to swaying stems in heavy gales
          float wSpd = length(uWindVec);
          vec2 wDir = wSpd > 0.12 ? uWindVec / wSpd : vec2(0.90, 0.43);
          float gustAmt = clamp(0.10 + wSpd * 0.068, 0.10, 1.25);
          float reedFlex = aHeadMeta.y;
          float phaseBase = dot(clumpXZ, wDir) * 0.16 - uWindTime * (1.08 + wSpd * 0.055);
          float swellWave = sin(phaseBase + aHeadMeta.x * 4.2) * 0.68
            + sin(phaseBase * 1.72 + clumpXZ.x * 0.11 - clumpXZ.y * 0.09) * 0.32;
          float topNod = sin(uWindTime * 2.15 + clumpXZ.x * 0.55 + clumpXZ.y * 0.47) * 0.16;

          float bendCurve = pow(aHeightFrac, 2.2) * reedFlex * gustAmt;
          vec2 dispXZ = wDir * (0.30 + swellWave * 0.70) * bendCurve
            + vec2(-wDir.y, wDir.x) * topNod * bendCurve;
          headWorld.x += dispXZ.x;
          headWorld.z += dispXZ.y;
          headWorld.y -= length(dispXZ) * 0.18;

          vHeadWorldPos = headWorld.xyz;
          vec4 mvPosition = modelViewMatrix * headWorld;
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
          varying float vPartMask;
          varying float vHeadFrac;
          varying float vWaterFrac;
          varying float vStage;
          varying float vHillLit;
          varying vec2 vHeadUv;
          varying vec2 vStalkSeed;
          varying vec3 vHeadWorldPos;`
        )
        .replace(
          '#include <color_fragment>',
          `#include <color_fragment>
          // Procedural velvety botanical PBR albedo per part & cattail stage (linear RGB)
          float grain = sin(vHeadUv.x * 42.0 + vHeadFrac * 24.0 + vStalkSeed.x * 21.0) * 0.5 + 0.5;
          float microSpeck = sin(vHeadUv.x * 88.0 - vHeadFrac * 56.0 + vStalkSeed.y * 37.0) * 0.5 + 0.5;
          float velour = mix(0.86, 1.12, grain * 0.65 + microSpeck * 0.35);

          vec3 partRgb = vec3(0.14, 0.22, 0.06);
          if (vPartMask < 0.5) {
            // Central cylindrical stem (olive-green in summer -> warm golden straw in autumn -> dry pale tan in winter)
            if (vStage < 4.5) {
              partRgb = mix(vec3(0.095, 0.165, 0.048), vec3(0.175, 0.265, 0.078), smoothstep(0.15, 0.72, vHeightFrac));
            } else if (vStage < 5.5) {
              partRgb = mix(vec3(0.19, 0.16, 0.068), vec3(0.32, 0.26, 0.11), smoothstep(0.15, 0.72, vHeightFrac));
            } else {
              partRgb = mix(vec3(0.21, 0.175, 0.105), vec3(0.35, 0.295, 0.185), smoothstep(0.15, 0.72, vHeightFrac));
            }
          } else if (vPartMask < 1.5) {
            // Volumetric capsule seed head ("corndog")
            if (vStage < 3.5) {
              // Stage 3 PollenSpike: firm olive-green lower female spike
              partRgb = mix(vec3(0.125, 0.195, 0.052), vec3(0.215, 0.295, 0.078), vHeadFrac) * velour;
            } else if (vStage < 4.5) {
              // Stage 4 BrownHead: rich velvety dark chocolate-chestnut cylindrical corndog!
              vec3 darkChoc = vec3(0.105, 0.042, 0.016);
              vec3 midChoc = vec3(0.195, 0.082, 0.032);
              vec3 warmSienna = vec3(0.285, 0.125, 0.048);
              float endDark = smoothstep(0.0, 0.14, vHeadFrac) * smoothstep(1.0, 0.86, vHeadFrac);
              partRgb = mix(darkChoc, mix(midChoc, warmSienna, grain * 0.58), endDark) * velour;
            } else if (vStage < 5.5) {
              // Stage 5 BurstingFluff: warm cinnamon-brown ragged cylinder bursting open with creamy-white cotton fluff
              float splitWave = sin(vHeadUv.x * 18.849 + vHeadFrac * 11.0 + vStalkSeed.x * 16.0) * 0.52
                + cos(vHeadUv.x * 12.566 - vHeadFrac * 16.0 + vStalkSeed.y * 19.0) * 0.48;
              float cottonMask = smoothstep(-0.22, 0.24, splitWave + sin(vHeadFrac * 3.14159) * 0.36);
              vec3 splitBrown = vec3(0.185, 0.082, 0.034) * velour;
              vec3 creamCotton = vec3(0.92, 0.89, 0.80) * mix(0.93, 1.07, microSpeck);
              partRgb = mix(splitBrown, creamCotton, cottonMask);
            } else {
              // Stage 6 StandingWinterReeds: weathered warm pale brown-grey tattered stub with dry fuzz
              float fuzzMask = smoothstep(0.38, 0.74, grain * 0.6 + microSpeck * 0.4);
              vec3 wornBrown = vec3(0.18, 0.125, 0.075);
              vec3 paleGreyFuzz = vec3(0.48, 0.44, 0.37);
              partRgb = mix(wornBrown, paleGreyFuzz, fuzzMask * 0.62) * velour;
            }
          } else {
            // Pointed upper spike / male pollen tip
            if (vStage < 3.5) {
              // Stage 3 PollenSpike: bright golden-yellow pollen-dusted upper spike
              partRgb = mix(vec3(0.55, 0.42, 0.06), vec3(0.84, 0.68, 0.12), smoothstep(0.0, 0.75, vHeadFrac)) * velour;
            } else {
              // Dried slender golden-tan upper pin
              partRgb = vec3(0.34, 0.26, 0.14) * velour;
            }
          }

          float rootZone = max(0.22, vWaterFrac + 0.14);
          float rootAO = mix(0.60, 1.0, smoothstep(0.0, rootZone, vHeightFrac));
          float hillShade = mix(0.88, 1.0, vHillLit);
          diffuseColor.rgb *= partRgb * rootAO * hillShade * (1.0 - uWetness * 0.12);`
        )
        .replace(
          '#include <lights_fragment_end>',
          `#include <lights_fragment_end>
          reflectedLight.directDiffuse *= mix(0.75, 1.0, vHillLit);
          // Subtle velvety peach-fuzz rim sheen on sunlit cylindrical heads & cottony bursting fluff
          if (vPartMask > 0.5 && vPartMask < 1.5) {
            vec3 sunDirH = normalize(uSunDir);
            float rimFuzz = pow(1.0 - clamp(abs(dot(normal, geometryViewDir)), 0.0, 1.0), 2.1);
            float sunUpH = smoothstep(0.06, 0.32, sunDirH.y) * mix(0.45, 1.0, vHillLit);
            float rimBoost = (vStage > 4.5 && vStage < 5.5) ? 0.38 : 0.28;
            reflectedLight.directDiffuse += diffuseColor.rgb * uSunColor * rimFuzz * sunUpH * rimBoost;
          }`
        );
    };
    this.headMat.customProgramCacheKey = () => 'epoch-cattail-heads-v1';

    this.headMesh = new THREE.InstancedMesh(this.headGeo, this.headMat, MAX_HEAD_INSTANCES);
    this.headMesh.count = 0;
    this.headMesh.castShadow = !isSoftwareGl;
    this.headMesh.receiveShadow = !isSoftwareGl;
    this.headMesh.frustumCulled = false;
    this.group.add(this.headMesh);

    // --- 3. Pooled Downwind Seed-Fluff Particles (1 draw call when Stage 5 / windy Stage 6 active) ---
    this.fluffParticles = new CattailFluffParticles(textures.cattailFluffTexture);
    this.group.add(this.fluffParticles.points);
  }

  public setWetness(wetness: number): void {
    this.wetnessUniform.value = wetness;
    this.mat.roughness = 0.87 - wetness * 0.18;
    this.headMat.roughness = 0.93 - wetness * 0.14;
  }

  public updateEnvironment(
    dt: number,
    camPos: THREE.Vector3,
    windVx: number,
    windVz: number,
    sunDir: THREE.Vector3,
    sunColor: THREE.Color,
    dayFactor = 1.0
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

    this.fluffParticles.update(
      safeDt,
      camPos.x,
      camPos.z,
      this.smoothWindX,
      this.smoothWindZ,
      sunColor,
      dayFactor
    );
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

        const warpX = world.microNoise.sample(wx * 0.034 + 7.2, wz * 0.034 - 14.8) * 6.5;
        const warpZ = world.microNoise.sample(wx * 0.034 - 18.4, wz * 0.034 + 11.3) * 6.5;
        const clumpA = world.microNoise.fbm((wx + warpX) * 0.068 - 22.1, (wz + warpZ) * 0.068 + 9.4, 2);
        const clumpB = world.microNoise.sample(wx * 0.17 + 5.1, wz * 0.17 - 3.7);
        const reedClump = smoothstep(0.28, 0.64, clumpA * 0.74 + clumpB * 0.26);

        const loneStray = hash2D(cx * 71 + ix * 5, cz * 83 + iz * 13, seed + 14341);
        if (reedClump < 0.12 && loneStray > 0.10) continue;

        const widthRand = hash2D(cx * 17 + ix * 23, cz * 43 + iz * 19, seed + 14449);
        const heightRand = hash2D(cx * 61 + ix * 13, cz * 19 + iz * 29, seed + 14563);
        const jitter = hash2D(cx * 37 + ix * 29, cz * 73 + iz * 11, seed + 14677);
        const variantRand = hash2D(cx * 89 + ix * 3, cz * 41 + iz * 23, seed + 14783);
        const yaw = hash2D(cx * 13 + ix * 31, cz * 53 + iz * 17, seed + 14897) * Math.PI * 2;

        tryPushSlot(wx, wz, reedClump, widthRand, heightRand, jitter, variantRand, yaw, false);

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
   * Rebuilds both the alpha-cutout splayed blade InstancedMesh AND the 3D volumetric seed-head
   * InstancedMesh across active near chunks, while refreshing nearby Stage 5/6 fluff emitters.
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
    const headMaxDistSq = (HEAD_FADE_END + 4.0) * (HEAD_FADE_END + 4.0);
    const fluffDistSq = 58.0 * 58.0;
    const colSpan = 1.0 / 6.0;
    const rowSpan = 1.0 / 2.0;
    const padU = 1.5 / 768.0;
    const padV = 1.5 / 256.0;

    let count = 0;
    let headCount = 0;
    this.fluffParticles.clearEmitters();

    for (const slots of chunkSlots) {
      for (let i = 0; i < slots.length; i++) {
        if (count >= MAX_CATTAIL_INSTANCES) break;
        const s = slots[i];

        const dx = s.x - camX;
        const dz = s.z - camZ;
        const distSq = dx * dx + dz * dz;
        if (distSq > maxDistSq) continue;

        const stage = stageArr[s.cellIdx] as CattailStage;
        if (stage === CattailStage.Dormant) continue;

        // Standing Winter Reeds poke above deep snowpack up to ~55cm;
        // Autumn Bursting Fluff lingers proudly above early frost & light snow up to ~22cm
        const snow = bilerp(snowArr, GRID_SIZE, s.gx, s.gz);
        if (stage === CattailStage.WinterReeds) {
          if (snow > 55.0) continue;
        } else if (stage === CattailStage.BurstingFluff) {
          if (snow > 22.0) continue;
        } else if (snow > 4.0) {
          continue;
        }

        const cover = bilerp(coverArr, GRID_SIZE, s.gx, s.gz);
        if (cover < 0.04) continue;

        const effCover = clamp(cover * 1.15, 0, 1);
        if (s.densityThreshold > effCover) continue;

        // Emergent blade height above waterline/mud with organic clump-to-clump height variation
        let emergentH: number;
        let widthM: number;
        let bendFlex: number;
        if (stage === CattailStage.SpringShoots) {
          emergentH = lerp(0.50, 0.96, s.heightRand);
          widthM = lerp(0.56, 0.84, s.widthRand);
          bendFlex = 0.09;
        } else if (stage === CattailStage.TallBlades) {
          emergentH = lerp(1.12, 1.84, s.heightRand);
          widthM = lerp(0.76, 1.16, s.widthRand);
          bendFlex = 0.16;
        } else if (stage === CattailStage.PollenSpike) {
          emergentH = lerp(1.18, 1.88, s.heightRand);
          widthM = lerp(0.80, 1.18, s.widthRand);
          bendFlex = 0.15;
        } else if (stage === CattailStage.BrownHead) {
          emergentH = lerp(1.22, 1.92, s.heightRand);
          widthM = lerp(0.82, 1.22, s.widthRand);
          bendFlex = 0.14;
        } else if (stage === CattailStage.BurstingFluff) {
          emergentH = lerp(1.16, 1.82, s.heightRand);
          widthM = lerp(0.80, 1.18, s.widthRand);
          bendFlex = 0.15;
        } else {
          emergentH = lerp(1.02, 1.64, s.heightRand);
          widthM = lerp(0.74, 1.08, s.widthRand);
          bendFlex = 0.10;
        }

        const clumpBoost = lerp(0.82, 1.12, s.reedClump);
        emergentH *= clumpBoost;
        widthM *= lerp(0.86, 1.12, s.reedClump);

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

        const tone = lerp(0.74, 0.90, s.jitter);
        const warmShift = lerp(0.95, 1.05, s.variantRand);
        _col.setRGB(
          clamp(tone * warmShift, 0, 1),
          clamp(tone, 0, 1),
          clamp(tone * (2.0 - warmShift), 0, 1)
        ).convertSRGBToLinear();
        this.mesh.setColorAt(count, _col);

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

        // --- Emit 1-3 Volumetric 3D Stalk + "Corndog" Seed Heads for Stages 3-6 ---
        if (stage >= CattailStage.PollenSpike && distSq <= headMaxDistSq && headCount < MAX_HEAD_INSTANCES) {
          // Winter reeds retain fewer surviving tattered heads than lush summer BrownHead stands
          const rawHeads =
            stage === CattailStage.WinterReeds
              ? s.variantRand > 0.32
                ? 1
                : 0
              : s.reedClump > 0.58
                ? 3
                : s.variantRand > 0.35
                  ? 2
                  : 1;

          for (let h = 0; h < rawHeads && headCount < MAX_HEAD_INSTANCES; h++) {
            const hSeedA = (s.jitter * 1.73 + h * 0.371) % 1;
            const hSeedB = (s.variantRand * 2.17 + h * 0.618) % 1;
            const ang = s.yaw + h * 2.15 + (hSeedA - 0.5) * 1.1;
            const radOff = rawHeads === 1 ? 0.04 + hSeedA * 0.09 : 0.07 + hSeedB * 0.17;
            const hx = s.x + Math.cos(ang) * radOff;
            const hz = s.z + Math.sin(ang) * radOff;

            // Stand clearly proud above the green sword blades (~1.06x..1.24x blade height)
            // so plump 3D chocolate-brown corndog heads catch directional sunlight cleanly
            const proudBoost =
              stage === CattailStage.WinterReeds
                ? lerp(0.96, 1.14, hSeedB)
                : lerp(1.06, 1.24, hSeedB);
            const stalkTotalH = totalH * proudBoost;
            const stalkRadScale = lerp(0.90, 1.14, hSeedA);

            // Slight natural asymmetric lean away from clump center (3°-7°)
            const leanMag = 0.05 + hSeedA * 0.07;
            _stalkUp
              .set(
                s.nx * 0.06 + Math.cos(ang) * leanMag,
                0.94 + s.ny * 0.06,
                s.nz * 0.06 + Math.sin(ang) * leanMag
              )
              .normalize();
            _qSlope.setFromUnitVectors(_up, _stalkUp);
            _qYaw.setFromAxisAngle(_up, ang);
            _qFinal.multiplyQuaternions(_qSlope, _qYaw);

            _pos.set(hx, rootY, hz);
            _scale.set(stalkRadScale, stalkTotalH, stalkRadScale);
            _mat.compose(_pos, _qFinal, _scale);
            this.headMesh.setMatrixAt(headCount, _mat);

            const hTone = lerp(0.84, 1.04, hSeedA);
            _col.setRGB(hTone, hTone, hTone).convertSRGBToLinear();
            this.headMesh.setColorAt(headCount, _col);

            const h4 = headCount * 4;
            this.headMetaData[h4] = s.jitter;
            this.headMetaData[h4 + 1] = bendFlex;
            this.headMetaData[h4 + 2] = waterFrac;
            this.headMetaData[h4 + 3] = stage;

            // Anchor wind phase to exact parent clump XZ so 3D head & blades bow in 100% lockstep
            this.headBaseData[h4] = s.x;
            this.headBaseData[h4 + 1] = s.z;
            this.headBaseData[h4 + 2] = hSeedA;
            this.headBaseData[h4 + 3] = hSeedB;

            const h3 = headCount * 3;
            this.headSlopeData[h3] = s.nx;
            this.headSlopeData[h3 + 1] = s.ny;
            this.headSlopeData[h3 + 2] = s.nz;

            // Register Stage 5 (BurstingFluff) & sparse Stage 6 upper head positions as particle emitters
            if (h === 0 && distSq <= fluffDistSq) {
              if (stage === CattailStage.BurstingFluff) {
                this.fluffParticles.addEmitter(hx, rootY + stalkTotalH * 0.84, hz, 1.0);
              } else if (stage === CattailStage.WinterReeds && s.variantRand > 0.72) {
                this.fluffParticles.addEmitter(hx, rootY + stalkTotalH * 0.82, hz, 0.22);
              }
            }

            headCount++;
          }
        }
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

    this.headMesh.count = headCount;
    this.headMesh.visible = headCount > 0;
    this.headMesh.instanceMatrix.needsUpdate = true;
    if (this.headMesh.instanceColor) {
      this.headMesh.instanceColor.needsUpdate = true;
    }
    this.headMetaAttr.needsUpdate = true;
    this.headBaseAttr.needsUpdate = true;
    this.headSlopeAttr.needsUpdate = true;

    // Immediately pre-warm a gentle drifting cloud of fuzzy seeds when entering a BurstingFluff reedbed
    this.fluffParticles.prewarmIfEmpty(this.smoothWindX, this.smoothWindZ);
  }

  public dispose(): void {
    this.group.remove(this.mesh);
    this.mesh.dispose();
    this.geo.dispose();
    this.mat.dispose();

    this.group.remove(this.headMesh);
    this.headMesh.dispose();
    this.headGeo.dispose();
    this.headMat.dispose();

    this.group.remove(this.fluffParticles.points);
    this.fluffParticles.dispose();
  }
}
