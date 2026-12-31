// 128x128 macro continent generator (128m per cell, 16,384m total).
// Domain-warped FBM + ridged multifractal spines, warm/cold currents, and D8 rivers.
// Zero React or Three.js imports.

import { Noise2D, clamp, hash2D, lerp, smoothstep } from './noise';

export const GRID_SIZE = 128;
export const CELL_SIZE = 128; // meters
export const WORLD_SIZE = GRID_SIZE * CELL_SIZE; // 16,384 meters
export const MAX_PEAK_HEIGHT = 2600; // meters

export interface InlandLake {
  readonly id: number;
  readonly x: number;
  readonly z: number;
  readonly radiusX: number;
  readonly radiusZ: number;
  readonly rotation: number;
  readonly waterY: number;
  readonly maxDepth: number;
  readonly seedOffset: number;
}

export interface WorldGrid {
  readonly seed: string;
  readonly seedInt: number;
  readonly size: number;
  readonly cellSize: number;
  readonly elevation: Float32Array;
  readonly initialElevation: Float32Array;
  readonly gradX: Float32Array;
  readonly gradZ: Float32Array;
  readonly slope: Float32Array;
  readonly seaSurfaceTempC: Float32Array;
  readonly riverDownhill: Int32Array;
  readonly flowAccum: Float32Array;
  readonly riverFlow: Float32Array;
  readonly lakes: InlandLake[];
  readonly microNoise: Noise2D;
  /** Dynamic clamped coastal dune sand accretion/blowout height offset (-1.2m..+2.2m) layered above bedrock */
  readonly duneSandOffset: Float32Array;
}

export function idx(x: number, z: number): number {
  return z * GRID_SIZE + x;
}

export function inBounds(x: number, z: number): boolean {
  return x >= 0 && x < GRID_SIZE && z >= 0 && z < GRID_SIZE;
}

export function generateWorld(seed: string): WorldGrid {
  const cleanSeed = seed.trim() || 'EPOCH-42';
  const contNoise = new Noise2D(`${cleanSeed}:continent`);
  const ridgeNoise = new Noise2D(`${cleanSeed}:ridge`);
  const detailNoise = new Noise2D(`${cleanSeed}:detail`);
  const microNoise = new Noise2D(`${cleanSeed}:micro`);

  const count = GRID_SIZE * GRID_SIZE;
  const elevation = new Float32Array(count);
  const initialElevation = new Float32Array(count);
  const gradX = new Float32Array(count);
  const gradZ = new Float32Array(count);
  const slope = new Float32Array(count);
  const seaSurfaceTempC = new Float32Array(count);
  const riverDownhill = new Int32Array(count);
  const flowAccum = new Float32Array(count);
  const riverFlow = new Float32Array(count);
  const duneSandOffset = new Float32Array(count);

  const spineCenterX = 0.40 + contNoise.sample(3.1, 7.4) * 0.10;
  const spineSkew = contNoise.sample(11.2, 2.7) * 0.24;
  const spineCurve = contNoise.sample(7.8, 15.3) * 0.14;

  // Deterministic broad river passes / saddle valleys through the primary mountain spine
  const pass1V = 0.34 + contNoise.sample(19.4, 5.1) * 0.09;
  const pass2V = 0.66 + contNoise.sample(4.7, 23.8) * 0.09;

  for (let z = 0; z < GRID_SIZE; z++) {
    const v = z / (GRID_SIZE - 1);
    const latTemp = lerp(6.0, 17.5, v);

    for (let x = 0; x < GRID_SIZE; x++) {
      const u = x / (GRID_SIZE - 1);
      const i = idx(x, z);

      const westWarmth = Math.exp(-Math.pow(u / 0.28, 1.8)) * 6.6;
      const eastChill = Math.exp(-Math.pow((1 - u) / 0.28, 1.8)) * -3.5;
      const currentMeander = contNoise.sample(u * 3.0 + 5, v * 3.0) * 1.1;
      seaSurfaceTempC[i] = latTemp + westWarmth + eastChill + currentMeander;

      const dx = (u - 0.5) * 1.98;
      const dz = (v - 0.5) * 2.15;
      const dist = Math.sqrt(dx * dx + dz * dz);

      const warped = contNoise.warpedFbm(u * 3.1 + 10.4, v * 3.1 + 4.2, 0.72, 5);
      const fjordCarve = detailNoise.fbm(u * 8.5, v * 8.5, 4) * 0.16;

      const edgeDist = Math.min(u, 1 - u, v, 1 - v);
      const borderGuard = smoothstep(0.055, 0.18, edgeDist);
      const islandMask = (1.0 - smoothstep(0.32, 0.96, dist + warped * 0.28)) * borderGuard;

      const baseContinent = (warped * 0.5 + 0.5 + fjordCarve) * islandMask;
      const seaThreshold = 0.26;

      if (baseContinent <= seaThreshold) {
        const depthT = clamp((seaThreshold - baseContinent) / seaThreshold, 0, 1);
        elevation[i] = -Math.pow(depthT, 1.35) * 420;
      } else {
        const landT = clamp((baseContinent - seaThreshold) / (1 - seaThreshold), 0, 1);
        const inlandFactor = smoothstep(0.0, 0.38, landT);

        const hills = Math.pow(landT, 1.25) * 540 + (detailNoise.fbm(u * 6.0, v * 6.0, 4) * 0.5 + 0.5) * 140 * inlandFactor;

        const spineWarp = contNoise.fbm(u * 2.2 + 21, v * 2.6 - 7, 3) * 0.10;
        const archOffset = Math.sin((v - 0.5) * Math.PI) * spineCurve;
        const localSpineX = spineCenterX + (v - 0.5) * spineSkew + archOffset + spineWarp;
        const distToSpine = Math.abs(u - localSpineX);
        const pass1 = Math.exp(-Math.pow((v - pass1V) / 0.085, 2.0));
        const pass2 = Math.exp(-Math.pow((v - pass2V) / 0.085, 2.0));
        const passCut = clamp(1.0 - 0.82 * (pass1 + pass2), 0.16, 1.0);
        const spineBand =
          Math.exp(-Math.pow(distToSpine / 0.115, 2.0)) *
          smoothstep(0.08, 0.24, v) *
          smoothstep(0.94, 0.78, v) *
          passCut;

        const spurX = 0.70 + contNoise.sample(31.2, 8.6) * 0.08;
        const spurZ = 0.34 + contNoise.sample(9.1, 29.4) * 0.14;
        const spurDist = Math.hypot((u - spurX) * 1.6, (v - spurZ) * 1.2);
        const spurBand = Math.exp(-Math.pow(spurDist / 0.18, 2.0)) * 0.52;

        const ridge = ridgeNoise.ridged(u * 5.2 + 3.7, v * 5.2 + 13.1, 5);
        const sharpRidge = Math.pow(ridge, 1.55);

        const mountainBoost = (spineBand * 2250 + spurBand * 1250) * (0.28 + 0.72 * sharpRidge) * inlandFactor;
        const fjordCliff = smoothstep(0.02, 0.18, landT) * (1 - u) * (1 - v) * 160 * sharpRidge;

        elevation[i] = clamp(hills + mountainBoost + fjordCliff, 1, MAX_PEAK_HEIGHT);
      }

      initialElevation[i] = elevation[i];
    }
  }

  const world: WorldGrid = {
    seed: cleanSeed,
    seedInt: contNoise.seedInt,
    size: GRID_SIZE,
    cellSize: CELL_SIZE,
    elevation,
    initialElevation,
    gradX,
    gradZ,
    slope,
    seaSurfaceTempC,
    riverDownhill,
    flowAccum,
    riverFlow,
    lakes: [],
    microNoise,
    duneSandOffset,
  };

  recomputeTopography(world);
  return world;
}

const D8_X = [-1, 0, 1, -1, 1, -1, 0, 1];
const D8_Z = [-1, -1, -1, 0, 0, 1, 1, 1];
const D8_DIST = [Math.SQRT2, 1, Math.SQRT2, 1, 1, Math.SQRT2, 1, Math.SQRT2];

export function recomputeTopography(world: WorldGrid, runoffWeights?: Float32Array): void {
  const { elevation, gradX, gradZ, slope, riverDownhill, flowAccum, riverFlow } = world;
  const n = GRID_SIZE;
  const count = n * n;

  for (let z = 0; z < n; z++) {
    const zm = z > 0 ? z - 1 : 0;
    const zp = z < n - 1 ? z + 1 : n - 1;
    const dz = (zp - zm) * CELL_SIZE;
    for (let x = 0; x < n; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x < n - 1 ? x + 1 : n - 1;
      const dx = (xp - xm) * CELL_SIZE;
      const i = idx(x, z);
      const gx = (elevation[idx(xp, z)] - elevation[idx(xm, z)]) / dx;
      const gz = (elevation[idx(x, zp)] - elevation[idx(x, zm)]) / dz;
      gradX[i] = gx;
      gradZ[i] = gz;
      slope[i] = Math.sqrt(gx * gx + gz * gz);
    }
  }

  const order = new Int32Array(count);
  for (let i = 0; i < count; i++) {
    order[i] = i;
    flowAccum[i] = elevation[i] > 0 ? (runoffWeights ? Math.max(0.05, runoffWeights[i]) : 1.0) : 0;
    riverDownhill[i] = -1;
  }

  for (let z = 1; z < n - 1; z++) {
    for (let x = 1; x < n - 1; x++) {
      const i = idx(x, z);
      const h = elevation[i];
      if (h <= 0) continue;
      let bestDrop = 0;
      let bestIdx = -1;
      for (let d = 0; d < 8; d++) {
        const ni = idx(x + D8_X[d], z + D8_Z[d]);
        const drop = (h - elevation[ni]) / D8_DIST[d];
        if (drop > bestDrop) {
          bestDrop = drop;
          bestIdx = ni;
        }
      }
      riverDownhill[i] = bestIdx;
    }
  }

  order.sort((a, b) => elevation[b] - elevation[a]);
  for (let k = 0; k < count; k++) {
    const i = order[k];
    if (elevation[i] <= 0) continue;
    const target = riverDownhill[i];
    if (target >= 0) {
      flowAccum[target] += flowAccum[i];
    }
  }

  for (let i = 0; i < count; i++) {
    if (elevation[i] <= 0) {
      riverFlow[i] = 0;
    } else {
      const acc = flowAccum[i];
      riverFlow[i] = acc > 10 ? clamp(Math.log2(acc / 8) * 0.22, 0, 2.0) : 0;
    }
  }

  detectInlandLakes(world);
}

/**
 * Deterministically identifies natural inland water basins (D8 drainage sinks above sea level
 * plus wide, low-slope valley basins with strong river accumulation) and forms modest,
 * level-surface inland lakes with gentle basins.
 */
function detectInlandLakes(world: WorldGrid): void {
  const { elevation, slope, riverDownhill, flowAccum, riverFlow, seedInt, lakes } = world;
  lakes.length = 0;

  interface LakeCandidate {
    x: number;
    z: number;
    score: number;
    waterY: number;
    isSink: boolean;
  }

  const candidates: LakeCandidate[] = [];
  for (let z = 10; z < GRID_SIZE - 10; z++) {
    for (let x = 10; x < GRID_SIZE - 10; x++) {
      const i = idx(x, z);
      const h = elevation[i];
      if (h < 18 || h > 950) continue;

      const s = slope[i];
      const isSink = riverDownhill[i] === -1 && flowAccum[i] >= 3 && s < 0.10;
      const isValleyBasin = riverFlow[i] >= 0.34 && s < 0.075;
      if (!isSink && !isValleyBasin) continue;

      // Ensure surrounding 3x3 cells are genuinely low-relief inland terrain (zero sheer rim cliffs)
      let minN = h;
      let maxN = h;
      let touchesSea = false;
      for (let dz = -1; dz <= 1; dz++) {
        for (let dx = -1; dx <= 1; dx++) {
          const nh = elevation[idx(x + dx, z + dz)];
          if (nh <= 6) {
            touchesSea = true;
            break;
          }
          if (nh < minN) minN = nh;
          if (nh > maxN) maxN = nh;
        }
        if (touchesSea) break;
      }
      if (touchesSea || maxN - minN > 58) continue;

      // Recess lake waterline ~0.65m-1.2m below the local valley rim so basins feel genuinely sunken
      const lakeRecess = 0.65 + hash2D(x * 11, z * 17, seedInt + 405) * 0.55;
      const waterY = Math.max(8.0, Math.min(h - lakeRecess, lerp(minN, h, 0.78) - lakeRecess * 0.65));
      const score =
        (isSink ? 2.8 : 0) +
        riverFlow[i] * 1.45 +
        Math.min(1.5, Math.log2(flowAccum[i] + 1) * 0.28) -
        s * 16.0 -
        (maxN - minN) * 0.02;
      candidates.push({ x, z, score, waterY, isSink });
    }
  }

  candidates.sort((a, b) => b.score - a.score);

  const minSpacingSq = 920 * 920;
  const maxLakes = 12;

  for (let k = 0; k < candidates.length && lakes.length < maxLakes; k++) {
    const c = candidates[k];
    const wx = (c.x + 0.5) * CELL_SIZE + (hash2D(c.x * 13, c.z * 7, seedInt + 410) - 0.5) * 20;
    const wz = (c.z + 0.5) * CELL_SIZE + (hash2D(c.x * 7, c.z * 19, seedInt + 420) - 0.5) * 20;

    let tooClose = false;
    for (let j = 0; j < lakes.length; j++) {
      const dx = wx - lakes[j].x;
      const dz = wz - lakes[j].z;
      if (dx * dx + dz * dz < minSpacingSq) {
        tooClose = true;
        break;
      }
    }
    if (tooClose) continue;

    const rScale = c.isSink ? 1.0 : 0.88;
    const radiusX = (42 + hash2D(c.x * 23, c.z * 11, seedInt + 430) * 38) * rScale;
    const radiusZ = (34 + hash2D(c.x * 17, c.z * 29, seedInt + 440) * 32) * rScale;
    const rotation = hash2D(c.x * 31, c.z * 37, seedInt + 450) * Math.PI;
    const maxDepth = 1.95 + hash2D(c.x * 41, c.z * 43, seedInt + 460) * 1.45; // 1.95m..3.4m
    const seedOffset = hash2D(c.x * 53, c.z * 59, seedInt + 470) * 100.0;

    lakes.push({
      id: lakes.length,
      x: wx,
      z: wz,
      radiusX,
      radiusZ,
      rotation,
      waterY: c.waterY,
      maxDepth,
      seedOffset,
    });
  }
}

export function applyMacroTerraform(
  world: WorldGrid,
  worldX: number,
  worldZ: number,
  radiusMeters: number,
  deltaMeters: number,
  runoffWeights?: Float32Array
): boolean {
  const cx = worldX / CELL_SIZE;
  const cz = worldZ / CELL_SIZE;
  const rCells = radiusMeters / CELL_SIZE;
  const minX = Math.max(2, Math.floor(cx - rCells));
  const maxX = Math.min(GRID_SIZE - 3, Math.ceil(cx + rCells));
  const minZ = Math.max(2, Math.floor(cz - rCells));
  const maxZ = Math.min(GRID_SIZE - 3, Math.ceil(cz + rCells));

  let changed = false;
  for (let z = minZ; z <= maxZ; z++) {
    for (let x = minX; x <= maxX; x++) {
      const d = Math.hypot(x - cx, z - cz);
      if (d >= rCells) continue;
      const w = smoothstep(1, 0, d / rCells);
      const i = idx(x, z);
      const next = clamp(world.elevation[i] + deltaMeters * w, -380, MAX_PEAK_HEIGHT);
      if (Math.abs(next - world.elevation[i]) > 0.01) {
        world.elevation[i] = next;
        changed = true;
      }
    }
  }

  if (changed) {
    recomputeTopography(world, runoffWeights);
  }
  return changed;
}

export function findScenicSpawn(world: WorldGrid): { x: number; z: number } {
  let bestScore = -Infinity;
  let bestX = WORLD_SIZE * 0.36;
  let bestZ = WORLD_SIZE * 0.52;

  for (let z = 24; z < GRID_SIZE - 24; z += 2) {
    for (let x = 20; x < GRID_SIZE - 24; x += 2) {
      const i = idx(x, z);
      const h = world.elevation[i];
      if (h < 120 || h > 520) continue;
      const s = world.slope[i];
      if (s > 0.22) continue;

      const eastPeak = world.elevation[idx(Math.min(GRID_SIZE - 1, x + 5), z)];
      const vistaBonus = clamp((eastPeak - h) / 480, 0, 2.0);
      const riverBonus = world.riverFlow[i] > 0.12 && world.riverFlow[i] < 0.75 ? 0.6 : 0;
      const westBonus = x < GRID_SIZE * 0.44 ? 0.8 : 0;
      const score = vistaBonus * 2.2 + riverBonus + westBonus - s * 4.5 - Math.abs(h - 240) / 280;
      if (score > bestScore) {
        bestScore = score;
        bestX = (x + 0.5) * CELL_SIZE;
        bestZ = (z + 0.5) * CELL_SIZE;
      }
    }
  }
  return { x: bestX, z: bestZ };
}
