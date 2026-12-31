// Unified world query exporting sampleWorldState(worldX, worldZ), continuous domain-warped
// river channels, natural inland lake basins, shore classification, and continuous height sampling.
// Zero React or Three.js imports.

import { BiomeId, BIOMES } from './biomes';
import {
  ClimateSim,
  bilerp,
  computeWindChillC,
  explainConditions,
  windDirectionLabel,
} from './climateSim';
import {
  CATTAIL_STAGE_LABELS,
  CattailStage,
  PLANTAIN_STAGE_LABELS,
  PlantainStage,
} from './floraSim';
import { clamp, hash2D, lerp, smoothstep } from './noise';
import { TerrainEditStore } from './terrainEdits';
import { CELL_SIZE, GRID_SIZE, InlandLake, WORLD_SIZE, WorldGrid, idx, inBounds } from './worldGen';

export type ShoreType = 'none' | 'river' | 'lake' | 'ocean';

export interface RiverChannelSample {
  /** Horizontal distance in metres from the meandering river centreline */
  dist: number;
  /** Half-width in metres (4.5m headwater creeks up to 15.5m major rivers) */
  halfWidth: number;
  /** Smoothly interpolated downhill water surface elevation anchored to valley floor */
  waterY: number;
  /** Downstream unit tangent X */
  dirX: number;
  /** Downstream unit tangent Z */
  dirZ: number;
  /** Interpolated riverFlow strength */
  flow: number;
  /** Positive downhill slope gradient along the river channel */
  gradient: number;
}

export interface LakeBasinSample {
  lake: InlandLake;
  /** Signed distance in metres from the organic waterline (< 0 inside lake, > 0 on shore) */
  signedDist: number;
  /** Normalized radial distance (0 at centre, 1 at shoreline) */
  normR: number;
  /** Flat water surface elevation in metres */
  waterY: number;
  /** Maximum basin depth in metres (1.7m..3.4m) */
  maxDepth: number;
}

export interface ShoreInfo {
  shoreType: ShoreType;
  shoreFactor: number;
}

export interface WorldSample {
  worldX: number;
  worldZ: number;
  elevation: number;
  naturalElevation: number;
  deltaY: number;
  slope: number;
  biome: BiomeId;
  biomeName: string;
  shoreType: ShoreType;
  shoreFactor: number;
  airTempC: number;
  windChillC: number;
  windVx: number;
  windVz: number;
  windSpeedMs: number;
  windDir: string;
  humidity: number;
  cloudCover: number;
  precipRate: number;
  isSnowing: boolean;
  snowDepthCm: number;
  soilMoisture: number;
  riverFlow: number;
  localSunlight: number;
  annualTempC: number;
  annualPrecipMm: number;
  plantainCover: number;
  plantainStage: PlantainStage;
  plantainStageName: string;
  plantainSeedbank: number;
  plantainRootstock: number;
  cattailCover: number;
  cattailStage: CattailStage;
  cattailStageName: string;
  duneSandOffset: number;
  dryThatch: number;
  soilErosion: number;
  explanation: string;
}

const MIN_RIVER_FLOW = 0.28;

function smin(a: number, b: number, k: number): number {
  const h = clamp(0.5 + (0.5 * (b - a)) / k, 0.0, 1.0);
  return lerp(b, a, h) - k * h * (1.0 - h);
}

/**
 * Queries the nearest natural inland lake basin around (worldX, worldZ) using organic noise
 * shoreline modulation so lakes feel natural and continuous across chunk boundaries.
 */
export function sampleLakeBasin(
  world: WorldGrid,
  worldX: number,
  worldZ: number,
  maxSearchDist = 66.0
): LakeBasinSample | null {
  const lakes = world.lakes;
  if (lakes.length === 0) return null;

  let best: LakeBasinSample | null = null;
  let bestSignedDist = maxSearchDist;

  for (let i = 0; i < lakes.length; i++) {
    const lake = lakes[i];
    const maxR = Math.max(lake.radiusX, lake.radiusZ) * 1.35 + maxSearchDist + 8.0;
    const dx = worldX - lake.x;
    const dz = worldZ - lake.z;
    if (Math.abs(dx) > maxR || Math.abs(dz) > maxR) continue;

    const c = Math.cos(-lake.rotation);
    const s = Math.sin(-lake.rotation);
    const lx = dx * c - dz * s;
    const lz = dx * s + dz * c;

    // Gentle organic shoreline contour modulation (no sterile geometric ovals)
    const w1 = world.microNoise.sample(worldX * 0.015 + lake.seedOffset, worldZ * 0.015 - lake.seedOffset);
    const w2 = world.microNoise.sample(worldX * 0.036 - lake.seedOffset * 0.5, worldZ * 0.036 + lake.seedOffset * 0.5);
    const shoreMod = 1.0 + w1 * 0.22 + w2 * 0.08;

    const normR = Math.hypot(lx / lake.radiusX, lz / lake.radiusZ) / shoreMod;
    const avgR = 0.5 * (lake.radiusX + lake.radiusZ);
    const signedDist = (normR - 1.0) * avgR;

    if (signedDist < bestSignedDist) {
      bestSignedDist = signedDist;
      best = {
        lake,
        signedDist,
        normR,
        waterY: lake.waterY,
        maxDepth: lake.maxDepth,
      };
    }
  }

  return best;
}

/**
 * Inspects the local 3x3 macro cells around domain-warped (worldX, worldZ) for active D8 river
 * segments, producing organically meandering rivers whose water surface stays closely anchored
 * to the smoothed valley floor and grades flush into inland lakes and ocean coastlines.
 */
export function sampleRiverChannel(
  world: WorldGrid,
  worldX: number,
  worldZ: number
): RiverChannelSample | null {
  const { riverFlow, riverDownhill, elevation, seedInt, microNoise } = world;

  // Quick 3x3 unwarped macro reject so non-river chunks skip noise warp completely
  const rawCx = Math.floor(worldX / CELL_SIZE);
  const rawCz = Math.floor(worldZ / CELL_SIZE);
  let hasNearRiver = false;
  for (let dz = -1; dz <= 1 && !hasNearRiver; dz++) {
    const z = rawCz + dz;
    if (z < 0 || z >= GRID_SIZE) continue;
    for (let dx = -1; dx <= 1; dx++) {
      const x = rawCx + dx;
      if (x < 0 || x >= GRID_SIZE) continue;
      if (riverFlow[idx(x, z)] >= MIN_RIVER_FLOW) {
        hasNearRiver = true;
        break;
      }
    }
  }
  if (!hasNearRiver) return null;

  // Continuous low-frequency world-space domain warp (~0.0095 freq, +/-14m meander)
  // produces organic winding rivers with zero kinks or seams across chunk borders
  const warpX = microNoise.fbm(worldX * 0.0095 + 13.7, worldZ * 0.0095 - 4.3, 2) * 15.5;
  const warpZ = microNoise.fbm(worldX * 0.0095 - 21.4, worldZ * 0.0095 + 19.1, 2) * 15.5;
  const qwx = worldX + warpX;
  const qwz = worldZ + warpZ;

  const cx = Math.floor(qwx / CELL_SIZE);
  const cz = Math.floor(qwz / CELL_SIZE);

  let bestScore = Infinity;
  let bestDist = Infinity;
  let bestHalfWidth = 6.0;
  let bestWaterY = 0;
  let bestDirX = 1;
  let bestDirZ = 0;
  let bestFlow = 0;
  let bestGrad = 0;
  let found = false;

  // Track candidate segments to smooth flow tangent smoothly across river junctions
  const candScores: number[] = [];
  const candDirX: number[] = [];
  const candDirZ: number[] = [];

  for (let dz = -1; dz <= 1; dz++) {
    const z = cz + dz;
    if (z < 0 || z >= GRID_SIZE) continue;
    for (let dx = -1; dx <= 1; dx++) {
      const x = cx + dx;
      if (x < 0 || x >= GRID_SIZE) continue;

      const ci = idx(x, z);
      const f0 = riverFlow[ci];
      if (f0 < MIN_RIVER_FLOW) continue;
      const di = riverDownhill[ci];
      if (di < 0) continue;
      const h0 = elevation[ci];
      if (h0 <= 0.5) continue;

      const tx = di % GRID_SIZE;
      const tz = (di - tx) / GRID_SIZE;
      if (!inBounds(tx, tz)) continue;

      const p0x = (x + 0.5) * CELL_SIZE;
      const p0z = (z + 0.5) * CELL_SIZE;
      const p2x = (tx + 0.5) * CELL_SIZE;
      const p2z = (tz + 0.5) * CELL_SIZE;

      const segX = p2x - p0x;
      const segZ = p2z - p0z;
      const segLen = Math.hypot(segX, segZ);
      if (segLen < 1) continue;

      // Bounding box quick-reject with bank margin
      const margin = 86;
      const minX = (p0x < p2x ? p0x : p2x) - margin;
      const maxX = (p0x > p2x ? p0x : p2x) + margin;
      const minZ = (p0z < p2z ? p0z : p2z) - margin;
      const maxZ = (p0z > p2z ? p0z : p2z) + margin;
      if (qwx < minX || qwx > maxX || qwz < minZ || qwz > maxZ) continue;

      // Subtle quadratic midpoint curve combined with continuous domain warp
      const perpX = -segZ / segLen;
      const perpZ = segX / segLen;
      const mHash = hash2D(x * 17 + tx * 3, z * 29 + tz * 5, seedInt + 913);
      const meander = (mHash - 0.5) * segLen * 0.22;
      const p1x = 0.5 * (p0x + p2x) + perpX * meander;
      const p1z = 0.5 * (p0z + p2z) + perpZ * meander;

      // Fast 4-span coarse projection + 2 Gauss-Newton refinement steps on B(t)
      let bestT = 0;
      let bestD2 = Infinity;
      let prevX = p0x;
      let prevZ = p0z;
      for (let s = 1; s <= 4; s++) {
        const t1 = s * 0.25;
        const omt = 1 - t1;
        const curX = omt * omt * p0x + 2 * omt * t1 * p1x + t1 * t1 * p2x;
        const curZ = omt * omt * p0z + 2 * omt * t1 * p1z + t1 * t1 * p2z;
        const ex = curX - prevX;
        const ez = curZ - prevZ;
        const eLen2 = ex * ex + ez * ez;
        const u = eLen2 > 1e-4 ? clamp(((qwx - prevX) * ex + (qwz - prevZ) * ez) / eLen2, 0, 1) : 0;
        const px = prevX + ex * u;
        const pz = prevZ + ez * u;
        const d2 = (qwx - px) * (qwx - px) + (qwz - pz) * (qwz - pz);
        if (d2 < bestD2) {
          bestD2 = d2;
          bestT = (s - 1 + u) * 0.25;
        }
        prevX = curX;
        prevZ = curZ;
      }

      let t = bestT;
      for (let iter = 0; iter < 2; iter++) {
        const omt = 1 - t;
        const bx = omt * omt * p0x + 2 * omt * t * p1x + t * t * p2x;
        const bz = omt * omt * p0z + 2 * omt * t * p1z + t * t * p2z;
        const dxDt = 2 * omt * (p1x - p0x) + 2 * t * (p2x - p1x);
        const dzDt = 2 * omt * (p1z - p0z) + 2 * t * (p2z - p1z);
        const rx = bx - qwx;
        const rz = bz - qwz;
        const denom = dxDt * dxDt + dzDt * dzDt;
        if (denom > 1e-4) {
          t = clamp(t - (rx * dxDt + rz * dzDt) / denom, 0, 1);
        }
      }

      const omt = 1 - t;
      const qx = omt * omt * p0x + 2 * omt * t * p1x + t * t * p2x;
      const qz = omt * omt * p0z + 2 * omt * t * p1z + t * t * p2z;
      const dist = Math.hypot(qwx - qx, qwz - qz);

      const f1 = Math.max(f0, riverFlow[di]);
      const flow = lerp(f0, f1, t);
      const halfWidth = clamp(4.5 + smoothstep(MIN_RIVER_FLOW, 1.85, flow) * 11.0, 4.5, 15.5);

      // Cover wide soft bank slope out to halfWidth * 3.6
      if (dist > halfWidth * 3.6) continue;

      const tanX = 2 * omt * (p1x - p0x) + 2 * t * (p2x - p1x);
      const tanZ = 2 * omt * (p1z - p0z) + 2 * t * (p2z - p1z);
      const tanLen = Math.hypot(tanX, tanZ) || 1;
      const segDirX = tanX / tanLen;
      const segDirZ = tanZ / tanLen;

      const score = dist - halfWidth;
      candScores.push(score);
      candDirX.push(segDirX);
      candDirZ.push(segDirZ);

      if (score < bestScore) {
        bestScore = score;
        bestDist = dist;
        bestHalfWidth = halfWidth;

        // Evaluate smoothed natural valley elevation strictly at the centreline point (qx, qz)
        // and recess waterY ~0.75m-1.3m below the surrounding inner bank shoulder
        const cWarpX = microNoise.fbm(qx * 0.0095 + 13.7, qz * 0.0095 - 4.3, 2) * 15.5;
        const cWarpZ = microNoise.fbm(qx * 0.0095 - 21.4, qz * 0.0095 + 19.1, 2) * 15.5;
        const ux = qx - cWarpX;
        const uz = qz - cWarpZ;
        const qGx = clamp(ux / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        const qGz = clamp(uz / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        const centerMacroH = bilerp(elevation, GRID_SIZE, qGx, qGz);

        const recess = clamp(0.75 + smoothstep(MIN_RIVER_FLOW, 1.65, flow) * 0.55, 0.75, 1.3);
        let y0 = Math.max(0.0, h0 - recess);
        const h1 = elevation[di];
        let y2Raw = h1 <= 0 ? 0.0 : Math.max(0.0, h1 - recess);

        // Lock segment endpoints inside (or entering) an inland lake strictly to lakeWaterY
        const lb0 = sampleLakeBasin(world, p0x, p0z, 58.0);
        if (lb0) {
          if (lb0.signedDist <= 2.0) {
            y0 = lb0.waterY;
          } else {
            const g0 = smoothstep(58.0, 2.0, lb0.signedDist);
            y0 = lerp(y0, Math.min(y0, lb0.waterY), g0);
          }
        }
        const lb2 = sampleLakeBasin(world, p2x, p2z, 58.0);
        if (lb2) {
          if (lb2.signedDist <= 2.0) {
            y2Raw = lb2.waterY;
          } else {
            const g2 = smoothstep(58.0, 2.0, lb2.signedDist);
            y2Raw = lerp(y2Raw, Math.min(y2Raw, lb2.waterY), g2);
          }
        }

        const y2 = Math.min(y0, y2Raw);
        const endpointY = lerp(y0, y2, t);
        const valleyFloorY = Math.max(0.0, centerMacroH - recess);

        // When draining into a lake or sea, do NOT clamp water back up to uncarved macro valley floor
        const drainsToBasin = lb0 !== null || lb2 !== null || h1 <= 0.5;
        let segWaterY = drainsToBasin
          ? Math.min(endpointY, valleyFloorY + 0.15)
          : clamp(endpointY, valleyFloorY - 1.35, valleyFloorY + 0.15);

        // Smoothly grade riverWaterY flush to lakeWaterY over the final ~56m before any lake perimeter
        const lbCenter = sampleLakeBasin(world, ux, uz, 62.0);
        if (lbCenter && lbCenter.signedDist < 58.0) {
          const lakeGrade = smoothstep(58.0, 2.0, lbCenter.signedDist);
          const targetLakeY = lbCenter.signedDist <= 0.0
            ? Math.min(segWaterY, lbCenter.waterY)
            : Math.min(segWaterY, lbCenter.waterY);
          segWaterY = lerp(segWaterY, targetLakeY, lakeGrade);
        }

        // Smoothly grade riverWaterY down to 0.0m over the final ~45m-60m before ocean coastline
        segWaterY *= smoothstep(0.25, 6.2, centerMacroH);
        if (h1 <= 0) {
          const distToSeaEnd = (1.0 - t) * segLen;
          segWaterY *= smoothstep(12.0, 58.0, distToSeaEnd);
        }

        bestWaterY = Math.max(0.0, segWaterY);
        bestGrad = Math.max(0, (y0 - y2) / segLen);
        bestDirX = segDirX;
        bestDirZ = segDirZ;
        bestFlow = flow;
        found = true;
      }
    }
  }

  if (!found) return null;

  // Strict guarantee: river water can NEVER float above a lower lake surface or ocean level
  const lbHere = sampleLakeBasin(world, worldX, worldZ, 58.0);
  if (lbHere) {
    if (lbHere.signedDist <= 0.0) {
      bestWaterY = Math.min(bestWaterY, lbHere.waterY);
    } else if (lbHere.signedDist < 54.0) {
      const localLakeGrade = smoothstep(54.0, 1.5, lbHere.signedDist);
      bestWaterY = lerp(bestWaterY, Math.min(bestWaterY, lbHere.waterY), localLakeGrade);
    }
  }

  const rawGx = clamp(worldX / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
  const rawGz = clamp(worldZ / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
  const localMacroH = bilerp(elevation, GRID_SIZE, rawGx, rawGz);
  if (localMacroH <= 0.15) {
    bestWaterY = 0.0;
  } else if (localMacroH < 5.5) {
    bestWaterY *= smoothstep(0.15, 5.5, localMacroH);
  }
  bestWaterY = Math.max(0.0, bestWaterY);

  // Smooth flow tangent across nearby segments at junctions so bends never snap 45°
  let smoothDirX = bestDirX;
  let smoothDirZ = bestDirZ;
  if (candScores.length > 1) {
    let sx = 0;
    let sz = 0;
    for (let k = 0; k < candScores.length; k++) {
      const w = Math.exp(-Math.max(0, candScores[k] - bestScore) / 10.0);
      sx += candDirX[k] * w;
      sz += candDirZ[k] * w;
    }
    const sLen = Math.hypot(sx, sz);
    if (sLen > 0.15) {
      smoothDirX = sx / sLen;
      smoothDirZ = sz / sLen;
    }
  }

  // Compensate for the continuous domain warp Jacobian so downstream tangent stays strictly
  // parallel to the actual meandering riverbanks (never skewed sideways)
  const eps = 4.0;
  const wxAhead = microNoise.fbm((worldX + smoothDirX * eps) * 0.0095 + 13.7, (worldZ + smoothDirZ * eps) * 0.0095 - 4.3, 2) * 15.5;
  const wzAhead = microNoise.fbm((worldX + smoothDirX * eps) * 0.0095 - 21.4, (worldZ + smoothDirZ * eps) * 0.0095 + 19.1, 2) * 15.5;
  const dWx = (wxAhead - warpX) / eps;
  const dWz = (wzAhead - warpZ) / eps;
  const wDirX = smoothDirX - dWx * 0.85;
  const wDirZ = smoothDirZ - dWz * 0.85;
  const wDirLen = Math.hypot(wDirX, wDirZ);
  if (wDirLen > 0.2 && wDirX * smoothDirX + wDirZ * smoothDirZ > 0.25) {
    bestDirX = wDirX / wDirLen;
    bestDirZ = wDirZ / wDirLen;
  } else {
    bestDirX = smoothDirX;
    bestDirZ = smoothDirZ;
  }

  return {
    dist: bestDist,
    halfWidth: bestHalfWidth,
    waterY: bestWaterY,
    dirX: bestDirX,
    dirZ: bestDirZ,
    flow: bestFlow,
    gradient: bestGrad,
  };
}

/**
 * Classifies river shore, lake shore, and ocean shore aprons (0..1) using the exact same
 * organic world-space noise breakup used by terrain shore splatting so visual gravel bars
 * align 1-to-1 with WorldSample.shoreType and WorldSample.shoreFactor.
 */
export function sampleShoreInfo(
  world: WorldGrid,
  worldX: number,
  worldZ: number,
  elevation: number,
  rc?: RiverChannelSample | null,
  lb?: LakeBasinSample | null
): ShoreInfo {
  const river = rc !== undefined ? rc : sampleRiverChannel(world, worldX, worldZ);
  const lake = lb !== undefined ? lb : sampleLakeBasin(world, worldX, worldZ);
  const shoreNoise = world.microNoise.sample(worldX * 0.088, worldZ * 0.088);

  let lakeFactor = 0;
  if (lake && lake.signedDist >= -2.2 && lake.signedDist <= 16.5) {
    const effSigned = lake.signedDist + shoreNoise * 3.0;
    lakeFactor = 1.0 - smoothstep(0.5, 14.5, Math.max(0, effSigned));
  }

  let riverFactor = 0;
  if (river && river.waterY > 0.08 && river.dist <= river.halfWidth * 2.9 && (!lake || lake.signedDist > -1.0)) {
    const effDist = river.dist + shoreNoise * (river.halfWidth * 0.34);
    riverFactor = 1.0 - smoothstep(river.halfWidth * 0.85, river.halfWidth * 2.65, effDist);
  }

  let oceanFactor = 0;
  if (elevation >= -1.5 && elevation <= 8.0) {
    const effElev = elevation + shoreNoise * 1.1;
    oceanFactor = 1.0 - smoothstep(0.8, 7.2, Math.abs(effElev - 1.2));
  }

  if (lakeFactor >= riverFactor && lakeFactor >= oceanFactor && lakeFactor > 0.05) {
    return { shoreType: 'lake', shoreFactor: clamp(lakeFactor, 0, 1) };
  }
  if (riverFactor >= oceanFactor && riverFactor > 0.05) {
    return { shoreType: 'river', shoreFactor: clamp(riverFactor, 0, 1) };
  }
  if (oceanFactor > 0.05) {
    return { shoreType: 'ocean', shoreFactor: clamp(oceanFactor, 0, 1) };
  }
  return { shoreType: 'none', shoreFactor: 0 };
}

/**
 * Computes how sandy (0..1) an ocean shoreline point is based on elevation (-2m..+5.5m),
 * terrain slope (gentle coves/beaches = sandy, steep headlands/cliffs = rocky/cobble),
 * and multi-scale world-space cove noise. Returns 0 along inland rivers and lakes so
 * inland shores remain unmistakable river-cobble / pebble gravel markers.
 */
export function sampleCoastalSandFactor(
  world: WorldGrid,
  worldX: number,
  worldZ: number,
  elevation: number,
  slope: number,
  rc?: RiverChannelSample | null,
  lb?: LakeBasinSample | null
): number {
  if (elevation < -3.0 || elevation > 7.4) return 0;

  // Exclude inland lakes and upland rivers so inland shores stay wet river-cobble gravel
  const lake = lb !== undefined ? lb : sampleLakeBasin(world, worldX, worldZ, 18.0);
  if (lake && lake.signedDist < 15.0) return 0;
  const river = rc !== undefined ? rc : sampleRiverChannel(world, worldX, worldZ);
  let riverSuppress = 1.0;
  if (river && river.waterY > 0.14 && river.dist < river.halfWidth * 2.5) {
    riverSuppress = smoothstep(river.halfWidth * 0.9, river.halfWidth * 2.4, river.dist);
  }

  // Low-frequency cove modulation widens beaches naturally into sheltered bays & narrows on points
  const coveNoise = world.microNoise.fbm(worldX * 0.0062 + 17.3, worldZ * 0.0062 - 23.1, 2);
  const patchNoise = world.microNoise.sample(worldX * 0.036 - 5.1, worldZ * 0.036 + 11.8);

  // Reach up to ~+5.5m in wide sandy coves, ~+2.8m on narrower stretches; extends cleanly to -2.2m seafloor
  const upperLimit = 4.6 + coveNoise * 2.0 + patchNoise * 0.65;
  const lowerFade = smoothstep(-2.8, -1.0, elevation);
  const upperFade = 1.0 - smoothstep(upperLimit - 2.2, upperLimit + 0.65, elevation);

  // Gentle low-slope coasts become warm beach sand; steeper coastal headlands stay rocky/gravelly
  const gentleSlope = 1.0 - smoothstep(0.10, 0.25, slope - coveNoise * 0.035);

  // Organic rocky-point patches prevent 100% uniform beaches while keeping coves lushly sandy
  const coveMask = smoothstep(-0.34, 0.18, coveNoise + patchNoise * 0.25);

  return clamp(lowerFade * upperFade * gentleSlope * coveMask * riverSuppress, 0, 1);
}

export function sampleNaturalHeight(world: WorldGrid, worldX: number, worldZ: number): number {
  const gx = clamp(worldX / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
  const gz = clamp(worldZ / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
  const macroH = bilerp(world.elevation, GRID_SIZE, gx, gz);

  if (macroH < -25) return macroH;

  const macroSlope = bilerp(world.slope, GRID_SIZE, gx, gz);

  const landFade = smoothstep(-6, 18, macroH);
  const slopeBoost = 1.0 + clamp(macroSlope * 3.2, 0, 2.4);

  const undul = world.microNoise.fbm(worldX * 0.011, worldZ * 0.011, 3) * 3.8 * slopeBoost;
  const crag = world.microNoise.sample(worldX * 0.042, worldZ * 0.042) * 0.95 * slopeBoost;
  const microDetail = (undul + crag) * landFade;

  // Smooth coastal dune sand accretion (+hummocks) & wind blowout hollows (-depressions) layered above bedrock
  let duneLift = 0;
  if (macroH > 0.2 && macroH < 28.5) {
    const rawDuneOff = bilerp(world.duneSandOffset, GRID_SIZE, gx, gz);
    if (Math.abs(rawDuneOff) > 0.001) {
      const coastMask = smoothstep(0.25, 1.4, macroH) * (1.0 - smoothstep(18.0, 28.5, macroH));
      const hummock =
        rawDuneOff > 0
          ? 0.72 + (world.microNoise.fbm(worldX * 0.028 + 5.1, worldZ * 0.028 - 8.4, 2) * 0.5 + 0.5) * 0.56
          : 0.80 + (world.microNoise.sample(worldX * 0.032 - 3.7, worldZ * 0.032 + 12.2) * 0.5 + 0.5) * 0.40;
      duneLift = clamp(rawDuneOff * coastMask * hummock, -1.2, 2.2);
    }
  }
  const baseHeight = macroH + microDetail + duneLift;

  // 1. Evaluate recessed natural inland lake basin independently
  const lb = sampleLakeBasin(world, worldX, worldZ, 42.0);
  let lakeHeight = baseHeight;
  let lakeInfl = 0;
  if (lb && lb.signedDist < 38.0) {
    const lakeNoiseMask = smoothstep(0.0, 36.0, Math.max(0, lb.signedDist));
    const lakeValleyTerrain = lerp(macroH, baseHeight, lakeNoiseMask);

    if (lb.signedDist < 0) {
      const r = clamp(lb.normR, 0, 1);
      const bowl = 1.0 - Math.pow(r, 2.1);
      lakeHeight = lb.waterY - lb.maxDepth * bowl + clamp(crag * 0.06, -0.08, 0.08) * bowl;
    } else {
      // Gentle inward-sloping gravel beach shelf (0..14.5m) rolling smoothly into surrounding terrain
      const shelfT = smoothstep(0.0, 14.5, lb.signedDist);
      const rimRise = clamp((lakeValleyTerrain - lb.waterY) * 0.58, 0.45, 1.35);
      const shelfY = lb.waterY + rimRise * shelfT;
      lakeHeight = lerp(shelfY, lakeValleyTerrain, smoothstep(6.0, 36.0, lb.signedDist));
    }
    lakeInfl = 1.0 - smoothstep(8.0, 38.0, Math.max(0, lb.signedDist));
  }

  // 2. Evaluate concave river channel carve independently (fades cleanly offshore at macroH < 0)
  const rc = sampleRiverChannel(world, worldX, worldZ);
  let riverHeight = baseHeight;
  let riverInfl = 0;
  if (rc && rc.dist < rc.halfWidth * 3.5 && macroH > -3.0) {
    const seaCarveFade = smoothstep(-3.0, 0.8, macroH);
    const bedDepth = clamp(1.6 + smoothstep(MIN_RIVER_FLOW, 1.75, rc.flow) * 1.2, 1.6, 2.8);
    // Damp harsh micro-undulations inside the river valley so banks stay gently sloped & walkable
    const valleyNoiseMask = smoothstep(rc.halfWidth * 0.45, rc.halfWidth * 3.5, rc.dist);
    const valleyTerrain = macroH + microDetail * valleyNoiseMask;

    let troughY: number;
    if (rc.dist < rc.halfWidth) {
      const u = rc.dist / rc.halfWidth;
      const uShape = 1.0 - u * u;
      troughY = rc.waterY - bedDepth * uShape + clamp(crag * 0.08, -0.1, 0.08) * uShape;
    } else {
      const bankT = smoothstep(rc.halfWidth, rc.halfWidth * 3.5, rc.dist);
      troughY = lerp(rc.waterY, valleyTerrain, bankT);
    }

    // Continuous excavation cap (~5.2m max below natural terrain), referenced smoothly to the
    // lake shelf at river-to-lake mouths so the mouth opens cleanly into the lake floor
    const maxCut = lerp(5.2, 0.0, smoothstep(rc.halfWidth * 0.45, rc.halfWidth * 3.5, rc.dist));
    let capRefY = valleyTerrain;
    if (lb && lb.signedDist < 28.0) {
      const mouthRefT = smoothstep(0.0, 28.0, Math.max(0, lb.signedDist));
      capRefY = Math.min(valleyTerrain, lerp(lakeHeight, valleyTerrain, mouthRefT));
    }
    const carvedRiver = Math.max(troughY, capRefY - maxCut);
    riverHeight = lerp(baseHeight, carvedRiver, seaCarveFade);
    riverInfl = (1.0 - smoothstep(rc.halfWidth * 1.1, rc.halfWidth * 3.5, rc.dist)) * seaCarveFade;
  }

  // 3. Combine river channel carve & lake basin carve via C1-continuous smooth minimum (deepest-bed blend)
  // so riverbeds open cleanly into lake floors with zero pinched dirt lip and zero sunken gaps
  if (riverInfl > 0 && lakeInfl > 0) {
    const riverW = smoothstep(0.0, 0.25, riverInfl);
    const lakeW = smoothstep(0.0, 0.25, lakeInfl);
    const k = 0.75 * riverW * lakeW;
    const deepest = k > 0.001 ? smin(riverHeight, lakeHeight, k) : Math.min(riverHeight, lakeHeight);
    const smoothDip = Math.max(0, Math.min(riverHeight, lakeHeight) - deepest);
    const baseMin = riverHeight < lakeHeight
      ? lerp(lakeHeight, riverHeight, riverW)
      : lerp(riverHeight, lakeHeight, lakeW);
    return baseMin - smoothDip;
  }

  if (lakeInfl > 0) return lakeHeight;
  if (riverInfl > 0) return riverHeight;
  return baseHeight;
}

export function sampleTerrainHeight(
  world: WorldGrid,
  edits: TerrainEditStore,
  worldX: number,
  worldZ: number
): number {
  return sampleNaturalHeight(world, worldX, worldZ) + edits.getDelta(worldX, worldZ);
}

export function sampleWorldState(
  sim: ClimateSim,
  edits: TerrainEditStore,
  worldX: number,
  worldZ: number
): WorldSample {
  const cx = clamp(worldX, 0, WORLD_SIZE - 1);
  const cz = clamp(worldZ, 0, WORLD_SIZE - 1);
  const gx = clamp(cx / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
  const gz = clamp(cz / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);

  const world = sim.world;
  const naturalElevation = sampleNaturalHeight(world, cx, cz);
  const deltaY = edits.getDelta(cx, cz);
  const elevation = naturalElevation + deltaY;
  const shore = sampleShoreInfo(world, cx, cz, elevation);

  const gradX = bilerp(world.gradX, GRID_SIZE, gx, gz);
  const gradZ = bilerp(world.gradZ, GRID_SIZE, gx, gz);
  const slope = Math.hypot(gradX, gradZ);

  const ix = clamp(Math.floor(cx / CELL_SIZE), 0, GRID_SIZE - 1);
  const iz = clamp(Math.floor(cz / CELL_SIZE), 0, GRID_SIZE - 1);
  const cellIdx = idx(ix, iz);
  const biome = sim.biomes[cellIdx] as BiomeId;
  const biomeName = BIOMES[biome]?.name ?? 'Temperate Meadow';

  const airTempC = bilerp(sim.airTempC, GRID_SIZE, gx, gz);
  const windVx = bilerp(sim.windVx, GRID_SIZE, gx, gz);
  const windVz = bilerp(sim.windVz, GRID_SIZE, gx, gz);
  const windSpeedMs = Math.hypot(windVx, windVz);
  const windChillC = computeWindChillC(airTempC, windSpeedMs);
  const windDir = windDirectionLabel(windVx, windVz);

  const humidity = clamp(bilerp(sim.relHumidity, GRID_SIZE, gx, gz), 0, 1);
  const cloudCover = clamp(bilerp(sim.cloudCover, GRID_SIZE, gx, gz), 0, 1);
  const precipRate = Math.max(0, bilerp(sim.precipRate, GRID_SIZE, gx, gz));
  const isSnowing = precipRate > 0.1 && airTempC <= 0.2;
  const snowDepthCm = Math.max(0, bilerp(sim.snowDepthCm, GRID_SIZE, gx, gz));
  const soilMoisture = clamp(bilerp(sim.soilMoisture, GRID_SIZE, gx, gz), 0, 1);
  const riverFlow = Math.max(0, bilerp(world.riverFlow, GRID_SIZE, gx, gz));
  const annualTempC = bilerp(sim.annualTempC, GRID_SIZE, gx, gz);
  const annualPrecipMm = Math.max(0, bilerp(sim.annualPrecipMm, GRID_SIZE, gx, gz));

  const cal = sim.getCalendar();
  const localSunlight = clamp(cal.sunElevationSin, 0, 1) * (1 - cloudCover * 0.68);
  const lift = windVx * gradX + windVz * gradZ;

  const explanation = explainConditions({
    elevation,
    slope,
    lift,
    airTempC,
    windSpeedMs,
    humidity,
    cloudCover,
    precipRate,
    isSnowing,
    snowDepthCm,
    soilMoisture,
    riverFlow,
    localSunlight,
    worldX: cx,
    biome,
  });

  // Sample local Broadleaf Plantain cover & stage, suppressing underwater/beach/cliff micro-spots
  const rawPlantainCover = clamp(bilerp(sim.flora.plantainCover, GRID_SIZE, gx, gz), 0, 1);
  const plantainSeedbank = clamp(bilerp(sim.flora.plantainSeedbank, GRID_SIZE, gx, gz), 0, 1);
  const plantainRootstock = clamp(bilerp(sim.flora.plantainRootstock, GRID_SIZE, gx, gz), 0, 1);
  const beachSand = sampleCoastalSandFactor(world, cx, cz, elevation, slope);
  const cellStage = sim.flora.plantainStage[cellIdx] as PlantainStage;
  const microSuit =
    elevation > 2.0 &&
    elevation < 1100.0 &&
    slope < 0.46 &&
    beachSand < 0.35 &&
    snowDepthCm <= 2.5
      ? 1.0
      : 0.0;
  const plantainCover = rawPlantainCover * microSuit;
  const plantainStage =
    plantainCover >= 0.03 && cellStage !== PlantainStage.Dormant ? cellStage : PlantainStage.Dormant;
  const plantainStageName = PLANTAIN_STAGE_LABELS[plantainStage] ?? 'Dormant';

  // Sample local emergent Cattails (freshwater ponds, lakeshores, marshes, slow wide rivers only)
  const rawCattailCover = clamp(bilerp(sim.flora.cattailCover, GRID_SIZE, gx, gz), 0, 1);
  const cCellStage = sim.flora.cattailStage[cellIdx] as CattailStage;
  const lb = sampleLakeBasin(world, cx, cz, 22.0);
  const rc = sampleRiverChannel(world, cx, cz);
  const nearFreshLake =
    lb !== null &&
    lb.waterY > 2.2 &&
    lb.signedDist >= -18.0 &&
    lb.signedDist <= 15.0 &&
    elevation >= lb.waterY - 0.65 &&
    elevation <= lb.waterY + 1.35;
  const nearSlowRiver =
    rc !== null &&
    rc.waterY > 2.2 &&
    rc.flow >= 0.25 &&
    rc.gradient < 0.048 &&
    rc.dist <= rc.halfWidth * 2.15 &&
    elevation >= rc.waterY - 0.65 &&
    elevation <= rc.waterY + 1.35;
  const inMacroWetland =
    sim.flora.freshwaterWetlandMask[cellIdx] > 0.22 &&
    elevation > 2.2 &&
    shore.shoreType !== 'ocean' &&
    beachSand < 0.25 &&
    slope < 0.28;
  const cattailSnowOk =
    cCellStage === CattailStage.WinterReeds ? snowDepthCm <= 55.0 : snowDepthCm <= 4.0;
  const cattailMicroSuit =
    (nearFreshLake || nearSlowRiver || inMacroWetland) &&
    elevation > 1.8 &&
    elevation < 1350.0 &&
    shore.shoreType !== 'ocean' &&
    beachSand < 0.25 &&
    cattailSnowOk
      ? 1.0
      : 0.0;
  const cattailCover = rawCattailCover * cattailMicroSuit;
  const cattailStage =
    cattailCover >= 0.04 && cCellStage !== CattailStage.Dormant ? cCellStage : CattailStage.Dormant;
  const cattailStageName = CATTAIL_STAGE_LABELS[cattailStage] ?? 'Dormant';

  const duneSandOffset = bilerp(world.duneSandOffset, GRID_SIZE, gx, gz);
  const dryThatch = clamp(bilerp(sim.flora.dryThatch, GRID_SIZE, gx, gz), 0, 1);
  const soilErosion = clamp(bilerp(sim.soilErosion, GRID_SIZE, gx, gz), 0, 1);

  return {
    worldX: cx,
    worldZ: cz,
    elevation,
    naturalElevation,
    deltaY,
    slope,
    biome,
    biomeName,
    shoreType: shore.shoreType,
    shoreFactor: shore.shoreFactor,
    airTempC,
    windChillC,
    windVx,
    windVz,
    windSpeedMs,
    windDir,
    humidity,
    cloudCover,
    precipRate,
    isSnowing,
    snowDepthCm,
    soilMoisture,
    riverFlow,
    localSunlight,
    annualTempC,
    annualPrecipMm,
    plantainCover,
    plantainStage,
    plantainStageName,
    plantainSeedbank,
    plantainRootstock,
    cattailCover,
    cattailStage,
    cattailStageName,
    duneSandOffset,
    dryThatch,
    soilErosion,
    explanation,
  };
}
