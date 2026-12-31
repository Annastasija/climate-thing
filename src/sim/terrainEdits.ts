// Valheim-style sparse heightmap modification & organic scar-regrowth store.
// Strictly clamps vertical vertex offsets (deltaY) to [-5.0m, +5.0m].
// Tracks decayable per-vertex dirt scars (0..1) that gradually heal & re-vegetate
// from the edges inward during warm, damp simulated hours while stalling in winter/drought.
// Zero React or Three.js imports.

import { clamp, smoothstep } from './noise';
import { CELL_SIZE, GRID_SIZE, idx } from './worldGen';

export const CHUNK_SIZE = 64; // meters per chunk edge
export const CHUNK_SEGMENTS = 32; // quads per chunk edge (33x33 vertices)
export const VERTEX_SPACING = CHUNK_SIZE / CHUNK_SEGMENTS; // 2.0 meters
export const MAX_EDIT_DELTA = 5.0; // strictly clamped [-5.0m, +5.0m]

export type SculptTool = 'explore' | 'dig' | 'flatten' | 'raise';

/** Minimal climate + flora environment needed to heal sculpted dirt scars headlessly. */
export interface ScarHealEnv {
  world: { slope: Float32Array };
  airTempC: Float32Array;
  soilMoisture: Float32Array;
  snowDepthCm: Float32Array;
  precipRate: Float32Array;
  flora: {
    meadowTurf: Float32Array;
    tundraTurf: Float32Array;
    duneTurf: Float32Array;
    steppeTurf: Float32Array;
  };
}

export function chunkKey(cx: number, cz: number): string {
  return `${cx},${cz}`;
}

const KEY_OFFSET = 131072;
const KEY_STRIDE = 262144;

function vertexKey(vx: number, vz: number): number {
  return (vx + KEY_OFFSET) * KEY_STRIDE + (vz + KEY_OFFSET);
}

function decodeVertexKey(key: number): [number, number] {
  const vzOff = key % KEY_STRIDE;
  const vxOff = (key - vzOff) / KEY_STRIDE;
  return [vxOff - KEY_OFFSET, vzOff - KEY_OFFSET];
}

function bilerpGrid(field: Float32Array, gx: number, gz: number): number {
  const x0 = Math.floor(gx);
  const z0 = Math.floor(gz);
  const x1 = Math.min(x0 + 1, GRID_SIZE - 1);
  const z1 = Math.min(z0 + 1, GRID_SIZE - 1);
  const tx = gx - x0;
  const tz = gz - z0;
  const a = field[idx(x0, z0)] * (1 - tx) + field[idx(x1, z0)] * tx;
  const b = field[idx(x0, z1)] * (1 - tx) + field[idx(x1, z1)] * tx;
  return a * (1 - tz) + b * tz;
}

export class TerrainEditStore {
  private readonly deltas = new Map<number, number>();
  private readonly scars = new Map<number, number>();
  /** Sparse per-vertex mowed/cut grass intensity (0=uncut, 1=clipped to ~0.15 stubble without exposing bare dirt) */
  private readonly cuts = new Map<number, number>();
  public version = 0;
  public scarVersion = 0;

  public clear(): void {
    this.deltas.clear();
    this.scars.clear();
    this.cuts.clear();
    this.version++;
    this.scarVersion++;
  }

  public get editedVertexCount(): number {
    return this.deltas.size;
  }

  public get activeScarCount(): number {
    return this.scars.size;
  }

  public get activeCutCount(): number {
    return this.cuts.size;
  }

  public getDeltaAtVertex(vx: number, vz: number): number {
    return this.deltas.get(vertexKey(vx, vz)) ?? 0;
  }

  public getScarAtVertex(vx: number, vz: number): number {
    return this.scars.get(vertexKey(vx, vz)) ?? 0;
  }

  public getCutAtVertex(vx: number, vz: number): number {
    return this.cuts.get(vertexKey(vx, vz)) ?? 0;
  }

  public getDelta(worldX: number, worldZ: number): number {
    if (this.deltas.size === 0) return 0;
    const fx = worldX / VERTEX_SPACING;
    const fz = worldZ / VERTEX_SPACING;
    const vx0 = Math.floor(fx);
    const vz0 = Math.floor(fz);
    const tx = fx - vx0;
    const tz = fz - vz0;

    const d00 = this.getDeltaAtVertex(vx0, vz0);
    const d10 = this.getDeltaAtVertex(vx0 + 1, vz0);
    const d01 = this.getDeltaAtVertex(vx0, vz0 + 1);
    const d11 = this.getDeltaAtVertex(vx0 + 1, vz0 + 1);

    const r0 = d00 + (d10 - d00) * tx;
    const r1 = d01 + (d11 - d01) * tx;
    return r0 + (r1 - r0) * tz;
  }

  public getScar(worldX: number, worldZ: number): number {
    if (this.scars.size === 0) return 0;
    const fx = worldX / VERTEX_SPACING;
    const fz = worldZ / VERTEX_SPACING;
    const vx0 = Math.floor(fx);
    const vz0 = Math.floor(fz);
    const tx = fx - vx0;
    const tz = fz - vz0;

    const s00 = this.getScarAtVertex(vx0, vz0);
    const s10 = this.getScarAtVertex(vx0 + 1, vz0);
    const s01 = this.getScarAtVertex(vx0, vz0 + 1);
    const s11 = this.getScarAtVertex(vx0 + 1, vz0 + 1);

    const r0 = s00 + (s10 - s00) * tx;
    const r1 = s01 + (s11 - s01) * tx;
    return clamp(r0 + (r1 - r0) * tz, 0, 1);
  }

  /**
   * Returns local grass height multiplier from mowed/harvested patches:
   * 1.0 = uncut full height, ~0.15 = freshly cut stubble (without stripping living turf to bare dirt).
   */
  public getMowFactor(worldX: number, worldZ: number): number {
    if (this.cuts.size === 0) return 1.0;
    const fx = worldX / VERTEX_SPACING;
    const fz = worldZ / VERTEX_SPACING;
    const vx0 = Math.floor(fx);
    const vz0 = Math.floor(fz);
    const tx = fx - vx0;
    const tz = fz - vz0;

    const c00 = this.getCutAtVertex(vx0, vz0);
    const c10 = this.getCutAtVertex(vx0 + 1, vz0);
    const c01 = this.getCutAtVertex(vx0, vz0 + 1);
    const c11 = this.getCutAtVertex(vx0 + 1, vz0 + 1);

    const r0 = c00 + (c10 - c00) * tx;
    const r1 = c01 + (c11 - c01) * tx;
    const cutIntensity = clamp(r0 + (r1 - r0) * tz, 0, 1);
    return 1.0 - cutIntensity * 0.85;
  }

  /**
   * Harvest-ready patch cutting/mowing hook: clips local grass down to ~0.15 stubble
   * without disturbing terrain elevation or stripping turf to bare dirt.
   */
  public applyMowPatch(
    worldX: number,
    worldZ: number,
    radiusMeters: number,
    cutStrength = 1.0
  ): Set<string> {
    const dirtyChunks = new Set<string>();
    const minVx = Math.floor((worldX - radiusMeters) / VERTEX_SPACING);
    const maxVx = Math.ceil((worldX + radiusMeters) / VERTEX_SPACING);
    const minVz = Math.floor((worldZ - radiusMeters) / VERTEX_SPACING);
    const maxVz = Math.ceil((worldZ + radiusMeters) / VERTEX_SPACING);

    let changed = false;
    for (let vz = minVz; vz <= maxVz; vz++) {
      const wz = vz * VERTEX_SPACING;
      const dz = wz - worldZ;
      for (let vx = minVx; vx <= maxVx; vx++) {
        const wx = vx * VERTEX_SPACING;
        const dist = Math.hypot(wx - worldX, dz);
        if (dist >= radiusMeters) continue;

        const falloff = smoothstep(1, 0, dist / radiusMeters);
        const stamp = clamp(falloff * cutStrength * 1.15, 0, 1);
        const key = vertexKey(vx, vz);
        const prev = this.cuts.get(key) ?? 0;
        const next = Math.max(prev, stamp);
        if (next > prev + 0.002) {
          this.cuts.set(key, next);
          changed = true;
          this.markVertexChunksDirty(vx, vz, dirtyChunks);
        }
      }
    }
    if (changed) {
      this.scarVersion++;
    }
    return dirtyChunks;
  }

  public applyBrush(
    mode: Exclude<SculptTool, 'explore'>,
    worldX: number,
    worldZ: number,
    radiusMeters: number,
    strength: number,
    targetHeight: number,
    getNaturalHeight: (x: number, z: number) => number
  ): Set<string> {
    const dirtyChunks = new Set<string>();
    const minVx = Math.floor((worldX - radiusMeters) / VERTEX_SPACING);
    const maxVx = Math.ceil((worldX + radiusMeters) / VERTEX_SPACING);
    const minVz = Math.floor((worldZ - radiusMeters) / VERTEX_SPACING);
    const maxVz = Math.ceil((worldZ + radiusMeters) / VERTEX_SPACING);

    let changedAny = false;
    let scarChanged = false;

    for (let vz = minVz; vz <= maxVz; vz++) {
      const wz = vz * VERTEX_SPACING;
      const dz = wz - worldZ;
      for (let vx = minVx; vx <= maxVx; vx++) {
        const wx = vx * VERTEX_SPACING;
        const dist = Math.hypot(wx - worldX, dz);
        if (dist >= radiusMeters) continue;

        const falloff = smoothstep(1, 0, dist / radiusMeters);
        const key = vertexKey(vx, vz);
        const prev = this.deltas.get(key) ?? 0;
        let next = prev;

        if (mode === 'dig') {
          next = clamp(prev - strength * falloff, -MAX_EDIT_DELTA, MAX_EDIT_DELTA);
        } else if (mode === 'raise') {
          next = clamp(prev + strength * falloff, -MAX_EDIT_DELTA, MAX_EDIT_DELTA);
        } else {
          const natY = getNaturalHeight(wx, wz);
          const desiredDelta = clamp(targetHeight - natY, -MAX_EDIT_DELTA, MAX_EDIT_DELTA);
          const alpha = clamp(strength * falloff, 0, 1);
          next = clamp(prev + (desiredDelta - prev) * alpha, -MAX_EDIT_DELTA, MAX_EDIT_DELTA);
        }

        const stepDiff = Math.abs(next - prev);
        if (stepDiff > 0.0005) {
          if (Math.abs(next) < 0.001) {
            this.deltas.delete(key);
          } else {
            this.deltas.set(key, next);
          }

          // Stamp fresh bare-soil disturbance weight (0..1) that will slowly re-vegetate over time
          const prevScar = this.scars.get(key) ?? 0;
          const stamp = clamp(falloff * 0.65 + smoothstep(0.02, 0.30, stepDiff) * 0.65, 0, 1);
          const nextScar = clamp(Math.max(prevScar, stamp), 0, 1);
          if (nextScar > prevScar + 0.001) {
            this.scars.set(key, nextScar);
            scarChanged = true;
          }

          changedAny = true;
          this.markVertexChunksDirty(vx, vz, dirtyChunks);
        }
      }
    }

    if (changedAny) {
      this.version++;
    }
    if (scarChanged) {
      this.scarVersion++;
    }
    return dirtyChunks;
  }

  /**
   * Advances natural edge-inward regrowth over sculpted dirt scars during simulated hours.
   * Heals slowly in warm (> 5C), snow-free, moist growing conditions with active surrounding turf
   * (faster after rain), stalls during frost/snow/drought, and keeps sheer vertical cut walls bare.
   * Returns chunk keys whose scar values visibly changed so render chunks can refresh throttled.
   */
  public stepScarHealing(
    dtHours: number,
    env: ScarHealEnv,
    getNaturalHeight?: (x: number, z: number) => number
  ): Set<string> {
    const dirtyChunks = new Set<string>();
    if (dtHours <= 0 || (this.scars.size === 0 && this.cuts.size === 0)) return dirtyChunks;

    // Sub-step large season jumps so edge-inward creep propagates naturally across wide pits
    const maxSub = 24.0;
    let remaining = dtHours;
    let anyChanged = false;
    const { world, airTempC, soilMoisture, snowDepthCm, precipRate, flora } = env;

    while (remaining > 0.0001 && (this.scars.size > 0 || this.cuts.size > 0)) {
      const h = Math.min(remaining, maxSub);
      remaining -= h;

      // Snapshot current scars so edge-inward checks are order-independent within each substep
      const entries = Array.from(this.scars.entries());

      for (let i = 0; i < entries.length; i++) {
        const [key, prevScar] = entries[i];
        if (prevScar <= 0.005) {
          this.scars.delete(key);
          anyChanged = true;
          continue;
        }

        const [vx, vz] = decodeVertexKey(key);
        const wx = vx * VERTEX_SPACING;
        const wz = vz * VERTEX_SPACING;
        const gx = clamp(wx / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
        const gz = clamp(wz / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);

        // 1. Weather gating: stall completely in freezing, snowy, or bone-dry conditions
        const temp = bilerpGrid(airTempC, gx, gz);
        if (temp <= 5.0) continue;
        const snow = bilerpGrid(snowDepthCm, gx, gz);
        if (snow > 1.5) continue;
        const moist = bilerpGrid(soilMoisture, gx, gz);
        if (moist < 0.16) continue;

        // 2. Active surrounding turf guild check (needs living adjacent turf to creep inward)
        const cx = clamp(Math.round(gx), 0, GRID_SIZE - 1);
        const cz = clamp(Math.round(gz), 0, GRID_SIZE - 1);
        let maxTurf = 0;
        for (let dz = -1; dz <= 1; dz++) {
          const nz = clamp(cz + dz, 0, GRID_SIZE - 1);
          for (let dx = -1; dx <= 1; dx++) {
            const nx = clamp(cx + dx, 0, GRID_SIZE - 1);
            const ci = idx(nx, nz);
            const localT = Math.max(
              flora.meadowTurf[ci],
              flora.tundraTurf[ci],
              flora.duneTurf[ci],
              flora.steppeTurf[ci]
            );
            if (localT > maxTurf) maxTurf = localT;
          }
        }
        if (maxTurf < 0.08) continue;

        // 3. Sheer cut walls stay exposed dirt/rock while gentler bowls and rims re-green
        const macroSlope = bilerpGrid(world.slope, gx, gz);
        let localSlope = macroSlope;
        if (getNaturalHeight) {
          const hL = getNaturalHeight(wx - VERTEX_SPACING, wz) + this.getDeltaAtVertex(vx - 1, vz);
          const hR = getNaturalHeight(wx + VERTEX_SPACING, wz) + this.getDeltaAtVertex(vx + 1, vz);
          const hD = getNaturalHeight(wx, wz - VERTEX_SPACING) + this.getDeltaAtVertex(vx, vz - 1);
          const hU = getNaturalHeight(wx, wz + VERTEX_SPACING) + this.getDeltaAtVertex(vx, vz + 1);
          const sx = (hR - hL) / (VERTEX_SPACING * 2);
          const sz = (hU - hD) / (VERTEX_SPACING * 2);
          localSlope = Math.hypot(sx, sz);
        } else {
          // Fast delta-gradient fallback when natural-height callback is omitted
          const dL = this.getDeltaAtVertex(vx - 1, vz);
          const dR = this.getDeltaAtVertex(vx + 1, vz);
          const dD = this.getDeltaAtVertex(vx, vz - 1);
          const dU = this.getDeltaAtVertex(vx, vz + 1);
          const editSlope = Math.hypot(dR - dL, dU - dD) / (VERTEX_SPACING * 2);
          localSlope = Math.max(macroSlope, editSlope);
        }

        const slopeFactor = 1.0 - smoothstep(0.54, 0.92, localSlope);
        if (slopeFactor <= 0.02) continue;

        // 4. Edge-inward regrowth bias: rims touching vegetated ground heal noticeably faster
        const sL = this.getScarAtVertex(vx - 1, vz);
        const sR = this.getScarAtVertex(vx + 1, vz);
        const sD = this.getScarAtVertex(vx, vz - 1);
        const sU = this.getScarAtVertex(vx, vz + 1);
        const avgNbrScar = (sL + sR + sD + sU) * 0.25;
        const edgeCreep = 1.0 + clamp(prevScar - avgNbrScar, 0, 1) * 1.35;

        const rain = bilerpGrid(precipRate, gx, gz);
        const tempFactor = smoothstep(5.0, 15.0, temp);
        const moistFactor = smoothstep(0.16, 0.56, moist) * (1.0 + smoothstep(0.15, 2.5, rain) * 0.65);
        const turfFactor = smoothstep(0.08, 0.52, maxTurf);

        // Cold tundra moss/sedge recovers far more slowly than temperate lowlands when stripped bare
        const localIdx = idx(cx, cz);
        const tundraDom =
          flora.tundraTurf[localIdx] > flora.meadowTurf[localIdx] &&
          flora.tundraTurf[localIdx] > flora.duneTurf[localIdx] &&
          flora.tundraTurf[localIdx] > flora.steppeTurf[localIdx];
        const tundraSlow = tundraDom ? 0.38 : 1.0;

        // Pacing: ~0.00145/hr base (~0.035/day center, ~0.065/day damp rim -> visible rim creep in 7-14d, closes in ~1 wet season)
        const healAmount = 0.00145 * h * tempFactor * moistFactor * turfFactor * slopeFactor * edgeCreep * tundraSlow;
        if (healAmount <= 0.00001) continue;

        const nextScar = prevScar - healAmount;
        if (nextScar <= 0.006) {
          this.scars.delete(key);
        } else {
          this.scars.set(key, nextScar);
        }
        anyChanged = true;
        this.markVertexChunksDirty(vx, vz, dirtyChunks);
      }

      // Advance mowed/cut grass stubble regrowth over warm (>7C), damp, snow-free growing hours
      if (this.cuts.size > 0) {
        const cutEntries = Array.from(this.cuts.entries());
        for (let i = 0; i < cutEntries.length; i++) {
          const [key, prevCut] = cutEntries[i];
          if (prevCut <= 0.005) {
            this.cuts.delete(key);
            anyChanged = true;
            continue;
          }
          const [vx, vz] = decodeVertexKey(key);
          const wx = vx * VERTEX_SPACING;
          const wz = vz * VERTEX_SPACING;
          const gx = clamp(wx / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);
          const gz = clamp(wz / CELL_SIZE - 0.5, 0, GRID_SIZE - 1.0001);

          const temp = bilerpGrid(airTempC, gx, gz);
          if (temp <= 7.0) continue;
          const snow = bilerpGrid(snowDepthCm, gx, gz);
          if (snow > 1.5) continue;
          const moist = bilerpGrid(soilMoisture, gx, gz);
          if (moist < 0.16) continue;

          const rain = bilerpGrid(precipRate, gx, gz);
          const tempFactor = smoothstep(7.0, 18.0, temp);
          const moistFactor = smoothstep(0.16, 0.56, moist) * (1.0 + smoothstep(0.15, 2.5, rain) * 0.55);
          // Regrows from 0.15 stubble back to full height over ~12-18 warm damp days
          const regrow = 0.0029 * h * tempFactor * moistFactor;
          if (regrow <= 0.00001) continue;

          const nextCut = prevCut - regrow;
          if (nextCut <= 0.006) {
            this.cuts.delete(key);
          } else {
            this.cuts.set(key, nextCut);
          }
          anyChanged = true;
          this.markVertexChunksDirty(vx, vz, dirtyChunks);
        }
      }
    }

    if (anyChanged) {
      this.scarVersion++;
    }
    return dirtyChunks;
  }

  private markVertexChunksDirty(vx: number, vz: number, out: Set<string>): void {
    const cx = Math.floor(vx / CHUNK_SEGMENTS);
    const cz = Math.floor(vz / CHUNK_SEGMENTS);
    const lx = ((vx % CHUNK_SEGMENTS) + CHUNK_SEGMENTS) % CHUNK_SEGMENTS;
    const lz = ((vz % CHUNK_SEGMENTS) + CHUNK_SEGMENTS) % CHUNK_SEGMENTS;

    out.add(chunkKey(cx, cz));
    if (lx === 0) out.add(chunkKey(cx - 1, cz));
    if (lz === 0) out.add(chunkKey(cx, cz - 1));
    if (lx === 0 && lz === 0) out.add(chunkKey(cx - 1, cz - 1));
  }
}
