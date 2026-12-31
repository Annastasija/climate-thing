// Valheim-style sparse heightmap modification store.
// Strictly clamps vertical vertex offsets (deltaY) to [-5.0m, +5.0m].
// Zero React or Three.js imports.

import { clamp, smoothstep } from './noise';

export const CHUNK_SIZE = 64; // meters per chunk edge
export const CHUNK_SEGMENTS = 32; // quads per chunk edge (33x33 vertices)
export const VERTEX_SPACING = CHUNK_SIZE / CHUNK_SEGMENTS; // 2.0 meters
export const MAX_EDIT_DELTA = 5.0; // strictly clamped [-5.0m, +5.0m]

export type SculptTool = 'explore' | 'dig' | 'flatten' | 'raise';

export function chunkKey(cx: number, cz: number): string {
  return `${cx},${cz}`;
}

function vertexKey(vx: number, vz: number): number {
  return (vx + 131072) * 262144 + (vz + 131072);
}

export class TerrainEditStore {
  private readonly deltas = new Map<number, number>();
  public version = 0;

  public clear(): void {
    this.deltas.clear();
    this.version++;
  }

  public get editedVertexCount(): number {
    return this.deltas.size;
  }

  public getDeltaAtVertex(vx: number, vz: number): number {
    return this.deltas.get(vertexKey(vx, vz)) ?? 0;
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

        if (Math.abs(next - prev) > 0.0005) {
          if (Math.abs(next) < 0.001) {
            this.deltas.delete(key);
          } else {
            this.deltas.set(key, next);
          }
          changedAny = true;
          this.markVertexChunksDirty(vx, vz, dirtyChunks);
        }
      }
    }

    if (changedAny) {
      this.version++;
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
