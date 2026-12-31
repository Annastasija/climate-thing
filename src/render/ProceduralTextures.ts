// Crisp Valheim-style procedural textures:
// - WebGL2 8-layer 64x64 DataArrayTexture with NearestFilter up close & LinearMipmapLinearFilter at distance (zero shimmer)
// - Smooth linear-filtered bump/roughness maps and continuous water ripple normal map
// - Clean low-contrast muted slate-grey granite & mineral-vein textures
// - Cloud deck, snowflake, and sculpt dust sprites

import * as THREE from 'three';
import { createRng, clamp } from '../sim/noise';

export interface ProceduralTextureSet {
  terrainAtlas: THREE.DataArrayTexture;
  terrainBump: THREE.CanvasTexture;
  terrainRoughness: THREE.CanvasTexture;
  rockColor: THREE.CanvasTexture;
  rockBump: THREE.CanvasTexture;
  oreVeinColor: THREE.CanvasTexture;
  waterNormalMap: THREE.CanvasTexture;
  cloudTexture: THREE.CanvasTexture;
  snowFlakeTexture: THREE.CanvasTexture;
  dustTexture: THREE.CanvasTexture;
  grassTuftAtlas: THREE.CanvasTexture;
  cattailAtlas: THREE.CanvasTexture;
  dispose: () => void;
}

const TILE = 64;
type RGB = [number, number, number];

function makeCanvas(w: number, h: number): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c;
}

function periodicNoise(size: number, period: number, rng: () => number): Float32Array {
  const grid = new Float32Array(period * period);
  for (let i = 0; i < grid.length; i++) grid[i] = rng();
  const out = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    const fy = (y / size) * period;
    const y0 = Math.floor(fy) % period;
    const y1 = (y0 + 1) % period;
    const ty = fy - Math.floor(fy);
    const sy = ty * ty * (3 - 2 * ty);
    for (let x = 0; x < size; x++) {
      const fx = (x / size) * period;
      const x0 = Math.floor(fx) % period;
      const x1 = (x0 + 1) % period;
      const tx = fx - Math.floor(fx);
      const sx = tx * tx * (3 - 2 * tx);
      const a = grid[y0 * period + x0] * (1 - sx) + grid[y0 * period + x1] * sx;
      const b = grid[y1 * period + x0] * (1 - sx) + grid[y1 * period + x1] * sx;
      out[y * size + x] = a * (1 - sy) + b * sy;
    }
  }
  return out;
}

function paintTile(
  seed: string,
  base: RGB,
  dark: RGB,
  light: RGB,
  speck: RGB,
  opts: {
    pixelStep?: number;
    speckRate?: number;
    pebbles?: number;
    streaks?: boolean;
    cracks?: boolean;
    veins?: boolean;
  } = {}
): HTMLCanvasElement {
  const rng = createRng(seed);
  const canvas = makeCanvas(TILE, TILE);
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(TILE, TILE);
  const d = img.data;

  const n1 = periodicNoise(TILE, 6, rng);
  const n2 = periodicNoise(TILE, 12, rng);
  const n3 = periodicNoise(TILE, 24, rng);
  const step = opts.pixelStep ?? 3;

  for (let y = 0; y < TILE; y++) {
    const sy = Math.floor(y / step) * step;
    for (let x = 0; x < TILE; x++) {
      const sx = Math.floor(x / step) * step;
      const si = sy * TILE + sx;
      let v = n1[si] * 0.52 + n2[si] * 0.32 + n3[si] * 0.16;

      if (opts.streaks) {
        const st = n2[sy * TILE + ((sx + sy * 2) % TILE)] * 0.24;
        v = clamp(v * 0.8 + st, 0, 1);
      }

      const q = Math.floor(v * 5.2) / 4.2;
      let r: number;
      let g: number;
      let b: number;
      if (q < 0.5) {
        const t = q * 2;
        r = dark[0] + (base[0] - dark[0]) * t;
        g = dark[1] + (base[1] - dark[1]) * t;
        b = dark[2] + (base[2] - dark[2]) * t;
      } else {
        const t = Math.min(1, (q - 0.5) * 2);
        r = base[0] + (light[0] - base[0]) * t;
        g = base[1] + (light[1] - base[1]) * t;
        b = base[2] + (light[2] - base[2]) * t;
      }

      if (opts.cracks && Math.abs(n2[si] - 0.5) < 0.048 && n1[si] > 0.4) {
        r *= 0.68;
        g *= 0.68;
        b *= 0.7;
      }

      if (opts.veins && Math.abs(n1[si] - 0.52) < 0.068) {
        r = r * 0.35 + light[0] * 0.75;
        g = g * 0.35 + light[1] * 0.72;
        b = b * 0.35 + light[2] * 0.65;
      }

      const grit = (n3[si] - 0.5) * 12;
      const i = (y * TILE + x) * 4;
      d[i] = clamp(Math.round(r + grit), 0, 255);
      d[i + 1] = clamp(Math.round(g + grit), 0, 255);
      d[i + 2] = clamp(Math.round(b + grit), 0, 255);
      d[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  const pebbles = opts.pebbles ?? 0;
  for (let p = 0; p < pebbles; p++) {
    const px = Math.floor(rng() * (TILE / step)) * step;
    const py = Math.floor(rng() * (TILE / step)) * step;
    const pw = (1 + Math.floor(rng() * 2.2)) * step;
    const ph = (1 + Math.floor(rng() * 1.6)) * step;
    const col = rng() > 0.45 ? light : dark;
    const fill = `rgb(${col[0]},${col[1]},${col[2]})`;
    const rim = `rgb(${dark[0]},${dark[1]},${dark[2]})`;
    for (let ox = -TILE; ox <= TILE; ox += TILE) {
      for (let oy = -TILE; oy <= TILE; oy += TILE) {
        if (px + ox + pw < 0 || px + ox >= TILE || py + oy + ph < 0 || py + oy >= TILE) continue;
        ctx.fillStyle = rim;
        ctx.fillRect(px + ox - 1, py + oy + 1, pw + 2, ph + 1);
        ctx.fillStyle = fill;
        ctx.fillRect(px + ox, py + oy, pw, ph);
      }
    }
  }

  const speckRate = opts.speckRate ?? 0.04;
  ctx.fillStyle = `rgb(${speck[0]},${speck[1]},${speck[2]})`;
  const speckCount = Math.floor((TILE / step) * (TILE / step) * speckRate);
  for (let s = 0; s < speckCount; s++) {
    const sx = Math.floor(rng() * (TILE / step)) * step;
    const sy = Math.floor(rng() * (TILE / step)) * step;
    ctx.fillRect(sx, sy, step, step);
  }

  return canvas;
}

function configurePixelColorTexture(canvas: HTMLCanvasElement, maxAniso: number): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = Math.min(8, maxAniso);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function configureLinearDataTexture(canvas: HTMLCanvasElement, maxAniso: number): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.anisotropy = Math.min(8, maxAniso);
  tex.needsUpdate = true;
  return tex;
}

function buildGrayscaleDetail(seed: string, mode: 'bump' | 'roughness'): HTMLCanvasElement {
  const rng = createRng(seed);
  const canvas = makeCanvas(TILE, TILE);
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(TILE, TILE);
  const d = img.data;
  const n1 = periodicNoise(TILE, 6, rng);
  const n2 = periodicNoise(TILE, 12, rng);
  const n3 = periodicNoise(TILE, 24, rng);

  for (let y = 0; y < TILE; y++) {
    for (let x = 0; x < TILE; x++) {
      const si = y * TILE + x;
      const raw = n1[si] * 0.5 + n2[si] * 0.34 + n3[si] * 0.16;
      const val =
        mode === 'bump'
          ? clamp(Math.round(raw * 255), 0, 255)
          : clamp(Math.round(168 + raw * 72), 140, 244);
      const i = si * 4;
      d[i] = val;
      d[i + 1] = val;
      d[i + 2] = val;
      d[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}

/**
 * Generates a smooth, continuously tileable 128x128 tangent-space normal map (RGB = normal, A = crest height)
 * with soft elongated swells so rivers, lakes, and oceans shimmer cleanly without choppy zig-zags.
 */
function buildWaterNormalCanvas(): HTMLCanvasElement {
  const rng = createRng('water-ripple-silky-v2');
  const size = 128;
  const n1 = periodicNoise(size, 3, rng);
  const n2 = periodicNoise(size, 6, rng);
  const n3 = periodicNoise(size, 12, rng);

  const height = new Float32Array(size * size);
  for (let i = 0; i < size * size; i++) {
    height[i] = n1[i] * 0.56 + n2[i] * 0.31 + n3[i] * 0.13;
  }

  const canvas = makeCanvas(size, size);
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const d = img.data;

  for (let y = 0; y < size; y++) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;
      const dx = (height[y * size + xp] - height[y * size + xm]) * 3.1;
      const dz = (height[yp * size + x] - height[ym * size + x]) * 3.1;
      const invLen = 1 / Math.hypot(dx, dz, 1.0);
      const nx = -dx * invLen;
      const nz = -dz * invLen;
      const ny = invLen;
      const i = (y * size + x) * 4;
      d[i] = clamp(Math.round((nx * 0.5 + 0.5) * 255), 0, 255);
      d[i + 1] = clamp(Math.round((nz * 0.5 + 0.5) * 255), 0, 255);
      d[i + 2] = clamp(Math.round((ny * 0.5 + 0.5) * 255), 0, 255);
      d[i + 3] = clamp(Math.round(height[y * size + x] * 255), 0, 255);
    }
  }

  ctx.putImageData(img, 0, 0);
  return canvas;
}

/**
 * Low-contrast muted slate-grey granite texture designed for world-space triplanar mapping
 * on Valheim-style boulder slabs (no harsh camo seams or pitch-black cracks).
 */
function buildSlateStoneCanvas(): HTMLCanvasElement {
  const rng = createRng('slate-granite-v3');
  const canvas = makeCanvas(TILE, TILE);
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(TILE, TILE);
  const d = img.data;

  const n1 = periodicNoise(TILE, 5, rng);
  const n2 = periodicNoise(TILE, 10, rng);
  const n3 = periodicNoise(TILE, 20, rng);
  const step = 2;

  for (let y = 0; y < TILE; y++) {
    const sy = Math.floor(y / step) * step;
    for (let x = 0; x < TILE; x++) {
      const sx = Math.floor(x / step) * step;
      const si = sy * TILE + sx;
      const v = n1[si] * 0.5 + n2[si] * 0.34 + n3[si] * 0.16;
      const strata = n2[sy * TILE + ((sx + sy) % TILE)] * 0.16;
      const q = Math.floor(clamp(v * 0.88 + strata, 0, 1) * 5) / 5;

      // Clean muted slate-grey range (~98..154) so rocks stay readable even in storms
      let r = 98 + q * 48;
      let g = 102 + q * 48;
      let b = 108 + q * 50;

      // Subtle hairline mineral fracture
      if (Math.abs(n2[si] - 0.5) < 0.032 && n1[si] > 0.45) {
        r *= 0.78;
        g *= 0.78;
        b *= 0.8;
      }

      const grain = (n3[si] - 0.5) * 8;
      const i = (y * TILE + x) * 4;
      d[i] = clamp(Math.round(r + grain), 0, 255);
      d[i + 1] = clamp(Math.round(g + grain), 0, 255);
      d[i + 2] = clamp(Math.round(b + grain), 0, 255);
      d[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}

/**
 * Dedicated smooth river-cobble & variegated flint-grey / pale-quartz / warm-ochre shoreline
 * gravel texture (64x64 seamlessly tileable). Reads unmistakably as wet/dry pebbly beaches
 * against dark rainforest mud, meadow earth, and desert sand — clearly distinct from cliff granite.
 */
function buildShoreCobbleCanvas(): HTMLCanvasElement {
  const rng = createRng('shore-cobble-flint-v3');
  const canvas = makeCanvas(TILE, TILE);
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(TILE, TILE);
  const d = img.data;

  const n1 = periodicNoise(TILE, 8, rng);
  const n2 = periodicNoise(TILE, 16, rng);
  const n3 = periodicNoise(TILE, 32, rng);

  // Damp fine mineral sand & pea-gravel base bed with subtle crevice texture
  for (let y = 0; y < TILE; y++) {
    const sy = Math.floor(y / 2) * 2;
    for (let x = 0; x < TILE; x++) {
      const sx = Math.floor(x / 2) * 2;
      const si = sy * TILE + sx;
      const v = n1[si] * 0.45 + n2[si] * 0.35 + n3[si] * 0.2;
      const r = 112 + v * 38;
      const g = 108 + v * 36;
      const b = 98 + v * 34;
      const i = (y * TILE + x) * 4;
      d[i] = clamp(Math.round(r), 0, 255);
      d[i + 1] = clamp(Math.round(g), 0, 255);
      d[i + 2] = clamp(Math.round(b), 0, 255);
      d[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  // Variegated geological cobble palette: flint-grey, cool slate, pale quartz, warm ochre
  const palette: { fill: RGB; hi: RGB; rim: RGB }[] = [
    { fill: [108, 114, 122], hi: [148, 154, 162], rim: [62, 66, 72] }, // flint grey
    { fill: [86, 92, 100], hi: [122, 128, 138], rim: [48, 52, 58] },   // dark flint slate
    { fill: [176, 172, 162], hi: [212, 208, 198], rim: [102, 98, 90] }, // pale river quartz
    { fill: [158, 136, 104], hi: [192, 170, 134], rim: [92, 76, 56] },  // warm ochre cobble
    { fill: [134, 126, 116], hi: [168, 160, 148], rim: [76, 70, 64] },  // smooth buff stone
  ];

  const drawWrappedRoundedStone = (
    cx: number,
    cy: number,
    rx: number,
    ry: number,
    col: { fill: RGB; hi: RGB; rim: RGB }
  ) => {
    for (let ox = -TILE; ox <= TILE; ox += TILE) {
      for (let oy = -TILE; oy <= TILE; oy += TILE) {
        const px = cx + ox;
        const py = cy + oy;
        if (px + rx + 2 < 0 || px - rx - 2 >= TILE || py + ry + 2 < 0 || py - ry - 2 >= TILE) {
          continue;
        }
        // Subtle dark gravel crevice shadow beneath cobble
        ctx.fillStyle = `rgb(${col.rim[0]},${col.rim[1]},${col.rim[2]})`;
        ctx.beginPath();
        ctx.ellipse(px, py + 1, rx + 0.9, ry + 0.8, 0, 0, Math.PI * 2);
        ctx.fill();

        // Smooth rounded cobble body
        ctx.fillStyle = `rgb(${col.fill[0]},${col.fill[1]},${col.fill[2]})`;
        ctx.beginPath();
        ctx.ellipse(px, py, rx, ry, 0, 0, Math.PI * 2);
        ctx.fill();

        // Crisp sunlit upper-left cobble crown pixel highlight
        ctx.fillStyle = `rgb(${col.hi[0]},${col.hi[1]},${col.hi[2]})`;
        ctx.fillRect(
          Math.round(px - rx * 0.45),
          Math.round(py - ry * 0.5),
          Math.max(1, Math.round(rx * 0.75)),
          Math.max(1, Math.round(ry * 0.55))
        );
      }
    }
  };

  // Medium rounded river cobbles
  for (let i = 0; i < 42; i++) {
    const cx = rng() * TILE;
    const cy = rng() * TILE;
    const rx = 2.2 + rng() * 2.6;
    const ry = 1.6 + rng() * 2.0;
    const col = palette[Math.floor(rng() * palette.length)];
    drawWrappedRoundedStone(cx, cy, rx, ry, col);
  }

  // Fine scattered pea-gravel & flint chips filling gaps between cobbles
  for (let i = 0; i < 54; i++) {
    const cx = rng() * TILE;
    const cy = rng() * TILE;
    const rx = 1.0 + rng() * 1.1;
    const ry = 0.9 + rng() * 0.9;
    const col = palette[Math.floor(rng() * palette.length)];
    drawWrappedRoundedStone(cx, cy, rx, ry, col);
  }

  return canvas;
}

/**
 * Clean warm coastal beach sand texture (64x64 seamlessly tileable):
 * pale tan/buff sand grains with soft wind-ripple undulations and faint quartz/mineral flecks.
 * Darkens organically to rich wet golden-brown sand near the surf via terrain shader aShoreWet.
 */
function buildBeachSandCanvas(): HTMLCanvasElement {
  const rng = createRng('coastal-beach-sand-v1');
  const canvas = makeCanvas(TILE, TILE);
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(TILE, TILE);
  const d = img.data;

  const n1 = periodicNoise(TILE, 4, rng);
  const n2 = periodicNoise(TILE, 8, rng);
  const n3 = periodicNoise(TILE, 16, rng);
  const n4 = periodicNoise(TILE, 32, rng);
  const step = 2;

  for (let y = 0; y < TILE; y++) {
    const sy = Math.floor(y / step) * step;
    for (let x = 0; x < TILE; x++) {
      const sx = Math.floor(x / step) * step;
      const si = sy * TILE + sx;

      // Subtle periodic wind-blown sand ripples running gently across the tile
      const ripplePhase =
        (sy / TILE) * Math.PI * 6.0 +
        (sx / TILE) * Math.PI * 2.0 +
        n1[si] * 2.2 +
        n2[si] * 0.9;
      const ripple = Math.sin(ripplePhase) * 0.5 + 0.5;
      const grain = n3[si] * 0.58 + n4[si] * 0.42;
      const blend = ripple * 0.34 + n1[si] * 0.30 + grain * 0.36;

      // Warm pale tan / buff sand palette
      let r = 200 + blend * 36;
      let g = 182 + blend * 34;
      let b = 144 + blend * 28;

      // Occasional faint quartz glint or darker mineral sand fleck
      if (n4[si] > 0.86 && n3[si] > 0.62) {
        r += 14;
        g += 13;
        b += 10;
      } else if (n4[si] < 0.11 && n2[si] < 0.42) {
        r -= 20;
        g -= 18;
        b -= 15;
      }

      const i = (y * TILE + x) * 4;
      d[i] = clamp(Math.round(r), 0, 255);
      d[i + 1] = clamp(Math.round(g), 0, 255);
      d[i + 2] = clamp(Math.round(b), 0, 255);
      d[i + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  return canvas;
}

function buildCloudCanvas(): HTMLCanvasElement {
  const rng = createRng('sky-clouds-v2');
  const size = 256;
  const canvas = makeCanvas(size, size);
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(size, size);
  const d = img.data;
  const n1 = periodicNoise(size, 4, rng);
  const n2 = periodicNoise(size, 8, rng);
  const n3 = periodicNoise(size, 16, rng);
  const n4 = periodicNoise(size, 32, rng);
  const wx = periodicNoise(size, 4, rng);
  const wz = periodicNoise(size, 4, rng);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i0 = y * size + x;
      const raw = n1[i0] * 0.48 + n2[i0] * 0.28 + n3[i0] * 0.16 + n4[i0] * 0.08;
      // Stretch FBM into full 0..1 dynamic range so shader smoothstep sculpting is silky and continuous
      const fbm = clamp((raw - 0.18) / 0.64, 0, 1);
      const alpha = clamp((fbm - 0.34) / 0.50, 0, 1);
      const i = i0 * 4;
      d[i] = Math.round(fbm * 255);
      d[i + 1] = Math.round(clamp(wx[i0], 0, 1) * 255);
      d[i + 2] = Math.round(clamp(wz[i0], 0, 1) * 255);
      d[i + 3] = Math.round(alpha * alpha * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}

function buildSnowFlakeCanvas(): HTMLCanvasElement {
  const canvas = makeCanvas(16, 16);
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, 16, 16);
  ctx.fillStyle = 'rgba(240, 247, 255, 0.95)';
  ctx.fillRect(6, 2, 4, 12);
  ctx.fillRect(2, 6, 12, 4);
  ctx.fillRect(4, 4, 8, 8);
  return canvas;
}

function buildDustClodCanvas(): HTMLCanvasElement {
  const canvas = makeCanvas(16, 16);
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, 16, 16);
  ctx.fillStyle = 'rgba(255, 255, 255, 0.95)';
  ctx.fillRect(4, 3, 8, 10);
  ctx.fillRect(3, 5, 10, 6);
  ctx.fillStyle = 'rgba(220, 212, 200, 0.65)';
  ctx.fillRect(2, 6, 12, 4);
  return canvas;
}

/**
 * Paints a crisp 512x384 (4x3 grid, 128x128 per cell) alpha-cutout botanical sprite atlas:
 * Row 0 (top, v: 2/3..1):
 *   (0,0) Coastal Marram Fan A (wide lush arching clump: dark warm-brown dry thatch -> coastal olive -> pale straw tips)
 *   (1,0) Coastal Marram Fan B (asymmetrical windswept hummock with layered crisscrossing curved arcs)
 *   (2,0) Coastal Tall Sea-Oat / Seed-Plume Stalks (slender curving stems bowing downwind with feathered golden-tan panicles)
 *   (3,0) Coastal Sparse Edge Shoot (light leaning marram shoots for feathering dune edges into open sand)
 * Row 1 (mid, v: 1/3..2/3):
 *   (0,1) Meadow Tussock A (low tousled curving meadow blades)
 *   (1,1) Meadow Arching Fan B (fuller cascading meadow clump for drift cores)
 *   (2,1) Meadow Wispy Seed-Headed Blades C (fine blades with 2-3 slender grass seed heads)
 *   (3,1) Tundra Moss-Cushion Sedge A (compact mossy cushion + short splayed hardy sedge)
 * Row 2 (bot, v: 0..1/3):
 *   (0,2) Tundra Wind-Cropped Lichen Sedge B (low windswept arctic sedge with russet-gold tips)
 *   (1,2) Steppe Spiky Bunchgrass A (radiating dry-country tussock needles + thatch crown)
 *   (2,2) Steppe Arching Feather-Grass B (sweeping dry steppe bunch with fine feathery awns)
 *   (3,2) Steppe Sparse Dry Tussock C (compact dry-soil fringe tussock)
 * RGB is dilated per-cell into transparent neighbors (4 passes) so mipmaps never pull dark halos or cross-cell bleed.
 */
function buildGrassTuftAtlasCanvas(): HTMLCanvasElement {
  const cols = 4;
  const rows = 3;
  const cell = 128;
  const width = cols * cell;
  const height = rows * cell;
  const canvas = makeCanvas(width, height);
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, width, height);

  type Rgb = [number, number, number];
  const rgbCss = (c: Rgb): string => `rgb(${clamp(Math.round(c[0]), 0, 255)},${clamp(Math.round(c[1]), 0, 255)},${clamp(Math.round(c[2]), 0, 255)})`;

  const drawColoredBlade = (
    ox: number,
    oy: number,
    baseX: number,
    baseY: number,
    ctrlX: number,
    ctrlY: number,
    tipX: number,
    tipY: number,
    baseW: number,
    cBase: Rgb,
    cMid: Rgb,
    cTip: Rgb,
    taperPow = 0.78
  ) => {
    const steps = 12;
    const leftPts: [number, number][] = [];
    const rightPts: [number, number][] = [];

    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const omt = 1 - t;
      const x = omt * omt * baseX + 2 * omt * t * ctrlX + t * t * tipX;
      const y = omt * omt * baseY + 2 * omt * t * ctrlY + t * t * tipY;
      const tx = 2 * omt * (ctrlX - baseX) + 2 * t * (tipX - ctrlX);
      const ty = 2 * omt * (ctrlY - baseY) + 2 * t * (tipY - ctrlY);
      const len = Math.hypot(tx, ty) || 1;
      const nx = -ty / len;
      const ny = tx / len;
      const halfW = baseW * 0.5 * Math.pow(Math.max(0.001, 1 - t), taperPow);
      leftPts.push([ox + x + nx * halfW, oy + y + ny * halfW]);
      rightPts.push([ox + x - nx * halfW, oy + y - ny * halfW]);
    }

    const grad = ctx.createLinearGradient(ox + baseX, oy + baseY, ox + tipX, oy + tipY);
    grad.addColorStop(0, rgbCss(cBase));
    grad.addColorStop(0.46, rgbCss(cMid));
    grad.addColorStop(1, rgbCss(cTip));

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(leftPts[0][0], leftPts[0][1]);
    for (let s = 1; s <= steps; s++) ctx.lineTo(leftPts[s][0], leftPts[s][1]);
    for (let s = steps; s >= 0; s--) ctx.lineTo(rightPts[s][0], rightPts[s][1]);
    ctx.closePath();
    ctx.fill();
  };

  /**
   * Draws a sleek, windswept coastal sea-oat or meadow grain stalk: a slender curving culm
   * bowing smoothly downwind with fine, narrow, drooping straw-gold spikelets and delicate awns
   * (reads cleanly as wild grain, never puffy blossoms).
   */
  const drawSeedPlume = (
    ox: number,
    oy: number,
    baseX: number,
    baseY: number,
    ctrlX: number,
    ctrlY: number,
    tipX: number,
    tipY: number,
    rng: () => number,
    startT: number,
    spikeCount: number,
    spikeLen: number,
    spikeWidth: number,
    cStem: Rgb,
    cPlumeBase: Rgb,
    cPlumeTip: Rgb
  ) => {
    // Slender gracefully arching culm stem
    drawColoredBlade(ox, oy, baseX, baseY, ctrlX, ctrlY, tipX, tipY, 2.3, cStem, cPlumeBase, cPlumeTip, 0.58);

    // Fine drooping lance-shaped grain spikelets hanging cleanly along the upper bowing arc
    for (let k = 0; k < spikeCount; k++) {
      const u = k / Math.max(1, spikeCount - 1);
      const t = startT + u * (0.985 - startT);
      const omt = 1 - t;
      const px = omt * omt * baseX + 2 * omt * t * ctrlX + t * t * tipX;
      const py = omt * omt * baseY + 2 * omt * t * ctrlY + t * t * tipY;
      const tx = 2 * omt * (ctrlX - baseX) + 2 * t * (tipX - ctrlX);
      const ty = 2 * omt * (ctrlY - baseY) + 2 * t * (tipY - ctrlY);
      const len = Math.hypot(tx, ty) || 1;
      const dirX = tx / len;
      const dirY = ty / len;
      const side = k % 2 === 0 ? 1 : -1;

      // Tapered grain ear envelope: sleek and narrow, hanging predominantly downward + downwind
      const env = Math.sin(u * Math.PI * 0.88 + 0.12);
      const sLen = spikeLen * (0.48 + env * 0.62) * (0.86 + rng() * 0.28);
      const outX = (dirX * 0.68 - dirY * side * 0.30) * sLen;
      const outY = (dirY * 0.42 + dirX * side * 0.16 + 0.68) * sLen;

      const gx = ox + px;
      const gy = oy + py;
      const ex = clamp(gx + outX, ox + 3, ox + cell - 3);
      const ey = clamp(gy + outY, oy + 3, oy + cell - 6);
      const rShade = 0.86 + rng() * 0.24;
      const c: Rgb = [
        (cPlumeBase[0] * (1 - u) + cPlumeTip[0] * u) * rShade,
        (cPlumeBase[1] * (1 - u) + cPlumeTip[1] * u) * rShade,
        (cPlumeBase[2] * (1 - u) + cPlumeTip[2] * u) * rShade,
      ];

      // Pointed drooping grain spikelet polygon (sleek oat-like lance shape)
      const dx = ex - gx;
      const dy = ey - gy;
      const sl = Math.hypot(dx, dy) || 1;
      const ux = dx / sl;
      const uy = dy / sl;
      const nx = -uy;
      const ny = ux;
      const hw = spikeWidth * (0.58 + env * 0.42);
      const midX = gx + dx * 0.42;
      const midY = gy + dy * 0.42;

      ctx.fillStyle = rgbCss(c);
      ctx.beginPath();
      ctx.moveTo(gx, gy);
      ctx.lineTo(midX + nx * hw, midY + ny * hw);
      ctx.lineTo(ex, ey);
      ctx.lineTo(midX - nx * hw, midY - ny * hw);
      ctx.closePath();
      ctx.fill();
    }
  };

  // --- ROW 0: COASTAL DUNE / MARRAM & SLEEK SEA-OAT VARIANTS ---

  // (0,0) Coastal Marram Fan A: Wide, thick, tangled multi-blade arching marram clump
  {
    const rng = createRng('dune-marram-fan-a-v3');
    const ox = 0;
    const oy = 0;
    // Dense lower thatch & dark-olive basal blades bridging cleanly into dune sand
    for (let i = 0; i < 16; i++) {
      const f = i / 15;
      const bx = 14 + f * 100 + (rng() - 0.5) * 6;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const h = 28 + rng() * 32;
      const reach = spread * (28 + rng() * 24);
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + reach * 0.45, 4, cell - 4), by - h * 0.80,
        clamp(bx + reach, 3, cell - 3), clamp(by - h * 0.54, 18, cell - 8),
        3.6 + rng() * 1.5,
        [102, 86, 58], [142, 128, 86], [194, 178, 126], 0.84
      );
    }
    // 36 thinner overlapping arching marram blades spanning wide across the card
    const count = 36;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 16 + f * 96 + (rng() - 0.5) * 5;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const h = 64 + (1 - Math.abs(spread) * 0.28) * 48 + (rng() - 0.5) * 20;
      const archReach = spread * (36 + rng() * 28) + (rng() - 0.5) * 14;
      const cx = clamp(bx + archReach * 0.36, 4, cell - 4);
      const cy = clamp(by - h * 0.94, 4, cell - 18);
      const tx = clamp(bx + archReach, 3, cell - 3);
      const tipDroop = Math.abs(spread) * (14 + rng() * 16);
      const ty = clamp(by - h + tipDroop, 4, cell - 14);
      const bw = 3.1 + rng() * 1.5;
      const sunBleach = rng();
      drawColoredBlade(
        ox, oy, bx, by, cx, cy, tx, ty, bw,
        [110, 96, 66],
        [156 + sunBleach * 32, 172 + sunBleach * 22, 114 + sunBleach * 18],
        [232 + sunBleach * 20, 220 + sunBleach * 18, 162 + sunBleach * 22],
        0.78
      );
    }
  }

  // (1,0) Coastal Marram Fan B: Wide asymmetrical windswept dune bank hummock
  {
    const rng = createRng('dune-marram-fan-b-v3');
    const ox = cell;
    const oy = 0;
    for (let i = 0; i < 14; i++) {
      const f = i / 13;
      const bx = 14 + f * 98 + (rng() - 0.5) * 6;
      const by = cell - 1;
      const h = 26 + rng() * 34;
      const sweep = 18 + rng() * 28 + (f - 0.42) * 28;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + sweep * 0.42, 4, cell - 4), by - h * 0.82,
        clamp(bx + sweep, 3, cell - 3), clamp(by - h * 0.56, 16, cell - 8),
        3.5 + rng() * 1.4,
        [98, 84, 58], [142, 128, 86], [198, 180, 128], 0.82
      );
    }
    const count = 34;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 14 + f * 96 + (rng() - 0.5) * 5;
      const by = cell - 1;
      const h = 60 + rng() * 54;
      const counter = rng() < 0.28 ? -1 : 1;
      const sweep = counter * (24 + rng() * 36) + (f - 0.45) * 26;
      const cx = clamp(bx + sweep * 0.34, 4, cell - 4);
      const cy = clamp(by - h * 0.94, 4, cell - 16);
      const tx = clamp(bx + sweep, 3, cell - 3);
      const ty = clamp(by - h + Math.abs(sweep) * 0.26, 4, cell - 14);
      const bw = 3.0 + rng() * 1.5;
      const warm = rng();
      drawColoredBlade(
        ox, oy, bx, by, cx, cy, tx, ty, bw,
        [108, 94, 66],
        [152 + warm * 34, 168 + warm * 24, 112 + warm * 20],
        [234 + warm * 18, 220 + warm * 18, 162 + warm * 22],
        0.78
      );
    }
  }

  // (2,0) Coastal Sleek Sea-Oat / Grain Stalks (slender arching culms bowing downwind with fine drooping straw-gold panicles)
  {
    const rng = createRng('dune-sea-oat-plume-v3');
    const ox = cell * 2;
    const oy = 0;
    // Full arching basal marram skirt anchoring the stalks into their host coastal bank
    for (let i = 0; i < 20; i++) {
      const f = i / 19;
      const bx = 18 + f * 84 + (rng() - 0.5) * 6;
      const by = cell - 1;
      const spread = (f - 0.48) * 2.0;
      const h = 38 + rng() * 38;
      const reach = spread * (28 + rng() * 22) + 10;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + reach * 0.38, 4, cell - 4), by - h * 0.88,
        clamp(bx + reach, 3, cell - 3), clamp(by - h * 0.62, 18, cell - 10),
        3.0 + rng() * 1.3,
        [104, 92, 62], [150, 162, 108], [218, 206, 152], 0.80
      );
    }
    // 5 tall slender arching sea-oat grain culms bowing cleanly downwind with narrow drooping golden panicles
    const stalks = [
      { bx: 36, cx: 44, cy: 14, tx: 96, ty: 24, spikes: 14, sLen: 10.5 },
      { bx: 48, cx: 60, cy: 8, tx: 112, ty: 32, spikes: 15, sLen: 11.5 },
      { bx: 60, cx: 74, cy: 16, tx: 120, ty: 46, spikes: 13, sLen: 10.0 },
      { bx: 28, cx: 26, cy: 26, tx: 72, ty: 12, spikes: 12, sLen: 9.5 },
      { bx: 70, cx: 84, cy: 32, tx: 122, ty: 60, spikes: 11, sLen: 9.0 },
    ];
    for (const st of stalks) {
      drawSeedPlume(
        ox, oy,
        st.bx, cell - 1,
        st.cx, st.cy,
        st.tx, st.ty,
        rng,
        0.52,
        st.spikes,
        st.sLen,
        1.35,
        [124, 114, 74],
        [204, 182, 120],
        [244, 228, 170]
      );
    }
  }

  // (3,0) Coastal Sparse Edge Shoot (light leaning shoots feathering bank edges into open pale sand)
  {
    const rng = createRng('dune-edge-shoot-v3');
    const ox = cell * 3;
    const oy = 0;
    const count = 13;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 32 + f * 62 + (rng() - 0.5) * 6;
      const by = cell - 1;
      const spread = (f - 0.46) * 2.0;
      const h = 42 + rng() * 48;
      const reach = spread * (26 + rng() * 18) + 10;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + reach * 0.36, 5, cell - 5), clamp(by - h * 0.86, 8, cell - 16),
        clamp(bx + reach, 4, cell - 4), clamp(by - h + Math.abs(spread) * 12, 8, cell - 16),
        2.9 + rng() * 1.2,
        [114, 98, 68], [164, 172, 118], [234, 222, 168], 0.80
      );
    }
  }

  // --- ROW 1: MEADOW (3 FULLER VARIANTS) + TUNDRA A ---

  // (0,1) Meadow Dense Understory Tussock A (wide tangled low-to-mid curving blades)
  {
    const rng = createRng('meadow-tussock-a-v3');
    const ox = 0;
    const oy = cell;
    // Deep olive basal thatch layer
    for (let i = 0; i < 12; i++) {
      const f = i / 11;
      const bx = 14 + f * 100 + (rng() - 0.5) * 6;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const h = 24 + rng() * 24;
      const lean = spread * (24 + rng() * 18);
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.44, 4, cell - 4), by - h * 0.78,
        clamp(bx + lean, 3, cell - 3), clamp(by - h * 0.60, 22, cell - 10),
        3.6 + rng() * 1.5,
        [92, 92, 68], [148, 158, 118], [202, 208, 162], 0.80
      );
    }
    const count = 30;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 12 + f * 104 + (rng() - 0.5) * 6;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const h = 48 + (1 - Math.abs(spread) * 0.32) * 44 + (rng() - 0.5) * 20;
      const lean = spread * (30 + rng() * 22) + (rng() - 0.5) * 14;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.40, 4, cell - 4), clamp(by - h * 0.80, 8, cell - 14),
        clamp(bx + lean, 3, cell - 3), clamp(by - h + Math.abs(spread) * 10, 10, cell - 16),
        3.5 + rng() * 1.6,
        [102, 102, 74], [168, 182, 140], [228, 234, 188], 0.78
      );
    }
  }

  // (1,1) Meadow Lush Tallgrass Arching Fan B (thick wide cascading fan for knee- & chest-high drifts)
  {
    const rng = createRng('meadow-fan-b-v3');
    const ox = cell;
    const oy = cell;
    for (let i = 0; i < 14; i++) {
      const f = i / 13;
      const bx = 14 + f * 100 + (rng() - 0.5) * 6;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const h = 30 + rng() * 30;
      const lean = spread * (28 + rng() * 20);
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.42, 4, cell - 4), by - h * 0.82,
        clamp(bx + lean, 3, cell - 3), clamp(by - h * 0.58, 20, cell - 8),
        3.6 + rng() * 1.5,
        [90, 90, 64], [148, 160, 118], [204, 212, 162], 0.82
      );
    }
    const count = 36;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 12 + f * 104 + (rng() - 0.5) * 5;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const h = 64 + (1 - Math.abs(spread) * 0.26) * 48 + (rng() - 0.5) * 18;
      const lean = spread * (36 + rng() * 24) + (rng() - 0.5) * 14;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.36, 4, cell - 4), clamp(by - h * 0.90, 5, cell - 16),
        clamp(bx + lean, 3, cell - 3), clamp(by - h + Math.abs(spread) * 16, 6, cell - 14),
        3.2 + rng() * 1.5,
        [96, 98, 70], [166, 184, 138], [232, 236, 188], 0.78
      );
    }
  }

  // (2,1) Meadow Tallgrass Seed-Headed Blades C (dense arching blades + 4 fine nodding meadow grass panicles)
  {
    const rng = createRng('meadow-seedhead-c-v3');
    const ox = cell * 2;
    const oy = cell;
    const count = 28;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 14 + f * 100 + (rng() - 0.5) * 6;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const h = 50 + (1 - Math.abs(spread) * 0.32) * 38 + (rng() - 0.5) * 16;
      const lean = spread * (30 + rng() * 20);
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.40, 4, cell - 4), clamp(by - h * 0.84, 12, cell - 16),
        clamp(bx + lean, 3, cell - 3), clamp(by - h + Math.abs(spread) * 12, 14, cell - 16),
        3.2 + rng() * 1.4,
        [98, 98, 70], [164, 180, 136], [226, 230, 184], 0.78
      );
    }
    const heads = [
      { bx: 42, cx: 36, cy: 22, tx: 22, ty: 10 },
      { bx: 56, cx: 62, cy: 14, tx: 82, ty: 10 },
      { bx: 70, cx: 80, cy: 24, tx: 102, ty: 20 },
      { bx: 84, cx: 96, cy: 36, tx: 116, ty: 38 },
    ];
    for (const hd of heads) {
      drawSeedPlume(
        ox, oy,
        hd.bx, cell - 1,
        hd.cx, hd.cy,
        hd.tx, hd.ty,
        rng,
        0.64,
        9,
        6.8,
        1.15,
        [132, 136, 98],
        [198, 192, 142],
        [238, 228, 176]
      );
    }
  }

  // (3,1) Tundra Moss-Cushion Sedge A (wide mossy cushion + thick splayed hardy sedge)
  {
    const rng = createRng('tundra-sedge-a-v3');
    const ox = cell * 3;
    const oy = cell;
    for (let m = 0; m < 15; m++) {
      const mx = ox + 16 + rng() * 96;
      const my = oy + cell - 7 - rng() * 14;
      const rx = 11 + rng() * 12;
      const ry = 6 + rng() * 7;
      const v = Math.round((0.46 + rng() * 0.16) * 255);
      ctx.fillStyle = `rgb(${v},${Math.round(v * 0.96)},${Math.round(v * 0.80)})`;
      ctx.beginPath();
      ctx.ellipse(mx, my, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();
    }
    const count = 28;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 14 + f * 100 + (rng() - 0.5) * 5;
      const by = cell - 2;
      const spread = (f - 0.5) * 2.0;
      const h = 34 + (1 - Math.abs(spread) * 0.30) * 38 + (rng() - 0.5) * 14;
      const lean = spread * (30 + rng() * 22) + (rng() - 0.5) * 10;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.48, 5, cell - 5), clamp(by - h * 0.68, 20, cell - 14),
        clamp(bx + lean, 4, cell - 4), clamp(by - h, 22, cell - 16),
        3.4 + rng() * 1.5,
        [104, 96, 74], [162, 166, 134], [218, 208, 164], 0.80
      );
    }
  }

  // --- ROW 2: TUNDRA B + STEPPE (3 FULLER VARIANTS) ---

  // (0,2) Tundra Wind-Cropped Lichen Sedge B
  {
    const rng = createRng('tundra-sedge-b-v3');
    const ox = 0;
    const oy = cell * 2;
    const count = 26;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 14 + f * 98 + (rng() - 0.5) * 5;
      const by = cell - 1;
      const spread = (f - 0.45) * 2.0;
      const h = 32 + rng() * 40;
      const lean = spread * 26 + 14 + rng() * 16;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.42, 5, cell - 5), clamp(by - h * 0.74, 20, cell - 14),
        clamp(bx + lean, 4, cell - 4), clamp(by - h, 22, cell - 16),
        3.2 + rng() * 1.4,
        [104, 92, 70], [164, 156, 122], [224, 202, 156], 0.78
      );
    }
  }

  // (1,2) Steppe Spiky Bunchgrass A
  {
    const rng = createRng('steppe-bunch-a-v3');
    const ox = cell;
    const oy = cell * 2;
    const count = 32;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 16 + f * 96 + (rng() - 0.5) * 4;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const isAwn = i % 4 === 1;
      const h = (isAwn ? 88 : 54) + (1 - Math.abs(spread) * 0.30) * 30 + (rng() - 0.5) * 16;
      const lean = spread * (38 + rng() * 20) + (rng() - 0.5) * 10;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.50, 4, cell - 4), clamp(by - h * 0.66, 8, cell - 14),
        clamp(bx + lean, 4, cell - 4), clamp(by - h, 6, cell - 18),
        isAwn ? 2.4 + rng() * 0.9 : 3.4 + rng() * 1.4,
        [110, 92, 62], [178, 166, 114], [240, 224, 164], 0.82
      );
    }
  }

  // (2,2) Steppe Arching Feather-Grass B (wide sweeping dry bunch + sleek drooping awns)
  {
    const rng = createRng('steppe-feather-b-v3');
    const ox = cell * 2;
    const oy = cell * 2;
    const count = 26;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 18 + f * 92 + (rng() - 0.5) * 5;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const h = 50 + (1 - Math.abs(spread) * 0.32) * 36 + (rng() - 0.5) * 14;
      const lean = spread * (34 + rng() * 20) + 8;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.42, 4, cell - 4), clamp(by - h * 0.84, 10, cell - 16),
        clamp(bx + lean, 4, cell - 4), clamp(by - h + Math.abs(spread) * 12, 12, cell - 16),
        3.0 + rng() * 1.3,
        [108, 90, 62], [180, 166, 114], [240, 224, 166], 0.80
      );
    }
    drawSeedPlume(ox, oy, 46, cell - 1, 56, 18, 92, 14, rng, 0.58, 11, 7.6, 1.15, [132, 116, 74], [208, 188, 128], [246, 232, 178]);
    drawSeedPlume(ox, oy, 68, cell - 1, 82, 26, 116, 30, rng, 0.58, 10, 7.2, 1.10, [132, 116, 74], [208, 188, 128], [246, 232, 178]);
  }

  // (3,2) Steppe Sparse Dry Tussock C
  {
    const rng = createRng('steppe-sparse-c-v3');
    const ox = cell * 3;
    const oy = cell * 2;
    const count = 18;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 24 + f * 78 + (rng() - 0.5) * 5;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const h = 40 + rng() * 38;
      const lean = spread * (32 + rng() * 18);
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.44, 5, cell - 5), clamp(by - h * 0.74, 16, cell - 14),
        clamp(bx + lean, 5, cell - 5), clamp(by - h, 16, cell - 16),
        3.0 + rng() * 1.3,
        [110, 92, 64], [176, 162, 112], [236, 218, 162], 0.80
      );
    }
  }

  // Per-cell isolated RGB color-bleed outward into transparent pixels (4 passes)
  // Prevents dark mipmap fringes while guaranteeing zero bleed across adjacent atlas cells
  const img = ctx.getImageData(0, 0, width, height);
  const d = img.data;
  const tmp = new Uint8ClampedArray(d);
  for (let pass = 0; pass < 4; pass++) {
    tmp.set(d);
    for (let cy = 0; cy < rows; cy++) {
      const yMin = cy * cell;
      const yMax = yMin + cell - 1;
      for (let cx = 0; cx < cols; cx++) {
        const xMin = cx * cell;
        const xMax = xMin + cell - 1;
        for (let y = yMin; y <= yMax; y++) {
          for (let x = xMin; x <= xMax; x++) {
            const idx4 = (y * width + x) * 4;
            if (tmp[idx4 + 3] > 20) continue;
            let rS = 0;
            let gS = 0;
            let bS = 0;
            let cnt = 0;
            for (let oy = -1; oy <= 1; oy++) {
              const ny = y + oy;
              if (ny < yMin || ny > yMax) continue;
              for (let ox = -1; ox <= 1; ox++) {
                const nx = x + ox;
                if (nx < xMin || nx > xMax) continue;
                const n4 = (ny * width + nx) * 4;
                if (tmp[n4 + 3] > 20) {
                  rS += tmp[n4];
                  gS += tmp[n4 + 1];
                  bS += tmp[n4 + 2];
                  cnt++;
                }
              }
            }
            if (cnt > 0) {
              d[idx4] = Math.round(rS / cnt);
              d[idx4 + 1] = Math.round(gS / cnt);
              d[idx4 + 2] = Math.round(bS / cnt);
            }
          }
        }
      }
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}

/**
 * 768x256 alpha-cutout Cattail / Reedmace (Typha latifolia) sprite atlas:
 * 6 columns (stages 1..6) x 2 rows (organic cluster variants A / B), 128x128 per cell:
 *   Col 0: Stage 1 SpringShoots (compact tender bright spring-green vertical spears)
 *   Col 1: Stage 2 TallBlades (lush tall narrow arching blue-green sword blades)
 *   Col 2: Stage 3 PollenSpike (tall sword blades + green stalks with bright yellow upper pollen tips)
 *   Col 3: Stage 4 BrownHead (tall sword blades + iconic velvety dark chocolate-brown cylindrical "cigar" heads)
 *   Col 4: Stage 5 BurstingFluff (tanning autumn blades + split heads erupting in cottony off-white fluff)
 *   Col 5: Stage 6 WinterReeds (pale-tan / silvery stiff dry winter stalks, bent broken blades, tattered stubs)
 */
function buildCattailAtlasCanvas(): HTMLCanvasElement {
  const cell = 128;
  const cols = 6;
  const rows = 2;
  const width = cols * cell;
  const height = rows * cell;
  const canvas = makeCanvas(width, height);
  const ctx = canvas.getContext('2d')!;
  ctx.clearRect(0, 0, width, height);

  const drawSwordBlade = (
    ox: number,
    oy: number,
    x0: number,
    y0: number,
    cx: number,
    cy: number,
    x1: number,
    y1: number,
    baseWidth: number,
    cRoot: RGB,
    cMid: RGB,
    cTip: RGB,
    midToneStop = 0.42
  ) => {
    const steps = 18;
    const leftPts: Array<[number, number]> = [];
    const rightPts: Array<[number, number]> = [];
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const mt = 1 - t;
      const px = mt * mt * x0 + 2 * mt * t * cx + t * t * x1;
      const py = mt * mt * y0 + 2 * mt * t * cy + t * t * y1;
      const tx = 2 * mt * (cx - x0) + 2 * t * (x1 - cx);
      const ty = 2 * mt * (cy - y0) + 2 * t * (y1 - cy);
      const len = Math.hypot(tx, ty) || 1;
      const nx = -ty / len;
      const ny = tx / len;
      // Cattail sword blades stay ribbon-like along lower 65%, then taper smoothly to a sharp point
      const w = baseWidth * (t < 0.62 ? 1.0 - t * 0.25 : Math.pow(Math.max(0, (1 - t) / 0.38), 0.78) * 0.84);
      leftPts.push([ox + px + nx * w, oy + py + ny * w]);
      rightPts.push([ox + px - nx * w, oy + py - ny * w]);
    }
    const grad = ctx.createLinearGradient(ox + x0, oy + y0, ox + x1, oy + y1);
    grad.addColorStop(0, `rgb(${cRoot[0]},${cRoot[1]},${cRoot[2]})`);
    grad.addColorStop(midToneStop, `rgb(${cMid[0]},${cMid[1]},${cMid[2]})`);
    grad.addColorStop(1, `rgb(${cTip[0]},${cTip[1]},${cTip[2]})`);
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(leftPts[0][0], leftPts[0][1]);
    for (let i = 1; i < leftPts.length; i++) ctx.lineTo(leftPts[i][0], leftPts[i][1]);
    for (let i = rightPts.length - 1; i >= 0; i--) ctx.lineTo(rightPts[i][0], rightPts[i][1]);
    ctx.closePath();
    ctx.fill();

    // Subtle longitudinal highlight rib down one side of the flat sword blade
    ctx.strokeStyle = `rgba(${Math.min(255, cTip[0] + 16)},${Math.min(255, cTip[1] + 14)},${Math.min(255, cTip[2] + 10)},0.28)`;
    ctx.lineWidth = Math.max(0.7, baseWidth * 0.28);
    ctx.beginPath();
    ctx.moveTo(ox + x0, oy + y0);
    ctx.quadraticCurveTo(ox + cx, oy + cy, ox + x1, oy + y1);
    ctx.stroke();
  };

  const drawBentWinterBlade = (
    ox: number,
    oy: number,
    x0: number,
    y0: number,
    kx: number,
    ky: number,
    x1: number,
    y1: number,
    baseWidth: number,
    cRoot: RGB,
    cMid: RGB,
    cTip: RGB
  ) => {
    // Lower upright segment
    drawSwordBlade(ox, oy, x0, y0, (x0 + kx) * 0.5, (y0 + ky) * 0.52, kx, ky, baseWidth, cRoot, cMid, cMid, 0.55);
    // Creased drooping upper blade segment
    drawSwordBlade(
      ox,
      oy,
      kx,
      ky,
      (kx + x1) * 0.5,
      Math.min(ky, y1) - 3,
      x1,
      y1,
      baseWidth * 0.72,
      cMid,
      cTip,
      cTip,
      0.5
    );
  };

  const drawCattailStalk = (
    ox: number,
    oy: number,
    bx: number,
    topX: number,
    topY: number,
    stemWidth: number,
    cStemBase: RGB,
    cStemTop: RGB
  ) => {
    const cx = bx + (topX - bx) * 0.42;
    const cy = (cell - 1 + topY) * 0.48;
    const grad = ctx.createLinearGradient(ox + bx, oy + cell - 1, ox + topX, oy + topY);
    grad.addColorStop(0, `rgb(${cStemBase[0]},${cStemBase[1]},${cStemBase[2]})`);
    grad.addColorStop(1, `rgb(${cStemTop[0]},${cStemTop[1]},${cStemTop[2]})`);
    ctx.strokeStyle = grad;
    ctx.lineWidth = stemWidth;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(ox + bx, oy + cell - 1);
    ctx.quadraticCurveTo(ox + cx, oy + cy, ox + topX, oy + topY);
    ctx.stroke();
  };

  const drawCigarCylinder = (
    ox: number,
    oy: number,
    x: number,
    y: number,
    angle: number,
    halfW: number,
    length: number,
    cDark: RGB,
    cMid: RGB,
    cLit: RGB,
    topPinLen: number,
    pinColor: RGB
  ) => {
    ctx.save();
    ctx.translate(ox + x, oy + y);
    ctx.rotate(angle);
    // Slender dried spike tip protruding above the cigar head
    if (topPinLen > 0) {
      ctx.strokeStyle = `rgb(${pinColor[0]},${pinColor[1]},${pinColor[2]})`;
      ctx.lineWidth = Math.max(1.1, halfW * 0.34);
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(0, -length * 0.5);
      ctx.lineTo(0, -length * 0.5 - topPinLen);
      ctx.stroke();
    }
    // Rounded velvety cylinder with directional shading across its width
    const grad = ctx.createLinearGradient(-halfW, 0, halfW, 0);
    grad.addColorStop(0, `rgb(${cDark[0]},${cDark[1]},${cDark[2]})`);
    grad.addColorStop(0.55, `rgb(${cMid[0]},${cMid[1]},${cMid[2]})`);
    grad.addColorStop(0.85, `rgb(${cLit[0]},${cLit[1]},${cLit[2]})`);
    grad.addColorStop(1, `rgb(${cDark[0]},${cDark[1]},${cDark[2]})`);
    ctx.fillStyle = grad;
    const r = halfW;
    ctx.beginPath();
    ctx.roundRect(-halfW, -length * 0.5, halfW * 2, length, r);
    ctx.fill();
    // Subtle dark velvety bands / texture flecks along the cigar
    ctx.fillStyle = `rgba(${Math.max(0, cDark[0] - 14)},${Math.max(0, cDark[1] - 12)},${Math.max(0, cDark[2] - 10)},0.32)`;
    for (let k = -2; k <= 2; k++) {
      ctx.fillRect(-halfW * 0.85, k * (length * 0.16), halfW * 1.7, 1.3);
    }
    ctx.restore();
  };

  for (let row = 0; row < rows; row++) {
    const oy = row * cell;

    // --- COL 0: Stage 1 SpringShoots (compact emerging tender spring-green spears) ---
    {
      const rng = createRng(`cattail-s1-r${row}`);
      const ox = 0;
      const count = 19 + row * 2;
      for (let i = 0; i < count; i++) {
        const f = i / (count - 1);
        const bx = 22 + f * 84 + (rng() - 0.5) * 6;
        const spread = (f - 0.5) * 2.0;
        const h = 44 + (1 - Math.abs(spread) * 0.34) * 34 + (rng() - 0.5) * 14;
        const lean = spread * (18 + rng() * 12) + (rng() - 0.5) * 6;
        drawSwordBlade(
          ox,
          oy,
          bx,
          cell - 1,
          clamp(bx + lean * 0.45, 8, cell - 8),
          clamp(cell - 1 - h * 0.58, 34, cell - 16),
          clamp(bx + lean, 6, cell - 6),
          clamp(cell - 1 - h, 32, cell - 20),
          3.0 + rng() * 1.1,
          [34, 52, 22],
          [66, 98, 36],
          [104, 136, 54],
          0.42
        );
      }
    }

    // --- COL 1: Stage 2 TallBlades (dense tall arching narrow blue-green sword-blade fans) ---
    {
      const rng = createRng(`cattail-s2-r${row}`);
      const ox = cell * 1;
      const count = 26 + row * 2;
      for (let i = 0; i < count; i++) {
        const f = i / (count - 1);
        const bx = 20 + f * 88 + (rng() - 0.5) * 6;
        const spread = (f - 0.5) * 2.0;
        const centerTaper = 1.0 - Math.pow(Math.abs(spread), 1.4) * 0.44;
        const h = (52 + centerTaper * 64) + (rng() - 0.5) * 18;
        const lean = spread * (28 + rng() * 16) + (rng() - 0.5) * 10;
        drawSwordBlade(
          ox,
          oy,
          bx,
          cell - 1,
          clamp(bx + lean * 0.34, 6, cell - 6),
          clamp(cell - 1 - h * 0.66, 8, cell - 18),
          clamp(bx + lean, 4, cell - 4),
          clamp(cell - 1 - h + Math.abs(spread) * 16, 4, cell - 18),
          3.0 + rng() * 1.1,
          [24, 44, 26],
          [44, 78, 42],
          [72, 108, 60],
          0.45
        );
      }
    }

    // --- COL 2: Stage 3 PollenSpike (tall sword blades + stalks with olive lower & golden-yellow upper spike) ---
    {
      const rng = createRng(`cattail-s3-r${row}`);
      const ox = cell * 2;
      for (let i = 0; i < 18; i++) {
        const f = i / 17;
        const bx = 16 + f * 96 + (rng() - 0.5) * 6;
        const spread = (f - 0.5) * 2.0;
        const h = 70 + (1 - Math.abs(spread) * 0.26) * 40 + (rng() - 0.5) * 14;
        const lean = spread * (30 + rng() * 16);
        drawSwordBlade(
          ox,
          oy,
          bx,
          cell - 1,
          clamp(bx + lean * 0.36, 6, cell - 6),
          clamp(cell - 1 - h * 0.66, 12, cell - 18),
          clamp(bx + lean, 4, cell - 4),
          clamp(cell - 1 - h + Math.abs(spread) * 10, 8, cell - 18),
          2.9 + rng() * 1.1,
          [24, 44, 26],
          [46, 78, 42],
          [76, 110, 60],
          0.46
        );
      }
      const stalks = row === 0
        ? [
            { bx: 44, tx: 36, ty: 28, ang: -0.09 },
            { bx: 64, tx: 62, ty: 18, ang: -0.02 },
            { bx: 84, tx: 92, ty: 32, ang: 0.10 },
          ]
        : [
            { bx: 38, tx: 30, ty: 34, ang: -0.11 },
            { bx: 56, tx: 54, ty: 20, ang: -0.03 },
            { bx: 74, tx: 78, ty: 22, ang: 0.05 },
            { bx: 90, tx: 100, ty: 38, ang: 0.12 },
          ];
      for (const s of stalks) {
        drawCattailStalk(ox, oy, s.bx, s.tx, s.ty + 18, 2.7, [34, 54, 28], [58, 86, 44]);
        drawCigarCylinder(
          ox,
          oy,
          s.tx,
          s.ty + 13,
          s.ang,
          3.8,
          18,
          [46, 62, 28],
          [74, 92, 42],
          [98, 116, 54],
          0,
          [96, 108, 56]
        );
        drawCigarCylinder(
          ox,
          oy,
          s.tx + Math.sin(s.ang) * 14,
          s.ty - 3,
          s.ang,
          2.8,
          16,
          [142, 118, 28],
          [194, 168, 48],
          [222, 202, 82],
          4,
          [146, 134, 62]
        );
      }
      for (let i = 0; i < 8; i++) {
        const f = i / 7;
        const bx = 22 + f * 84 + (rng() - 0.5) * 6;
        const spread = (f - 0.5) * 2.0;
        const h = 48 + rng() * 34;
        const lean = spread * (28 + rng() * 14);
        drawSwordBlade(
          ox,
          oy,
          bx,
          cell - 1,
          clamp(bx + lean * 0.42, 6, cell - 6),
          clamp(cell - 1 - h * 0.68, 26, cell - 16),
          clamp(bx + lean, 4, cell - 4),
          clamp(cell - 1 - h, 24, cell - 16),
          2.8 + rng() * 0.9,
          [28, 48, 28],
          [52, 84, 46],
          [84, 118, 66],
          0.44
        );
      }
    }

    // --- COL 3: Stage 4 BrownHead (tall deep-green blades + iconic dark velvety chocolate-brown cigars) ---
    {
      const rng = createRng(`cattail-s4-r${row}`);
      const ox = cell * 3;
      for (let i = 0; i < 18; i++) {
        const f = i / 17;
        const bx = 16 + f * 96 + (rng() - 0.5) * 6;
        const spread = (f - 0.5) * 2.0;
        const h = 70 + (1 - Math.abs(spread) * 0.25) * 42 + (rng() - 0.5) * 14;
        const lean = spread * (32 + rng() * 16);
        drawSwordBlade(
          ox,
          oy,
          bx,
          cell - 1,
          clamp(bx + lean * 0.36, 6, cell - 6),
          clamp(cell - 1 - h * 0.66, 12, cell - 18),
          clamp(bx + lean, 4, cell - 4),
          clamp(cell - 1 - h + Math.abs(spread) * 10, 8, cell - 18),
          2.9 + rng() * 1.1,
          [24, 42, 22],
          [46, 74, 38],
          [78, 102, 54],
          0.46
        );
      }
      const stalks = row === 0
        ? [
            { bx: 38, tx: 29, ty: 34, ang: -0.11, len: 25, hw: 5.0 },
            { bx: 55, tx: 52, ty: 20, ang: -0.04, len: 28, hw: 5.3 },
            { bx: 72, tx: 75, ty: 24, ang: 0.04, len: 27, hw: 5.2 },
            { bx: 88, tx: 99, ty: 38, ang: 0.12, len: 24, hw: 4.8 },
          ]
        : [
            { bx: 34, tx: 24, ty: 38, ang: -0.13, len: 23, hw: 4.7 },
            { bx: 50, tx: 46, ty: 22, ang: -0.05, len: 28, hw: 5.3 },
            { bx: 66, tx: 67, ty: 17, ang: 0.01, len: 29, hw: 5.4 },
            { bx: 80, tx: 86, ty: 28, ang: 0.07, len: 26, hw: 5.0 },
            { bx: 94, tx: 105, ty: 44, ang: 0.14, len: 22, hw: 4.6 },
          ];
      for (const s of stalks) {
        drawCattailStalk(ox, oy, s.bx, s.tx, s.ty + 10, 2.8, [34, 52, 26], [64, 80, 42]);
        drawCigarCylinder(
          ox,
          oy,
          s.tx,
          s.ty,
          s.ang,
          s.hw,
          s.len,
          [42, 20, 10],
          [74, 38, 18],
          [102, 56, 30],
          10,
          [116, 98, 62]
        );
      }
      for (let i = 0; i < 8; i++) {
        const f = i / 7;
        const bx = 20 + f * 88 + (rng() - 0.5) * 6;
        const spread = (f - 0.5) * 2.0;
        const h = 48 + rng() * 34;
        const lean = spread * (28 + rng() * 14);
        drawSwordBlade(
          ox,
          oy,
          bx,
          cell - 1,
          clamp(bx + lean * 0.42, 6, cell - 6),
          clamp(cell - 1 - h * 0.68, 28, cell - 16),
          clamp(bx + lean, 4, cell - 4),
          clamp(cell - 1 - h, 26, cell - 16),
          2.8 + rng() * 0.9,
          [26, 46, 24],
          [52, 80, 42],
          [86, 108, 58],
          0.46
        );
      }
    }

    // --- COL 4: Stage 5 BurstingFluff (tanning autumn blades + split brown heads erupting with cottony fluff) ---
    {
      const rng = createRng(`cattail-s5-r${row}`);
      const ox = cell * 4;
      for (let i = 0; i < 18; i++) {
        const f = i / 17;
        const bx = 16 + f * 96 + (rng() - 0.5) * 6;
        const spread = (f - 0.5) * 2.0;
        const h = 66 + (1 - Math.abs(spread) * 0.25) * 40 + (rng() - 0.5) * 14;
        const lean = spread * (32 + rng() * 18);
        drawSwordBlade(
          ox,
          oy,
          bx,
          cell - 1,
          clamp(bx + lean * 0.38, 6, cell - 6),
          clamp(cell - 1 - h * 0.65, 14, cell - 18),
          clamp(bx + lean, 4, cell - 4),
          clamp(cell - 1 - h + Math.abs(spread) * 12, 10, cell - 18),
          2.8 + rng() * 1.1,
          [48, 46, 26],
          [88, 82, 42],
          [130, 114, 66],
          0.45
        );
      }
      const stalks = row === 0
        ? [
            { bx: 40, tx: 32, ty: 34, ang: -0.10 },
            { bx: 62, tx: 60, ty: 20, ang: -0.02 },
            { bx: 84, tx: 93, ty: 32, ang: 0.11 },
          ]
        : [
            { bx: 36, tx: 28, ty: 38, ang: -0.12 },
            { bx: 54, tx: 51, ty: 22, ang: -0.04 },
            { bx: 74, tx: 78, ty: 24, ang: 0.05 },
            { bx: 90, tx: 100, ty: 40, ang: 0.12 },
          ];
      for (const s of stalks) {
        drawCattailStalk(ox, oy, s.bx, s.tx, s.ty + 10, 2.7, [56, 48, 28], [96, 82, 50]);
        drawCigarCylinder(
          ox,
          oy,
          s.tx,
          s.ty + 3,
          s.ang,
          4.2,
          21,
          [50, 28, 14],
          [82, 48, 26],
          [106, 68, 38],
          8,
          [124, 108, 76]
        );
        const puffs = 11;
        for (let p = 0; p < puffs; p++) {
          const pf = (p / (puffs - 1)) - 0.5;
          const px = ox + s.tx + (rng() - 0.35) * 14 + pf * 4;
          const py = oy + s.ty + pf * 18 + (rng() - 0.5) * 6;
          const rx = 3.2 + rng() * 4.4;
          const ry = 2.6 + rng() * 3.8;
          const warm = Math.round(182 + rng() * 28);
          ctx.fillStyle = `rgb(${warm},${warm - 5},${Math.max(150, warm - 18)})`;
          ctx.beginPath();
          ctx.ellipse(px, py, rx, ry, rng() * Math.PI, 0, Math.PI * 2);
          ctx.fill();
        }
        for (let p = 0; p < 5; p++) {
          const px = ox + s.tx + (rng() - 0.3) * 16;
          const py = oy + s.ty + (rng() - 0.5) * 20;
          ctx.fillStyle = 'rgb(218,212,196)';
          ctx.beginPath();
          ctx.arc(px, py, 1.8 + rng() * 2.1, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      for (let i = 0; i < 7; i++) {
        const f = i / 6;
        const bx = 22 + f * 84 + (rng() - 0.5) * 6;
        const spread = (f - 0.5) * 2.0;
        const h = 44 + rng() * 30;
        const lean = spread * (28 + rng() * 14);
        drawSwordBlade(
          ox,
          oy,
          bx,
          cell - 1,
          clamp(bx + lean * 0.42, 6, cell - 6),
          clamp(cell - 1 - h * 0.68, 30, cell - 16),
          clamp(bx + lean, 4, cell - 4),
          clamp(cell - 1 - h, 28, cell - 16),
          2.6 + rng() * 0.9,
          [52, 48, 28],
          [94, 86, 46],
          [134, 118, 70],
          0.45
        );
      }
    }

    // --- COL 5: Stage 6 StandingWinterReeds (weathered tan/ochre-silver stiff winter stalks, bent leaves, stubs) ---
    {
      const rng = createRng(`cattail-s6-r${row}`);
      const ox = cell * 5;
      for (let i = 0; i < 15; i++) {
        const f = i / 14;
        const bx = 22 + f * 84 + (rng() - 0.5) * 6;
        const spread = (f - 0.5) * 2.0;
        const centerTaper = 1.0 - Math.pow(Math.abs(spread), 1.35) * 0.46;
        const h = (44 + centerTaper * 50) + (rng() - 0.5) * 16;
        if (rng() < 0.52) {
          const kx = clamp(bx + spread * 14 + (rng() - 0.5) * 8, 12, cell - 12);
          const ky = clamp(cell - 1 - h * (0.55 + rng() * 0.22), 24, cell - 26);
          const tx = clamp(kx + (spread >= 0 ? 1 : -1) * (16 + rng() * 18), 5, cell - 5);
          const ty = clamp(ky + 12 + rng() * 22, 32, cell - 8);
          drawBentWinterBlade(
            ox,
            oy,
            bx,
            cell - 1,
            kx,
            ky,
            tx,
            ty,
            2.5 + rng() * 0.9,
            [56, 44, 30],
            [92, 76, 52],
            [122, 106, 78]
          );
        } else {
          const lean = spread * (24 + rng() * 14);
          drawSwordBlade(
            ox,
            oy,
            bx,
            cell - 1,
            clamp(bx + lean * 0.42, 6, cell - 6),
            clamp(cell - 1 - h * 0.65, 16, cell - 18),
            clamp(bx + lean, 5, cell - 5),
            clamp(cell - 1 - h + Math.abs(spread) * 14, 14, cell - 18),
            2.4 + rng() * 0.9,
            [54, 44, 28],
            [90, 76, 52],
            [124, 108, 80],
            0.48
          );
        }
      }
      const stalks = row === 0
        ? [
            { bx: 44, tx: 38, ty: 24, ang: -0.08, hasStub: true },
            { bx: 62, tx: 60, ty: 14, ang: -0.02, hasStub: true },
            { bx: 82, tx: 88, ty: 32, ang: 0.08, hasStub: false },
          ]
        : [
            { bx: 40, tx: 34, ty: 28, ang: -0.09, hasStub: false },
            { bx: 56, tx: 55, ty: 14, ang: -0.02, hasStub: true },
            { bx: 74, tx: 78, ty: 22, ang: 0.06, hasStub: true },
            { bx: 88, tx: 96, ty: 38, ang: 0.10, hasStub: true },
          ];
      for (const s of stalks) {
        drawCattailStalk(ox, oy, s.bx, s.tx, s.ty, 2.5, [62, 50, 34], [108, 94, 68]);
        if (s.hasStub) {
          drawCigarCylinder(
            ox,
            oy,
            s.tx,
            s.ty + 6,
            s.ang,
            2.9,
            14,
            [50, 36, 22],
            [78, 60, 40],
            [102, 84, 58],
            7,
            [114, 100, 76]
          );
          for (let p = 0; p < 4; p++) {
            const px = ox + s.tx + (rng() - 0.5) * 8;
            const py = oy + s.ty + 6 + (rng() - 0.5) * 11;
            ctx.fillStyle = 'rgb(148,140,126)';
            ctx.beginPath();
            ctx.ellipse(px, py, 2.2 + rng() * 2.0, 1.8 + rng() * 1.8, rng() * Math.PI, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
    }
  }

  // Per-cell isolated RGB color-bleed outward into transparent pixels (4 passes)
  const img = ctx.getImageData(0, 0, width, height);
  const d = img.data;
  const tmp = new Uint8ClampedArray(d);
  for (let pass = 0; pass < 4; pass++) {
    tmp.set(d);
    for (let cy = 0; cy < rows; cy++) {
      const yMin = cy * cell;
      const yMax = yMin + cell - 1;
      for (let cx = 0; cx < cols; cx++) {
        const xMin = cx * cell;
        const xMax = xMin + cell - 1;
        for (let y = yMin; y <= yMax; y++) {
          for (let x = xMin; x <= xMax; x++) {
            const idx4 = (y * width + x) * 4;
            if (tmp[idx4 + 3] > 20) continue;
            let rS = 0;
            let gS = 0;
            let bS = 0;
            let cnt = 0;
            for (let oy = -1; oy <= 1; oy++) {
              const ny = y + oy;
              if (ny < yMin || ny > yMax) continue;
              for (let ox = -1; ox <= 1; ox++) {
                const nx = x + ox;
                if (nx < xMin || nx > xMax) continue;
                const n4 = (ny * width + nx) * 4;
                if (tmp[n4 + 3] > 20) {
                  rS += tmp[n4];
                  gS += tmp[n4 + 1];
                  bS += tmp[n4 + 2];
                  cnt++;
                }
              }
            }
            if (cnt > 0) {
              d[idx4] = Math.round(rS / cnt);
              d[idx4 + 1] = Math.round(gS / cnt);
              d[idx4 + 2] = Math.round(bS / cnt);
            }
          }
        }
      }
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}

export function createProceduralTextures(maxAniso = 4): ProceduralTextureSet {
  // 9 organic painterly terrain layers packed into a smoothly filtered WebGL2 DataArrayTexture
  const mossyC = paintTile('mossy', [88, 96, 64], [54, 60, 40], [118, 124, 82], [42, 46, 32], {
    pixelStep: 1,
    speckRate: 0.06,
    pebbles: 6,
  });
  const loamC = paintTile('loam', [98, 84, 66], [64, 54, 42], [128, 112, 86], [50, 42, 32], {
    pixelStep: 1,
    speckRate: 0.06,
    pebbles: 8,
  });
  const graniteC = paintTile('granite', [114, 116, 120], [74, 76, 82], [148, 150, 154], [174, 176, 180], {
    pixelStep: 2,
    speckRate: 0.08,
    pebbles: 10,
    cracks: true,
    streaks: true,
  });
  const steppeC = paintTile('steppe', [156, 134, 94], [114, 96, 66], [188, 166, 122], [100, 84, 56], {
    pixelStep: 1,
    speckRate: 0.06,
    pebbles: 8,
    cracks: true,
  });
  const snowC = paintTile('snow', [224, 232, 240], [184, 198, 214], [244, 248, 252], [202, 214, 228], {
    pixelStep: 1,
    speckRate: 0.04,
    streaks: true,
  });
  const pebbleC = buildShoreCobbleCanvas();
  const subsoilC = paintTile('subsoil', [72, 50, 34], [38, 25, 16], [104, 72, 50], [128, 96, 68], {
    pixelStep: 1,
    speckRate: 0.09,
    pebbles: 12,
    cracks: true,
  });
  const aridC = paintTile('arid', [182, 148, 102], [138, 108, 72], [214, 182, 134], [122, 94, 62], {
    pixelStep: 1,
    speckRate: 0.07,
    pebbles: 12,
  });
  const beachSandC = buildBeachSandCanvas();

  const layerCanvases = [mossyC, loamC, graniteC, steppeC, snowC, pebbleC, subsoilC, aridC, beachSandC];
  const layerBytes = TILE * TILE * 4;
  const atlasData = new Uint8Array(layerBytes * layerCanvases.length);
  for (let l = 0; l < layerCanvases.length; l++) {
    const ctx = layerCanvases[l].getContext('2d')!;
    const px = ctx.getImageData(0, 0, TILE, TILE).data;
    atlasData.set(px, l * layerBytes);
  }

  // Smooth LinearFilter up close + LinearMipmapLinearFilter at distance eliminates blocky grid pixels under flora
  const terrainAtlas = new THREE.DataArrayTexture(atlasData, TILE, TILE, layerCanvases.length);
  terrainAtlas.format = THREE.RGBAFormat;
  terrainAtlas.type = THREE.UnsignedByteType;
  terrainAtlas.colorSpace = THREE.SRGBColorSpace;
  terrainAtlas.wrapS = THREE.RepeatWrapping;
  terrainAtlas.wrapT = THREE.RepeatWrapping;
  terrainAtlas.magFilter = THREE.LinearFilter;
  terrainAtlas.minFilter = THREE.LinearMipmapLinearFilter;
  terrainAtlas.generateMipmaps = true;
  terrainAtlas.anisotropy = Math.min(8, maxAniso);
  terrainAtlas.needsUpdate = true;

  // Smooth linear filtering on bump & roughness data maps eliminates wet-slope specular sparkle
  const terrainBump = configureLinearDataTexture(buildGrayscaleDetail('t-bump', 'bump'), maxAniso);
  const terrainRoughness = configureLinearDataTexture(buildGrayscaleDetail('t-rough', 'roughness'), maxAniso);

  const rockColor = configurePixelColorTexture(buildSlateStoneCanvas(), maxAniso);
  const rockBump = configureLinearDataTexture(buildGrayscaleDetail('r-bump-v3', 'bump'), maxAniso);

  const oreC = paintTile('ore-vein-v3', [158, 108, 60], [82, 54, 32], [224, 174, 102], [248, 222, 156], {
    pixelStep: 2,
    speckRate: 0.2,
    cracks: true,
    streaks: true,
    veins: true,
  });
  const oreVeinColor = configurePixelColorTexture(oreC, maxAniso);

  // Smooth linear-filtered water ripple normal map for fluid scrolling water
  const waterNormalMap = configureLinearDataTexture(buildWaterNormalCanvas(), maxAniso);

  const cloudTexture = new THREE.CanvasTexture(buildCloudCanvas());
  cloudTexture.wrapS = THREE.RepeatWrapping;
  cloudTexture.wrapT = THREE.RepeatWrapping;
  cloudTexture.magFilter = THREE.LinearFilter;
  cloudTexture.minFilter = THREE.LinearMipmapLinearFilter;
  cloudTexture.colorSpace = THREE.SRGBColorSpace;
  cloudTexture.needsUpdate = true;

  const snowFlakeTexture = new THREE.CanvasTexture(buildSnowFlakeCanvas());
  snowFlakeTexture.magFilter = THREE.NearestFilter;
  snowFlakeTexture.minFilter = THREE.NearestFilter;
  snowFlakeTexture.colorSpace = THREE.SRGBColorSpace;
  snowFlakeTexture.needsUpdate = true;

  const dustTexture = new THREE.CanvasTexture(buildDustClodCanvas());
  dustTexture.magFilter = THREE.NearestFilter;
  dustTexture.minFilter = THREE.NearestFilter;
  dustTexture.colorSpace = THREE.SRGBColorSpace;
  dustTexture.needsUpdate = true;

  const grassTuftAtlas = new THREE.CanvasTexture(buildGrassTuftAtlasCanvas());
  grassTuftAtlas.wrapS = THREE.ClampToEdgeWrapping;
  grassTuftAtlas.wrapT = THREE.ClampToEdgeWrapping;
  grassTuftAtlas.magFilter = THREE.LinearFilter;
  grassTuftAtlas.minFilter = THREE.LinearMipmapLinearFilter;
  grassTuftAtlas.generateMipmaps = true;
  grassTuftAtlas.anisotropy = Math.min(8, maxAniso);
  grassTuftAtlas.colorSpace = THREE.SRGBColorSpace;
  grassTuftAtlas.needsUpdate = true;

  const cattailAtlas = new THREE.CanvasTexture(buildCattailAtlasCanvas());
  cattailAtlas.wrapS = THREE.ClampToEdgeWrapping;
  cattailAtlas.wrapT = THREE.ClampToEdgeWrapping;
  cattailAtlas.magFilter = THREE.LinearFilter;
  cattailAtlas.minFilter = THREE.LinearMipmapLinearFilter;
  cattailAtlas.generateMipmaps = true;
  cattailAtlas.anisotropy = Math.min(8, maxAniso);
  cattailAtlas.colorSpace = THREE.SRGBColorSpace;
  cattailAtlas.needsUpdate = true;

  const all: THREE.Texture[] = [
    terrainAtlas,
    terrainBump,
    terrainRoughness,
    rockColor,
    rockBump,
    oreVeinColor,
    waterNormalMap,
    cloudTexture,
    snowFlakeTexture,
    dustTexture,
    grassTuftAtlas,
    cattailAtlas,
  ];

  return {
    terrainAtlas,
    terrainBump,
    terrainRoughness,
    rockColor,
    rockBump,
    oreVeinColor,
    waterNormalMap,
    cloudTexture,
    snowFlakeTexture,
    dustTexture,
    grassTuftAtlas,
    cattailAtlas,
    dispose: () => {
      for (const t of all) t.dispose();
    },
  };
}
