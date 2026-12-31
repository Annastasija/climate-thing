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

  /** Draws a delicate drooping feathered golden-tan sea-oat or meadow seed panicle along the upper curve of a stalk. */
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
    // Slender curving culm stem
    drawColoredBlade(ox, oy, baseX, baseY, ctrlX, ctrlY, tipX, tipY, 3.0, cStem, cPlumeBase, cPlumeTip, 0.55);

    // Overlapping feathered chaff spikelets drooping naturally along the upper arc
    for (let k = 0; k < spikeCount; k++) {
      const u = k / Math.max(1, spikeCount - 1);
      const t = startT + u * (0.98 - startT);
      const omt = 1 - t;
      const px = omt * omt * baseX + 2 * omt * t * ctrlX + t * t * tipX;
      const py = omt * omt * baseY + 2 * omt * t * ctrlY + t * t * tipY;
      const tx = 2 * omt * (ctrlX - baseX) + 2 * t * (tipX - ctrlX);
      const ty = 2 * omt * (ctrlY - baseY) + 2 * t * (tipY - ctrlY);
      const len = Math.hypot(tx, ty) || 1;
      const dirX = tx / len;
      const dirY = ty / len;
      const side = k % 2 === 0 ? 1 : -1;
      // Droop gracefully outward + slightly downward under seed weight
      const env = Math.sin(u * Math.PI * 0.85 + 0.15);
      const sLen = spikeLen * (0.55 + env * 0.55) * (0.85 + rng() * 0.3);
      const outX = (-dirY * side * 0.65 + dirX * 0.55) * sLen;
      const outY = (dirX * side * 0.35 + dirY * 0.45 + 0.36) * sLen;

      const gx = ox + px;
      const gy = oy + py;
      const ex = clamp(gx + outX, ox + 4, ox + cell - 4);
      const ey = clamp(gy + outY, oy + 4, oy + cell - 8);
      const mx = (gx + ex) * 0.5;
      const my = (gy + ey) * 0.5;
      const ang = Math.atan2(ey - gy, ex - gx);
      const rShade = 0.88 + rng() * 0.22;
      const c: Rgb = [
        (cPlumeBase[0] * (1 - u) + cPlumeTip[0] * u) * rShade,
        (cPlumeBase[1] * (1 - u) + cPlumeTip[1] * u) * rShade,
        (cPlumeBase[2] * (1 - u) + cPlumeTip[2] * u) * rShade,
      ];

      ctx.save();
      ctx.translate(mx, my);
      ctx.rotate(ang);
      ctx.fillStyle = rgbCss(c);
      ctx.beginPath();
      ctx.ellipse(0, 0, Math.hypot(ex - gx, ey - gy) * 0.56, spikeWidth * (0.65 + env * 0.4), 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  };

  // --- ROW 0: COASTAL DUNE / MARRAM & SEA-OAT VARIANTS ---

  // (0,0) Coastal Marram Fan A: Wide lush multi-blade arching marram clump
  {
    const rng = createRng('dune-marram-fan-a-v2');
    const ox = 0;
    const oy = 0;
    // Lower layer: darker warm-brown dry basal thatch blades
    for (let i = 0; i < 12; i++) {
      const f = i / 11;
      const bx = 26 + f * 76 + (rng() - 0.5) * 6;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const h = 30 + rng() * 28;
      const reach = spread * (28 + rng() * 22);
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + reach * 0.45, 5, cell - 5), by - h * 0.78,
        clamp(bx + reach, 4, cell - 4), clamp(by - h * 0.52, 20, cell - 10),
        4.6 + rng() * 2.0,
        [118, 96, 68], [156, 134, 94], [198, 178, 128], 0.82
      );
    }
    // Main arching marram fan: curved outward left & right from warm-brown base -> olive mid -> pale golden-straw tips
    const count = 24;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 30 + f * 68 + (rng() - 0.5) * 5;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const h = 68 + (1 - Math.abs(spread) * 0.35) * 44 + (rng() - 0.5) * 18;
      const archReach = spread * (34 + rng() * 28) + (rng() - 0.5) * 12;
      const cx = clamp(bx + archReach * 0.36, 5, cell - 5);
      const cy = clamp(by - h * 0.92, 4, cell - 20);
      const tx = clamp(bx + archReach, 4, cell - 4);
      // Graceful outward-arching droop on the outer blades
      const tipDroop = Math.abs(spread) * (12 + rng() * 14);
      const ty = clamp(by - h + tipDroop, 5, cell - 18);
      const bw = 4.2 + rng() * 1.9;
      const sunBleach = rng();
      drawColoredBlade(
        ox, oy, bx, by, cx, cy, tx, ty, bw,
        [136, 114, 80],
        [174 + sunBleach * 26, 184 + sunBleach * 18, 126 + sunBleach * 18],
        [236 + sunBleach * 18, 224 + sunBleach * 18, 170 + sunBleach * 22],
        0.74
      );
    }
  }

  // (1,0) Coastal Marram Fan B: Asymmetrical windswept hummock
  {
    const rng = createRng('dune-marram-fan-b-v2');
    const ox = cell;
    const oy = 0;
    for (let i = 0; i < 10; i++) {
      const f = i / 9;
      const bx = 24 + f * 74 + (rng() - 0.5) * 6;
      const by = cell - 1;
      const h = 28 + rng() * 30;
      const sweep = 18 + rng() * 28 + (f - 0.4) * 24;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + sweep * 0.4, 5, cell - 5), by - h * 0.8,
        clamp(bx + sweep, 4, cell - 4), clamp(by - h * 0.56, 16, cell - 10),
        4.4 + rng() * 1.8,
        [114, 92, 66], [154, 134, 92], [202, 182, 130], 0.80
      );
    }
    const count = 22;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 26 + f * 66 + (rng() - 0.5) * 5;
      const by = cell - 1;
      const h = 64 + rng() * 50;
      const counter = rng() < 0.25 ? -1 : 1;
      const sweep = counter * (24 + rng() * 34) + (f - 0.45) * 22;
      const cx = clamp(bx + sweep * 0.32, 5, cell - 5);
      const cy = clamp(by - h * 0.94, 4, cell - 18);
      const tx = clamp(bx + sweep, 4, cell - 4);
      const ty = clamp(by - h + Math.abs(sweep) * 0.24, 5, cell - 16);
      const bw = 4.0 + rng() * 1.8;
      const warm = rng();
      drawColoredBlade(
        ox, oy, bx, by, cx, cy, tx, ty, bw,
        [132, 110, 78],
        [168 + warm * 28, 178 + warm * 22, 122 + warm * 20],
        [238 + warm * 16, 224 + warm * 18, 168 + warm * 24],
        0.74
      );
    }
  }

  // (2,0) Coastal Tall Sea-Oat / Seed-Plume Stalks (graceful arching plumes bowing downwind)
  {
    const rng = createRng('dune-sea-oat-plume-v2');
    const ox = cell * 2;
    const oy = 0;
    // Basal skirt of thin arching marram leaves grounding the sea-oat stalks
    for (let i = 0; i < 11; i++) {
      const f = i / 10;
      const bx = 34 + f * 52 + (rng() - 0.5) * 6;
      const by = cell - 1;
      const spread = (f - 0.48) * 2.0;
      const h = 38 + rng() * 30;
      const reach = spread * (24 + rng() * 20) + 8;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + reach * 0.4, 5, cell - 5), by - h * 0.85,
        clamp(bx + reach, 4, cell - 4), clamp(by - h * 0.65, 22, cell - 10),
        3.6 + rng() * 1.4,
        [124, 102, 72], [170, 176, 122], [228, 214, 160], 0.78
      );
    }
    // 4 tall slender arching sea-oat culms bowing gracefully downwind with feathered golden-tan panicles
    const stalks = [
      { bx: 48, cx: 56, cy: 16, tx: 102, ty: 24, spikes: 13, sLen: 12.5 },
      { bx: 58, cx: 70, cy: 10, tx: 114, ty: 36, spikes: 14, sLen: 13.5 },
      { bx: 40, cx: 36, cy: 26, tx: 78, ty: 14, spikes: 11, sLen: 11.0 },
      { bx: 68, cx: 80, cy: 28, tx: 118, ty: 52, spikes: 11, sLen: 10.5 },
    ];
    for (const st of stalks) {
      drawSeedPlume(
        ox, oy,
        st.bx, cell - 1,
        st.cx, st.cy,
        st.tx, st.ty,
        rng,
        0.54,
        st.spikes,
        st.sLen,
        2.3,
        [142, 126, 84],
        [216, 194, 134],
        [252, 238, 186]
      );
    }
  }

  // (3,0) Coastal Sparse Edge Shoot (light leaning shoots feathering onto bare pale sand)
  {
    const rng = createRng('dune-edge-shoot-v2');
    const ox = cell * 3;
    const oy = 0;
    const count = 9;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 42 + f * 44 + (rng() - 0.5) * 6;
      const by = cell - 1;
      const spread = (f - 0.45) * 2.0;
      const h = 44 + rng() * 44;
      const reach = spread * (22 + rng() * 18) + 10;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + reach * 0.35, 6, cell - 6), clamp(by - h * 0.85, 8, cell - 16),
        clamp(bx + reach, 5, cell - 5), clamp(by - h + Math.abs(spread) * 10, 8, cell - 18),
        3.6 + rng() * 1.4,
        [136, 116, 84], [182, 186, 134], [240, 228, 178], 0.78
      );
    }
  }

  // --- ROW 1: MEADOW (3 VARIANTS) + TUNDRA A ---

  // (0,1) Meadow Tussock A (low tousled curving blades)
  {
    const rng = createRng('meadow-tussock-a-v2');
    const ox = 0;
    const oy = cell;
    const count = 19;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 22 + f * 84 + (rng() - 0.5) * 6;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const h = 48 + (1 - Math.abs(spread) * 0.4) * 38 + (rng() - 0.5) * 18;
      const lean = spread * (26 + rng() * 20) + (rng() - 0.5) * 14;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.42, 6, cell - 6), clamp(by - h * 0.72, 10, cell - 16),
        clamp(bx + lean, 5, cell - 5), clamp(by - h + Math.abs(spread) * 8, 12, cell - 18),
        5.8 + rng() * 2.6,
        [124, 120, 96], [186, 196, 162], [236, 242, 206], 0.74
      );
    }
  }

  // (1,1) Meadow Arching Fan B (fuller cascading clump for dense drift interiors)
  {
    const rng = createRng('meadow-fan-b-v2');
    const ox = cell;
    const oy = cell;
    const count = 24;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 24 + f * 80 + (rng() - 0.5) * 5;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const h = 62 + (1 - Math.abs(spread) * 0.32) * 44 + (rng() - 0.5) * 16;
      const lean = spread * (32 + rng() * 22) + (rng() - 0.5) * 12;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.38, 5, cell - 5), clamp(by - h * 0.88, 6, cell - 18),
        clamp(bx + lean, 4, cell - 4), clamp(by - h + Math.abs(spread) * 14, 8, cell - 16),
        5.2 + rng() * 2.2,
        [118, 114, 90], [184, 198, 160], [240, 244, 204], 0.76
      );
    }
  }

  // (2,1) Meadow Wispy Seed-Headed Blades C (fine grass blades + 3 slender airy seed heads)
  {
    const rng = createRng('meadow-seedhead-c-v2');
    const ox = cell * 2;
    const oy = cell;
    const count = 16;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 26 + f * 76 + (rng() - 0.5) * 6;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const h = 44 + (1 - Math.abs(spread) * 0.4) * 30 + (rng() - 0.5) * 14;
      const lean = spread * (24 + rng() * 18);
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.42, 6, cell - 6), clamp(by - h * 0.78, 16, cell - 16),
        clamp(bx + lean, 5, cell - 5), clamp(by - h + Math.abs(spread) * 8, 18, cell - 18),
        5.0 + rng() * 2.0,
        [124, 120, 94], [184, 194, 158], [234, 236, 198], 0.76
      );
    }
    // 3 airy meadow grass seed heads nodding lightly above the blades
    const heads = [
      { bx: 50, cx: 44, cy: 28, tx: 34, ty: 10 },
      { bx: 64, cx: 70, cy: 20, tx: 86, ty: 12 },
      { bx: 78, cx: 88, cy: 36, tx: 104, ty: 28 },
    ];
    for (const hd of heads) {
      drawSeedPlume(
        ox, oy,
        hd.bx, cell - 1,
        hd.cx, hd.cy,
        hd.tx, hd.ty,
        rng,
        0.66,
        8,
        7.5,
        1.7,
        [146, 146, 114],
        [208, 200, 154],
        [244, 234, 184]
      );
    }
  }

  // (3,1) Tundra Moss-Cushion Sedge A (compact mossy cushion + short splayed hardy sedge)
  {
    const rng = createRng('tundra-sedge-a-v2');
    const ox = cell * 3;
    const oy = cell;
    for (let m = 0; m < 11; m++) {
      const mx = ox + 26 + rng() * 76;
      const my = oy + cell - 8 - rng() * 14;
      const rx = 10 + rng() * 11;
      const ry = 6 + rng() * 7;
      const v = Math.round((0.52 + rng() * 0.16) * 255);
      ctx.fillStyle = `rgb(${v},${Math.round(v * 0.96)},${Math.round(v * 0.84)})`;
      ctx.beginPath();
      ctx.ellipse(mx, my, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();
    }
    const count = 20;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 22 + f * 84 + (rng() - 0.5) * 5;
      const by = cell - 2;
      const spread = (f - 0.5) * 2.0;
      const h = 34 + (1 - Math.abs(spread) * 0.35) * 34 + (rng() - 0.5) * 14;
      const lean = spread * (28 + rng() * 20) + (rng() - 0.5) * 10;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.48, 6, cell - 6), clamp(by - h * 0.66, 22, cell - 16),
        clamp(bx + lean, 5, cell - 5), clamp(by - h, 24, cell - 18),
        4.8 + rng() * 2.2,
        [124, 114, 92], [176, 178, 148], [224, 212, 172], 0.78
      );
    }
  }

  // --- ROW 2: TUNDRA B + STEPPE (3 VARIANTS) ---

  // (0,2) Tundra Wind-Cropped Lichen Sedge B
  {
    const rng = createRng('tundra-sedge-b-v2');
    const ox = 0;
    const oy = cell * 2;
    const count = 18;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 24 + f * 78 + (rng() - 0.5) * 5;
      const by = cell - 1;
      const spread = (f - 0.45) * 2.0;
      const h = 32 + rng() * 36;
      const lean = spread * 24 + 14 + rng() * 14;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.4, 6, cell - 6), clamp(by - h * 0.72, 22, cell - 16),
        clamp(bx + lean, 5, cell - 5), clamp(by - h, 24, cell - 18),
        4.4 + rng() * 2.0,
        [122, 108, 86], [178, 166, 134], [228, 206, 164], 0.76
      );
    }
  }

  // (1,2) Steppe Spiky Bunchgrass A
  {
    const rng = createRng('steppe-bunch-a-v2');
    const ox = cell;
    const oy = cell * 2;
    const count = 23;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 28 + f * 72 + (rng() - 0.5) * 4;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const isAwn = i % 4 === 1;
      const h = (isAwn ? 82 : 52) + (1 - Math.abs(spread) * 0.35) * 26 + (rng() - 0.5) * 14;
      const lean = spread * (34 + rng() * 18) + (rng() - 0.5) * 8;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.52, 5, cell - 5), clamp(by - h * 0.62, 10, cell - 16),
        clamp(bx + lean, 5, cell - 5), clamp(by - h, 8, cell - 20),
        isAwn ? 3.2 + rng() * 1.2 : 4.8 + rng() * 2.0,
        [132, 110, 76], [192, 178, 126], [244, 228, 170], 0.80
      );
    }
  }

  // (2,2) Steppe Arching Feather-Grass B (sweeping dry bunch + airy awns)
  {
    const rng = createRng('steppe-feather-b-v2');
    const ox = cell * 2;
    const oy = cell * 2;
    const count = 17;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 30 + f * 66 + (rng() - 0.5) * 5;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const h = 48 + (1 - Math.abs(spread) * 0.35) * 32 + (rng() - 0.5) * 12;
      const lean = spread * (30 + rng() * 18) + 8;
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.42, 5, cell - 5), clamp(by - h * 0.82, 12, cell - 16),
        clamp(bx + lean, 5, cell - 5), clamp(by - h + Math.abs(spread) * 10, 14, cell - 18),
        4.2 + rng() * 1.6,
        [128, 106, 74], [194, 178, 126], [244, 228, 172], 0.78
      );
    }
    drawSeedPlume(ox, oy, 54, cell - 1, 62, 22, 92, 14, rng, 0.62, 9, 8.0, 1.8, [148, 130, 86], [218, 198, 138], [248, 236, 184]);
    drawSeedPlume(ox, oy, 70, cell - 1, 82, 30, 112, 32, rng, 0.62, 8, 7.5, 1.7, [148, 130, 86], [218, 198, 138], [248, 236, 184]);
  }

  // (3,2) Steppe Sparse Dry Tussock C
  {
    const rng = createRng('steppe-sparse-c-v2');
    const ox = cell * 3;
    const oy = cell * 2;
    const count = 13;
    for (let i = 0; i < count; i++) {
      const f = i / (count - 1);
      const bx = 36 + f * 56 + (rng() - 0.5) * 5;
      const by = cell - 1;
      const spread = (f - 0.5) * 2.0;
      const h = 38 + rng() * 34;
      const lean = spread * (28 + rng() * 16);
      drawColoredBlade(
        ox, oy, bx, by,
        clamp(bx + lean * 0.45, 6, cell - 6), clamp(by - h * 0.72, 18, cell - 16),
        clamp(bx + lean, 6, cell - 6), clamp(by - h, 18, cell - 18),
        4.0 + rng() * 1.6,
        [130, 108, 76], [190, 174, 124], [240, 222, 168], 0.80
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
    dispose: () => {
      for (const t of all) t.dispose();
    },
  };
}
