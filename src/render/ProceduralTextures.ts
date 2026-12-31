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

export function createProceduralTextures(maxAniso = 4): ProceduralTextureSet {
  // 8 Valheim painterly bare-earth terrain layers packed into a mipmapped WebGL2 DataArrayTexture
  const mossyC = paintTile('mossy', [88, 96, 64], [54, 60, 40], [118, 124, 82], [42, 46, 32], {
    pixelStep: 3,
    speckRate: 0.08,
    pebbles: 8,
  });
  const loamC = paintTile('loam', [98, 84, 66], [64, 54, 42], [128, 112, 86], [50, 42, 32], {
    pixelStep: 3,
    speckRate: 0.07,
    pebbles: 10,
  });
  const graniteC = paintTile('granite', [114, 116, 120], [74, 76, 82], [148, 150, 154], [174, 176, 180], {
    pixelStep: 3,
    speckRate: 0.09,
    pebbles: 12,
    cracks: true,
    streaks: true,
  });
  const steppeC = paintTile('steppe', [156, 134, 94], [114, 96, 66], [188, 166, 122], [100, 84, 56], {
    pixelStep: 3,
    speckRate: 0.07,
    pebbles: 10,
    cracks: true,
  });
  const snowC = paintTile('snow', [224, 232, 240], [184, 198, 214], [244, 248, 252], [202, 214, 228], {
    pixelStep: 3,
    speckRate: 0.05,
    streaks: true,
  });
  const pebbleC = buildShoreCobbleCanvas();
  const subsoilC = paintTile('subsoil', [72, 50, 34], [38, 25, 16], [104, 72, 50], [128, 96, 68], {
    pixelStep: 3,
    speckRate: 0.11,
    pebbles: 16,
    cracks: true,
  });
  const aridC = paintTile('arid', [182, 148, 102], [138, 108, 72], [214, 182, 134], [122, 94, 62], {
    pixelStep: 3,
    speckRate: 0.08,
    pebbles: 16,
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

  // NearestFilter up close for chunky Valheim pixels + LinearMipmapLinearFilter at distance to kill shimmer
  const terrainAtlas = new THREE.DataArrayTexture(atlasData, TILE, TILE, layerCanvases.length);
  terrainAtlas.format = THREE.RGBAFormat;
  terrainAtlas.type = THREE.UnsignedByteType;
  terrainAtlas.colorSpace = THREE.SRGBColorSpace;
  terrainAtlas.wrapS = THREE.RepeatWrapping;
  terrainAtlas.wrapT = THREE.RepeatWrapping;
  terrainAtlas.magFilter = THREE.NearestFilter;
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
    dispose: () => {
      for (const t of all) t.dispose();
    },
  };
}
