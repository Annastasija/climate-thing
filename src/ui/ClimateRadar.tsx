import React, { useEffect, useRef } from 'react';
import { BIOMES, BiomeId } from '../sim/biomes';
import { ClimateSim } from '../sim/climateSim';
import { CattailStage, PlantainStage } from '../sim/floraSim';
import { clamp, lerp } from '../sim/noise';
import { TerrainEditStore } from '../sim/terrainEdits';
import {
  CELL_SIZE,
  GRID_SIZE,
  WORLD_SIZE,
  applyMacroTerraform,
  idx,
} from '../sim/worldGen';
import { WorldSample, sampleWorldState } from '../sim/worldQuery';
import { MapLayer, PerfStats, TIME_SPEEDS, TerraformTool, TimeSpeed } from './types';

interface ClimateRadarProps {
  sim: ClimateSim;
  edits: TerrainEditStore;
  worldVersion: number;
  layer: MapLayer;
  terraformTool: TerraformTool;
  timeSpeed: TimeSpeed;
  playerPin: { x: number; z: number } | null;
  onProbeUpdate: (sample: WorldSample | null) => void;
  onCalendarTick: () => void;
  onDropToGround: (worldX: number, worldZ: number) => void;
  onAudioSample: (windSpeedMs: number, precipRate: number, isSnowing: boolean) => void;
  onPerfUpdate: (stats: PerfStats) => void;
}

interface WindParticle {
  x: number;
  z: number;
  age: number;
  life: number;
  speed: number;
}

const PARTICLE_COUNT = 640;

function detectSoftwareRenderer(): boolean {
  try {
    const probe = document.createElement('canvas');
    const gl = probe.getContext('webgl2') || probe.getContext('webgl');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const rendererStr = ext
      ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL))
      : String(gl.getParameter(gl.RENDERER));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render|Subzero|Mesa/i.test(rendererStr);
  } catch {
    return false;
  }
}

function colorRamp(
  t: number,
  stops: [number, number, number, number][]
): [number, number, number] {
  const c = clamp(t, 0, 1);
  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (c <= b[0]) {
      const f = (c - a[0]) / Math.max(0.0001, b[0] - a[0]);
      return [lerp(a[1], b[1], f), lerp(a[2], b[2], f), lerp(a[3], b[3], f)];
    }
  }
  const last = stops[stops.length - 1];
  return [last[1], last[2], last[3]];
}

const TEMP_STOPS: [number, number, number, number][] = [
  [0.0, 26, 56, 130],
  [0.24, 52, 126, 196],
  [0.44, 114, 196, 190],
  [0.62, 214, 216, 116],
  [0.8, 224, 134, 62],
  [1.0, 184, 48, 38],
];

const WIND_STOPS: [number, number, number, number][] = [
  [0.0, 18, 38, 66],
  [0.3, 38, 102, 148],
  [0.6, 74, 186, 178],
  [0.82, 232, 188, 74],
  [1.0, 232, 86, 62],
];

const HUMIDITY_STOPS: [number, number, number, number][] = [
  [0.0, 138, 110, 74],
  [0.35, 168, 162, 114],
  [0.62, 82, 152, 154],
  [0.82, 48, 128, 192],
  [1.0, 116, 202, 244],
];

const MOISTURE_STOPS: [number, number, number, number][] = [
  [0.0, 148, 112, 74],
  [0.35, 146, 144, 96],
  [0.68, 74, 126, 88],
  [1.0, 56, 152, 188],
];

export const ClimateRadar: React.FC<ClimateRadarProps> = ({
  sim,
  edits,
  worldVersion,
  layer,
  terraformTool,
  timeSpeed,
  playerPin,
  onProbeUpdate,
  onCalendarTick,
  onDropToGround,
  onAudioSample,
  onPerfUpdate,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const propsRef = useRef({
    sim,
    edits,
    layer,
    terraformTool,
    timeSpeed,
    playerPin,
    onProbeUpdate,
    onCalendarTick,
    onDropToGround,
    onAudioSample,
    onPerfUpdate,
  });
  propsRef.current = {
    sim,
    edits,
    layer,
    terraformTool,
    timeSpeed,
    playerPin,
    onProbeUpdate,
    onCalendarTick,
    onDropToGround,
    onAudioSample,
    onPerfUpdate,
  };

  const dirtyRasterRef = useRef(true);

  useEffect(() => {
    dirtyRasterRef.current = true;
  }, [worldVersion, layer]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const isSoftware = detectSoftwareRenderer();

    // Offscreen 128x128 raster buffer + 64x64 cloud deck buffer (1 drawImage instead of 2000 arcs)
    const mapCanvas = document.createElement('canvas');
    mapCanvas.width = GRID_SIZE;
    mapCanvas.height = GRID_SIZE;
    const mapCtx = mapCanvas.getContext('2d')!;
    const mapImg = mapCtx.createImageData(GRID_SIZE, GRID_SIZE);

    const CLOUD_RES = GRID_SIZE >> 1;
    const cloudCanvas = document.createElement('canvas');
    cloudCanvas.width = CLOUD_RES;
    cloudCanvas.height = CLOUD_RES;
    const cloudCtx = cloudCanvas.getContext('2d')!;
    const cloudImg = cloudCtx.createImageData(CLOUD_RES, CLOUD_RES);

    // Camera view state (zoom 0.84 ensures full 16.4 km continent + current labels stay unclipped)
    const view = {
      zoom: 0.84,
      panX: 0,
      panY: 0,
      hoverScreenX: -1,
      hoverScreenY: -1,
      hoverWorldX: WORLD_SIZE * 0.48,
      hoverWorldZ: WORLD_SIZE * 0.5,
      isDragging: false,
      dragMode: 'none' as 'none' | 'pan' | 'terraform',
      didTerraform: false,
      dragStartX: 0,
      dragStartY: 0,
      dragMoved: false,
      lastX: 0,
      lastY: 0,
    };

    // Wind streamlines
    const particles: WindParticle[] = [];
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      particles.push({
        x: Math.random() * GRID_SIZE,
        z: Math.random() * GRID_SIZE,
        age: Math.random() * 2.4,
        life: 1.4 + Math.random() * 2.2,
        speed: 0,
      });
    }

    const resize = () => {
      const dpr = isSoftware ? 1 : Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, window.innerWidth);
      const h = Math.max(1, window.innerHeight);
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();
    window.addEventListener('resize', resize);

    const getMapRect = () => {
      const w = window.innerWidth;
      const h = window.innerHeight;
      const baseSize = Math.min(w, h) * 0.94;
      const size = baseSize * view.zoom;
      const left = w * 0.5 - size * 0.5 + view.panX;
      const top = h * 0.5 - size * 0.5 + view.panY;
      return { left, top, size, w, h };
    };

    const screenToWorld = (sx: number, sy: number) => {
      const rect = getMapRect();
      const nx = (sx - rect.left) / rect.size;
      const nz = (sy - rect.top) / rect.size;
      return {
        x: nx * WORLD_SIZE,
        z: nz * WORLD_SIZE,
        inside: nx >= 0 && nx <= 1 && nz >= 0 && nz <= 1,
      };
    };

    const applyBrushAt = (sx: number, sy: number, strengthScale = 1) => {
      const { sim: s, terraformTool: tool } = propsRef.current;
      if (tool === 'inspect') return;
      const pt = screenToWorld(sx, sy);
      if (!pt.inside) return;
      const deltaM = (tool === 'raise' ? 115 : -115) * strengthScale;
      const changed = applyMacroTerraform(s.world, pt.x, pt.z, 950, deltaM, s.runoff);
      if (changed) {
        view.didTerraform = true;
        s.flora.scarTurfAt(pt.x, pt.z, 620, 0.55);
        s.stepHours(0.8);
        s.reclassifyBiomes();
        dirtyRasterRef.current = true;
      }
    };

    const onPointerDown = (e: PointerEvent) => {
      view.didTerraform = false;
      if (e.button === 1 || e.button === 2 || e.shiftKey) {
        view.isDragging = true;
        view.dragMode = 'pan';
      } else if (e.button === 0) {
        const tool = propsRef.current.terraformTool;
        view.isDragging = true;
        view.dragMode = tool === 'inspect' ? 'pan' : 'terraform';
        if (tool !== 'inspect') {
          applyBrushAt(e.clientX, e.clientY, 1.0);
        }
      }
      view.dragStartX = e.clientX;
      view.dragStartY = e.clientY;
      view.lastX = e.clientX;
      view.lastY = e.clientY;
      view.dragMoved = false;
      canvas.setPointerCapture?.(e.pointerId);
    };

    const onPointerMove = (e: PointerEvent) => {
      view.hoverScreenX = e.clientX;
      view.hoverScreenY = e.clientY;
      const pt = screenToWorld(e.clientX, e.clientY);
      if (pt.inside) {
        view.hoverWorldX = pt.x;
        view.hoverWorldZ = pt.z;
      }

      if (!view.isDragging) return;
      const dx = e.clientX - view.lastX;
      const dy = e.clientY - view.lastY;
      view.lastX = e.clientX;
      view.lastY = e.clientY;
      if (Math.hypot(e.clientX - view.dragStartX, e.clientY - view.dragStartY) > 5) {
        view.dragMoved = true;
      }

      if (view.dragMode === 'pan') {
        view.panX = clamp(view.panX + dx, -window.innerWidth * 0.65, window.innerWidth * 0.65);
        view.panY = clamp(view.panY + dy, -window.innerHeight * 0.65, window.innerHeight * 0.65);
      } else if (view.dragMode === 'terraform') {
        applyBrushAt(e.clientX, e.clientY, 0.52);
      }
    };

    const onPointerUp = (e: PointerEvent) => {
      const wasClick = view.isDragging && !view.dragMoved && e.button === 0;
      const shouldResampleClimate = view.didTerraform;
      view.isDragging = false;
      view.dragMode = 'none';
      view.didTerraform = false;
      canvas.releasePointerCapture?.(e.pointerId);

      if (shouldResampleClimate) {
        propsRef.current.sim.refreshClimateForTerraform(12);
        dirtyRasterRef.current = true;
        return;
      }

      if (wasClick && propsRef.current.terraformTool === 'inspect') {
        const pt = screenToWorld(e.clientX, e.clientY);
        if (pt.inside) {
          const sample = sampleWorldState(propsRef.current.sim, propsRef.current.edits, pt.x, pt.z);
          if (sample.elevation > 0.5) {
            propsRef.current.onDropToGround(pt.x, pt.z);
          }
        }
      }
    };

    const onPointerLeave = () => {
      view.hoverScreenX = -1;
      view.hoverScreenY = -1;
    };

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = getMapRect();
      const mx = e.clientX - (rect.left + rect.size * 0.5);
      const my = e.clientY - (rect.top + rect.size * 0.5);
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      const nextZoom = clamp(view.zoom * factor, 0.55, 4.5);
      const ratio = nextZoom / view.zoom;
      view.panX -= mx * (ratio - 1);
      view.panY -= my * (ratio - 1);
      view.zoom = nextZoom;
    };

    const onContextMenu = (e: MouseEvent) => e.preventDefault();

    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', onPointerUp);
    canvas.addEventListener('pointerleave', onPointerLeave);
    canvas.addEventListener('wheel', onWheel, { passive: false });
    canvas.addEventListener('contextmenu', onContextMenu);

    const rasterizeMap = () => {
      const { sim: s, layer: activeLayer } = propsRef.current;
      const world = s.world;
      const data = mapImg.data;
      const cal = s.getCalendar();
      const sunFactor = 0.58 + clamp(cal.sunElevationSin, 0, 1) * 0.42;

      for (let z = 0; z < GRID_SIZE; z++) {
        for (let x = 0; x < GRID_SIZE; x++) {
          const i = idx(x, z);
          const elev = world.elevation[i];
          const gx = world.gradX[i];
          const gz = world.gradZ[i];
          const snow = s.snowDepthCm[i];
          const cloud = s.cloudCover[i];
          const precip = s.precipRate[i];
          const moist = s.soilMoisture[i];
          const biomeId = s.biomes[i] as BiomeId;

          // Subtle directional NW relief shading
          const shade = clamp(1.0 + (-gx * 0.58 - gz * 0.44) * 0.82, 0.52, 1.32);

          let r = 18;
          let g = 42;
          let b = 68;

          if (activeLayer === 'natural') {
            if (elev <= 0) {
              const depth = clamp(-elev / 320, 0, 1);
              const cur = (world.seaSurfaceTempC[i] - 12.0) * 0.2;
              r = lerp(24, 9, depth) + (cur > 0 ? cur * 3.8 : 0);
              g = lerp(64, 24, depth) + (cur > 0 ? cur * 2.2 : cur * 1.4);
              b = lerp(96, 46, depth) - (cur < 0 ? cur * 4.5 : 0);
            } else {
              const bInfo = BIOMES[biomeId];
              [r, g, b] = bInfo.mapColor;

              // Height rock lift & wetness darkening
              const alpineBlend = clamp((elev - 1150) / 800, 0, 0.65);
              r = lerp(r, 126, alpineBlend);
              g = lerp(g, 124, alpineBlend);
              b = lerp(b, 126, alpineBlend);

              const wetDark = 1.0 - moist * 0.14;
              r *= shade * wetDark;
              g *= shade * wetDark;
              b *= shade * wetDark;

              // Snow cover
              if (snow > 1.5) {
                const sf = clamp((snow - 1.5) / 28, 0, 0.94);
                r = lerp(r, 232 * (0.85 + shade * 0.15), sf);
                g = lerp(g, 238 * (0.85 + shade * 0.15), sf);
                b = lerp(b, 246 * (0.85 + shade * 0.15), sf);
              }
            }
            // Bake cloud shadow directly into raster pass (avoids expensive multiply compositing)
            const cloudShadow = 1.0 - cloud * 0.22;
            const light = sunFactor * cloudShadow;
            r *= light;
            g *= light;
            b *= light;
          } else if (activeLayer === 'biomes') {
            const bInfo = BIOMES[biomeId];
            [r, g, b] = bInfo.mapColor;
            if (elev > 0) {
              const sMix = 0.72 + shade * 0.28;
              r *= sMix;
              g *= sMix;
              b *= sMix;
            }
          } else if (activeLayer === 'flora') {
            if (elev <= 0) {
              const depth = clamp(-elev / 320, 0, 1);
              r = lerp(20, 9, depth);
              g = lerp(46, 20, depth);
              b = lerp(70, 38, depth);
            } else {
              // Muted dark-earth relief base with subtle climate-adapted turf guilds underneath crisp Plantain colonies
              const rockLift = clamp((elev - 950) / 900, 0, 0.7);
              r = lerp(58, 96, rockLift);
              g = lerp(60, 98, rockLift);
              b = lerp(54, 102, rockLift);

              // Living ground-cover turf guilds (meadow sage, tundra russet-moss, coastal dune buff, dry steppe ochre)
              const mTurf = s.flora.meadowTurf[i];
              const tTurf = s.flora.tundraTurf[i];
              const dTurf = s.flora.duneTurf[i];
              const sTurf = s.flora.steppeTurf[i];
              const turfTotal = mTurf + tTurf + dTurf + sTurf;
              if (turfTotal > 0.04) {
                const vit = s.flora.turfVitality[i];
                const invT = 1.0 / turfTotal;
                // Muted earthy guild hues shifting softly with seasonal vitality
                const mr = lerp(128, 76, vit);
                const mg = lerp(114, 106, vit);
                const mb = lerp(68, 62, vit);
                const tr = lerp(108, 86, vit);
                const tg = lerp(94, 104, vit);
                const tb = lerp(70, 74, vit);
                const dr = lerp(164, 134, vit);
                const dg = lerp(150, 136, vit);
                const db = lerp(102, 92, vit);
                const sr = lerp(150, 128, vit);
                const sg = lerp(122, 118, vit);
                const sb = lerp(72, 68, vit);

                const turfR = (mTurf * mr + tTurf * tr + dTurf * dr + sTurf * sr) * invT;
                const turfG = (mTurf * mg + tTurf * tg + dTurf * dg + sTurf * sg) * invT;
                const turfB = (mTurf * mb + tTurf * tb + dTurf * db + sTurf * sb) * invT;
                const turfBlend = clamp(turfTotal * 0.72, 0, 0.68);
                r = lerp(r, turfR, turfBlend);
                g = lerp(g, turfG, turfBlend);
                b = lerp(b, turfB, turfBlend);
              }

              const pCover = s.flora.plantainCover[i];
              const pSeed = s.flora.plantainSeedbank[i];
              const pStage = s.flora.plantainStage[i] as PlantainStage;

              // Faint warm soil-seedbank glint in dormant valleys waiting for Spring
              if (pStage === PlantainStage.Dormant && pSeed > 0.14) {
                const sbT = clamp((pSeed - 0.14) * 0.45, 0, 0.28);
                r = lerp(r, 124, sbT);
                g = lerp(g, 110, sbT);
                b = lerp(b, 68, sbT);
              } else if (pCover > 0.025 && pStage !== PlantainStage.Dormant) {
                let fr = 72;
                let fg = 158;
                let fb = 76;
                if (pStage === PlantainStage.Sprout) {
                  fr = 132;
                  fg = 224;
                  fb = 96;
                } else if (pStage === PlantainStage.MatureRosette) {
                  fr = 44;
                  fg = 178;
                  fb = 74;
                } else if (pStage === PlantainStage.Flowering) {
                  fr = 154;
                  fg = 216;
                  fb = 82;
                } else if (pStage === PlantainStage.Seeding) {
                  fr = 226;
                  fg = 172;
                  fb = 64;
                } else if (pStage === PlantainStage.Senescent) {
                  fr = 202;
                  fg = 118;
                  fb = 54;
                } else if (pStage === PlantainStage.Withered) {
                  fr = 122;
                  fg = 94;
                  fb = 68;
                }
                const blend = clamp(0.38 + pCover * 0.60, 0.34, 0.96);
                r = lerp(r, fr, blend);
                g = lerp(g, fg, blend);
                b = lerp(b, fb, blend);
              }

              // Emergent Cattails / Reedmace along inland freshwater lakeshores, marshes & slow rivers
              const cCover = s.flora.cattailCover[i];
              const cStage = s.flora.cattailStage[i] as CattailStage;
              if (cCover > 0.04 && cStage !== CattailStage.Dormant) {
                let cr = 34;
                let cg = 158;
                let cb = 148;
                if (cStage === CattailStage.SpringShoots) {
                  cr = 58;
                  cg = 186;
                  cb = 148;
                } else if (cStage === CattailStage.TallBlades) {
                  cr = 26;
                  cg = 154;
                  cb = 144;
                } else if (cStage === CattailStage.PollenSpike) {
                  cr = 62;
                  cg = 174;
                  cb = 128;
                } else if (cStage === CattailStage.BrownHead) {
                  cr = 182;
                  cg = 98;
                  cb = 52;
                } else if (cStage === CattailStage.BurstingFluff) {
                  cr = 198;
                  cg = 142;
                  cb = 96;
                } else if (cStage === CattailStage.WinterReeds) {
                  cr = 186;
                  cg = 146;
                  cb = 104;
                }
                const cBlend = clamp(0.48 + cCover * 0.50, 0.45, 0.96);
                r = lerp(r, cr, cBlend);
                g = lerp(g, cg, cBlend);
                b = lerp(b, cb, cBlend);
              }

              // Winter snowpack blankets dormant ground cleanly (standing winter reeds still peek through)
              if (snow > 2.0) {
                const sf = clamp((snow - 2.0) / 30, 0, 0.88);
                const reedPeek = cStage === CattailStage.WinterReeds && cCover > 0.12 ? 0.42 : 0.0;
                const effSf = sf * (1.0 - reedPeek);
                r = lerp(r, 224, effSf);
                g = lerp(g, 236, effSf);
                b = lerp(b, 248, effSf);
              }

              const sMix = 0.74 + shade * 0.26;
              r *= sMix;
              g *= sMix;
              b *= sMix;
            }
          } else if (activeLayer === 'temperature') {
            const tNorm = clamp((s.airTempC[i] + 18) / 48, 0, 1);
            [r, g, b] = colorRamp(tNorm, TEMP_STOPS);
            const sMix = elev > 0 ? 0.76 + shade * 0.24 : 0.72;
            r *= sMix;
            g *= sMix;
            b *= sMix;
          } else if (activeLayer === 'wind') {
            const spd = Math.hypot(s.windVx[i], s.windVz[i]);
            [r, g, b] = colorRamp(clamp(spd / 22, 0, 1), WIND_STOPS);
            if (elev > 0) {
              const sMix = 0.74 + shade * 0.26;
              r *= sMix;
              g *= sMix;
              b *= sMix;
            }
          } else if (activeLayer === 'humidity') {
            const hNorm = clamp(s.relHumidity[i], 0, 1);
            [r, g, b] = colorRamp(hNorm, HUMIDITY_STOPS);
            if (precip > 0.2) {
              const pf = clamp(precip / 4.2, 0, 0.75);
              const isSnow = s.airTempC[i] <= 0.2;
              r = lerp(r, isSnow ? 236 : 92, pf);
              g = lerp(g, isSnow ? 244 : 210, pf);
              b = lerp(b, 255, pf);
            }
            if (elev > 0) {
              const sMix = 0.78 + shade * 0.22;
              r *= sMix;
              g *= sMix;
              b *= sMix;
            }
          } else {
            // Soil moisture & snowpack
            if (elev <= 0) {
              r = 14;
              g = 32;
              b = 54;
            } else {
              [r, g, b] = colorRamp(moist, MOISTURE_STOPS);
              if (snow > 2) {
                const sf = clamp(snow / 45, 0, 0.92);
                r = lerp(r, 224, sf);
                g = lerp(g, 238, sf);
                b = lerp(b, 252, sf);
              }
              const sMix = 0.76 + shade * 0.24;
              r *= sMix;
              g *= sMix;
              b *= sMix;
            }
          }

          // Subtle coastline highlight
          if (elev > 0 && elev < 26) {
            r = lerp(r, 188, 0.22);
            g = lerp(g, 198, 0.2);
            b = lerp(b, 194, 0.16);
          }

          const p = i * 4;
          data[p] = clamp(Math.round(r), 0, 255);
          data[p + 1] = clamp(Math.round(g), 0, 255);
          data[p + 2] = clamp(Math.round(b), 0, 255);
          data[p + 3] = 255;
        }
      }

      mapCtx.putImageData(mapImg, 0, 0);

      // Update 64x64 cloud deck texture alongside raster
      const cData = cloudImg.data;
      for (let cz = 0; cz < CLOUD_RES; cz++) {
        for (let cx = 0; cx < CLOUD_RES; cx++) {
          const i = idx(cx * 2, cz * 2);
          const c = s.cloudCover[i];
          const p = (cz * CLOUD_RES + cx) * 4;
          if (c < 0.28) {
            cData[p + 3] = 0;
          } else {
            const precip = s.precipRate[i];
            const storm = precip > 0.35;
            cData[p] = storm ? 190 : 240;
            cData[p + 1] = storm ? 212 : 246;
            cData[p + 2] = storm ? 232 : 252;
            cData[p + 3] = Math.round(clamp((c - 0.26) * 0.55, 0, 0.44) * 255);
          }
        }
      }
      cloudCtx.putImageData(cloudImg, 0, 0);
      dirtyRasterRef.current = false;
    };

    let rafId = 0;
    let timerId = 0;
    let disposed = false;
    let lastTime = performance.now();
    let simStepAccum = 0;
    let probeAccum = 0;
    let calAccum = 0;
    let perfFrames = 0;
    let perfAccum = 0;

    const drawOceanCurrents = (rect: { left: number; top: number; size: number }, timeSec: number) => {
      const dashOffset = -(timeSec * 14) % 24;
      ctx.save();
      ctx.lineWidth = Math.max(1.5, rect.size * 0.0024);
      ctx.setLineDash([8, 7]);
      ctx.lineDashOffset = dashOffset;

      // Western Warm Current (flows northward along western margin)
      ctx.strokeStyle = 'rgba(238, 126, 74, 0.62)';
      ctx.beginPath();
      ctx.moveTo(rect.left + rect.size * 0.06, rect.top + rect.size * 0.88);
      ctx.bezierCurveTo(
        rect.left + rect.size * 0.04,
        rect.top + rect.size * 0.62,
        rect.left + rect.size * 0.08,
        rect.top + rect.size * 0.36,
        rect.left + rect.size * 0.06,
        rect.top + rect.size * 0.14
      );
      ctx.stroke();

      // Eastern Cold Current (flows southward along eastern margin)
      ctx.strokeStyle = 'rgba(92, 178, 240, 0.62)';
      ctx.lineDashOffset = -dashOffset;
      ctx.beginPath();
      ctx.moveTo(rect.left + rect.size * 0.94, rect.top + rect.size * 0.14);
      ctx.bezierCurveTo(
        rect.left + rect.size * 0.96,
        rect.top + rect.size * 0.4,
        rect.left + rect.size * 0.92,
        rect.top + rect.size * 0.66,
        rect.left + rect.size * 0.94,
        rect.top + rect.size * 0.88
      );
      ctx.stroke();

      ctx.setLineDash([]);
      ctx.font = '600 10px "IBM Plex Mono", monospace';
      ctx.textAlign = 'center';
      ctx.fillStyle = 'rgba(248, 162, 114, 0.85)';
      ctx.fillText('WARM CURRENT ▲', rect.left + rect.size * 0.09, rect.top + rect.size * 0.93);
      ctx.fillStyle = 'rgba(132, 206, 250, 0.85)';
      ctx.fillText('COLD CURRENT ▼', rect.left + rect.size * 0.91, rect.top + rect.size * 0.93);
      ctx.restore();
    };

    const drawRivers = (rect: { left: number; top: number; size: number }) => {
      const { sim: s, layer: activeLayer } = propsRef.current;
      const world = s.world;
      const cellPx = rect.size / GRID_SIZE;
      const scale = rect.size / 760;

      // Batch rivers into 3 line-width buckets (3 stroke calls total)
      const buckets: [number, number, number, number][][] = [[], [], []];
      for (let z = 1; z < GRID_SIZE - 1; z++) {
        for (let x = 1; x < GRID_SIZE - 1; x++) {
          const i = idx(x, z);
          const flow = world.riverFlow[i];
          if (flow < 0.24 || world.elevation[i] <= 0) continue;
          const next = world.riverDownhill[i];
          if (next < 0) continue;
          const nx = next % GRID_SIZE;
          const nz = Math.floor(next / GRID_SIZE);
          const bIdx = flow < 0.5 ? 0 : flow < 1.0 ? 1 : 2;
          buckets[bIdx].push([
            rect.left + (x + 0.5) * cellPx,
            rect.top + (z + 0.5) * cellPx,
            rect.left + (nx + 0.5) * cellPx,
            rect.top + (nz + 0.5) * cellPx,
          ]);
        }
      }

      ctx.save();
      ctx.lineCap = 'round';
      ctx.strokeStyle =
        activeLayer === 'biomes' ? 'rgba(64, 152, 212, 0.78)' : 'rgba(96, 184, 232, 0.84)';
      const widths = [1.1 * scale, 1.9 * scale, 3.0 * scale];
      for (let b = 0; b < 3; b++) {
        const segs = buckets[b];
        if (segs.length === 0) continue;
        ctx.lineWidth = clamp(widths[b], 0.9, 4.0);
        ctx.beginPath();
        for (let k = 0; k < segs.length; k++) {
          const seg = segs[k];
          ctx.moveTo(seg[0], seg[1]);
          ctx.lineTo(seg[2], seg[3]);
        }
        ctx.stroke();
      }
      // Render detected natural inland lakes so players can spot & drop onto them from radar
      if (world.lakes.length > 0) {
        const pxPerM = rect.size / WORLD_SIZE;
        ctx.fillStyle =
          activeLayer === 'biomes' ? 'rgba(54, 140, 198, 0.88)' : 'rgba(68, 166, 214, 0.90)';
        ctx.strokeStyle = 'rgba(186, 226, 245, 0.45)';
        ctx.lineWidth = Math.max(0.8, 1.0 * scale);
        for (let i = 0; i < world.lakes.length; i++) {
          const lake = world.lakes[i];
          const lx = rect.left + lake.x * pxPerM;
          const lz = rect.top + lake.z * pxPerM;
          const rx = Math.max(2.6, lake.radiusX * pxPerM * 1.15);
          const rz = Math.max(2.1, lake.radiusZ * pxPerM * 1.15);
          ctx.beginPath();
          ctx.ellipse(lx, lz, rx, rz, lake.rotation, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }
      ctx.restore();
    };

    const drawClouds = (rect: { left: number; top: number; size: number }) => {
      const { layer: activeLayer } = propsRef.current;
      if (activeLayer !== 'natural' && activeLayer !== 'humidity') return;
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(cloudCanvas, rect.left, rect.top, rect.size, rect.size);
      ctx.restore();
    };

    const updateAndDrawWind = (
      rect: { left: number; top: number; size: number },
      dt: number
    ) => {
      const { sim: s, layer: activeLayer } = propsRef.current;
      const cellPx = rect.size / GRID_SIZE;
      const showVectors = activeLayer === 'wind';

      // Batch wind streaks into 3 alpha buckets (3 strokes total instead of 640)
      const buckets: [number, number, number, number][][] = [[], [], []];

      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        p.age += dt;
        const ix = clamp(Math.floor(p.x), 0, GRID_SIZE - 1);
        const iz = clamp(Math.floor(p.z), 0, GRID_SIZE - 1);
        const cell = idx(ix, iz);
        const vx = s.windVx[cell];
        const vz = s.windVz[cell];
        const spd = Math.hypot(vx, vz);
        p.speed = spd;

        const prevX = p.x;
        const prevZ = p.z;
        const step = dt * 0.42;
        p.x += vx * step;
        p.z += vz * step;

        if (
          p.age > p.life ||
          p.x < 0 ||
          p.x >= GRID_SIZE ||
          p.z < 0 ||
          p.z >= GRID_SIZE ||
          spd < 0.3
        ) {
          p.x = Math.random() * GRID_SIZE;
          p.z = Math.random() * GRID_SIZE;
          p.age = 0;
          p.life = 1.4 + Math.random() * 2.2;
          continue;
        }

        const lifeFade = Math.sin(clamp(p.age / p.life, 0, 1) * Math.PI);
        const bucketIdx = lifeFade < 0.35 ? 0 : lifeFade < 0.72 ? 1 : 2;
        const tailScale = 1.9;
        buckets[bucketIdx].push([
          rect.left + prevX * cellPx,
          rect.top + prevZ * cellPx,
          rect.left + (prevX + (p.x - prevX) * tailScale) * cellPx,
          rect.top + (prevZ + (p.z - prevZ) * tailScale) * cellPx,
        ]);
      }

      ctx.save();
      ctx.lineCap = 'round';
      ctx.lineWidth = showVectors ? 1.5 : 1.05;
      const alphas = showVectors ? [0.18, 0.38, 0.62] : [0.1, 0.22, 0.36];
      for (let b = 0; b < 3; b++) {
        const segs = buckets[b];
        if (segs.length === 0) continue;
        ctx.strokeStyle = `rgba(214, 236, 250, ${alphas[b]})`;
        ctx.beginPath();
        for (let k = 0; k < segs.length; k++) {
          const seg = segs[k];
          ctx.moveTo(seg[0], seg[1]);
          ctx.lineTo(seg[2], seg[3]);
        }
        ctx.stroke();
      }

      // Wind vector grid arrows on the Wind layer
      if (showVectors) {
        ctx.strokeStyle = 'rgba(244, 248, 255, 0.68)';
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        for (let z = 4; z < GRID_SIZE; z += 8) {
          for (let x = 4; x < GRID_SIZE; x += 8) {
            const cell = idx(x, z);
            const vx = s.windVx[cell];
            const vz = s.windVz[cell];
            const spd = Math.hypot(vx, vz);
            if (spd < 0.5) continue;
            const sx = rect.left + (x + 0.5) * cellPx;
            const sy = rect.top + (z + 0.5) * cellPx;
            const len = clamp(spd * 1.15, 5, 18) * (rect.size / 760);
            const dx = (vx / spd) * len;
            const dy = (vz / spd) * len;
            const ex = sx + dx;
            const ey = sy + dy;
            ctx.moveTo(sx, sy);
            ctx.lineTo(ex, ey);
            const hx = -dx * 0.34 - dy * 0.26;
            const hy = -dy * 0.34 + dx * 0.26;
            const hx2 = -dx * 0.34 + dy * 0.26;
            const hy2 = -dy * 0.34 - dx * 0.26;
            ctx.moveTo(ex, ey);
            ctx.lineTo(ex + hx, ey + hy);
            ctx.moveTo(ex, ey);
            ctx.lineTo(ex + hx2, ey + hy2);
          }
        }
        ctx.stroke();
      }
      ctx.restore();
    };

    const scheduleNext = () => {
      if (disposed) return;
      if (isSoftware) {
        timerId = window.setTimeout(() => {
          if (!disposed) rafId = requestAnimationFrame(tick);
        }, 110);
      } else {
        rafId = requestAnimationFrame(tick);
      }
    };

    const tick = (now: number) => {
      if (disposed) return;
      const rawDt = Math.max(0.001, (now - lastTime) / 1000);
      const dt = Math.min(rawDt, 0.1);
      lastTime = now;

      const {
        sim: s,
        edits: ed,
        timeSpeed: speedId,
        terraformTool: tool,
        playerPin: pin,
        onProbeUpdate: emitProbe,
        onCalendarTick: emitCal,
        onAudioSample: emitAudio,
        onPerfUpdate: emitPerf,
      } = propsRef.current;

      // Throttle climate stepping (~4.5Hz) so software/headless browsers never stall
      const speedCfg = TIME_SPEEDS.find((t) => t.id === speedId) ?? TIME_SPEEDS[1];
      if (speedCfg.hoursPerSec > 0) {
        simStepAccum += dt;
        if (simStepAccum >= 0.22) {
          const steppedHours = speedCfg.hoursPerSec * simStepAccum;
          s.stepHours(steppedHours);
          if (ed.activeScarCount > 0 || ed.activeCutCount > 0) {
            ed.stepScarHealing(steppedHours, s);
          }
          simStepAccum = 0;
          dirtyRasterRef.current = true;
        }
      }

      if (dirtyRasterRef.current) {
        rasterizeMap();
      }

      const rect = getMapRect();
      ctx.fillStyle = '#090e16';
      ctx.fillRect(0, 0, rect.w, rect.h);

      // Map frame & continent raster
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(mapCanvas, rect.left, rect.top, rect.size, rect.size);
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
      ctx.lineWidth = 1;
      ctx.strokeRect(rect.left, rect.top, rect.size, rect.size);
      ctx.restore();

      // Subtle lat/lon grid ticks (4km spacing)
      ctx.save();
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let k = 1; k < 4; k++) {
        const p = k / 4;
        ctx.moveTo(rect.left + rect.size * p, rect.top);
        ctx.lineTo(rect.left + rect.size * p, rect.top + rect.size);
        ctx.moveTo(rect.left, rect.top + rect.size * p);
        ctx.lineTo(rect.left + rect.size, rect.top + rect.size * p);
      }
      ctx.stroke();
      ctx.restore();

      drawRivers(rect);
      drawClouds(rect);
      drawOceanCurrents(rect, now * 0.001);
      updateAndDrawWind(rect, dt);

      // Scale bar bottom-right of map frame
      const kmWidth = (2000 / WORLD_SIZE) * rect.size;
      ctx.save();
      const sbX = rect.left + 12;
      const sbY = rect.top + rect.size - 12;
      ctx.strokeStyle = 'rgba(226, 232, 240, 0.55)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(sbX, sbY - 4);
      ctx.lineTo(sbX, sbY);
      ctx.lineTo(sbX + kmWidth, sbY);
      ctx.lineTo(sbX + kmWidth, sbY - 4);
      ctx.stroke();
      ctx.fillStyle = 'rgba(226, 232, 240, 0.72)';
      ctx.font = '500 10px "IBM Plex Mono", monospace';
      ctx.fillText('2 km · 16.4 km World', sbX + kmWidth + 6, sbY + 1);
      ctx.restore();

      // Active player position pin
      if (pin) {
        const px = rect.left + (pin.x / WORLD_SIZE) * rect.size;
        const py = rect.top + (pin.z / WORLD_SIZE) * rect.size;
        ctx.save();
        ctx.strokeStyle = '#f59e0b';
        ctx.fillStyle = '#fef3c7';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(px, py, 6, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(px, py, 2.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }

      // Terraform brush ring cursor
      if (tool !== 'inspect' && view.hoverScreenX >= 0) {
        const brushPx = (950 / WORLD_SIZE) * rect.size;
        ctx.save();
        ctx.strokeStyle = tool === 'raise' ? 'rgba(251, 191, 36, 0.85)' : 'rgba(56, 189, 248, 0.85)';
        ctx.lineWidth = 1.8;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.arc(view.hoverScreenX, view.hoverScreenY, brushPx, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      // Throttled probe & calendar & audio updates
      probeAccum += dt;
      if (probeAccum >= 0.12) {
        probeAccum = 0;
        const sample = sampleWorldState(s, ed, view.hoverWorldX, view.hoverWorldZ);
        emitProbe(sample);
        emitAudio(sample.windSpeedMs, sample.precipRate, sample.isSnowing);
      }

      calAccum += dt;
      if (calAccum >= 0.25) {
        calAccum = 0;
        emitCal();
      }

      perfFrames++;
      perfAccum += rawDt;
      if (perfAccum >= 0.35) {
        emitPerf({
          fps: Math.round(perfFrames / perfAccum),
          drawCalls: 1,
          triangles: 0,
        });
        perfFrames = 0;
        perfAccum = 0;
      }

      scheduleNext();
    };

    rafId = requestAnimationFrame(tick);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      clearTimeout(timerId);
      window.removeEventListener('resize', resize);
      canvas.removeEventListener('pointerdown', onPointerDown);
      canvas.removeEventListener('pointermove', onPointerMove);
      canvas.removeEventListener('pointerup', onPointerUp);
      canvas.removeEventListener('pointerleave', onPointerLeave);
      canvas.removeEventListener('wheel', onWheel);
      canvas.removeEventListener('contextmenu', onContextMenu);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      aria-label="Climate Radar Continent Map"
      className={`block w-full h-full select-none ${
        terraformTool === 'inspect' ? 'cursor-crosshair' : 'cursor-none'
      }`}
    />
  );
};
