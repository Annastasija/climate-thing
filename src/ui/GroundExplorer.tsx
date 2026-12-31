import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { ChunkedTerrain } from '../render/ChunkedTerrain';
import { GroundWeather } from '../render/GroundWeather';
import { createProceduralTextures } from '../render/ProceduralTextures';
import { ClimateSim } from '../sim/climateSim';
import { clamp } from '../sim/noise';
import { SculptTool, TerrainEditStore } from '../sim/terrainEdits';
import { WORLD_SIZE } from '../sim/worldGen';
import {
  WorldSample,
  sampleNaturalHeight,
  sampleTerrainHeight,
  sampleWorldState,
} from '../sim/worldQuery';
import { PerfStats, TIME_SPEEDS, TimeSpeed } from './types';

interface GroundExplorerProps {
  sim: ClimateSim;
  edits: TerrainEditStore;
  spawnX: number;
  spawnZ: number;
  tool: SculptTool;
  flyMode: boolean;
  timeSpeed: TimeSpeed;
  onProbeUpdate: (sample: WorldSample | null) => void;
  onCalendarTick: () => void;
  onPositionChange: (x: number, z: number) => void;
  onAudioSample: (windSpeedMs: number, precipRate: number, isSnowing: boolean) => void;
  onPerfUpdate: (stats: PerfStats) => void;
  onPointerLockChange: (locked: boolean) => void;
}

const EYE_HEIGHT = 1.85;
const PLAYER_RADIUS = 0.55;
const BRUSH_RADIUS = 5.2;

export const GroundExplorer: React.FC<GroundExplorerProps> = ({
  sim,
  edits,
  spawnX,
  spawnZ,
  tool,
  flyMode,
  timeSpeed,
  onProbeUpdate,
  onCalendarTick,
  onPositionChange,
  onAudioSample,
  onPerfUpdate,
  onPointerLockChange,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [pointerLocked, setPointerLocked] = useState(false);

  const propsRef = useRef({
    sim,
    edits,
    tool,
    flyMode,
    timeSpeed,
    onProbeUpdate,
    onCalendarTick,
    onPositionChange,
    onAudioSample,
    onPerfUpdate,
    onPointerLockChange,
  });
  propsRef.current = {
    sim,
    edits,
    tool,
    flyMode,
    timeSpeed,
    onProbeUpdate,
    onCalendarTick,
    onPositionChange,
    onAudioSample,
    onPerfUpdate,
    onPointerLockChange,
  };

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    // Probe renderer to pace software WebGL cleanly without changing visual lighting
    const probeCanvas = document.createElement('canvas');
    const probeGl = probeCanvas.getContext('webgl2') || probeCanvas.getContext('webgl');
    let isSoftwareGl = false;
    if (probeGl) {
      const ext = probeGl.getExtension('WEBGL_debug_renderer_info');
      const rStr = ext
        ? String(probeGl.getParameter(ext.UNMASKED_RENDERER_WEBGL))
        : String(probeGl.getParameter(probeGl.RENDERER));
      isSoftwareGl = /SwiftShader|llvmpipe|softpipe|Software|Basic Render|Subzero|Mesa/i.test(rStr);
      probeGl.getExtension('WEBGL_lose_context')?.loseContext();
    }

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.04;
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#6f8da6');

    const camera = new THREE.PerspectiveCamera(
      62,
      window.innerWidth / Math.max(1, window.innerHeight),
      0.35,
      6500
    );

    const maxAniso = isSoftwareGl ? 1 : Math.min(8, renderer.capabilities.getMaxAnisotropy());
    const textures = createProceduralTextures(maxAniso);
    const terrain = new ChunkedTerrain(sim, edits, textures, isSoftwareGl);
    scene.add(terrain.group);

    // Outdoor natural lighting via sunLight + HemisphereLight + ACESFilmicToneMapping (no RoomEnvironment)
    const weather = new GroundWeather(scene, textures, isSoftwareGl);

    // Spawn player on ground facing downhill/scenic direction
    const startX = clamp(spawnX, 128, WORLD_SIZE - 128);
    const startZ = clamp(spawnZ, 128, WORLD_SIZE - 128);
    const startGroundY = sampleTerrainHeight(sim.world, edits, startX, startZ);

    const player = {
      x: startX,
      y: Math.max(startGroundY, 0.5) + EYE_HEIGHT,
      z: startZ,
      vy: 0,
      yaw: 0.65,
      pitch: -0.14,
      grounded: true,
    };

    camera.position.set(player.x, player.y, player.z);
    terrain.updateStreaming(player.x, player.z);

    // Push player clear if spawn lands inside a boulder outcrop
    const spawnCol = terrain.resolveBoulderCollision(player.x, player.y - EYE_HEIGHT, player.z, PLAYER_RADIUS);
    if (spawnCol.collided) {
      player.x = spawnCol.x;
      player.z = spawnCol.z;
      player.y = Math.max(sampleTerrainHeight(sim.world, edits, player.x, player.z), 0.5) + EYE_HEIGHT;
      camera.position.set(player.x, player.y, player.z);
    }

    // Emit initial local ground probe immediately on mount
    propsRef.current.onProbeUpdate(sampleWorldState(sim, edits, player.x, player.z));
    propsRef.current.onPositionChange(player.x, player.z);

    // Input state
    const keys = new Set<string>();
    const pointer = {
      ndcX: 0,
      ndcY: 0,
      looking: false,
      sculpting: false,
      lastX: 0,
      lastY: 0,
      flattenTargetY: startGroundY,
    };

    const raycaster = new THREE.Raycaster();
    raycaster.layers.set(1);
    const pointerVec = new THREE.Vector2();
    const euler = new THREE.Euler(0, 0, 0, 'YXZ');
    const forward = new THREE.Vector3();
    const right = new THREE.Vector3();

    const clearInputs = () => {
      keys.clear();
      pointer.looking = false;
      pointer.sculpting = false;
    };

    const requestLockSafe = () => {
      if (document.pointerLockElement === renderer.domElement) return;
      try {
        const res = renderer.domElement.requestPointerLock?.() as unknown as Promise<void> | undefined;
        if (res && typeof res.catch === 'function') {
          res.catch(() => {
            // Silently ignore browser pointer-lock cooldown or rejection
          });
        }
      } catch {
        // Silently ignore synchronous rejection
      }
    };

    const togglePointerLock = () => {
      if (document.pointerLockElement === renderer.domElement) {
        document.exitPointerLock?.();
      } else {
        requestLockSafe();
      }
    };

    const onPointerLockChangeDom = () => {
      const locked = document.pointerLockElement === renderer.domElement;
      setPointerLocked(locked);
      propsRef.current.onPointerLockChange(locked);
      if (!locked) {
        pointer.looking = false;
        pointer.sculpting = false;
      }
    };

    const onPointerLockErrorDom = () => {
      // Never jam camera or sculpt state if browser rejects pointer lock during cooldown
      setPointerLocked(false);
      propsRef.current.onPointerLockChange(false);
      pointer.looking = false;
      pointer.sculpting = false;
    };

    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) return;
      if (e.code === 'KeyL' && !e.repeat) {
        togglePointerLock();
        return;
      }
      keys.add(e.code);
    };
    const onKeyUp = (e: KeyboardEvent) => {
      keys.delete(e.code);
    };

    const onWindowBlur = () => clearInputs();
    const onVisibilityChange = () => {
      if (document.hidden) clearInputs();
    };

    const raycastTerrain = (): THREE.Vector3 | null => {
      if (document.pointerLockElement === renderer.domElement) {
        pointerVec.set(0, 0);
      } else {
        pointerVec.set(pointer.ndcX, pointer.ndcY);
      }
      raycaster.setFromCamera(pointerVec, camera);
      const hits = raycaster.intersectObjects(terrain.terrainMeshes, false);
      if (hits.length > 0 && hits[0].distance <= 95) {
        return hits[0].point;
      }
      return null;
    };

    const applySculptAt = (point: THREE.Vector3, strength: number) => {
      const { sim: s, edits: ed, tool: activeTool } = propsRef.current;
      if (activeTool === 'explore') return;
      const dirty = ed.applyBrush(
        activeTool,
        point.x,
        point.z,
        BRUSH_RADIUS,
        strength,
        pointer.flattenTargetY,
        (wx, wz) => sampleNaturalHeight(s.world, wx, wz)
      );
      if (dirty.size > 0) {
        s.flora.scarTurfAt(point.x, point.z, BRUSH_RADIUS * 2.4, 0.35);
        terrain.refreshDirtyChunks(dirty);
        terrain.spawnSculptDust(point.x, point.y, point.z, activeTool);
      }
    };

    const onPointerDown = (e: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.ndcX = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.ndcY = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      pointer.lastX = e.clientX;
      pointer.lastY = e.clientY;

      const activeTool = propsRef.current.tool;
      const isLocked = document.pointerLockElement === renderer.domElement;

      // Right-click drag ALWAYS rotates the camera smoothly in any tool mode
      if (e.button === 2) {
        pointer.looking = true;
        return;
      }

      if (e.button === 0 && activeTool === 'explore' && !isLocked) {
        // Single-click in Explore mode requests Pointer Lock; also enables drag-look if lock is in cooldown
        pointer.looking = true;
        requestLockSafe();
      } else if (e.button === 0 && activeTool !== 'explore') {
        pointer.sculpting = true;
        const hit = raycastTerrain();
        if (hit) {
          pointer.flattenTargetY = hit.y;
          applySculptAt(hit, activeTool === 'flatten' ? 0.55 : 0.72);
        }
      }
    };

    const onPointerMove = (e: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.ndcX = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.ndcY = -((e.clientY - rect.top) / rect.height) * 2 + 1;

      if (document.pointerLockElement === renderer.domElement) {
        player.yaw -= e.movementX * 0.0024;
        player.pitch = clamp(player.pitch - e.movementY * 0.0024, -1.42, 1.38);
      } else if (pointer.looking) {
        const dx = e.clientX - pointer.lastX;
        const dy = e.clientY - pointer.lastY;
        player.yaw -= dx * 0.0045;
        player.pitch = clamp(player.pitch - dy * 0.0045, -1.42, 1.38);
      }
      pointer.lastX = e.clientX;
      pointer.lastY = e.clientY;
    };

    const onPointerUp = () => {
      pointer.looking = false;
      pointer.sculpting = false;
    };

    const onContextMenu = (e: MouseEvent) => e.preventDefault();

    const onResize = () => {
      camera.aspect = window.innerWidth / Math.max(1, window.innerHeight);
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    };

    let contextLost = false;
    const onContextLost = (e: Event) => {
      e.preventDefault();
      contextLost = true;
    };
    const onContextRestored = () => {
      contextLost = false;
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onWindowBlur);
    window.addEventListener('resize', onResize);
    document.addEventListener('visibilitychange', onVisibilityChange);
    document.addEventListener('pointerlockchange', onPointerLockChangeDom);
    document.addEventListener('pointerlockerror', onPointerLockErrorDom);
    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    renderer.domElement.addEventListener('contextmenu', onContextMenu);
    renderer.domElement.addEventListener('webglcontextlost', onContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', onContextRestored);

    let disposed = false;
    let rafId = 0;
    let timerId = 0;
    let lastTime = performance.now();
    let simAccum = 0;
    let climateSliceAccum = 0;
    let scarFlushAccum = 0;
    const scarDirtyChunks = new Set<string>();
    let probeAccum = 0;
    let calAccum = 0;
    let sculptAccum = 0;
    let perfFrames = 0;
    let perfAccum = 0;

    const afterDraw = (cb: () => void) => {
      if (!isSoftwareGl) {
        rafId = requestAnimationFrame(cb);
        return;
      }
      const gl = renderer.getContext() as WebGL2RenderingContext;
      const sync = gl.fenceSync ? gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0) : null;
      if (sync) {
        gl.flush();
        const startedAt = performance.now();
        const poll = () => {
          if (disposed) {
            gl.deleteSync(sync);
            return;
          }
          const status = gl.clientWaitSync(sync, 0, 0);
          if (
            status === gl.ALREADY_SIGNALED ||
            status === gl.CONDITION_SATISFIED ||
            status === gl.WAIT_FAILED ||
            performance.now() - startedAt > 900
          ) {
            gl.deleteSync(sync);
            timerId = window.setTimeout(() => {
              if (!disposed) rafId = requestAnimationFrame(cb);
            }, 110);
          } else {
            timerId = window.setTimeout(poll, 24);
          }
        };
        timerId = window.setTimeout(poll, 24);
      } else {
        timerId = window.setTimeout(() => {
          if (!disposed) rafId = requestAnimationFrame(cb);
        }, 110);
      }
    };

    const tick = () => {
      if (disposed) return;
      const now = performance.now();
      const rawDt = Math.max(0.001, (now - lastTime) / 1000);
      const dt = Math.min(rawDt, 0.08);
      lastTime = now;

      const {
        sim: s,
        edits: ed,
        tool: activeTool,
        flyMode: isFly,
        timeSpeed: speedId,
        onProbeUpdate: emitProbe,
        onCalendarTick: emitCal,
        onPositionChange: emitPos,
        onAudioSample: emitAudio,
        onPerfUpdate: emitPerf,
      } = propsRef.current;

      // 1. Camera & player locomotion
      euler.set(player.pitch, player.yaw, 0, 'YXZ');
      camera.quaternion.setFromEuler(euler);

      forward.set(-Math.sin(player.yaw), 0, -Math.cos(player.yaw));
      right.set(Math.cos(player.yaw), 0, -Math.sin(player.yaw));

      let moveF = 0;
      let moveR = 0;
      if (keys.has('KeyW') || keys.has('ArrowUp')) moveF += 1;
      if (keys.has('KeyS') || keys.has('ArrowDown')) moveF -= 1;
      if (keys.has('KeyD') || keys.has('ArrowRight')) moveR += 1;
      if (keys.has('KeyA') || keys.has('ArrowLeft')) moveR -= 1;

      const moveLen = Math.hypot(moveF, moveR);
      if (moveLen > 0.01) {
        moveF /= moveLen;
        moveR /= moveLen;
      }

      const sprint = keys.has('ShiftLeft') || keys.has('ShiftRight');
      const speed = isFly ? (sprint ? 56 : 24) : sprint ? 14.5 : 7.8;

      let nextX = clamp(player.x + (forward.x * moveF + right.x * moveR) * speed * dt, 64, WORLD_SIZE - 64);
      let nextZ = clamp(player.z + (forward.z * moveF + right.z * moveR) * speed * dt, 64, WORLD_SIZE - 64);

      if (!isFly) {
        const col = terrain.resolveBoulderCollision(nextX, player.y - EYE_HEIGHT, nextZ, PLAYER_RADIUS);
        nextX = clamp(col.x, 64, WORLD_SIZE - 64);
        nextZ = clamp(col.z, 64, WORLD_SIZE - 64);
      }

      player.x = nextX;
      player.z = nextZ;

      const groundY = sampleTerrainHeight(s.world, ed, player.x, player.z);
      const minSurface = Math.max(groundY, -0.35);

      if (isFly) {
        let moveU = 0;
        if (keys.has('Space') || keys.has('KeyE')) moveU += 1;
        // Fly Down bound to Q/C (never Ctrl, avoiding browser Ctrl+W tab-close trap)
        if (keys.has('KeyQ') || keys.has('KeyC')) moveU -= 1;
        player.y = Math.max(minSurface + EYE_HEIGHT, player.y + moveU * speed * 0.75 * dt);
        player.vy = 0;
      } else {
        if (keys.has('Space') && player.grounded) {
          player.vy = 8.4;
          player.grounded = false;
        }
        player.vy -= 22.0 * dt;
        player.y += player.vy * dt;
        if (player.y <= minSurface + EYE_HEIGHT) {
          player.y = minSurface + EYE_HEIGHT;
          player.vy = 0;
          player.grounded = true;
        }
      }

      camera.position.set(player.x, player.y, player.z);

      // 2. Step live climate simulation & dynamic scar regrowth
      const speedCfg = TIME_SPEEDS.find((t) => t.id === speedId) ?? TIME_SPEEDS[1];
      if (speedCfg.hoursPerSec > 0) {
        simAccum += dt;
        if (simAccum >= 0.25) {
          const steppedHours = speedCfg.hoursPerSec * simAccum;
          s.stepHours(steppedHours);
          if (ed.activeScarCount > 0 || ed.activeCutCount > 0) {
            const healedChunks = ed.stepScarHealing(steppedHours, s, (wx, wz) =>
              sampleNaturalHeight(s.world, wx, wz)
            );
            for (const key of healedChunks) {
              scarDirtyChunks.add(key);
            }
          }
          simAccum = 0;
        }
      }

      // 3. Stream chunks, refresh snow/moisture colors, flush healing scars, and animate sculpt dust
      terrain.updateStreaming(player.x, player.z);
      terrain.updateSculptDust(dt);

      if (scarDirtyChunks.size > 0) {
        scarFlushAccum += dt;
        if (scarFlushAccum >= 0.45) {
          terrain.refreshScarHealing(scarDirtyChunks);
          scarDirtyChunks.clear();
          scarFlushAccum = 0;
        }
      }

      climateSliceAccum += dt;
      if (climateSliceAccum >= 0.35) {
        climateSliceAccum = 0;
        terrain.refreshClimateSlice(2);
      }

      // 4. Sculpt reticle & continuous brush application (layer 1 terrain only)
      if (activeTool !== 'explore') {
        const hit = raycastTerrain();
        terrain.updateReticle(
          Boolean(hit),
          activeTool,
          hit ? hit.x : 0,
          hit ? hit.z : 0,
          BRUSH_RADIUS
        );
        if (pointer.sculpting && hit) {
          sculptAccum += dt;
          if (sculptAccum >= 0.065) {
            sculptAccum = 0;
            applySculptAt(hit, activeTool === 'flatten' ? 0.35 : 0.48);
          }
        }
      } else {
        terrain.updateReticle(false, activeTool, 0, 0, BRUSH_RADIUS);
      }

      // 5. Live weather, wetness, and stylised animated water driven strictly by sampleWorldState
      const cal = s.getCalendar();
      const sample = sampleWorldState(s, ed, player.x, player.z);
      weather.update(dt, camera.position, sample, cal, (wetness) => {
        terrain.setWetness(wetness, sample.snowDepthCm);
      });

      const dayFactor = clamp((cal.sunElevationSin + 0.08) / 0.28, 0, 1);
      const storminess = clamp(
        sample.cloudCover * 0.55 + clamp(sample.windSpeedMs / 18, 0, 1) * 0.55 + clamp(sample.precipRate / 5, 0, 1) * 0.35,
        0,
        1
      );
      terrain.updateWaterScroll(
        dt,
        camera.position,
        sample.windVx,
        sample.windVz,
        weather.sunLight,
        weather.skyZenithColor,
        weather.skyHorizonColor,
        weather.sunVisibility,
        weather.goldenFactor,
        dayFactor,
        storminess
      );

      // 6. Render frame
      if (!contextLost) {
        renderer.render(scene, camera);
      }

      // 7. Throttled UI/Audio/Perf reporting
      probeAccum += dt;
      if (probeAccum >= 0.16) {
        probeAccum = 0;
        emitProbe(sample);
        emitPos(player.x, player.z);
        emitAudio(sample.windSpeedMs, sample.precipRate, sample.isSnowing);
      }

      calAccum += dt;
      if (calAccum >= 0.3) {
        calAccum = 0;
        emitCal();
      }

      perfFrames++;
      perfAccum += rawDt;
      if (perfAccum >= 0.35) {
        emitPerf({
          fps: Math.round(perfFrames / perfAccum),
          drawCalls: renderer.info.render.calls,
          triangles: renderer.info.render.triangles,
        });
        perfFrames = 0;
        perfAccum = 0;
      }

      afterDraw(tick);
    };

    rafId = requestAnimationFrame(tick);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      clearTimeout(timerId);
      if (document.pointerLockElement === renderer.domElement) {
        document.exitPointerLock?.();
      }
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onWindowBlur);
      window.removeEventListener('resize', onResize);
      document.removeEventListener('visibilitychange', onVisibilityChange);
      document.removeEventListener('pointerlockchange', onPointerLockChangeDom);
      document.removeEventListener('pointerlockerror', onPointerLockErrorDom);
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('contextmenu', onContextMenu);
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);
      propsRef.current.onPointerLockChange(false);

      terrain.dispose();
      weather.dispose();
      textures.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [sim, edits, spawnX, spawnZ]);

  return (
    <div className="relative w-full h-full">
      <div
        ref={mountRef}
        aria-label="3D Ground Explorer Viewport"
        className="w-full h-full select-none cursor-crosshair"
      />
      {pointerLocked && (
        <div
          aria-hidden="true"
          className="pointer-events-none fixed inset-0 z-20 flex items-center justify-center"
        >
          <div className="w-1.5 h-1.5 rounded-full bg-amber-200/90 ring-2 ring-slate-950/80" />
        </div>
      )}
    </div>
  );
};
