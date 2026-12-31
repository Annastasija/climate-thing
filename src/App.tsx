import React, { useCallback, useEffect, useRef, useState } from 'react';
import { WeatherAudio } from './render/WeatherAudio';
import { CalendarState, ClimateSim } from './sim/climateSim';
import { SculptTool, TerrainEditStore } from './sim/terrainEdits';
import { findScenicSpawn, generateWorld } from './sim/worldGen';
import { WorldSample } from './sim/worldQuery';
import { ClimateRadar } from './ui/ClimateRadar';
import { GroundExplorer } from './ui/GroundExplorer';
import { LabHud } from './ui/LabHud';
import { AppMode, MapLayer, PerfStats, TerraformTool, TimeSpeed } from './ui/types';

function createSimulationBundle(seed: string) {
  const world = generateWorld(seed);
  const sim = new ClimateSim(world);
  sim.fastForwardOneYear();
  const edits = new TerrainEditStore();
  return { sim, edits };
}

export function App() {
  const initialSeed = 'EPOCH-42';
  const bundleRef = useRef<{ sim: ClimateSim; edits: TerrainEditStore } | null>(null);
  if (!bundleRef.current) {
    bundleRef.current = createSimulationBundle(initialSeed);
  }

  const audioRef = useRef<WeatherAudio | null>(null);
  if (!audioRef.current) {
    audioRef.current = new WeatherAudio();
  }

  const [worldVersion, setWorldVersion] = useState(1);
  const [seedInput, setSeedInput] = useState(initialSeed);
  const [mode, setMode] = useState<AppMode>('radar');
  const [layer, setLayer] = useState<MapLayer>('natural');
  const [terraformTool, setTerraformTool] = useState<TerraformTool>('inspect');
  const [timeSpeed, setTimeSpeed] = useState<TimeSpeed>('realtime');
  const [sculptTool, setSculptTool] = useState<SculptTool>('explore');
  const [flyMode, setFlyMode] = useState(false);
  const [pointerLocked, setPointerLocked] = useState(false);
  const [audioEnabled, setAudioEnabled] = useState(false);
  const [showPerf, setShowPerf] = useState(false);
  const [perfStats, setPerfStats] = useState<PerfStats>({ fps: 0, drawCalls: 0, triangles: 0 });
  const [playerPin, setPlayerPin] = useState<{ x: number; z: number } | null>(null);
  const [spawnCoords, setSpawnCoords] = useState<{ x: number; z: number }>({ x: 5200, z: 8192 });
  const [probe, setProbe] = useState<WorldSample | null>(null);
  const [calendar, setCalendar] = useState<CalendarState>(() => bundleRef.current!.sim.getCalendar());

  useEffect(() => {
    document.body.dataset.state = mode;
  }, [mode]);

  useEffect(() => {
    return () => {
      audioRef.current?.dispose();
    };
  }, []);

  // Global hotkeys (1-4 sculpt tools, F fly toggle in ground mode, M audio toggle, P perf toggle)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA')) return;

      if (mode === 'ground') {
        if (e.key === '1') setSculptTool('explore');
        else if (e.key === '2') setSculptTool('dig');
        else if (e.key === '3') setSculptTool('flatten');
        else if (e.key === '4') setSculptTool('raise');
        else if (e.code === 'KeyF') setFlyMode((v) => !v);
      }

      if (e.code === 'KeyM') {
        setAudioEnabled((prev) => {
          const next = !prev;
          audioRef.current?.setEnabled(next);
          return next;
        });
      } else if (e.code === 'KeyP') {
        setShowPerf((v) => !v);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [mode]);

  const handleCalendarTick = useCallback(() => {
    if (bundleRef.current) {
      setCalendar(bundleRef.current.sim.getCalendar());
    }
  }, []);

  const handleAudioSample = useCallback((windSpeedMs: number, precipRate: number, isSnowing: boolean) => {
    audioRef.current?.update(windSpeedMs, precipRate, isSnowing);
  }, []);

  const handleToggleAudio = useCallback(() => {
    setAudioEnabled((prev) => {
      const next = !prev;
      audioRef.current?.setEnabled(next);
      return next;
    });
  }, []);

  const handleTogglePerf = useCallback(() => {
    setShowPerf((v) => !v);
  }, []);

  const handleNewContinent = useCallback(
    (e: React.FormEvent) => {
      e.preventDefault();
      const trimmed = seedInput.trim();
      const nextSeed =
        trimmed && trimmed !== bundleRef.current?.sim.world.seed
          ? trimmed
          : `EPOCH-${Math.floor(100 + Math.random() * 899)}`;
      setSeedInput(nextSeed);
      bundleRef.current = createSimulationBundle(nextSeed);
      setPlayerPin(null);
      setCalendar(bundleRef.current.sim.getCalendar());
      setMode('radar');
      setWorldVersion((v) => v + 1);
    },
    [seedInput]
  );

  const handleDropToGround = useCallback((worldX: number, worldZ: number) => {
    setSpawnCoords({ x: worldX, z: worldZ });
    setPlayerPin({ x: worldX, z: worldZ });
    setSculptTool('explore');
    setMode('ground');
  }, []);

  const handleQuickExplore = useCallback(() => {
    if (!bundleRef.current) return;
    const spot = playerPin ?? findScenicSpawn(bundleRef.current.sim.world);
    handleDropToGround(spot.x, spot.z);
  }, [playerPin, handleDropToGround]);

  const handleReturnToRadar = useCallback(() => {
    if (document.pointerLockElement) {
      document.exitPointerLock?.();
    }
    setPointerLocked(false);
    setMode('radar');
  }, []);

  const handlePositionChange = useCallback((x: number, z: number) => {
    setPlayerPin({ x, z });
  }, []);

  const { sim, edits } = bundleRef.current;

  return (
    <main className="relative w-screen h-screen overflow-hidden bg-[#0b0f14]">
      {mode === 'radar' ? (
        <ClimateRadar
          sim={sim}
          edits={edits}
          worldVersion={worldVersion}
          layer={layer}
          terraformTool={terraformTool}
          timeSpeed={timeSpeed}
          playerPin={playerPin}
          onProbeUpdate={setProbe}
          onCalendarTick={handleCalendarTick}
          onDropToGround={handleDropToGround}
          onAudioSample={handleAudioSample}
          onPerfUpdate={setPerfStats}
        />
      ) : (
        <GroundExplorer
          sim={sim}
          edits={edits}
          spawnX={spawnCoords.x}
          spawnZ={spawnCoords.z}
          tool={sculptTool}
          flyMode={flyMode}
          timeSpeed={timeSpeed}
          onProbeUpdate={setProbe}
          onCalendarTick={handleCalendarTick}
          onPositionChange={handlePositionChange}
          onAudioSample={handleAudioSample}
          onPerfUpdate={setPerfStats}
          onPointerLockChange={setPointerLocked}
        />
      )}

      <LabHud
        mode={mode}
        calendar={calendar}
        timeSpeed={timeSpeed}
        seedInput={seedInput}
        audioEnabled={audioEnabled}
        showPerf={showPerf}
        perfStats={perfStats}
        layer={layer}
        terraformTool={terraformTool}
        sculptTool={sculptTool}
        flyMode={flyMode}
        pointerLocked={pointerLocked}
        probe={probe}
        onTimeSpeedChange={setTimeSpeed}
        onSeedInputChange={setSeedInput}
        onNewContinent={handleNewContinent}
        onToggleAudio={handleToggleAudio}
        onTogglePerf={handleTogglePerf}
        onLayerChange={setLayer}
        onTerraformToolChange={setTerraformTool}
        onSculptToolChange={setSculptTool}
        onToggleFlyMode={() => setFlyMode((v) => !v)}
        onReturnToRadar={handleReturnToRadar}
        onQuickExplore={handleQuickExplore}
      />
    </main>
  );
}

export default App;
