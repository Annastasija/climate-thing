import React, { useState } from 'react';
import {
  Activity,
  ChevronDown,
  ChevronUp,
  Compass,
  Feather,
  Footprints,
  Hammer,
  Map as MapIcon,
  Mountain,
  Pause,
  Play,
  RefreshCw,
  Shovel,
  SlidersHorizontal,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { BIOME_LIST } from '../sim/biomes';
import { CalendarState } from '../sim/climateSim';
import { CattailStage, PlantainStage } from '../sim/floraSim';
import { SculptTool } from '../sim/terrainEdits';
import { WorldSample } from '../sim/worldQuery';
import {
  AppMode,
  MAP_LAYERS,
  MapLayer,
  PerfStats,
  TIME_SPEEDS,
  TerraformTool,
  TimeSpeed,
} from './types';

interface LabHudProps {
  mode: AppMode;
  calendar: CalendarState;
  timeSpeed: TimeSpeed;
  seedInput: string;
  audioEnabled: boolean;
  showPerf: boolean;
  perfStats: PerfStats;
  layer: MapLayer;
  terraformTool: TerraformTool;
  sculptTool: SculptTool;
  flyMode: boolean;
  pointerLocked: boolean;
  probe: WorldSample | null;
  onTimeSpeedChange: (speed: TimeSpeed) => void;
  onSeedInputChange: (seed: string) => void;
  onNewContinent: (e: React.FormEvent) => void;
  onToggleAudio: () => void;
  onTogglePerf: () => void;
  onLayerChange: (layer: MapLayer) => void;
  onTerraformToolChange: (tool: TerraformTool) => void;
  onSculptToolChange: (tool: SculptTool) => void;
  onToggleFlyMode: () => void;
  onReturnToRadar: () => void;
  onQuickExplore: () => void;
}

function formatClock(hourOfDay: number): string {
  const h = Math.floor(hourOfDay) % 24;
  const m = Math.floor((hourOfDay - Math.floor(hourOfDay)) * 60);
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}`;
}

function blurThen(action: () => void) {
  return (e: React.MouseEvent<HTMLButtonElement>) => {
    e.currentTarget.blur();
    action();
  };
}

const LayerLegend: React.FC<{ layer: MapLayer }> = ({ layer }) => {
  if (layer === 'biomes') {
    return (
      <div className="hud-surface rounded-md p-2.5 w-[158px] text-[11px] pointer-events-auto">
        <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold mb-1.5">
          Whittaker Biomes
        </div>
        <div className="grid grid-cols-1 gap-1">
          {BIOME_LIST.map((b) => (
            <div key={b.id} className="flex items-center gap-1.5">
              <span
                className="inline-block w-2.5 h-2.5 rounded-xs shrink-0 border border-white/15"
                style={{
                  backgroundColor: `rgb(${b.mapColor[0]}, ${b.mapColor[1]}, ${b.mapColor[2]})`,
                }}
              />
              <span className="truncate text-slate-200">{b.name}</span>
            </div>
          ))}
        </div>
      </div>
    );
  }

  const meta: Record<
    Exclude<MapLayer, 'biomes'>,
    { title: string; gradient: string; left: string; mid: string; right: string }
  > = {
    natural: {
      title: 'Elevation & Cover',
      gradient: 'linear-gradient(90deg, #132f4f, #4c6440, #8a7e5c, #8c8c90, #ecf2f8)',
      left: 'Sea',
      mid: 'Midland',
      right: '2.6 km',
    },
    flora: {
      title: 'Turf, Plantain & Reeds',
      gradient: 'linear-gradient(90deg, #424741, #768854, #2cb24a, #249b94, #b86838)',
      left: 'Bare',
      mid: 'Turf / Reed',
      right: 'Head',
    },
    temperature: {
      title: 'Air Temp (°C)',
      gradient: 'linear-gradient(90deg, #1a3882, #347ec4, #72c4be, #d6d874, #e0863e, #b83026)',
      left: '-18°',
      mid: '+6°',
      right: '+30°',
    },
    wind: {
      title: 'Wind Speed (m/s)',
      gradient: 'linear-gradient(90deg, #122642, #266694, #4abab2, #e8bc4a, #e8563e)',
      left: '0',
      mid: '11',
      right: '22+',
    },
    humidity: {
      title: 'Relative Humidity',
      gradient: 'linear-gradient(90deg, #8a6e4a, #a8a272, #52989a, #3080c0, #74caf4)',
      left: 'Dry',
      mid: '55%',
      right: 'Rain',
    },
    moisture: {
      title: 'Soil & Snowpack',
      gradient: 'linear-gradient(90deg, #94704a, #929060, #4a7e58, #3898bc, #e0eefc)',
      left: 'Arid',
      mid: 'Wet',
      right: 'Snow',
    },
  };

  const info = meta[layer];
  return (
    <div className="hud-surface rounded-md p-2.5 w-[158px] text-[11px] pointer-events-auto">
      <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold mb-1.5">
        {info.title}
      </div>
      <div
        className="h-2 w-full rounded-xs border border-white/15 mb-1"
        style={{ background: info.gradient }}
      />
      <div className="flex justify-between text-[10px] font-mono text-slate-300">
        <span>{info.left}</span>
        <span>{info.mid}</span>
        <span>{info.right}</span>
      </div>
    </div>
  );
};

export const LabHud: React.FC<LabHudProps> = ({
  mode,
  calendar,
  timeSpeed,
  seedInput,
  audioEnabled,
  showPerf,
  perfStats,
  layer,
  terraformTool,
  sculptTool,
  flyMode,
  pointerLocked,
  probe,
  onTimeSpeedChange,
  onSeedInputChange,
  onNewContinent,
  onToggleAudio,
  onTogglePerf,
  onLayerChange,
  onTerraformToolChange,
  onSculptToolChange,
  onToggleFlyMode,
  onReturnToRadar,
  onQuickExplore,
}) => {
  const [probeOpen, setProbeOpen] = useState(true);

  return (
    <div className="pointer-events-none fixed inset-0 z-10 flex flex-col justify-between p-3">
      {/* TOP ROW */}
      <div className="flex items-start justify-between gap-3">
        {/* Top-Left: Identity + Calendar + Time Speed */}
        <div className="hud-surface-strong pointer-events-auto rounded-md px-3 py-2 flex flex-wrap items-center gap-3">
          <div className="flex items-baseline gap-2 pr-2 border-r border-slate-700/80">
            <span className="font-display text-lg font-bold tracking-wider text-slate-100 leading-none">
              EPOCH
            </span>
            <span className="text-[10px] font-semibold tracking-widest uppercase text-amber-400/90">
              World &amp; Weather Lab
            </span>
          </div>

          <div className="font-mono text-xs text-slate-200 whitespace-nowrap">
            Y{calendar.year} · {calendar.seasonName} · Day {calendar.dayOfSeason} ·{' '}
            <span className="text-amber-300">{formatClock(calendar.hourOfDay)}</span>
          </div>

          <div className="flex items-center gap-1 border-l border-slate-700/80 pl-2">
            {TIME_SPEEDS.map((sp) => {
              const active = timeSpeed === sp.id;
              return (
                <button
                  key={sp.id}
                  type="button"
                  onClick={blurThen(() => onTimeSpeedChange(sp.id))}
                  aria-pressed={active}
                  className={`px-2 py-1 rounded text-[11px] font-medium transition-colors flex items-center gap-1 cursor-pointer ${
                    active
                      ? 'bg-amber-500/90 text-slate-950 font-semibold'
                      : 'text-slate-300 hover:bg-slate-800 hover:text-white'
                  }`}
                >
                  {sp.id === 'paused' ? <Pause className="w-3 h-3" /> : null}
                  {sp.id === 'realtime' ? <Play className="w-3 h-3" /> : null}
                  <span>{sp.label}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Top-Right: Seed, Audio, Subtle Perf Counter, Primary Mode Switch */}
        <div className="hud-surface-strong pointer-events-auto rounded-md px-2.5 py-2 flex items-center gap-2">
          <form onSubmit={onNewContinent} className="flex items-center gap-1.5">
            <input
              type="text"
              value={seedInput}
              onChange={(e) => onSeedInputChange(e.target.value)}
              aria-label="World Seed"
              className="w-24 bg-slate-950 border border-slate-700 rounded px-2 py-1 text-xs font-mono text-slate-100 focus:outline-none focus:border-amber-400"
            />
            <button
              type="submit"
              onClick={(e) => e.currentTarget.blur()}
              className="px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-100 text-xs font-medium flex items-center gap-1.5 border border-slate-700 cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>New Continent</span>
            </button>
          </form>

          <button
            type="button"
            onClick={blurThen(onToggleAudio)}
            aria-label={audioEnabled ? 'Mute Weather Audio' : 'Enable Weather Audio'}
            aria-pressed={audioEnabled}
            title="Weather Audio (M)"
            className={`p-1.5 rounded border transition-colors cursor-pointer ${
              audioEnabled
                ? 'bg-sky-500/20 border-sky-400/60 text-sky-300'
                : 'bg-slate-900 border-slate-700 text-slate-400 hover:text-slate-100'
            }`}
          >
            {audioEnabled ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
          </button>

          {/* Subtle toggleable FPS & draw-call counter */}
          <button
            type="button"
            onClick={blurThen(onTogglePerf)}
            aria-label="Toggle FPS and Draw-Call Counter"
            aria-pressed={showPerf}
            title="Performance Counter (P)"
            className={`px-2 py-1 rounded border text-[11px] font-mono flex items-center gap-1.5 transition-colors cursor-pointer ${
              showPerf
                ? 'bg-emerald-500/15 border-emerald-500/50 text-emerald-300'
                : 'bg-slate-900 border-slate-700 text-slate-400 hover:text-slate-200'
            }`}
          >
            <Activity className="w-3.5 h-3.5" />
            {showPerf ? (
              <span>
                {perfStats.fps} FPS
                {mode === 'ground' ? ` · ${perfStats.drawCalls} calls` : ' · 2D'}
              </span>
            ) : (
              <span>FPS</span>
            )}
          </button>

          {mode === 'radar' ? (
            <button
              type="button"
              onClick={blurThen(onQuickExplore)}
              className="px-3 py-1 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
            >
              <Compass className="w-3.5 h-3.5" />
              <span>Explore Land</span>
            </button>
          ) : (
            <>
              <button
                type="button"
                onClick={blurThen(onToggleFlyMode)}
                aria-pressed={flyMode}
                title="Toggle Walk / Fly Mode (F)"
                className={`px-2.5 py-1 rounded text-xs font-medium flex items-center gap-1.5 border cursor-pointer ${
                  flyMode
                    ? 'bg-sky-500/25 border-sky-400/60 text-sky-200'
                    : 'bg-slate-800 border-slate-700 text-slate-200 hover:bg-slate-700'
                }`}
              >
                {flyMode ? <Feather className="w-3.5 h-3.5" /> : <Footprints className="w-3.5 h-3.5" />}
                <span>{flyMode ? 'Fly' : 'Walk'}</span>
              </button>

              <button
                type="button"
                onClick={blurThen(onReturnToRadar)}
                className="px-3 py-1 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
              >
                <MapIcon className="w-3.5 h-3.5" />
                <span>Return to Climate Radar</span>
              </button>
            </>
          )}
        </div>
      </div>

      {/* BOTTOM ROW */}
      <div className="flex items-end justify-between gap-3">
        {/* Bottom-Left: Collapsible Live Tile / Weather Probe */}
        <div className="hud-surface pointer-events-auto rounded-md w-[268px] text-xs">
          <button
            type="button"
            onClick={blurThen(() => setProbeOpen((v) => !v))}
            className="w-full px-3 py-2 flex items-center justify-between text-left border-b border-slate-800/80 cursor-pointer"
          >
            <div>
              <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">
                {mode === 'radar' ? 'Live Tile Probe' : 'Local Atmosphere'}
              </div>
              <div className="font-semibold text-slate-100 leading-tight mt-0.5">
                {probe ? probe.biomeName : 'Scanning continent…'}
              </div>
            </div>
            {probeOpen ? (
              <ChevronDown className="w-4 h-4 text-slate-400" />
            ) : (
              <ChevronUp className="w-4 h-4 text-slate-400" />
            )}
          </button>

          {probeOpen && probe && (
            <div className="px-3 py-2 space-y-2">
              <div className="flex items-center justify-between text-[11px] font-mono text-slate-300">
                <span>
                  {(probe.worldX / 1000).toFixed(2)}km, {(probe.worldZ / 1000).toFixed(2)}km
                </span>
                <span>
                  {probe.elevation >= 0
                    ? `${Math.round(probe.elevation)}m`
                    : `${Math.round(probe.elevation)}m sea`}
                  {Math.abs(probe.deltaY) >= 0.05 && (
                    <span className="ml-1 text-amber-300">
                      ({probe.deltaY > 0 ? '+' : ''}
                      {probe.deltaY.toFixed(1)}m)
                    </span>
                  )}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px] font-mono">
                <div className="flex justify-between">
                  <span className="text-slate-400">Temp</span>
                  <span className="text-slate-100">{probe.airTempC.toFixed(1)}°C</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Chill</span>
                  <span className="text-sky-200">{probe.windChillC.toFixed(1)}°C</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Wind</span>
                  <span className="text-slate-100">
                    {probe.windSpeedMs.toFixed(1)}m/s {probe.windDir}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Humid</span>
                  <span className="text-slate-100">{Math.round(probe.humidity * 100)}%</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Clouds</span>
                  <span className="text-slate-100">{Math.round(probe.cloudCover * 100)}%</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">{probe.isSnowing ? 'Snow' : 'Rain'}</span>
                  <span className="text-sky-300">{probe.precipRate.toFixed(1)}mm/h</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Pack</span>
                  <span className="text-slate-100">{Math.round(probe.snowDepthCm)}cm</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Soil</span>
                  <span className="text-slate-100">{Math.round(probe.soilMoisture * 100)}%</span>
                </div>
              </div>

              {((probe.cattailCover >= 0.04 && probe.cattailStage !== CattailStage.Dormant) ||
                (probe.plantainCover >= 0.03 && probe.plantainStage !== PlantainStage.Dormant)) && (
                <div className="pt-1.5 border-t border-slate-800/80 space-y-1 text-[11px]">
                  {probe.cattailCover >= 0.04 && probe.cattailStage !== CattailStage.Dormant && (
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-slate-400">Flora</span>
                      <span
                        className={`font-medium text-right ${
                          probe.cattailStage === CattailStage.BrownHead
                            ? 'text-amber-300'
                            : probe.cattailStage === CattailStage.BurstingFluff ||
                                probe.cattailStage === CattailStage.WinterReeds
                              ? 'text-orange-200/90'
                              : 'text-teal-300'
                        }`}
                      >
                        Cattails · {probe.cattailStageName}
                      </span>
                    </div>
                  )}
                  {probe.plantainCover >= 0.03 && probe.plantainStage !== PlantainStage.Dormant && (
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-slate-400">
                        {probe.cattailCover >= 0.04 && probe.cattailStage !== CattailStage.Dormant
                          ? ''
                          : 'Flora'}
                      </span>
                      <span
                        className={`font-medium text-right ${
                          probe.plantainStage === PlantainStage.Seeding
                            ? 'text-amber-300'
                            : probe.plantainStage === PlantainStage.Senescent ||
                                probe.plantainStage === PlantainStage.Withered
                              ? 'text-orange-300/90'
                              : 'text-emerald-300'
                        }`}
                      >
                        Broadleaf Plantain · {probe.plantainStageName}
                      </span>
                    </div>
                  )}
                </div>
              )}

              <div className="pt-1.5 border-t border-slate-800/80 text-[11px] leading-snug text-amber-200/90">
                {probe.explanation}
              </div>
            </div>
          )}
        </div>

        {/* Bottom-Center: Single-row Radar Dock OR Ground Sculpting Dock */}
        <div className="flex flex-col items-center gap-1.5">
          {mode === 'radar' ? (
            <>
              <div className="hud-surface-strong pointer-events-auto rounded-md px-2 py-1.5 flex items-center gap-1.5">
                <div className="flex items-center gap-1">
                  {MAP_LAYERS.map((ml) => {
                    const active = layer === ml.id;
                    return (
                      <button
                        key={ml.id}
                        type="button"
                        aria-label={ml.ariaLabel}
                        aria-pressed={active}
                        onClick={blurThen(() => onLayerChange(ml.id))}
                        className={`px-2.5 py-1 rounded text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                          active
                            ? 'bg-amber-500 text-slate-950 font-semibold'
                            : 'text-slate-300 hover:bg-slate-800 hover:text-white'
                        }`}
                      >
                        {ml.label}
                      </button>
                    );
                  })}
                </div>

                <div className="h-5 w-px bg-slate-700/80 mx-0.5" />

                <div className="flex items-center gap-1">
                  {(
                    [
                      { id: 'inspect', label: 'Inspect' },
                      { id: 'raise', label: 'Raise' },
                      { id: 'lower', label: 'Lower' },
                    ] as { id: TerraformTool; label: string }[]
                  ).map((t) => {
                    const active = terraformTool === t.id;
                    return (
                      <button
                        key={t.id}
                        type="button"
                        aria-pressed={active}
                        onClick={blurThen(() => onTerraformToolChange(t.id))}
                        className={`px-2.5 py-1 rounded text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                          active
                            ? 'bg-sky-500 text-slate-950 font-semibold'
                            : 'text-slate-300 hover:bg-slate-800 hover:text-white'
                        }`}
                      >
                        {t.label}
                      </button>
                    );
                  })}
                </div>
              </div>
              <div className="text-[11px] text-slate-400">
                Click any landmass to enter 3D ground explorer · Scroll zoom · Drag pan
              </div>
            </>
          ) : (
            <>
              <div className="hud-surface-strong pointer-events-auto rounded-md px-2 py-1.5 flex items-center gap-1.5">
                {(
                  [
                    { id: 'explore', key: '1', label: 'Explore', Icon: Compass },
                    { id: 'dig', key: '2', label: 'Dig', Icon: Shovel },
                    { id: 'flatten', key: '3', label: 'Flatten', Icon: SlidersHorizontal },
                    { id: 'raise', key: '4', label: 'Raise', Icon: Mountain },
                  ] as const
                ).map(({ id, key, label, Icon }) => {
                  const active = sculptTool === id;
                  return (
                    <button
                      key={id}
                      type="button"
                      aria-pressed={active}
                      onClick={blurThen(() => onSculptToolChange(id))}
                      className={`px-3 py-1 rounded text-xs font-medium flex items-center gap-1.5 whitespace-nowrap transition-colors cursor-pointer ${
                        active
                          ? 'bg-amber-500 text-slate-950 font-semibold'
                          : 'text-slate-300 hover:bg-slate-800 hover:text-white'
                      }`}
                    >
                      <span className="font-mono text-[10px] opacity-75">{key}</span>
                      <Icon className="w-3.5 h-3.5" />
                      <span>{label}</span>
                    </button>
                  );
                })}
                <div className="pl-2 ml-0.5 border-l border-slate-700/80 flex items-center gap-1 text-[11px] font-mono text-slate-400">
                  <Hammer className="w-3 h-3 text-amber-400/80" />
                  <span>±5m</span>
                </div>
              </div>
              <div className="text-[11px] text-slate-300/85 flex items-center gap-2">
                <span>
                  WASD Move · {flyMode ? 'Space/E Up · Q/C Down · ' : 'Space Jump · '}F Fly · P Perf
                </span>
                <span className="text-slate-500">·</span>
                <span className={pointerLocked ? 'text-emerald-300 font-medium' : 'text-amber-200/90'}>
                  {pointerLocked ? 'Locked · Esc to free' : 'Click or L to lock · Right-drag look'}
                </span>
              </div>
            </>
          )}
        </div>

        {/* Bottom-Right: Active Layer Legend (Radar) or balanced spacer (Ground) */}
        <div className="w-[158px] flex justify-end">
          {mode === 'radar' ? <LayerLegend layer={layer} /> : null}
        </div>
      </div>
    </div>
  );
};
