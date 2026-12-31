export type AppMode = 'radar' | 'ground';

export type MapLayer =
  | 'natural'
  | 'biomes'
  | 'flora'
  | 'temperature'
  | 'wind'
  | 'humidity'
  | 'moisture';

export type TerraformTool = 'inspect' | 'raise' | 'lower';

export type TimeSpeed = 'paused' | 'realtime' | 'fast' | 'season';

export interface PerfStats {
  fps: number;
  drawCalls: number;
  triangles: number;
}

export const MAP_LAYERS: { id: MapLayer; label: string; ariaLabel: string; short: string }[] = [
  { id: 'natural', label: 'Natural', ariaLabel: 'Natural Terrain', short: 'NAT' },
  { id: 'biomes', label: 'Biomes', ariaLabel: 'Whittaker Biomes', short: 'BIO' },
  { id: 'flora', label: 'Flora', ariaLabel: 'Living Flora & Stages', short: 'FLR' },
  { id: 'temperature', label: 'Temp', ariaLabel: 'Air Temperature', short: 'TMP' },
  { id: 'wind', label: 'Wind', ariaLabel: 'Wind & Pressure', short: 'WND' },
  { id: 'humidity', label: 'Humidity', ariaLabel: 'Humidity & Rain', short: 'HUM' },
  { id: 'moisture', label: 'Moisture', ariaLabel: 'Soil & Snowpack', short: 'MST' },
];

export const TIME_SPEEDS: { id: TimeSpeed; label: string; hoursPerSec: number }[] = [
  { id: 'paused', label: 'Pause', hoursPerSec: 0 },
  { id: 'realtime', label: '1x', hoursPerSec: 1 / 60 },
  { id: 'fast', label: '60x', hoursPerSec: 1.0 },
  { id: 'season', label: 'Season', hoursPerSec: 28.0 },
];
