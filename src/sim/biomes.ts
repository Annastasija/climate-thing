// Whittaker-style biome classification strictly earned from simulated annual climate.
// Zero React or Three.js imports.

export enum BiomeId {
  DeepOcean = 0,
  StonyShore = 1,
  CoastalTemperateRainforest = 2,
  BorealTaiga = 3,
  AlpineTundra = 4,
  GlacialPeak = 5,
  TemperateMeadow = 6,
  RiverMarsh = 7,
  RainShadowSteppe = 8,
  AridScrubDesert = 9,
}

export interface BiomeInfo {
  id: BiomeId;
  name: string;
  shortName: string;
  /** RGB [0..255] for Earned Biomes radar layer */
  mapColor: [number, number, number];
  /** RGB [0..255] bare-earth ground color (no foliage/plants in Phase 1) */
  groundColor: [number, number, number];
  /** Texture atlas tile index (0..7) */
  surfaceTile: number;
  /** Base roughness [0..1] when dry */
  roughness: number;
  /** Micro-terrain detail amplitude in meters */
  microAmp: number;
  /** Relative density of buried ore/flint boulder deposits */
  boulderDensity: number;
}

export const BIOMES: Record<BiomeId, BiomeInfo> = {
  [BiomeId.DeepOcean]: {
    id: BiomeId.DeepOcean,
    name: 'Deep Ocean',
    shortName: 'Ocean',
    mapColor: [18, 46, 74],
    groundColor: [38, 52, 62],
    surfaceTile: 5,
    roughness: 0.72,
    microAmp: 0.6,
    boulderDensity: 0.05,
  },
  [BiomeId.StonyShore]: {
    id: BiomeId.StonyShore,
    name: 'Stony Shore',
    shortName: 'Shore',
    mapColor: [130, 128, 118],
    groundColor: [118, 114, 104],
    surfaceTile: 5,
    roughness: 0.84,
    microAmp: 0.55,
    boulderDensity: 0.55,
  },
  [BiomeId.CoastalTemperateRainforest]: {
    id: BiomeId.CoastalTemperateRainforest,
    name: 'Coastal Temperate Rainforest',
    shortName: 'Rainforest',
    mapColor: [44, 98, 72],
    groundColor: [72, 82, 56],
    surfaceTile: 0,
    roughness: 0.82,
    microAmp: 1.0,
    boulderDensity: 0.35,
  },
  [BiomeId.BorealTaiga]: {
    id: BiomeId.BorealTaiga,
    name: 'Boreal Taiga',
    shortName: 'Taiga',
    mapColor: [64, 92, 84],
    groundColor: [84, 86, 72],
    surfaceTile: 0,
    roughness: 0.88,
    microAmp: 1.1,
    boulderDensity: 0.45,
  },
  [BiomeId.AlpineTundra]: {
    id: BiomeId.AlpineTundra,
    name: 'Alpine Tundra',
    shortName: 'Tundra',
    mapColor: [122, 130, 126],
    groundColor: [108, 106, 98],
    surfaceTile: 2,
    roughness: 0.9,
    microAmp: 1.45,
    boulderDensity: 0.72,
  },
  [BiomeId.GlacialPeak]: {
    id: BiomeId.GlacialPeak,
    name: 'Glacial Peak',
    shortName: 'Glacial',
    mapColor: [218, 228, 238],
    groundColor: [210, 220, 230],
    surfaceTile: 4,
    roughness: 0.78,
    microAmp: 1.7,
    boulderDensity: 0.4,
  },
  [BiomeId.TemperateMeadow]: {
    id: BiomeId.TemperateMeadow,
    name: 'Temperate Meadow',
    shortName: 'Meadow',
    mapColor: [108, 134, 82],
    groundColor: [94, 88, 66],
    surfaceTile: 1,
    roughness: 0.88,
    microAmp: 0.85,
    boulderDensity: 0.3,
  },
  [BiomeId.RiverMarsh]: {
    id: BiomeId.RiverMarsh,
    name: 'River Marsh',
    shortName: 'Marsh',
    mapColor: [58, 106, 108],
    groundColor: [64, 68, 58],
    surfaceTile: 1,
    roughness: 0.62,
    microAmp: 0.4,
    boulderDensity: 0.32,
  },
  [BiomeId.RainShadowSteppe]: {
    id: BiomeId.RainShadowSteppe,
    name: 'Rain-Shadow Steppe',
    shortName: 'Steppe',
    mapColor: [168, 146, 98],
    groundColor: [148, 128, 92],
    surfaceTile: 3,
    roughness: 0.93,
    microAmp: 0.75,
    boulderDensity: 0.36,
  },
  [BiomeId.AridScrubDesert]: {
    id: BiomeId.AridScrubDesert,
    name: 'Arid Scrub/Desert',
    shortName: 'Arid Desert',
    mapColor: [198, 162, 108],
    groundColor: [176, 142, 98],
    surfaceTile: 7,
    roughness: 0.95,
    microAmp: 0.65,
    boulderDensity: 0.42,
  },
};

export const BIOME_LIST: BiomeInfo[] = Object.values(BIOMES);

export function classifyBiome(
  elevation: number,
  annualTempC: number,
  annualPrecipMm: number,
  annualSoilMoisture: number,
  riverFlow: number,
  slope: number
): BiomeId {
  if (elevation <= 0) {
    return BiomeId.DeepOcean;
  }

  if (elevation < 28 && (riverFlow < 0.25 || slope > 0.14)) {
    return BiomeId.StonyShore;
  }

  if (
    elevation < 420 &&
    slope < 0.16 &&
    (annualSoilMoisture > 0.76 || (riverFlow > 0.38 && annualSoilMoisture > 0.56)) &&
    annualTempC > 0.5
  ) {
    return BiomeId.RiverMarsh;
  }

  if (annualTempC <= -3.5 || elevation > 1760) {
    return BiomeId.GlacialPeak;
  }

  if (annualTempC <= 1.4 || elevation > 1280) {
    return BiomeId.AlpineTundra;
  }

  if (annualTempC <= 6.2) {
    if (annualPrecipMm < 290) {
      return BiomeId.RainShadowSteppe;
    }
    return BiomeId.BorealTaiga;
  }

  if (annualPrecipMm >= 1280) {
    return BiomeId.CoastalTemperateRainforest;
  }
  if (annualPrecipMm >= 560 || (annualPrecipMm >= 420 && annualSoilMoisture >= 0.44)) {
    return BiomeId.TemperateMeadow;
  }
  if (annualPrecipMm >= 220) {
    return BiomeId.RainShadowSteppe;
  }
  return BiomeId.AridScrubDesert;
}
