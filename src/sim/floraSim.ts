// Headless macro flora, seasonal ageing, senescence, and seedbank engine (128x128 grid).
// Phase 2 species 1: Broadleaf Plantain (Plantago major).
// Designed as a reusable flora simulation grid layer with zero Three.js or React imports.

import { clamp, hash2D, lerp, smoothstep } from './noise';
import { CELL_SIZE, GRID_SIZE, WorldGrid, idx, inBounds } from './worldGen';

export enum PlantainStage {
  Dormant = 0,
  Sprout = 1,
  MatureRosette = 2,
  Flowering = 3,
  Seeding = 4,
  Senescent = 5,
  Withered = 6,
}

export const PLANTAIN_STAGE_LABELS: Record<PlantainStage, string> = {
  [PlantainStage.Dormant]: 'Dormant',
  [PlantainStage.Sprout]: 'Sprout',
  [PlantainStage.MatureRosette]: 'Mature Rosette',
  [PlantainStage.Flowering]: 'Flowering',
  [PlantainStage.Seeding]: 'Seeding',
  [PlantainStage.Senescent]: 'Senescent',
  [PlantainStage.Withered]: 'Withered',
};

export enum CattailStage {
  Dormant = 0,
  SpringShoots = 1,
  TallBlades = 2,
  PollenSpike = 3,
  BrownHead = 4,
  BurstingFluff = 5,
  WinterReeds = 6,
}

export const CATTAIL_STAGE_LABELS: Record<CattailStage, string> = {
  [CattailStage.Dormant]: 'Dormant',
  [CattailStage.SpringShoots]: 'Spring Shoots',
  [CattailStage.TallBlades]: 'Tall Blades',
  [CattailStage.PollenSpike]: 'Pollen Spike',
  [CattailStage.BrownHead]: 'Brown Head',
  [CattailStage.BurstingFluff]: 'Bursting Fluff',
  [CattailStage.WinterReeds]: 'Winter Reeds',
};

export interface FloraCellSnapshot {
  plantainCover: number;
  plantainRootstock: number;
  plantainSeedbank: number;
  plantainAge: number;
  plantainStage: PlantainStage;
  cattailCover: number;
  cattailRhizome: number;
  cattailAge: number;
  cattailStage: CattailStage;
  meadowTurf: number;
  tundraTurf: number;
  duneTurf: number;
  steppeTurf: number;
  turfVitality: number;
  grassMaturity: number;
  duneSandOffset: number;
  dryThatch: number;
}

export interface TurfTargets {
  meadow: number;
  tundra: number;
  dune: number;
  steppe: number;
}

/**
 * Computes habitat target densities (0..1) for the four climate-adapted ground-cover turf guilds:
 * 1. meadowTurf: Temperate plains, damp valleys, and rainforest clearings
 * 2. tundraTurf: Cold high-altitude and sub-arctic moss, lichen, and low sedge
 * 3. duneTurf: Hardy coastal beach/marram grass stabilising upper sandy beaches & coastal rims
 * 4. steppeTurf: Tough dry-country bunchgrass for semi-arid rain-shadow hills and warm dry basins
 */
export function computeTurfTargets(
  elevation: number,
  slope: number,
  tempC: number,
  soilMoisture: number,
  riverFlow: number,
  isCoastalRim: boolean,
  snowDepthCm: number
): TurfTargets {
  // Underwater, permanent deep icefield, or sheer rock cliff exclusion
  if (elevation <= 0.6 || slope >= 0.62) {
    return { meadow: 0, tundra: 0, dune: 0, steppe: 0 };
  }

  // Active high-energy scouring river channel suppresses dense turf inside the channel bed
  const riverScour = 1.0 - smoothstep(0.65, 1.45, riverFlow) * 0.45;
  // Permanent deep glacier ice suppresses all turf
  const glacialSuppress = 1.0 - smoothstep(140.0, 260.0, snowDepthCm);

  // 1. Meadow Turf: soilMoisture 0.30..0.92, mild temps, low-to-mid elevation (below 1180m)
  const meadowElev = smoothstep(3.5, 18.0, elevation) * (1.0 - smoothstep(820.0, 1180.0, elevation));
  const meadowSlope = 1.0 - smoothstep(0.26, 0.50, slope);
  const meadowMoist =
    smoothstep(0.24, 0.38, soilMoisture) * (1.0 - smoothstep(0.92, 1.0, soilMoisture) * 0.22);
  const meadowTemp =
    smoothstep(-2.0, 6.5, tempC) * (1.0 - smoothstep(26.5, 34.0, tempC));
  const valleyBoost = 1.0 + smoothstep(0.12, 0.55, riverFlow) * 0.22;
  const meadow = clamp(
    meadowElev * meadowSlope * meadowMoist * meadowTemp * valleyBoost * riverScour * glacialSuppress,
    0,
    1
  );

  // 2. Tundra Turf: cool high-altitude & sub-arctic moss, lichen, and low sedge (thrives in cool rocky zones)
  const tundraColdElev = smoothstep(540.0, 960.0, elevation);
  const tundraColdTemp = 1.0 - smoothstep(4.5, 11.5, tempC);
  const tundraNiche = Math.max(tundraColdElev, tundraColdTemp * 0.92);
  const tundraCeiling = 1.0 - smoothstep(1550.0, 2080.0, elevation);
  const tundraSlope = 1.0 - smoothstep(0.38, 0.62, slope);
  const tundraMoist = smoothstep(0.14, 0.32, soilMoisture);
  const tundraNotTooHot = 1.0 - smoothstep(11.0, 17.5, tempC);
  const tundra = clamp(
    tundraNiche * tundraCeiling * tundraSlope * tundraMoist * tundraNotTooHot * glacialSuppress * 0.95,
    0,
    1
  );

  // 3. Dune Turf: hardy coastal marram/beach grass stabilising upper sandy beaches & rims (1.5m..14m)
  let dune = 0;
  if (isCoastalRim && elevation >= 1.5 && elevation <= 15.0) {
    const duneElev = smoothstep(1.4, 3.2, elevation) * (1.0 - smoothstep(9.5, 15.0, elevation));
    const duneSlope = 1.0 - smoothstep(0.20, 0.42, slope);
    const duneTemp = smoothstep(-4.0, 4.5, tempC);
    const duneMoist = smoothstep(0.08, 0.22, soilMoisture);
    dune = clamp(duneElev * duneSlope * duneTemp * duneMoist * 0.94, 0, 1);
  }

  // 4. Steppe Turf: tough dry-country bunchgrass for semi-arid rain-shadow hills & warm dry basins (0.14..0.42)
  const steppeElev = smoothstep(5.0, 24.0, elevation) * (1.0 - smoothstep(1050.0, 1480.0, elevation));
  const steppeSlope = 1.0 - smoothstep(0.30, 0.54, slope);
  // Stops cleanly before hyper-arid barren desert (< 0.13) and yields to lush meadow above 0.44
  const steppeMoist =
    smoothstep(0.13, 0.22, soilMoisture) * (1.0 - smoothstep(0.34, 0.50, soilMoisture));
  const steppeTemp = smoothstep(1.0, 8.5, tempC);
  const steppe = clamp(
    steppeElev * steppeSlope * steppeMoist * steppeTemp * riverScour * glacialSuppress * 0.92,
    0,
    1
  );

  return { meadow, tundra, dune, steppe };
}

/**
 * Computes static + dynamic habitat suitability (0..1) for Broadleaf Plantain (Plantago major).
 * Thrives on damp-to-moist inland meadows and river valleys (2m..1100m, gentle-to-moderate slope),
 * and fails in saltwater/low sandy beaches, arid rain-shadow deserts, steep cliffs, and alpine snowfields.
 */
export function computePlantainSuitability(
  elevation: number,
  slope: number,
  soilMoisture: number,
  riverFlow: number
): number {
  // Saltwater ocean, tidal shore, and high alpine exclusion
  if (elevation <= 2.0 || elevation >= 1100.0) return 0;
  // Steep bare rock cliff exclusion
  if (slope >= 0.45) return 0;
  // Arid soil exclusion (< 0.20 cannot sustain living plantain)
  if (soilMoisture < 0.20) return 0;

  // Gentle elevation band: suppress salty coastal beach fringe (< 8m) and cool high ridges (> 820m)
  const lowBand = smoothstep(2.0, 14.0, elevation);
  const highBand = 1.0 - smoothstep(780.0, 1100.0, elevation);

  // Non-cliff slopes: best on meadows & riverbanks, tapers on steep hills
  const slopeBand = 1.0 - smoothstep(0.22, 0.45, slope);

  // Damp-to-moist soil sweet spot (0.30..0.92), slight penalty in permanently submerged bogs (> 0.96)
  const dryRamp = smoothstep(0.20, 0.34, soilMoisture);
  const bogDrop = 1.0 - smoothstep(0.92, 1.0, soilMoisture) * 0.25;

  // Damp river valleys & marsh margins boost fertility and micro-moisture
  const valleyBoost = 1.0 + smoothstep(0.14, 0.72, riverFlow) * 0.28;

  return clamp(lowBand * highBand * slopeBand * dryRamp * bogDrop * valleyBoost, 0, 1);
}

/**
 * Maps biological growing-season age (0..1) into the active Broadleaf Plantain stage.
 */
function stageFromAge(age: number): PlantainStage {
  if (age < 0.20) return PlantainStage.Sprout;
  if (age < 0.50) return PlantainStage.MatureRosette;
  if (age < 0.72) return PlantainStage.Flowering;
  if (age < 0.88) return PlantainStage.Seeding;
  if (age < 1.0) return PlantainStage.Senescent;
  return PlantainStage.Withered;
}

/**
 * Computes habitat suitability (0..1) for emergent freshwater Cattails (Typha latifolia).
 * Strictly requires non-saline freshwater lake/pond margins or slow/moderate gentle-sloped
 * inland rivers with wet soil; returns 0 on saltwater ocean/beaches, dry hillsides, alpine
 * peaks, and steep high-velocity rocky rapids.
 */
export function computeCattailSuitability(
  elevation: number,
  slope: number,
  soilMoisture: number,
  wetlandBase: number
): number {
  if (wetlandBase <= 0.02 || elevation <= 2.2 || elevation >= 1350.0) return 0;
  // Steep rocky mountain rapids / sheer cliffs exclude emergent cattail reedbeds
  if (slope >= 0.34) return 0;
  // Dried-out basins cannot sustain emergent wetland reeds
  if (soilMoisture < 0.28) return 0;

  const elevBand = smoothstep(2.2, 6.5, elevation) * (1.0 - smoothstep(980.0, 1350.0, elevation));
  const slopeBand = 1.0 - smoothstep(0.18, 0.34, slope);
  const moistBand = smoothstep(0.28, 0.48, soilMoisture);
  return clamp(wetlandBase * elevBand * slopeBand * moistBand, 0, 1);
}

/**
 * Maps seasonal phenology age (0..1) into the active growing-season Cattail stage.
 */
function cattailStageFromAge(age: number): CattailStage {
  if (age < 0.14) return CattailStage.SpringShoots;
  if (age < 0.30) return CattailStage.TallBlades;
  if (age < 0.44) return CattailStage.PollenSpike;
  if (age < 0.78) return CattailStage.BrownHead;
  if (age < 1.0) return CattailStage.BurstingFluff;
  return CattailStage.WinterReeds;
}

export class FloraSim {
  public readonly world: WorldGrid;
  public readonly size = GRID_SIZE;
  private readonly count = GRID_SIZE * GRID_SIZE;

  /** Living above-ground foliage density (0..1) */
  public readonly plantainCover: Float32Array;
  /** Perennial crown/root vitality (0..1), gradually ages over seasons unless replenished */
  public readonly plantainRootstock: Float32Array;
  /** Dormant viable seeds in soil (0..1) */
  public readonly plantainSeedbank: Float32Array;
  /** Seasonal maturity & senescence clock for the current growing season (0..1) */
  public readonly plantainAge: Float32Array;
  /** Current phenological stage (PlantainStage enum 0..6) */
  public readonly plantainStage: Uint8Array;

  /** Standing cattail/reedmace density (0..1) along freshwater pond/lake/river margins */
  public readonly cattailCover: Float32Array;
  /** Perennial underwater cattail root-mat (rhizome) vitality (0..1) */
  public readonly cattailRhizome: Float32Array;
  /** Seasonal cattail phenology clock (0..1) */
  public readonly cattailAge: Float32Array;
  /** Current cattail phenological stage (CattailStage enum 0..6) */
  public readonly cattailStage: Uint8Array;
  /** Cached non-saline freshwater wetland suitability mask (0..1) for lake margins & slow rivers */
  public readonly freshwaterWetlandMask: Float32Array;

  /** Climate-adapted living ground-cover turf guilds (0..1 density) */
  public readonly meadowTurf: Float32Array;
  public readonly tundraTurf: Float32Array;
  public readonly duneTurf: Float32Array;
  public readonly steppeTurf: Float32Array;
  /** Shared seasonal turf vitality (0=dry straw/dormant, 1=lush active green) */
  public readonly turfVitality: Float32Array;
  /** Seasonal weather-driven grass height maturity (0..1: ~0.18 spring thaw -> 1.0 chest-high summer tallgrass) */
  public readonly grassMaturity: Float32Array;
  /** Clamped coastal dune sand accretion / wind blowout offset (-1.2m..+2.2m), aliased to world.duneSandOffset */
  public readonly duneSandOffset: Float32Array;
  /** Accumulated dry late-summer straw/thatch fuel load (0..1) on senescing meadow & steppe grass */
  public readonly dryThatch: Float32Array;

  /** Incremented whenever flora or turf state updates so 3D chunk instancing can sync cleanly */
  public version = 0;
  /** Incremented only when duneSandOffset shifts noticeably so coastal chunk vertex heights refresh throttled */
  public duneVersion = 0;

  // Preallocated scratch buffers (zero per-step GC)
  private readonly seedDelta: Float32Array;
  private readonly cattailSeedDelta: Float32Array;
  private readonly meadowNext: Float32Array;
  private readonly tundraNext: Float32Array;
  private readonly duneNext: Float32Array;
  private readonly steppeNext: Float32Array;
  private readonly sandDelta: Float32Array;
  private readonly sandNext: Float32Array;
  private readonly coastalRimMask: Uint8Array;
  private duneDeltaAccum = 0;

  constructor(world: WorldGrid) {
    this.world = world;
    const c = this.count;
    this.plantainCover = new Float32Array(c);
    this.plantainRootstock = new Float32Array(c);
    this.plantainSeedbank = new Float32Array(c);
    this.plantainAge = new Float32Array(c);
    this.plantainStage = new Uint8Array(c);

    this.cattailCover = new Float32Array(c);
    this.cattailRhizome = new Float32Array(c);
    this.cattailAge = new Float32Array(c);
    this.cattailStage = new Uint8Array(c);
    this.freshwaterWetlandMask = new Float32Array(c);

    this.meadowTurf = new Float32Array(c);
    this.tundraTurf = new Float32Array(c);
    this.duneTurf = new Float32Array(c);
    this.steppeTurf = new Float32Array(c);
    this.turfVitality = new Float32Array(c);
    this.grassMaturity = new Float32Array(c);
    this.duneSandOffset = world.duneSandOffset;
    this.dryThatch = new Float32Array(c);

    this.seedDelta = new Float32Array(c);
    this.cattailSeedDelta = new Float32Array(c);
    this.meadowNext = new Float32Array(c);
    this.tundraNext = new Float32Array(c);
    this.duneNext = new Float32Array(c);
    this.steppeNext = new Float32Array(c);
    this.sandDelta = new Float32Array(c);
    this.sandNext = new Float32Array(c);
    this.coastalRimMask = new Uint8Array(c);
    this.rebuildCoastalRimMask();
  }

  /**
   * Flags land cells within 2 macro cells (~256m) of saltwater ocean (elevation <= 0)
   * so hardy duneTurf strictly colonises coastal sandy rims rather than inland valleys,
   * and rebuilds the strictly non-saline freshwater wetland mask for emergent cattails.
   */
  public rebuildCoastalRimMask(): void {
    const n = this.size;
    const { elevation, slope, riverFlow, lakes } = this.world;
    this.coastalRimMask.fill(0);
    this.freshwaterWetlandMask.fill(0);

    for (let z = 0; z < n; z++) {
      for (let x = 0; x < n; x++) {
        const i = idx(x, z);
        const elev = elevation[i];

        // 1. Coastal saltwater rim mask (for duneTurf and saltwater exclusion)
        let adjSea1 = false;
        let nearSea2 = false;
        if (elev > 0.5 && elev <= 18.0) {
          for (let dz = -2; dz <= 2; dz++) {
            const nz = z + dz;
            if (nz < 0 || nz >= n) continue;
            for (let dx = -2; dx <= 2; dx++) {
              const nx = x + dx;
              if (nx < 0 || nx >= n) continue;
              if (elevation[idx(nx, nz)] <= 0.0) {
                nearSea2 = true;
                if (Math.abs(dx) <= 1 && Math.abs(dz) <= 1) adjSea1 = true;
              }
            }
          }
          if (nearSea2) this.coastalRimMask[i] = 1;
        }

        // 2. Strictly inland non-saline freshwater wetland mask (lakeshores, ponds, slow wide rivers)
        if (elev <= 2.2 || elev >= 1350.0) continue;
        // Exclude immediate brackish/tidal saltwater shoreline cells
        if (adjSea1 && elev < 8.5) continue;

        const slp = slope[i];
        let wetScore = 0;

        // A. Wide / slow inland river marshes & meanders (excludes steep rocky mountain rapids)
        const rFlow = riverFlow[i];
        if (rFlow >= 0.25 && slp < 0.32) {
          const slowRiver = smoothstep(0.24, 0.65, rFlow) * (1.0 - smoothstep(0.18, 0.32, slp));
          wetScore = Math.max(wetScore, slowRiver * 0.96);
        }

        // B. Standing inland lake & pond margins (flat carved water basin perimeter)
        if (lakes.length > 0 && slp < 0.34) {
          const wx = (x + 0.5) * CELL_SIZE;
          const wz = (z + 0.5) * CELL_SIZE;
          for (let l = 0; l < lakes.length; l++) {
            const lk = lakes[l];
            if (lk.waterY <= 2.2) continue;
            const maxR = Math.max(lk.radiusX, lk.radiusZ) * 1.55 + 165.0;
            const dx = wx - lk.x;
            const dz = wz - lk.z;
            if (Math.abs(dx) > maxR || Math.abs(dz) > maxR) continue;
            const cosR = Math.cos(-lk.rotation);
            const sinR = Math.sin(-lk.rotation);
            const lx = dx * cosR - dz * sinR;
            const lz = dx * sinR + dz * cosR;
            const normR = Math.hypot(lx / lk.radiusX, lz / lk.radiusZ);
            const avgR = 0.5 * (lk.radiusX + lk.radiusZ);
            const distFromShore = (normR - 1.0) * avgR;
            if (distFromShore <= 160.0) {
              const shoreWeight = 1.0 - smoothstep(55.0, 160.0, Math.max(0, distFromShore));
              wetScore = Math.max(wetScore, shoreWeight);
            }
          }
        }

        this.freshwaterWetlandMask[i] = clamp(wetScore, 0, 1);
      }
    }
  }

  /**
   * Strips or thins local turf and fragile plantain shoots where player sculpting
   * (Dig / Flatten / Raise) or macro-terraforming disturbs the soil, forcing gradual regrowth.
   */
  public scarTurfAt(worldX: number, worldZ: number, radiusM: number, strength = 0.85): void {
    const n = this.size;
    const cx = worldX / CELL_SIZE - 0.5;
    const cz = worldZ / CELL_SIZE - 0.5;
    const rCells = Math.max(0.85, radiusM / CELL_SIZE);
    const minX = Math.max(0, Math.floor(cx - rCells - 0.5));
    const maxX = Math.min(n - 1, Math.ceil(cx + rCells + 0.5));
    const minZ = Math.max(0, Math.floor(cz - rCells - 0.5));
    const maxZ = Math.min(n - 1, Math.ceil(cz + rCells + 0.5));

    let changed = false;
    for (let z = minZ; z <= maxZ; z++) {
      for (let x = minX; x <= maxX; x++) {
        const dist = Math.hypot(x - cx, z - cz);
        if (dist > rCells + 0.5) continue;
        const falloff = 1.0 - smoothstep(0, rCells + 0.5, dist);
        const keep = clamp(1.0 - falloff * strength, 0, 1);
        const i = idx(x, z);
        this.meadowTurf[i] *= keep;
        this.tundraTurf[i] *= keep;
        this.duneTurf[i] *= keep;
        this.steppeTurf[i] *= keep;
        this.dryThatch[i] *= keep;
        this.plantainCover[i] *= keep;
        this.plantainRootstock[i] *= lerp(1.0, keep, 0.55);
        this.cattailCover[i] *= keep;
        this.cattailRhizome[i] *= lerp(1.0, keep, 0.50);
        changed = true;
      }
    }
    if (changed) {
      this.version++;
    }
  }

  /**
   * Harvest-ready mowing/cutting hook: clips macro grassMaturity down toward stubble (~0.15)
   * without stripping underlying living turf to bare soil, allowing natural regrowth over warm damp days.
   */
  public mowGrassAt(worldX: number, worldZ: number, radiusM: number, stubbleLevel = 0.15): void {
    const n = this.size;
    const cx = worldX / CELL_SIZE - 0.5;
    const cz = worldZ / CELL_SIZE - 0.5;
    const rCells = Math.max(0.75, radiusM / CELL_SIZE);
    const minX = Math.max(0, Math.floor(cx - rCells - 0.5));
    const maxX = Math.min(n - 1, Math.ceil(cx + rCells + 0.5));
    const minZ = Math.max(0, Math.floor(cz - rCells - 0.5));
    const maxZ = Math.min(n - 1, Math.ceil(cz + rCells + 0.5));
    const targetStubble = clamp(stubbleLevel, 0.08, 0.4);

    let changed = false;
    for (let z = minZ; z <= maxZ; z++) {
      for (let x = minX; x <= maxX; x++) {
        const dist = Math.hypot(x - cx, z - cz);
        if (dist > rCells + 0.5) continue;
        const falloff = 1.0 - smoothstep(0, rCells + 0.5, dist);
        const i = idx(x, z);
        const cur = this.grassMaturity[i];
        const next = lerp(cur, Math.min(cur, targetStubble), falloff);
        if (next < cur - 0.001) {
          this.grassMaturity[i] = next;
          changed = true;
        }
      }
    }
    if (changed) {
      this.version++;
    }
  }

  /**
   * Deterministically seeds initial wild Broadleaf Plantain colonies into suitable damp
   * temperate meadows and river valleys after world climate calibration.
   */
  public seedInitialColonies(
    annualTempC: Float32Array,
    annualMoisture: Float32Array,
    soilMoisture: Float32Array
  ): void {
    const { elevation, slope, riverFlow, seedInt, microNoise } = this.world;
    const n = this.size;

    this.plantainCover.fill(0);
    this.plantainRootstock.fill(0);
    this.plantainSeedbank.fill(0);
    this.plantainAge.fill(0);
    this.plantainStage.fill(PlantainStage.Dormant);

    this.cattailCover.fill(0);
    this.cattailRhizome.fill(0);
    this.cattailAge.fill(0);
    this.cattailStage.fill(CattailStage.Dormant);

    this.meadowTurf.fill(0);
    this.tundraTurf.fill(0);
    this.duneTurf.fill(0);
    this.steppeTurf.fill(0);
    this.turfVitality.fill(0);
    this.grassMaturity.fill(0);
    this.duneSandOffset.fill(0);
    this.dryThatch.fill(0);
    this.duneDeltaAccum = 0;
    this.rebuildCoastalRimMask();

    for (let z = 0; z < n; z++) {
      for (let x = 0; x < n; x++) {
        const i = idx(x, z);
        const elev = elevation[i];
        if (elev <= 0.6) continue;

        const moist = Math.max(annualMoisture[i], soilMoisture[i] * 0.90);
        const patch = microNoise.fbm(x * 0.13 + 7.1, z * 0.13 - 11.4, 2) * 0.5 + 0.5;
        const patchVar = 0.78 + patch * 0.34;

        // Pre-colonise balanced climate-adapted living turf guilds
        const targets = computeTurfTargets(
          elev,
          slope[i],
          annualTempC[i],
          moist,
          riverFlow[i],
          this.coastalRimMask[i] === 1,
          0
        );
        this.meadowTurf[i] = clamp(targets.meadow * patchVar, 0, 1);
        this.tundraTurf[i] = clamp(targets.tundra * (0.82 + patch * 0.28), 0, 1);
        this.duneTurf[i] = clamp(targets.dune * (0.80 + patch * 0.32), 0, 1);
        this.steppeTurf[i] = clamp(targets.steppe * (0.76 + (1 - patch) * 0.34), 0, 1);
        this.turfVitality[i] = clamp(
          smoothstep(0.14, 0.58, moist) * smoothstep(-1.0, 10.0, annualTempC[i]),
          0.18,
          0.95
        );
        // Post-winter / early-spring wake-up height (~0.18-0.25) so valleys grow up into summer tallgrass
        const hasTurf =
          this.meadowTurf[i] + this.tundraTurf[i] + this.duneTurf[i] + this.steppeTurf[i] > 0.04;
        this.grassMaturity[i] = hasTurf ? clamp(0.18 + patch * 0.07, 0.16, 0.26) : 0;

        // Seed wild Cattail (Typha latifolia) colonies strictly along freshwater lake/pond/slow-river margins
        const wetBase = this.freshwaterWetlandMask[i];
        if (wetBase > 0.08) {
          const catSuit = computeCattailSuitability(elev, slope[i], moist, wetBase);
          const catTempBand =
            smoothstep(-2.0, 5.5, annualTempC[i]) * (1.0 - smoothstep(26.5, 34.5, annualTempC[i]));
          const catRnd = hash2D(x * 23 + 11, z * 31 + 5, seedInt + 5903);
          const catScore = catSuit * catTempBand * (0.72 + patch * 0.42);
          if (catScore > 0.16 && catRnd < clamp(catScore * 1.45, 0.25, 0.98)) {
            const rhiz = clamp(catScore * (0.68 + catRnd * 0.34), 0.28, 0.96);
            this.cattailRhizome[i] = rhiz;
            // Begin as standing winter reeds ready to wake into fresh shoots on spring thaw
            this.cattailCover[i] = clamp(rhiz * 0.62, 0.24, 0.72);
            this.cattailAge[i] = 0;
            this.cattailStage[i] = CattailStage.WinterReeds;
          }
        }

        if (elev <= 2.0 || elev >= 1100.0) continue;

        const suit = computePlantainSuitability(elev, slope[i], moist, riverFlow[i]);
        if (suit < 0.22) continue;

        // Temperate climate preference: avoids polar tundra and scorching sterile flats
        const tempBand =
          smoothstep(-1.5, 5.5, annualTempC[i]) * (1.0 - smoothstep(23.5, 31.0, annualTempC[i]));
        if (tempBand < 0.15) continue;

        // Organic wild colonization patches (clustered along valleys and meadows rather than uniform)
        const rnd = hash2D(x * 13 + 3, z * 19 + 7, seedInt + 4201);
        const valleyPresence = smoothstep(0.16, 0.55, riverFlow[i]) * 0.34;
        const colonizeScore = suit * tempBand * (0.62 + patch * 0.52) + valleyPresence;

        if (colonizeScore > 0.30 && rnd < clamp(colonizeScore * 1.15, 0.15, 0.96)) {
          const vigor = clamp(suit * tempBand * (0.52 + 0.48 * patch), 0.18, 0.92);
          this.plantainRootstock[i] = vigor * (0.68 + rnd * 0.28);
          this.plantainSeedbank[i] = vigor * (0.55 + (1 - rnd) * 0.35);
          this.plantainAge[i] = 0;
          this.plantainStage[i] = PlantainStage.Dormant;
        }
      }
    }

    // Smooth initial macro turf edges gently across neighbours so borders feel organic from Day 1
    for (let pass = 0; pass < 2; pass++) {
      this.diffuseTurfPass(0.14);
    }

    this.version++;
  }

  /**
   * 8-neighbour isotropic turf diffusion helper used for initial settling.
   */
  private diffuseTurfPass(rate: number): void {
    const n = this.size;
    const elev = this.world.elevation;
    const mArr = this.meadowTurf;
    const tArr = this.tundraTurf;
    const dArr = this.duneTurf;
    const sArr = this.steppeTurf;
    this.meadowNext.set(mArr);
    this.tundraNext.set(tArr);
    this.duneNext.set(dArr);
    this.steppeNext.set(sArr);

    for (let z = 1; z < n - 1; z++) {
      const row = z * n;
      for (let x = 1; x < n - 1; x++) {
        const i = row + x;
        if (elev[i] <= 0.6) continue;
        const mAvg = (mArr[i - 1] + mArr[i + 1] + mArr[i - n] + mArr[i + n]) * 0.25;
        const tAvg = (tArr[i - 1] + tArr[i + 1] + tArr[i - n] + tArr[i + n]) * 0.25;
        const dAvg = (dArr[i - 1] + dArr[i + 1] + dArr[i - n] + dArr[i + n]) * 0.25;
        const sAvg = (sArr[i - 1] + sArr[i + 1] + sArr[i - n] + sArr[i + n]) * 0.25;
        this.meadowNext[i] = lerp(mArr[i], mAvg, rate);
        this.tundraNext[i] = lerp(tArr[i], tAvg, rate);
        if (this.coastalRimMask[i] === 1) {
          this.duneNext[i] = lerp(dArr[i], dAvg, rate);
        }
        this.steppeNext[i] = lerp(sArr[i], sAvg, rate);
      }
    }
    mArr.set(this.meadowNext);
    tArr.set(this.tundraNext);
    dArr.set(this.duneNext);
    sArr.set(this.steppeNext);
  }

  /**
   * Simulates an initial spring wake-up window (e.g. 14 spring days) against settled spring weather
   * so warm damp valleys show natural Sprouts and Mature Rosettes right at Y1 Spring Day 14.
   */
  public warmUpSpring(
    airTempC: Float32Array,
    soilMoisture: Float32Array,
    snowDepthCm: Float32Array,
    cloudCover: Float32Array,
    windVx: Float32Array,
    windVz: Float32Array,
    days = 14
  ): void {
    for (let d = 0; d < days; d++) {
      this.stepHours(24, airTempC, soilMoisture, snowDepthCm, cloudCover, windVx, windVz, 0.56, true);
    }
  }

  /**
   * Advances Broadleaf Plantain growth, flowering, seeding, downwind/downstream dispersal,
   * post-seeding senescence, frost/drought withering, and multi-year rootstock/seedbank turnover.
   */
  public stepHours(
    dtHours: number,
    airTempC: Float32Array,
    soilMoisture: Float32Array,
    snowDepthCm: Float32Array,
    cloudCover: Float32Array,
    windVx: Float32Array,
    windVz: Float32Array,
    sunElevationSin: number,
    dailyMeanMode: boolean
  ): void {
    if (dtHours <= 0) return;

    const dtDays = dtHours / 24.0;
    const n = this.size;
    const { elevation, slope, riverFlow, riverDownhill } = this.world;
    const coverArr = this.plantainCover;
    const rootArr = this.plantainRootstock;
    const seedArr = this.plantainSeedbank;
    const ageArr = this.plantainAge;
    const stageArr = this.plantainStage;
    const seedDelta = this.seedDelta;
    seedDelta.fill(0);

    // Consistent biological light availability across hourly (1x/60x) and daily-mean stepping
    const baseSun = dailyMeanMode
      ? clamp(sunElevationSin, 0.22, 0.85)
      : clamp(0.24 + Math.max(0, sunElevationSin) * 0.72, 0.24, 0.96);

    for (let z = 0; z < n; z++) {
      const row = z * n;
      for (let x = 0; x < n; x++) {
        const i = row + x;
        const elev = elevation[i];

        // 1. Ocean / low coastal salt exclusion
        if (elev <= 2.0) {
          coverArr[i] = 0;
          rootArr[i] = 0;
          seedArr[i] = 0;
          ageArr[i] = 0;
          stageArr[i] = PlantainStage.Dormant;
          continue;
        }

        const temp = airTempC[i];
        const moist = soilMoisture[i];
        const snow = snowDepthCm[i];
        const cloud = cloudCover[i];
        const slp = slope[i];
        const rFlow = riverFlow[i];

        let cover = coverArr[i];
        let root = rootArr[i];
        let seed = seedArr[i];
        let age = ageArr[i];
        let stage = stageArr[i] as PlantainStage;

        // Fast skip for completely uncolonized bare cells
        if (cover <= 0.0001 && root <= 0.0001 && seed <= 0.0001) {
          if (stage !== PlantainStage.Dormant) stageArr[i] = PlantainStage.Dormant;
          continue;
        }

        const suit = computePlantainSuitability(elev, slp, moist, rFlow);
        const sun = baseSun * (1.0 - cloud * 0.52);
        const isHardFrost = temp < -2.0;
        const isSnowBuried = snow > 2.0;
        const isSevereDrought = moist < 0.20;
        const isHostile = isHardFrost || isSnowBuried || isSevereDrought || elev >= 1100.0 || slp >= 0.45;

        // 2. Dormant or Withered state
        if (stage === PlantainStage.Dormant || stage === PlantainStage.Withered) {
          // Collapse remaining withered brown litter cleanly into dormancy
          if (stage === PlantainStage.Withered) {
            const decayRate = isSnowBuried ? 0.28 : 0.11;
            cover = Math.max(0, cover - decayRate * dtDays);
            if (cover <= 0.025 || isSnowBuried) {
              cover = 0;
              stage = PlantainStage.Dormant;
            }
          } else {
            cover = 0;
          }

          // Multi-year perennial turnover: rootstock gradually weakens over winters/droughts
          // unless replenished by successful seeding; seedbank decays slowly in soil
          const rootDecay = isSevereDrought || suit < 0.08 ? 0.015 : 0.0042;
          root = Math.max(0, root - rootDecay * dtDays);
          const seedDecay = elev < 5.0 || slp >= 0.44 ? 0.012 : 0.0014;
          seed = Math.max(0, seed - seedDecay * dtDays);

          // Post-senescence refractory / vernalization reset:
          // After completing a season (age >= 0.95), plants wait for cool winter chill (< 7°C / snow)
          // or a long dormant rest before waking up again next Spring.
          if (age > 0) {
            const chillReset = temp < 7.0 || isSnowBuried ? 0.18 : 0.022;
            age = Math.max(0, age - chillReset * dtDays);
          }

          // Spring Wake-Up / Germination driven by real weather (never hardcoded calendar dates)
          const canGerminate =
            stage === PlantainStage.Dormant &&
            age <= 0.04 &&
            !isHostile &&
            temp >= 9.0 &&
            moist > 0.30 &&
            suit >= 0.12 &&
            (root > 0.045 || seed > 0.055);

          if (canGerminate) {
            stage = PlantainStage.Sprout;
            age = 0.01;
            const fromRoot = root * 0.26;
            const fromSeed = seed * 0.18;
            cover = clamp(Math.max(0.08, fromRoot + fromSeed) * (0.55 + 0.45 * suit), 0.06, 0.32);
            // Germinating draws slightly from dormant seedbank to establish new perennial crown
            if (seed > 0.04) {
              const drawn = Math.min(seed, 0.08 * suit + 0.02);
              seed = Math.max(0, seed - drawn * 0.55);
              root = clamp(root + drawn * 0.72, 0, 1);
            }
          }
        } else {
          // 3. Living active stages: Sprout (1) -> Mature (2) -> Flowering (3) -> Seeding (4) -> Senescent (5)

          if (isHostile) {
            // Sudden hard frost, snow burial, or severe drought withers living foliage early before seeding
            const killRate = isSnowBuried ? 0.48 : isHardFrost ? 0.38 : 0.26;
            cover = Math.max(0, cover - killRate * dtDays);
            root = Math.max(0, root - (isSevereDrought ? 0.024 : 0.012) * dtDays);

            if (isSnowBuried && cover <= 0.04) {
              cover = 0;
              stage = PlantainStage.Dormant;
              age = 1.0;
            } else if (cover <= 0.16 || isHardFrost || isSevereDrought) {
              stage = PlantainStage.Withered;
              age = Math.max(age, 1.0);
              cover = Math.min(cover, 0.24);
            }
          } else {
            // Warmth + sunlight + moisture drive biological maturity clock
            const warmth = smoothstep(4.0, 21.0, temp) * (1.0 - smoothstep(30.0, 39.0, temp) * 0.45);
            const moistDrive = smoothstep(0.20, 0.56, moist);
            const sunDrive = clamp(0.42 + sun * 0.82, 0.35, 1.2);

            // ~50-65 warm days from Sprout (0.0) to full post-seeding collapse (1.0)
            if (age < 0.88) {
              const ageStep = (0.0045 + 0.0155 * warmth * sunDrive * moistDrive) * dtDays;
              age = Math.min(1.0, age + ageStep);
            } else {
              // Natural post-seeding ageing & senescence continues even in mild autumn weather,
              // accelerating as autumn cools below 12°C
              const coolAccel = smoothstep(13.0, 2.0, temp) * 0.026;
              age = Math.min(1.0, age + (0.0165 + coolAccel) * dtDays);
            }

            stage = stageFromAge(age);

            if (stage === PlantainStage.Withered) {
              cover = Math.min(cover, 0.24);
            } else if (stage === PlantainStage.Senescent) {
              // Stage 5: Natural yellowing & foliage thinning after dropping seeds
              const thinRate = (0.052 + smoothstep(11.0, 1.0, temp) * 0.065) * dtDays;
              cover = Math.max(0.06, cover - thinRate);
            } else {
              // Stages 1..4: Active foliage growth with realistic meadow-canopy shade competition
              // Dense tall meadow grass shades low-growing Broadleaf Plantain down to scattered foraging
              // pockets (~0.18-0.30), while disturbed/mowed/sparse ground gives Plantain a pioneer boost.
              const mDense = smoothstep(0.46, 0.80, this.meadowTurf[i]);
              const gTall = smoothstep(0.44, 0.78, this.grassMaturity[i]);
              const canopyShade = clamp(mDense * gTall, 0, 1);
              const pioneerOpen = clamp(
                smoothstep(0.48, 0.12, this.meadowTurf[i]) * 0.32 +
                  smoothstep(0.36, 0.15, this.grassMaturity[i]) * 0.26 +
                  smoothstep(0.22, 0.65, rFlow) * 0.14,
                0,
                0.55
              );

              const stageCap =
                stage === PlantainStage.Sprout
                  ? 0.42
                  : stage === PlantainStage.MatureRosette
                    ? 0.92
                    : stage === PlantainStage.Flowering
                      ? 1.0
                      : 0.90;
              const shadeCap = lerp(1.0, 0.25, canopyShade);
              const targetCover = clamp(
                suit * stageCap * shadeCap * (0.48 + 0.52 * Math.max(root, 0.25)) * (1.0 + pioneerOpen * 0.22),
                0.05,
                1.0
              );
              const shadeThrottle = lerp(1.0, 0.28, canopyShade) * (1.0 + pioneerOpen * 0.55);
              const growRate = (0.045 + 0.115 * warmth * moistDrive * sunDrive) * shadeThrottle * dtDays;
              if (cover < targetCover) {
                cover = lerp(cover, targetCover, clamp(growRate, 0, 0.65));
              } else {
                const crowdRate = (0.04 + canopyShade * 0.055) * dtDays;
                cover = lerp(cover, targetCover, clamp(crowdRate, 0, 0.42));
              }

              // Stage 4 (Seeding): replenish local seedbank, fortify rootstock, and disperse seeds
              if (stage === PlantainStage.Seeding && cover > 0.06) {
                const seedProd = cover * (0.55 + 0.45 * suit) * dtDays;
                seed = clamp(seed + seedProd * 0.11, 0, 1);
                root = clamp(root + seedProd * 0.055 * lerp(1.0, 0.45, canopyShade), 0, 1);

                // A. Wind-biased dispersal into downwind neighbor cells
                const vx = windVx[i];
                const vz = windVz[i];
                const wSpd = Math.hypot(vx, vz);
                if (wSpd > 0.4) {
                  const invW = 1.0 / wSpd;
                  const dx1 = Math.round(vx * invW);
                  const dz1 = Math.round(vz * invW);
                  const windStrength = clamp(wSpd / 11.0, 0.28, 1.45);
                  const windDrop = seedProd * 0.038 * windStrength;

                  const tx1 = x + dx1;
                  const tz1 = z + dz1;
                  if ((dx1 !== 0 || dz1 !== 0) && inBounds(tx1, tz1)) {
                    const ti1 = idx(tx1, tz1);
                    if (elevation[ti1] > 2.0) {
                      seedDelta[ti1] += windDrop;
                    }
                  }
                  // Strong gusts carry lightweight seeds a second cell downwind
                  if (wSpd > 6.5) {
                    const tx2 = x + dx1 * 2;
                    const tz2 = z + dz1 * 2;
                    if ((dx1 !== 0 || dz1 !== 0) && inBounds(tx2, tz2)) {
                      const ti2 = idx(tx2, tz2);
                      if (elevation[ti2] > 2.0) {
                        seedDelta[ti2] += windDrop * 0.42;
                      }
                    }
                  }
                }

                // B. Hydrochory: river runoff carries seeds downstream along riverDownhill
                if (rFlow >= 0.18) {
                  const di = riverDownhill[i];
                  if (di >= 0 && elevation[di] > 2.0) {
                    const flowStrength = clamp(rFlow, 0.25, 1.8);
                    seedDelta[di] += seedProd * 0.062 * flowStrength;
                    // Also wash a small fraction onto the downstream river's next bank cell
                    const di2 = riverDownhill[di];
                    if (di2 >= 0 && elevation[di2] > 2.0) {
                      seedDelta[di2] += seedProd * 0.024 * flowStrength;
                    }
                  }
                }

                // C. Gentle short-range local spread to cardinal neighbors
                const localSpread = seedProd * 0.008;
                if (x > 0 && elevation[i - 1] > 2.0) seedDelta[i - 1] += localSpread;
                if (x < n - 1 && elevation[i + 1] > 2.0) seedDelta[i + 1] += localSpread;
                if (z > 0 && elevation[i - n] > 2.0) seedDelta[i - n] += localSpread;
                if (z < n - 1 && elevation[i + n] > 2.0) seedDelta[i + n] += localSpread;
              }
            }
          }
        }

        coverArr[i] = cover;
        rootArr[i] = root;
        seedArr[i] = seed;
        ageArr[i] = age;
        stageArr[i] = stage;
      }
    }

    // Apply dispersed seed deposits cleanly across all land cells
    for (let i = 0; i < this.count; i++) {
      const ds = seedDelta[i];
      if (ds > 0 && elevation[i] > 2.0) {
        seedArr[i] = clamp(seedArr[i] + ds, 0, 1);
      }
    }

    // Step emergent freshwater Cattails (Typha latifolia) lifecycle & long-range wind/water dispersal
    this.stepCattails(dtDays, airTempC, soilMoisture, snowDepthCm, cloudCover, windVx, windVz, baseSun);

    // Step living ground-cover turf guilds, coastal dune sand dynamics, dry thatch & 4-neighbour spread
    this.stepTurfChannels(dtDays, airTempC, soilMoisture, snowDepthCm, cloudCover, windVx, windVz, baseSun);

    this.version++;
  }

  /**
   * Advances emergent freshwater Cattails (Typha latifolia) along ponds, lakeshores, marshes,
   * and wide slow inland rivers: Spring Shoots -> Tall Blades -> Pollen Spike -> Brown Cigar Head
   * -> Bursting Fluff (long-range wind + river dispersal) -> Standing Winter Reeds persisting
   * through winter snow until spring thaw refreshes them from perennial underwater rhizomes.
   */
  private stepCattails(
    dtDays: number,
    airTempC: Float32Array,
    soilMoisture: Float32Array,
    snowDepthCm: Float32Array,
    cloudCover: Float32Array,
    windVx: Float32Array,
    windVz: Float32Array,
    baseSun: number
  ): void {
    const n = this.size;
    const { elevation, slope, riverFlow, riverDownhill } = this.world;
    const wetMask = this.freshwaterWetlandMask;
    const coverArr = this.cattailCover;
    const rhizArr = this.cattailRhizome;
    const ageArr = this.cattailAge;
    const stageArr = this.cattailStage;
    const seedDelta = this.cattailSeedDelta;
    seedDelta.fill(0);

    for (let z = 0; z < n; z++) {
      const row = z * n;
      for (let x = 0; x < n; x++) {
        const i = row + x;
        const wetBase = wetMask[i];

        // Strictly exclude saltwater ocean/beaches, dry hillsides, alpine peaks, and steep rapids
        if (wetBase <= 0.02 || elevation[i] <= 2.2 || elevation[i] >= 1350.0) {
          if (coverArr[i] !== 0 || rhizArr[i] !== 0 || stageArr[i] !== CattailStage.Dormant) {
            coverArr[i] = 0;
            rhizArr[i] = 0;
            ageArr[i] = 0;
            stageArr[i] = CattailStage.Dormant;
          }
          continue;
        }

        let cover = coverArr[i];
        let rhiz = rhizArr[i];
        let age = ageArr[i];
        let stage = stageArr[i] as CattailStage;

        if (cover <= 0.0001 && rhiz <= 0.0001) {
          if (stage !== CattailStage.Dormant) stageArr[i] = CattailStage.Dormant;
          continue;
        }

        const temp = airTempC[i];
        const moist = soilMoisture[i];
        const snow = snowDepthCm[i];
        const slp = slope[i];
        const rFlow = riverFlow[i];
        const vx = windVx[i];
        const vz = windVz[i];
        const wSpd = Math.hypot(vx, vz);
        const suit = computeCattailSuitability(elevation[i], slp, moist, wetBase);
        const sun = baseSun * (1.0 - cloudCover[i] * 0.48);

        const isImmatureFreeze = temp < -2.0 || snow > 4.0;
        const isEarlyFrost = temp < 1.0 || snow > 2.5;
        const isDeepWinter = temp < -4.5 || snow > 14.0;
        const isDriedOut = moist < 0.28 || suit < 0.06;

        if (stage === CattailStage.Dormant || stage === CattailStage.WinterReeds) {
          // Winter chill / snowpack resets seasonal phenology clock so spring thaw triggers fresh shoots
          if (age > 0) {
            const chillReset = temp < 5.5 || snow > 2.0 ? 0.22 : 0.025;
            age = Math.max(0, age - chillReset * dtDays);
          }

          if (isDriedOut) {
            // Permanent die-out only if a pond or river dries out for consecutive seasons
            rhiz = Math.max(0, rhiz - 0.015 * dtDays);
            cover = Math.max(0, cover - 0.022 * dtDays);
            if (rhiz <= 0.02 && cover <= 0.04) {
              rhiz = 0;
              cover = 0;
              stage = CattailStage.Dormant;
              age = 0;
            }
          } else {
            // Standing winter reeds weather very slowly in winter winds/ice while underwater rhizomes survive
            if (stage === CattailStage.WinterReeds) {
              const weatherLoss = snow > 45 ? 0.006 : 0.0022;
              cover = Math.max(0.18 * rhiz, cover - weatherLoss * dtDays);
            } else {
              cover = 0;
            }
            rhiz = Math.max(0, rhiz - 0.0012 * dtDays);

            // Cool-climate-adapted spring wake-up (>= 6°C shallow water thaw & snow clear)
            const canWake = age <= 0.05 && temp >= 6.0 && snow <= 2.5 && suit >= 0.12 && rhiz > 0.05;
            if (canWake) {
              stage = CattailStage.SpringShoots;
              age = 0.02;
              cover = clamp(Math.max(cover * 0.52, rhiz * 0.36 * (0.65 + 0.35 * suit)), 0.14, 0.48);
            }
          }
        } else {
          // Active growing & autumn shedding stages:
          // SpringShoots (1) -> TallBlades (2) -> PollenSpike (3) -> BrownHead (4) -> BurstingFluff (5)
          if (isDriedOut) {
            // Severe wetland drought dries stalks into standing dead reeds & steadily weakens rhizomes
            rhiz = Math.max(0, rhiz - 0.020 * dtDays);
            cover = Math.max(0.12, cover - 0.042 * dtDays);
            if (rhiz < 0.20 || moist < 0.20) {
              stage = CattailStage.WinterReeds;
              age = 1.0;
            }
          } else if (stage <= CattailStage.PollenSpike && isImmatureFreeze) {
            // Hard frost before mature seed heads form freezes tender stalks into standing winter reeds
            stage = CattailStage.WinterReeds;
            age = Math.max(age, 1.0);
            cover = clamp(Math.max(cover * 0.88, 0.28 * rhiz), 0.22, 0.92);
          } else {
            // Cool-climate-adapted warmth curve so boreal summers (11-14°C) reliably reach BrownHead & BurstingFluff
            const warmth = smoothstep(3.5, 16.5, temp) * (1.0 - smoothstep(32.0, 40.0, temp) * 0.30);
            const sunDrive = clamp(0.50 + sun * 0.72, 0.42, 1.16);
            const wetDrive = smoothstep(0.28, 0.58, moist);

            if (stage === CattailStage.BrownHead && isEarlyFrost && age >= 0.54) {
              // Early autumn frost/light snow naturally splits mature brown cigars into Bursting Fluff
              // instead of snapping straight to winter reeds
              age = Math.max(age, 0.79);
            } else if (age < 0.78) {
              // Reaches PollenSpike by early-to-mid Summer and holds a long unmissable BrownHead window
              const ageStep = (0.0046 + 0.0124 * warmth * sunDrive * wetDrive) * dtDays;
              age = Math.min(0.78, age + ageStep);
            }

            if (age >= 0.78) {
              // Bursting Fluff lingers through cool autumn, early frost, and light snow;
              // brisk winds and deep winter blizzards gradually strip heads down to WinterReeds
              const windStrip = smoothstep(4.5, 15.0, wSpd) * 0.018;
              const coldStrip = smoothstep(8.0, -4.5, temp) * 0.010;
              const snowStrip = smoothstep(3.0, 18.0, snow) * 0.018;
              const deepWinterStrip = isDeepWinter ? 0.036 : 0.0;
              const fluffStep = (0.0085 + windStrip + coldStrip + snowStrip + deepWinterStrip) * dtDays;
              age = Math.min(1.0, age + fluffStep);
            }

            stage = cattailStageFromAge(age);

            if (stage === CattailStage.WinterReeds) {
              // After bursting fluff finishes, tattered pale-tan reeds remain standing into winter
              cover = clamp(Math.max(cover * 0.90, 0.28 * rhiz), 0.24, 0.92);
            } else {
              const stageCap =
                stage === CattailStage.SpringShoots
                  ? 0.48
                  : stage === CattailStage.TallBlades
                    ? 0.92
                    : stage === CattailStage.PollenSpike
                      ? 0.98
                      : stage === CattailStage.BrownHead
                        ? 1.0
                        : 0.90;
              const targetCover = clamp(
                suit * stageCap * (0.45 + 0.55 * Math.max(rhiz, 0.30)),
                0.14,
                1.0
              );
              const growRate =
                stage === CattailStage.BurstingFluff
                  ? 0.035 * dtDays
                  : (0.055 + 0.125 * warmth * wetDrive * sunDrive) * dtDays;
              cover = lerp(cover, targetCover, clamp(growRate, 0, 0.62));
              // Healthy summer stands replenish underwater rhizome mats
              if (stage >= CattailStage.TallBlades && stage <= CattailStage.BrownHead) {
                rhiz = clamp(rhiz + 0.022 * suit * warmth * dtDays, 0, 1);
              }

              // Stage 5 (Bursting Fluff): long-range wind-borne cottony fluff & river hydrochory dispersal
              if (stage === CattailStage.BurstingFluff && cover > 0.10) {
                const fluffProd = cover * (0.55 + 0.45 * suit) * dtDays;

                // A. Long-range downwind fluff drift (up to 4 macro cells in brisk wind)
                if (wSpd > 0.5) {
                  const invW = 1.0 / wSpd;
                  const dirX = vx * invW;
                  const dirZ = vz * invW;
                  const maxSteps = wSpd > 10.0 ? 4 : wSpd > 5.5 ? 3 : 2;
                  const windFactor = clamp(wSpd / 10.0, 0.32, 1.55);
                  for (let step = 1; step <= maxSteps; step++) {
                    const tx = x + Math.round(dirX * step);
                    const tz = z + Math.round(dirZ * step);
                    if (!inBounds(tx, tz)) break;
                    const ti = idx(tx, tz);
                    if (wetMask[ti] > 0.05) {
                      const decay = step === 1 ? 1.0 : step === 2 ? 0.68 : step === 3 ? 0.42 : 0.25;
                      seedDelta[ti] += fluffProd * 0.068 * windFactor * decay;
                    }
                  }
                }

                // B. Downstream river hydrochory (carries floating seeds & rhizome fragments along slow bends)
                if (rFlow >= 0.22) {
                  let curD = riverDownhill[i];
                  for (let hop = 0; hop < 3 && curD >= 0; hop++) {
                    if (wetMask[curD] > 0.05) {
                      const hopScale = hop === 0 ? 1.0 : hop === 1 ? 0.55 : 0.28;
                      seedDelta[curD] += fluffProd * 0.075 * clamp(rFlow, 0.3, 1.6) * hopScale;
                    }
                    curD = riverDownhill[curD];
                  }
                }

                // C. Local rhizome/fluff spread along contiguous shoreline margins
                const localSpread = fluffProd * 0.018;
                if (x > 0 && wetMask[i - 1] > 0.05) seedDelta[i - 1] += localSpread;
                if (x < n - 1 && wetMask[i + 1] > 0.05) seedDelta[i + 1] += localSpread;
                if (z > 0 && wetMask[i - n] > 0.05) seedDelta[i - n] += localSpread;
                if (z < n - 1 && wetMask[i + n] > 0.05) seedDelta[i + n] += localSpread;
              }
            }
          }
        }

        coverArr[i] = cover;
        rhizArr[i] = rhiz;
        ageArr[i] = age;
        stageArr[i] = stage;
      }
    }

    // Apply wind/water dispersed cattail fluff to colonise suitable empty ponds & slow river bends
    for (let i = 0; i < this.count; i++) {
      const ds = seedDelta[i];
      if (ds > 0 && wetMask[i] > 0.05 && soilMoisture[i] >= 0.30) {
        rhizArr[i] = clamp(rhizArr[i] + ds, 0, 1);
      }
    }
  }

  /**
   * Advances the 4 living ground-cover turf guilds, seasonal turfVitality, grassMaturity,
   * coastal dune sand accretion/wind blowouts (duneSandOffset), and dry late-summer thatch.
   */
  private stepTurfChannels(
    dtDays: number,
    airTempC: Float32Array,
    soilMoisture: Float32Array,
    snowDepthCm: Float32Array,
    cloudCover: Float32Array,
    windVx: Float32Array,
    windVz: Float32Array,
    baseSun: number
  ): void {
    const n = this.size;
    const { elevation, slope, riverFlow } = this.world;
    const mArr = this.meadowTurf;
    const tArr = this.tundraTurf;
    const dArr = this.duneTurf;
    const sArr = this.steppeTurf;
    const vitArr = this.turfVitality;
    const matArr = this.grassMaturity;
    const sandArr = this.duneSandOffset;
    const thatchArr = this.dryThatch;
    const mNext = this.meadowNext;
    const tNext = this.tundraNext;
    const dNext = this.duneNext;
    const sNext = this.steppeNext;
    const sandDelta = this.sandDelta;
    const sandNext = this.sandNext;
    const coastalMask = this.coastalRimMask;
    sandDelta.fill(0);

    const spreadCoeff = clamp(0.055 * dtDays, 0, 0.32);
    const growBase = clamp(0.038 * dtDays, 0, 0.28);
    const dieBase = clamp(0.030 * dtDays, 0, 0.28);
    const vitRate = clamp(0.095 * dtDays, 0, 0.45);
    let maxSandStepChange = 0;

    for (let z = 0; z < n; z++) {
      const row = z * n;
      const zm = z > 0 ? (z - 1) * n : row;
      const zp = z < n - 1 ? (z + 1) * n : row;

      for (let x = 0; x < n; x++) {
        const i = row + x;
        const elev = elevation[i];

        if (elev <= 0.6) {
          mNext[i] = 0;
          tNext[i] = 0;
          dNext[i] = 0;
          sNext[i] = 0;
          vitArr[i] = 0;
          matArr[i] = 0;
          sandArr[i] = 0;
          thatchArr[i] = 0;
          continue;
        }

        const xm = x > 0 ? x - 1 : 0;
        const xp = x < n - 1 ? x + 1 : n - 1;
        const iL = row + xm;
        const iR = row + xp;
        const iU = zm + x;
        const iD = zp + x;

        const temp = airTempC[i];
        const moist = soilMoisture[i];
        const snow = snowDepthCm[i];
        const slp = slope[i];
        const rFlow = riverFlow[i];
        const vx = windVx[i];
        const vz = windVz[i];
        const windSpd = Math.hypot(vx, vz);
        const sun = baseSun * (1.0 - cloudCover[i] * 0.48);
        const sunFactor = clamp(0.48 + sun * 0.75, 0.35, 1.15);

        const targets = computeTurfTargets(
          elev,
          slp,
          temp,
          moist,
          rFlow,
          coastalMask[i] === 1,
          snow
        );

        const snowDormant = snow > 3.0;
        const hardFreeze = temp < -3.5;

        // 4-neighbour average supply lets scarred or bare suitable tiles regrow organically from neighbours
        const mNeigh = 0.25 * (mArr[iL] + mArr[iR] + mArr[iU] + mArr[iD]);
        const tNeigh = 0.25 * (tArr[iL] + tArr[iR] + tArr[iU] + tArr[iD]);
        const dNeigh = 0.25 * (dArr[iL] + dArr[iR] + dArr[iU] + dArr[iD]);
        const sNeigh = 0.25 * (sArr[iL] + sArr[iR] + sArr[iU] + sArr[iD]);

        const updateGuild = (
          cur: number,
          neigh: number,
          target: number,
          coldTolerant: boolean,
          coloniseScale = 1.0
        ): number => {
          if (snowDormant && !coldTolerant) {
            // Heavy snowpack gently suppresses exposed blades but preserves dormant sod beneath
            const snowLoss = snow > 65 ? dieBase * 0.35 : dieBase * 0.08;
            return clamp(cur - snowLoss * cur, 0, 1);
          }
          if (target > cur) {
            // Require either local remnant sod or neighbouring turf to colonise bare scarred ground
            const coloniseDrive = clamp(cur * 1.35 + neigh * 1.25 + 0.015, 0, 1) * coloniseScale;
            const activeTemp = coldTolerant
              ? smoothstep(-2.5, 5.0, temp)
              : smoothstep(3.0, 14.0, temp);
            const gRate = growBase * sunFactor * activeTemp * coloniseDrive;
            const spread = Math.max(0, neigh - cur) * spreadCoeff * target * activeTemp * coloniseScale;
            return clamp(cur + (target - cur) * gRate + spread, 0, target);
          }
          // Thin back toward bare soil under drought, scouring rivers, steep cliffs, or unsuitable climate
          const stressMult = moist < 0.14 || hardFreeze || slp >= 0.56 ? 1.55 : 0.75;
          return clamp(cur - (cur - target) * dieBase * stressMult, 0, 1);
        };

        // Tundra moss/sedge recovers far more slowly when stripped bare; exposed dry windy steppe resists recolonisation until rain returns
        const tundraColonise = tArr[i] < 0.24 ? 0.42 : 0.78;
        const dryWindySteppe =
          sArr[i] < 0.24 && moist < 0.26 && windSpd > 7.5 ? 0.20 : 1.0;

        let nm = updateGuild(mArr[i], mNeigh, targets.meadow, false, 1.0);
        let nt = updateGuild(tArr[i], tNeigh, targets.tundra, true, tundraColonise);
        let nd = updateGuild(dArr[i], dNeigh, targets.dune, false, 1.0);
        let ns = updateGuild(sArr[i], sNeigh, targets.steppe, false, dryWindySteppe);

        // Keep total guild sum softly balanced so dominant climate guild wins cleanly
        const total = nm + nt + nd + ns;
        if (total > 1.15) {
          const inv = 1.15 / total;
          nm *= inv;
          nt *= inv;
          nd *= inv;
          ns *= inv;
        }

        mNext[i] = nm;
        tNext[i] = nt;
        dNext[i] = nd;
        sNext[i] = ns;

        // Coastal Dune Sand Trapping & Wind Blowouts (duneSandOffset in [-1.2m, +2.2m], bedrock untouched)
        if (coastalMask[i] === 1 && elev >= 1.0 && elev <= 16.0 && slp < 0.34 && snow <= 1.5) {
          const curSand = sandArr[i];
          if (windSpd > 6.0 && nd > 0.35) {
            // Dense marram/dune grass traps windblown sand, gradually raising soft dune hummocks
            const accreteDrive = smoothstep(6.0, 15.0, windSpd) * smoothstep(0.35, 0.85, nd);
            const headroom = clamp((2.2 - curSand) / 2.2, 0.05, 1.0);
            const gain = 0.058 * accreteDrive * headroom * dtDays;
            sandDelta[i] += gain;
          } else if (windSpd > 9.0 && nd < 0.34) {
            // Sparse/stripped coastal sand scours into a blowout depression during strong winds
            const bareFrac = 1.0 - smoothstep(0.06, 0.34, nd);
            const scourDrive = smoothstep(9.0, 17.5, windSpd) * bareFrac;
            const depthRoom = clamp((curSand + 1.2) / 2.2, 0.12, 1.0);
            const scour = 0.088 * scourDrive * depthRoom * dtDays;
            sandDelta[i] -= scour;

            // Push a fraction of loose windblown sand downwind into the adjacent land cell
            if (scour > 0.0002) {
              const invW = 1.0 / windSpd;
              const tx = x + Math.round(vx * invW);
              const tz = z + Math.round(vz * invW);
              if (inBounds(tx, tz)) {
                const ti = idx(tx, tz);
                if (elevation[ti] > 0.8 && elevation[ti] <= 28.0) {
                  sandDelta[ti] += scour * 0.56;
                }
              }
            }
          }
        }

        // Shared seasonal vitality: lush green in wet warm spring/summer -> warm straw in drought/autumn chill -> dormant in snow
        const moistGreen = smoothstep(0.14, 0.55, moist);
        const warmGreen =
          smoothstep(1.0, 11.5, temp) * (1.0 - smoothstep(28.5, 36.5, temp) * 0.45);
        const snowMute = 1.0 - smoothstep(1.5, 10.0, snow);
        const tundraFloor = nt * 0.42 * smoothstep(-2.0, 4.5, temp);
        const targetVit = clamp(Math.max(moistGreen * warmGreen, tundraFloor) * snowMute, 0, 1);
        vitArr[i] = lerp(vitArr[i], targetVit, vitRate);

        // Weather-driven seasonal grass height maturity (0..1)
        const totalTurf = nm + nt + nd + ns;
        let curMat = matArr[i];
        if (totalTurf < 0.03) {
          curMat = Math.max(0, curMat - 0.12 * dtDays);
        } else if (snow > 2.2 || temp < -1.5) {
          const winterFloor = 0.16;
          const dieRate = snow > 5.0 || temp < -4.0 ? 0.11 : 0.065;
          curMat = lerp(curMat, winterFloor, clamp(dieRate * dtDays, 0, 0.55));
        } else if (moist < 0.16) {
          curMat = Math.max(0.18, curMat - 0.012 * dtDays);
        } else if (temp <= 7.0) {
          const coolTarget = Math.min(curMat, Math.max(0.22, curMat - 0.014 * dtDays));
          curMat = coolTarget;
        } else {
          const riverFertility = smoothstep(0.08, 0.48, rFlow);
          const moistFertility = smoothstep(0.22, 0.72, moist);
          const meadowCap = nm * clamp(0.68 + moistFertility * 0.26 + riverFertility * 0.16, 0.45, 1.0);
          const duneCap = nd * clamp(0.76 + moistFertility * 0.24, 0.65, 1.0);
          const steppeCap = ns * clamp(0.38 + moistFertility * 0.24, 0.30, 0.62);
          const tundraCap = nt * 0.34;
          const heightCap = clamp(
            (meadowCap + duneCap + steppeCap + tundraCap) / Math.max(0.08, totalTurf),
            0.26,
            1.0
          );

          if (curMat < heightCap) {
            const warmthDrive = smoothstep(7.0, 19.5, temp) * (1.0 - smoothstep(31.0, 38.0, temp) * 0.45);
            const moistDrive = smoothstep(0.16, 0.60, moist);
            const fertBoost = 1.0 + riverFertility * 0.35 + (nd > nm ? 0.18 : 0);
            const growStep = 0.032 * warmthDrive * moistDrive * sunFactor * fertBoost * dtDays;
            curMat = Math.min(heightCap, curMat + growStep);
          } else {
            curMat = lerp(curMat, heightCap, clamp(0.025 * dtDays, 0, 0.35));
          }
        }
        matArr[i] = clamp(curMat, 0, 1);

        // Dry Thatch accumulation (wildfire-ready straw/thatch hook): builds when mature steppe/meadow
        // dries out during hot low-vitality spells, and slowly decomposes under wet rain or winter snowpack
        const thatchBiomass = clamp(ns * 1.15 + nm * 0.88, 0, 1) * clamp(0.30 + curMat * 0.70, 0, 1);
        const dryHeat = smoothstep(15.5, 27.0, temp) * (1.0 - smoothstep(0.16, 0.56, vitArr[i])) * smoothstep(0.38, 0.14, moist);
        let curThatch = thatchArr[i];
        if (dryHeat > 0.02 && thatchBiomass > 0.04 && snow <= 1.0) {
          curThatch = clamp(curThatch + 0.068 * dryHeat * thatchBiomass * dtDays, 0, 1);
        } else {
          // Moist decomposition & winter compaction gradually break down old thatch
          const decompRate = snow > 2.5 ? 0.028 : moist > 0.52 ? 0.024 : 0.008;
          curThatch = Math.max(0, curThatch - decompRate * dtDays);
        }
        thatchArr[i] = curThatch;
      }
    }

    // Apply dune sand deltas, lightly bury rival non-dune turf under rapid windblown sand deposition,
    // and gently smooth coastal sand neighbours so hummocks and blowouts stay softly rounded
    for (let i = 0; i < this.count; i++) {
      const ds = sandDelta[i];
      if (ds !== 0) {
        const prev = sandArr[i];
        const next = clamp(prev + ds, -1.2, 2.2);
        const diff = Math.abs(next - prev);
        if (diff > maxSandStepChange) maxSandStepChange = diff;
        sandArr[i] = next;

        // Rapid windblown sand piling onto a downwind cell lightly smothers rival non-dune turf
        if (ds > 0.008 && dNext[i] < 0.45) {
          const bury = clamp(ds * 2.4, 0, 0.25);
          mNext[i] = Math.max(0, mNext[i] - bury);
          tNext[i] = Math.max(0, tNext[i] - bury);
          sNext[i] = Math.max(0, sNext[i] - bury);
          this.plantainCover[i] = Math.max(0, this.plantainCover[i] - bury * 0.8);
        }
      }
    }

    // Gentle coastal sand lateral relaxation keeps dune hummocks rounded and prevents sharp spikes
    const sandSmooth = clamp(0.035 * dtDays, 0, 0.16);
    if (sandSmooth > 0.0001) {
      sandNext.set(sandArr);
      for (let z = 1; z < n - 1; z++) {
        const row = z * n;
        for (let x = 1; x < n - 1; x++) {
          const i = row + x;
          if (coastalMask[i] !== 1) continue;
          const avg = 0.25 * (sandArr[i - 1] + sandArr[i + 1] + sandArr[i - n] + sandArr[i + n]);
          const smoothed = clamp(lerp(sandArr[i], avg, sandSmooth), -1.2, 2.2);
          sandNext[i] = smoothed;
        }
      }
      sandArr.set(sandNext);
    }

    this.duneDeltaAccum += maxSandStepChange;
    if (this.duneDeltaAccum >= 0.025) {
      this.duneDeltaAccum = 0;
      this.duneVersion++;
    }

    mArr.set(mNext);
    tArr.set(tNext);
    dArr.set(dNext);
    sArr.set(sNext);
  }
}
