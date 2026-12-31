// Headless macro flora, seasonal ageing, senescence, and seedbank engine (128x128 grid).
// Phase 2 species 1: Broadleaf Plantain (Plantago major).
// Designed as a reusable flora simulation grid layer with zero Three.js or React imports.

import { clamp, hash2D, lerp, smoothstep } from './noise';
import { GRID_SIZE, WorldGrid, idx, inBounds } from './worldGen';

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

export interface FloraCellSnapshot {
  plantainCover: number;
  plantainRootstock: number;
  plantainSeedbank: number;
  plantainAge: number;
  plantainStage: PlantainStage;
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
 * Maps biological growing-season age (0..1) into the active vegetative/reproductive stage.
 */
function stageFromAge(age: number): PlantainStage {
  if (age < 0.20) return PlantainStage.Sprout;
  if (age < 0.50) return PlantainStage.MatureRosette;
  if (age < 0.72) return PlantainStage.Flowering;
  if (age < 0.88) return PlantainStage.Seeding;
  if (age < 1.0) return PlantainStage.Senescent;
  return PlantainStage.Withered;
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

  /** Incremented whenever flora state updates so 3D chunk instancing can sync cleanly */
  public version = 0;

  // Preallocated scratch buffer for synchronous wind/river seed dispersal (zero per-step GC)
  private readonly seedDelta: Float32Array;

  constructor(world: WorldGrid) {
    this.world = world;
    const c = this.count;
    this.plantainCover = new Float32Array(c);
    this.plantainRootstock = new Float32Array(c);
    this.plantainSeedbank = new Float32Array(c);
    this.plantainAge = new Float32Array(c);
    this.plantainStage = new Uint8Array(c);
    this.seedDelta = new Float32Array(c);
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

    for (let z = 0; z < n; z++) {
      for (let x = 0; x < n; x++) {
        const i = idx(x, z);
        const elev = elevation[i];
        if (elev <= 2.0 || elev >= 1100.0) continue;

        const moist = Math.max(annualMoisture[i], soilMoisture[i] * 0.92);
        const suit = computePlantainSuitability(elev, slope[i], moist, riverFlow[i]);
        if (suit < 0.22) continue;

        // Temperate climate preference: avoids polar tundra and scorching sterile flats
        const tempBand =
          smoothstep(-1.5, 5.5, annualTempC[i]) * (1.0 - smoothstep(23.5, 31.0, annualTempC[i]));
        if (tempBand < 0.15) continue;

        // Organic wild colonization patches (clustered along valleys and meadows rather than uniform)
        const patch = microNoise.fbm(x * 0.13 + 7.1, z * 0.13 - 11.4, 2) * 0.5 + 0.5;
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

    this.version++;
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
              // Stages 1..4: Active foliage growth toward habitat carrying capacity
              const stageCap =
                stage === PlantainStage.Sprout
                  ? 0.42
                  : stage === PlantainStage.MatureRosette
                    ? 0.94
                    : stage === PlantainStage.Flowering
                      ? 1.0
                      : 0.92;
              const targetCover = clamp(
                suit * stageCap * (0.48 + 0.52 * Math.max(root, 0.25)),
                0.06,
                1.0
              );
              const growRate = (0.045 + 0.115 * warmth * moistDrive * sunDrive) * dtDays;
              if (cover < targetCover) {
                cover = lerp(cover, targetCover, clamp(growRate, 0, 0.65));
              } else {
                cover = lerp(cover, targetCover, clamp(0.04 * dtDays, 0, 0.4));
              }

              // Stage 4 (Seeding): replenish local seedbank, fortify rootstock, and disperse seeds
              if (stage === PlantainStage.Seeding && cover > 0.06) {
                const seedProd = cover * (0.55 + 0.45 * suit) * dtDays;
                seed = clamp(seed + seedProd * 0.11, 0, 1);
                root = clamp(root + seedProd * 0.055, 0, 1);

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

    this.version++;
  }
}
