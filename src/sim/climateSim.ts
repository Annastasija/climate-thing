// Headless interacting weather & climate simulation engine (128x128 grid).
// Simulates wind deflection, evaporation, advection, diffusion, adiabatic cooling,
// clouds, precipitation, rain shadows, Foehn warming, snowpack, and soil runoff.
// Zero React or Three.js imports.

import { BiomeId, BIOMES, classifyBiome } from './biomes';
import { FloraSim } from './floraSim';
import { clamp, lerp, smoothstep } from './noise';
import { CELL_SIZE, GRID_SIZE, WorldGrid, idx, recomputeTopography } from './worldGen';

export const DAYS_PER_SEASON = 28;
export const SEASONS_PER_YEAR = 4;
export const DAYS_PER_YEAR = DAYS_PER_SEASON * SEASONS_PER_YEAR; // 112
export const SEASON_NAMES = ['Spring', 'Summer', 'Autumn', 'Winter'] as const;
export type SeasonName = (typeof SEASON_NAMES)[number];

export interface CalendarState {
  year: number;
  seasonIndex: number;
  seasonName: SeasonName;
  dayOfSeason: number;
  dayOfYear: number;
  hourOfDay: number;
  totalHours: number;
  seasonPhase: number;
  sunElevationSin: number;
}

export class ClimateSim {
  public readonly world: WorldGrid;
  public readonly size = GRID_SIZE;
  private readonly count = GRID_SIZE * GRID_SIZE;

  public totalHours = 0;

  public readonly potentialTempC: Float32Array;
  public readonly airTempC: Float32Array;
  public readonly humidityQ: Float32Array;
  public readonly relHumidity: Float32Array;
  public readonly cloudCover: Float32Array;
  public readonly precipRate: Float32Array;
  public readonly windVx: Float32Array;
  public readonly windVz: Float32Array;

  public readonly snowDepthCm: Float32Array;
  public readonly soilMoisture: Float32Array;
  public readonly runoff: Float32Array;
  /** Active storm/runoff soil erosion intensity on slopes & riverbanks (0..1), strongly reduced by meadow root armour */
  public readonly soilErosion: Float32Array;

  public readonly annualTempC: Float32Array;
  public readonly annualPrecipMm: Float32Array;
  public readonly annualMoisture: Float32Array;
  public readonly biomes: Uint8Array;
  public readonly flora: FloraSim;

  private readonly nextTheta: Float32Array;
  private readonly nextQ: Float32Array;
  private readonly nextCloud: Float32Array;

  private hoursSinceRunoffUpdate = 0;
  private maxWindSpeed = 12.0;

  constructor(world: WorldGrid) {
    this.world = world;
    const c = this.count;

    this.potentialTempC = new Float32Array(c);
    this.airTempC = new Float32Array(c);
    this.humidityQ = new Float32Array(c);
    this.relHumidity = new Float32Array(c);
    this.cloudCover = new Float32Array(c);
    this.precipRate = new Float32Array(c);
    this.windVx = new Float32Array(c);
    this.windVz = new Float32Array(c);

    this.snowDepthCm = new Float32Array(c);
    this.soilMoisture = new Float32Array(c);
    this.runoff = new Float32Array(c);
    this.soilErosion = new Float32Array(c);

    this.annualTempC = new Float32Array(c);
    this.annualPrecipMm = new Float32Array(c);
    this.annualMoisture = new Float32Array(c);
    this.biomes = new Uint8Array(c);

    this.nextTheta = new Float32Array(c);
    this.nextQ = new Float32Array(c);
    this.nextCloud = new Float32Array(c);
    this.flora = new FloraSim(world);

    this.initializeState();
  }

  private initializeState(): void {
    const { elevation, seaSurfaceTempC } = this.world;
    for (let i = 0; i < this.count; i++) {
      const h = Math.max(0, elevation[i]);
      const sst = seaSurfaceTempC[i];
      this.potentialTempC[i] = sst;
      const t = sst - (h / 1000) * 7.2;
      this.airTempC[i] = t;
      const qs = saturationQ(t, h);
      const rh = elevation[i] <= 0 ? 0.8 : 0.52;
      this.humidityQ[i] = qs * rh;
      this.relHumidity[i] = rh;
      this.cloudCover[i] = elevation[i] <= 0 ? 0.25 : 0.15;
      this.precipRate[i] = 0;
      this.soilMoisture[i] = elevation[i] <= 0 ? 1.0 : 0.42;
      this.snowDepthCm[i] = t < -1 && elevation[i] > 0 ? clamp((-t) * 18, 0, 240) : 0;
      this.soilErosion[i] = 0;
      this.windVx[i] = 8.0;
      this.windVz[i] = 0.0;
    }
    this.updateWindField(this.getCalendar());
  }

  public getCalendar(): CalendarState {
    const totalDaysFloat = this.totalHours / 24;
    const totalDays = Math.floor(totalDaysFloat);
    const year = Math.floor(totalDays / DAYS_PER_YEAR) + 1;
    const dayOfYear = ((totalDays % DAYS_PER_YEAR) + DAYS_PER_YEAR) % DAYS_PER_YEAR;
    const seasonIndex = Math.floor(dayOfYear / DAYS_PER_SEASON);
    const dayOfSeason = (dayOfYear % DAYS_PER_SEASON) + 1;
    const hourOfDay = ((this.totalHours % 24) + 24) % 24;
    const seasonPhase = ((dayOfYear + hourOfDay / 24) / DAYS_PER_YEAR) * Math.PI * 2;
    const solarDeclination = Math.sin(seasonPhase) * 0.34;
    const hourAngle = ((hourOfDay - 12) / 24) * Math.PI * 2;
    const sunElevationSin = clamp(
      Math.sin(0.68) * solarDeclination + Math.cos(0.68) * Math.cos(hourAngle) * 0.88,
      -1,
      1
    );
    return {
      year,
      seasonIndex,
      seasonName: SEASON_NAMES[seasonIndex],
      dayOfSeason,
      dayOfYear,
      hourOfDay,
      totalHours: this.totalHours,
      seasonPhase,
      sunElevationSin,
    };
  }

  public fastForwardOneYear(): void {
    const tempSum = new Float32Array(this.count);
    const precipSum = new Float32Array(this.count);
    const moistSum = new Float32Array(this.count);

    for (let d = 0; d < 14; d++) {
      this.stepInternal(24, true, true);
    }

    const annualScale = 365 / DAYS_PER_YEAR;
    const dailyPrecipHours = 2.8;
    for (let d = 0; d < DAYS_PER_YEAR; d++) {
      this.stepInternal(24, true, true);
      for (let i = 0; i < this.count; i++) {
        tempSum[i] += this.airTempC[i];
        precipSum[i] += this.precipRate[i] * dailyPrecipHours;
        moistSum[i] += this.soilMoisture[i];
      }
    }

    for (let i = 0; i < this.count; i++) {
      this.annualTempC[i] = tempSum[i] / DAYS_PER_YEAR;
      this.annualPrecipMm[i] = precipSum[i] * annualScale;
      this.annualMoisture[i] = moistSum[i] / DAYS_PER_YEAR;
      this.runoff[i] = clamp((this.annualPrecipMm[i] / 900) * (0.4 + 0.6 * this.annualMoisture[i]), 0.1, 4.0);
    }

    recomputeTopography(this.world, this.runoff);
    this.reclassifyBiomes();
    this.flora.seedInitialColonies(this.annualTempC, this.annualMoisture, this.soilMoisture);

    this.totalHours = 13 * 24 + 15.5;
    for (let h = 0; h < 3; h++) {
      this.stepInternal(1, false, true);
    }
    this.totalHours = 13 * 24 + 15.5;
    this.flora.warmUpSpring(
      this.airTempC,
      this.soilMoisture,
      this.snowDepthCm,
      this.cloudCover,
      this.windVx,
      this.windVz,
      14
    );
  }

  /**
   * Brief calendar-preserving 4-season climate re-sample after macro-terraforming so newly raised
   * or lowered mountain ranges immediately update annual climate stats and carve rain-shadow biomes.
   */
  public refreshClimateForTerraform(sampleDays = 24): void {
    const savedHours = this.totalHours;
    const stepsPerSeason = Math.max(4, Math.round(sampleDays / 4));
    const totalSamples = stepsPerSeason * 4;
    const tempSum = new Float32Array(this.count);
    const precipSum = new Float32Array(this.count);
    const moistSum = new Float32Array(this.count);
    const dailyPrecipHours = 2.8;

    // Sample across all 4 seasons (each covering a full synoptic cycle) without displacing calendar
    for (let s = 0; s < 4; s++) {
      const seasonStartHours = (s * DAYS_PER_SEASON + 6) * 24 + 12;
      this.totalHours = seasonStartHours;
      this.stepInternal(24, true, true);
      for (let d = 0; d < stepsPerSeason; d++) {
        this.stepInternal(24, true, true);
        for (let i = 0; i < this.count; i++) {
          tempSum[i] += this.airTempC[i];
          precipSum[i] += this.precipRate[i] * dailyPrecipHours;
          moistSum[i] += this.soilMoisture[i];
        }
      }
    }

    const annualScale = 365 / totalSamples;
    for (let i = 0; i < this.count; i++) {
      this.annualTempC[i] = tempSum[i] / totalSamples;
      this.annualPrecipMm[i] = precipSum[i] * annualScale;
      this.annualMoisture[i] = moistSum[i] / totalSamples;
      this.runoff[i] = clamp(
        (this.annualPrecipMm[i] / 900) * (0.4 + 0.6 * this.annualMoisture[i]),
        0.1,
        4.0
      );
    }

    recomputeTopography(this.world, this.runoff);
    this.reclassifyBiomes();
    this.flora.rebuildCoastalRimMask();

    // Restore exact calendar timestamp and run 2 quick live-weather settling steps
    this.totalHours = savedHours;
    this.stepInternal(1, false, true);
    this.stepInternal(1, false, true);
    this.totalHours = savedHours;
  }

  public reclassifyBiomes(): void {
    const { elevation, riverFlow, slope } = this.world;
    for (let i = 0; i < this.count; i++) {
      this.biomes[i] = classifyBiome(
        elevation[i],
        this.annualTempC[i],
        this.annualPrecipMm[i],
        this.annualMoisture[i],
        riverFlow[i],
        slope[i]
      );
    }
  }

  public stepHours(dtHours: number): void {
    if (dtHours <= 0) return;
    const maxSub = 6.0;
    let remaining = dtHours;
    while (remaining > 0.00001) {
      const h = Math.min(remaining, maxSub);
      this.stepInternal(h, h >= 12);
      remaining -= h;
    }

    this.hoursSinceRunoffUpdate += dtHours;
    if (this.hoursSinceRunoffUpdate >= 48) {
      this.hoursSinceRunoffUpdate = 0;
      recomputeTopography(this.world, this.runoff);
    }
  }

  public updateWindField(cal: CalendarState): void {
    const n = this.size;
    const { elevation, gradX, gradZ, seaSurfaceTempC } = this.world;
    const waveTime = cal.totalHours * 0.018;
    const seasonShift = Math.sin(cal.seasonPhase) * 4.2;
    const synopticCycle = Math.sin(cal.totalHours * 0.0092 + 0.5);
    const diurnalFactor = cal.sunElevationSin;
    let maxSpdSq = 1.0;

    // Precompute synoptic frontal wind surge per longitude column
    const colFrontWind = new Float32Array(n);
    for (let x = 0; x < n; x++) {
      const syn = sampleSynopticRegime(cal.totalHours, x, cal.seasonPhase);
      colFrontWind[x] = lerp(0.76, 1.36, syn.front);
    }

    for (let z = 0; z < n; z++) {
      const v = z / (n - 1);
      for (let x = 0; x < n; x++) {
        const u = x / (n - 1);
        const i = idx(x, z);
        const frontBoost = colFrontWind[x];

        const rossby = Math.sin(u * 4.8 - waveTime + v * 2.1) * 4.4;
        const trough = Math.cos(u * 3.2 - waveTime * 0.72 - v * 3.8) * 2.8;
        // Predominant westerlies with periodic summer/autumn onshore cyclonic swings along the east & south coasts
        const eastOnshore = u > 0.48 && synopticCycle < -0.15 ? (u - 0.48) * (-synopticCycle - 0.15) * 18.5 : 0;
        let vx = (6.8 + Math.cos(v * Math.PI * 2 - 0.6) * 1.6 + trough * 0.9 - eastOnshore) * frontBoost;
        let vz = (seasonShift * 0.78 + rossby * 0.92 + Math.sin(v * Math.PI - 0.5) * 1.2) * lerp(0.84, 1.24, (frontBoost - 0.76) / 0.60);

        const xm = x > 0 ? x - 1 : 0;
        const xp = x < n - 1 ? x + 1 : n - 1;
        const zm = z > 0 ? z - 1 : 0;
        const zp = z < n - 1 ? z + 1 : n - 1;
        const dtDx = this.airTempC[idx(xp, z)] - this.airTempC[idx(xm, z)];
        const dtDz = this.airTempC[idx(x, zp)] - this.airTempC[idx(x, zm)];
        const breezeScale = 0.08 + Math.max(0, diurnalFactor) * 0.14;
        vx += clamp(dtDx * breezeScale, -2.5, 2.5);
        vz += clamp(dtDz * breezeScale, -2.5, 2.5);

        const h = elevation[i];
        if (h > 0) {
          const gx = gradX[i];
          const gz = gradZ[i];
          const gSq = gx * gx + gz * gz;
          if (gSq > 0.002) {
            const gLen = Math.sqrt(gSq);
            const nx = gx / gLen;
            const nz = gz / gLen;
            const intoSlope = vx * nx + vz * nz;
            if (intoSlope > 0) {
              const block = clamp(gLen * 1.35 * (0.4 + h / 2800), 0, 0.58);
              vx -= nx * intoSlope * block;
              vz -= nz * intoSlope * block;
            }
          }

          const hAvgNS = 0.5 * (elevation[idx(x, zm)] + elevation[idx(x, zp)]);
          const saddle = clamp((hAvgNS - h) / 280, 0, 1);
          const venturi = 1 + saddle * 0.34;
          vx *= venturi;
          vz *= venturi;
        } else {
          const warmBoost = clamp((seaSurfaceTempC[i] - 10) * 0.04, -0.1, 0.25);
          vx *= 1.12 + warmBoost;
          vz *= 1.08 + warmBoost;
        }

        const friction = h > 0 ? lerp(0.86, 1.08, clamp(h / 2000, 0, 1)) : 1.0;
        const fvx = clamp(vx * friction, -24, 28);
        const fvz = clamp(vz * friction, -22, 22);
        this.windVx[i] = fvx;
        this.windVz[i] = fvz;
        const spdSq = fvx * fvx + fvz * fvz;
        if (spdSq > maxSpdSq) maxSpdSq = spdSq;
      }
    }
    this.maxWindSpeed = Math.sqrt(maxSpdSq);
  }

  private stepInternal(dtHours: number, dailyMeanMode: boolean, skipFlora = false): void {
    this.totalHours += dtHours;
    const cal = this.getCalendar();
    this.updateWindField(cal);

    const n = this.size;
    const { elevation, seaSurfaceTempC, gradX, gradZ, riverFlow } = this.world;

    const advectHours = dailyMeanMode ? Math.min(dtHours, 3.6) : Math.min(dtHours, 8.0);
    const totalAdvect = 0.145 * advectHours;
    const totalDiff = clamp(0.032 * Math.min(dtHours, 4.0), 0, 0.16);
    const seasonTempOffset = Math.sin(cal.seasonPhase) * 9.5;
    const insolationBase = dailyMeanMode
      ? clamp(0.42 + Math.sin(cal.seasonPhase) * 0.24, 0.14, 0.72)
      : clamp(cal.sunElevationSin, 0, 1);

    // Precompute travelling synoptic front/ridge regime per longitude column
    const colFront = new Float32Array(n);
    const colRidge = new Float32Array(n);
    for (let x = 0; x < n; x++) {
      const syn = sampleSynopticRegime(cal.totalHours, x, cal.seasonPhase);
      colFront[x] = syn.front;
      colRidge[x] = syn.ridge;
    }

    // Sub-step semi-Lagrangian advection so max displacement stays <= 1.5 grid cells
    // and strong winds never leapfrog narrow mountain ridges during fast-forward.
    const maxDisplacement = this.maxWindSpeed * totalAdvect;
    const advectSubSteps = Math.max(1, Math.min(12, Math.ceil(maxDisplacement / 1.48)));
    const subAdvect = totalAdvect / advectSubSteps;
    const subDiff = totalDiff / advectSubSteps;

    let srcTheta = this.potentialTempC;
    let srcQ = this.humidityQ;
    let srcCloud = this.cloudCover;
    let dstTheta = this.nextTheta;
    let dstQ = this.nextQ;
    let dstCloud = this.nextCloud;

    const nMinus1 = n - 1;
    const maxCoord = n - 1.0001;
    const waveTimeA = cal.totalHours * 0.036 + Math.sin(cal.totalHours * 0.011) * 1.8;

    for (let step = 0; step < advectSubSteps; step++) {
      for (let z = 0; z < n; z++) {
        const row = z * n;
        const rowM = (z > 0 ? z - 1 : 0) * n;
        const rowP = (z < nMinus1 ? z + 1 : nMinus1) * n;
        for (let x = 0; x < n; x++) {
          const i = row + x;
          const srcX = x - this.windVx[i] * subAdvect;
          const srcZ = z - this.windVz[i] * subAdvect;

          let advTheta: number;
          let advQ: number;
          let advCloud: number;

          if (srcX < 0 || srcX >= nMinus1 || srcZ < 0 || srcZ >= nMinus1) {
            const bx = srcX < 0 ? 0 : srcX > nMinus1 ? nMinus1 : srcX;
            const bz = srcZ < 0 ? 0 : srcZ > nMinus1 ? nMinus1 : srcZ;
            const bxInt = Math.round(bx);
            const bi = Math.round(bz) * n + bxInt;
            const fB = colFront[bxInt];
            const bandPulse = 0.5 + 0.5 * Math.sin(waveTimeA + (bz / n) * 4.4);
            const baseSst = seaSurfaceTempC[bi] + seasonTempOffset * 0.42;
            advTheta = baseSst + lerp(1.1, -1.6, fB) + (bandPulse - 0.5) * 1.8;

            // High-pressure clear spells: RH 0.34-0.52, clouds 0.00-0.15
            // Low-pressure storm fronts: RH 0.78-0.96, clouds 0.55-0.92
            const clearRh = 0.35 + 0.16 * bandPulse;
            const stormRh = 0.79 + 0.17 * bandPulse;
            const clearCloud = 0.14 * bandPulse;
            const stormCloud = 0.56 + 0.36 * bandPulse;
            const eastDryOffset = srcX >= nMinus1 ? -0.05 : 0.0;

            const inflowRh = clamp(lerp(clearRh, stormRh, fB) + eastDryOffset, 0.32, 0.96);
            advQ = saturationQ(advTheta, 0) * inflowRh;
            advCloud = clamp(lerp(clearCloud, stormCloud, fB) + eastDryOffset, 0.0, 0.94);
          } else {
            const fx = srcX < maxCoord ? srcX : maxCoord;
            const fz = srcZ < maxCoord ? srcZ : maxCoord;
            const x0 = fx | 0;
            const z0 = fz | 0;
            const tx = fx - x0;
            const tz = fz - z0;
            const omtX = 1 - tx;
            const omtZ = 1 - tz;
            const idx00 = z0 * n + x0;
            const idx10 = idx00 + 1;
            const idx01 = idx00 + n;
            const idx11 = idx01 + 1;
            const w00 = omtX * omtZ;
            const w10 = tx * omtZ;
            const w01 = omtX * tz;
            const w11 = tx * tz;

            advTheta = srcTheta[idx00] * w00 + srcTheta[idx10] * w10 + srcTheta[idx01] * w01 + srcTheta[idx11] * w11;
            advQ = srcQ[idx00] * w00 + srcQ[idx10] * w10 + srcQ[idx01] * w01 + srcQ[idx11] * w11;
            advCloud = srcCloud[idx00] * w00 + srcCloud[idx10] * w10 + srcCloud[idx01] * w01 + srcCloud[idx11] * w11;
          }

          const xm = x > 0 ? x - 1 : 0;
          const xp = x < nMinus1 ? x + 1 : nMinus1;
          const iL = row + xm;
          const iR = row + xp;
          const iU = rowM + x;
          const iD = rowP + x;

          const lapTheta = 0.25 * (srcTheta[iL] + srcTheta[iR] + srcTheta[iU] + srcTheta[iD]) - srcTheta[i];
          const lapQ = 0.25 * (srcQ[iL] + srcQ[iR] + srcQ[iU] + srcQ[iD]) - srcQ[i];
          const lapCloud = 0.25 * (srcCloud[iL] + srcCloud[iR] + srcCloud[iU] + srcCloud[iD]) - srcCloud[i];

          dstTheta[i] = advTheta + lapTheta * subDiff;
          const nq = advQ + lapQ * subDiff;
          dstQ[i] = nq > 0.05 ? nq : 0.05;
          const nc = advCloud + lapCloud * subDiff;
          dstCloud[i] = nc < 0 ? 0 : nc > 1 ? 1 : nc;
        }
      }

      if (step < advectSubSteps - 1) {
        const tT = srcTheta; srcTheta = dstTheta; dstTheta = tT;
        const tQ = srcQ; srcQ = dstQ; dstQ = tQ;
        const tC = srcCloud; srcCloud = dstCloud; dstCloud = tC;
      }
    }

    // Ensure final advected fields live in nextTheta/nextQ/nextCloud for physics pass
    if (dstTheta !== this.nextTheta) {
      this.nextTheta.set(dstTheta);
      this.nextQ.set(dstQ);
      this.nextCloud.set(dstCloud);
    }

    const dtPhys = dailyMeanMode ? Math.min(dtHours, 3.6) : Math.min(dtHours, 6.0);
    const relaxOcean = clamp(0.16 * dtPhys, 0, 0.72);
    const relaxLand = clamp(0.065 * dtPhys, 0, 0.45);

    for (let z = 0; z < n; z++) {
      const v = z / (n - 1);
      const latEquil = lerp(7.0, 18.8, v) + seasonTempOffset;

      for (let x = 0; x < n; x++) {
        const i = idx(x, z);
        const h = elevation[i];
        const isLand = h > 0;
        const elevKm = isLand ? h / 1000 : 0;

        let theta = this.nextTheta[i];
        let q = this.nextQ[i];
        let cloud = this.nextCloud[i];

        const fCol = colFront[x];
        const rCol = colRidge[x];

        const vx = this.windVx[i];
        const vz = this.windVz[i];
        const windSpeed = Math.hypot(vx, vz);

        const localSun = insolationBase * (1 - cloud * 0.68);
        const nightTrap = dailyMeanMode ? 0 : (1 - insolationBase) * cloud * 2.8;

        if (!isLand) {
          const sst = seaSurfaceTempC[i] + seasonTempOffset * 0.42;
          theta = lerp(theta, sst + localSun * 1.4, relaxOcean);
        } else {
          const moist = this.soilMoisture[i];
          const snowAlbedo = this.snowDepthCm[i] > 4 ? 0.52 : 0.0;
          const diurnalSwing = dailyMeanMode
            ? 0
            : (localSun - 0.34) * lerp(9.5, 4.8, moist) * (1 - snowAlbedo * 0.65);
          const snowCool = snowAlbedo * -4.2;
          const targetTheta = latEquil + diurnalSwing + nightTrap + snowCool;
          theta = lerp(theta, targetTheta, relaxLand);
        }

        const lapse = lerp(9.8, 6.0, clamp(cloud * 1.15, 0, 1));
        let airTemp = theta - elevKm * lapse;

        const lift = isLand ? vx * gradX[i] + vz * gradZ[i] : 0;
        if (lift > 0) {
          airTemp -= clamp(lift * 1.05, 0, 5.8);
        } else if (lift < 0) {
          airTemp += clamp(-lift * 0.48, 0, 3.2);
        }
        // Synoptic frontal lifting cools active low-pressure troughs; high-pressure ridges warm slightly via subsidence
        airTemp += rCol * 1.1 - fCol * (isLand ? 2.4 : 0.8);

        const mTurf = isLand ? this.flora.meadowTurf[i] : 0;
        const tTurf = isLand ? this.flora.tundraTurf[i] : 0;
        const dTurf = isLand ? this.flora.duneTurf[i] : 0;
        const sTurf = isLand ? this.flora.steppeTurf[i] : 0;
        const cCover = isLand ? this.flora.cattailCover[i] : 0;
        const gMat = isLand ? this.flora.grassMaturity[i] : 0;
        const totalTurf = clamp(mTurf + tTurf + dTurf + sTurf + cCover * 0.85, 0, 1);

        const qs = saturationQ(airTemp, isLand ? h : 0);
        if (!isLand) {
          const sst = seaSurfaceTempC[i] + seasonTempOffset * 0.42;
          const warmFactor = clamp(0.68 + (sst - 8) * 0.05, 0.35, 1.5);
          // High-pressure ridges keep marine air crisp (~0.45 RH); low-pressure troughs charge moist storm air (~0.94 RH)
          const targetOceanRh = lerp(0.44, 0.94, fCol);
          const marineTargetQ = qs * targetOceanRh;
          const marineRate = clamp((0.09 + windSpeed * 0.006) * warmFactor * dtPhys, 0, 0.72);
          q = lerp(q, marineTargetQ, marineRate);
          this.soilMoisture[i] = 1.0;
          this.snowDepthCm[i] = 0;
          this.soilErosion[i] = 0;
        } else {
          const deficit = Math.max(0, qs - q);
          const wetSource = clamp(this.soilMoisture[i] * 0.82 + Math.min(1, riverFlow[i]) * 0.75, 0.10, 1);
          const tempFactor = clamp((airTemp + 4) / 22, 0.06, 1.3);

          // Grass ecosystem moisture engineering:
          // - Tall mature meadowTurf shades soil, cutting daytime soilMoisture evaporation by up to ~35%
          // - Dense tundraTurf acts like an insulating moss/peat sponge
          // - Dense steppeTurf shields dry soils from wind desiccation, whereas stripped bare soil dries much faster in wind
          const meadowShade = clamp(mTurf * (0.45 + 0.55 * gMat), 0, 1);
          const tundraSponge = clamp(tTurf, 0, 1);
          const steppeShield = clamp(sTurf, 0, 1);
          const cattailShade = clamp(cCover, 0, 1);
          const windDesiccation =
            smoothstep(5.0, 14.0, windSpeed) *
            (1.0 - smoothstep(0.18, 0.48, this.soilMoisture[i])) *
            (1.0 - clamp(steppeShield * 1.15 + totalTurf * 0.65, 0, 1));
          const evapMod = clamp(
            (1.0 - meadowShade * 0.35 - tundraSponge * 0.18 - steppeShield * 0.16 - cattailShade * 0.28) *
              (1.0 + windDesiccation * 0.55),
            0.40,
            1.65
          );

          const evap = deficit * 0.065 * wetSource * tempFactor * (0.55 + localSun * 0.85) * dtPhys;
          q += evap * (0.82 + 0.18 * evapMod);
          this.soilMoisture[i] = clamp(this.soilMoisture[i] - evap * 0.0055 * evapMod, 0.04, 1.0);
        }

        const rhRaw = q / (qs || 0.1);
        const liftRate = lift > 0 ? clamp(lift * 0.16, 0, 0.46) : 0;
        // Over land: strict 0.74 condensation onset (0.64 on strong upslope lift > 0.22).
        // Over open ocean: higher 0.84 marine threshold keeps storm vapor intact until coastal landfall.
        const condThresh = !isLand ? 0.84 : lift > 0.22 ? 0.64 : 0.74;
        let condensed = 0;

        if (rhRaw > condThresh) {
          const excess = Math.max(0, q - qs * condThresh);
          const frontLift = fCol > 0.28 ? (fCol - 0.28) * 0.34 : 0;
          const rate = clamp((0.20 + liftRate * 1.05 + frontLift) * dtPhys, 0, 0.72);
          condensed = excess * rate;
          q -= condensed * (isLand ? 0.68 : 0.28);
          cloud = clamp(
            cloud + (condensed / (qs + 1.2)) * (isLand ? 2.45 : 1.25) + (liftRate * 0.24 + frontLift * 0.56) * dtPhys,
            0,
            1
          );
          theta += condensed * (isLand ? 0.12 : 0.03);
        } else {
          const leeSubside = lift < 0 ? clamp(-lift * 0.13, 0, 0.25) : 0;
          const ridgeSubside = rCol * 0.060;
          const dryness = clamp((condThresh - rhRaw) / 0.42, 0, 1);
          const marineFrontHold = !isLand && fCol > 0.35 ? lerp(1.0, 0.15, (fCol - 0.35) / 0.65) : 1.0;
          const dryEvapRate = lerp(0.055, 0.095, dryness) * marineFrontHold + leeSubside + ridgeSubside;
          const dryEvap = clamp(dryEvapRate * dtPhys, 0, 0.82);
          cloud = clamp(cloud - dryEvap, 0, 1);
        }

        // Pure cloud-driven precipitation: ZERO constant drizzle from scattered or dry overcast skies
        let precip = 0;
        const strongUpslope = lift > 0.25;
        const cloudThresh = strongUpslope ? 0.58 : 0.70;
        const rhThresh = strongUpslope ? 0.60 : 0.68;
        if (cloud > cloudThresh && rhRaw > rhThresh) {
          const overCloud = (cloud - cloudThresh) / (1.0 - cloudThresh);
          const overRh = clamp((rhRaw - rhThresh) / (1.0 - rhThresh) + 0.22, 0.22, 1.30);
          const oroBoost = lift > 0 ? 1.0 + clamp(lift * 0.45, 0, 1.15) : 0.90;
          const frontBoost = 0.75 + fCol * 0.55;
          const landConvergence = isLand ? 1.0 : 0.28;
          precip = clamp(
            Math.pow(overCloud, 1.32) * 8.6 * overRh * oroBoost * frontBoost * landConvergence * (0.48 + q / 14.5),
            0,
            16.0
          );
        }

        if (precip > 0) {
          // Punchy rain-out depletes cloud deck and humidity so storms exhaust themselves naturally
          const waterRemoved = precip * (isLand ? 0.042 : 0.014) * dtPhys;
          cloud = clamp(cloud - waterRemoved * 0.30, 0, 1);
          q = Math.max(0.05, q - waterRemoved * 0.19);

          if (precip > 0.4) {
            airTemp -= clamp(precip * 0.18, 0, 2.8);
          }
        }

        if (isLand) {
          const precipMmStep = precip * dtHours;
          let meltMm = 0;
          if (precipMmStep > 0) {
            if (airTemp <= 0.2) {
              this.snowDepthCm[i] = clamp(this.snowDepthCm[i] + precipMmStep * 0.85, 0, 480);
            } else {
              // Dense meadow root sponge slightly improves rainfall soil infiltration
              const infilBoost = 1.0 + clamp(mTurf, 0, 1) * 0.14;
              this.soilMoisture[i] = clamp(this.soilMoisture[i] + precipMmStep * 0.024 * infilBoost, 0, 1);
            }
          }

          if (airTemp > 0.5 && this.snowDepthCm[i] > 0) {
            // Dense tundra moss/sedge insulates ground, slowing snowpack melt by ~20-25%
            const meltInsul = 1.0 - clamp(tTurf, 0, 1) * 0.24;
            const meltCm = Math.min(
              this.snowDepthCm[i],
              (airTemp - 0.2) * (0.16 + localSun * 0.28) * meltInsul * dtHours
            );
            this.snowDepthCm[i] -= meltCm;
            meltMm = meltCm * 0.9;
            this.soilMoisture[i] = clamp(this.soilMoisture[i] + meltMm * 0.025, 0, 1);
          }

          // Cold tundra peat bog and cattail rhizome mats retain wetland/post-thaw moisture noticeably longer
          const drainRetention = clamp(
            1.0 - clamp(tTurf, 0, 1) * 0.42 - clamp(mTurf, 0, 1) * 0.16 - clamp(cCover, 0, 1) * 0.36,
            0.34,
            1.0
          );
          const drain = this.soilMoisture[i] * 0.0042 * drainRetention * dtHours;
          this.soilMoisture[i] = clamp(this.soilMoisture[i] - drain, 0.02, 1.0);

          // Riverbank, shoreline & slope erosion armour:
          // - dense meadowTurf cuts erosion up to ~65%
          // - dense emergent cattail rhizomes anchor silt & dampen runoff/shoreline erosion by up to ~70%
          const turfArmour = mTurf * 0.65 + dTurf * 0.52 + tTurf * 0.45 + sTurf * 0.38;
          const rootArmour = clamp(Math.max(turfArmour, clamp(cCover, 0, 1) * 0.70), 0, 0.72);
          const meltRate = meltMm / Math.max(0.25, dtHours);
          const slopeEnergy =
            (precip * 0.068 + meltRate * 0.045) *
            (0.35 + clamp(this.world.slope[i] * 2.6, 0, 1.8) + smoothstep(0.15, 0.9, riverFlow[i]) * 0.85);
          const stepErosion = clamp(slopeEnergy * (1.0 - rootArmour), 0, 1);
          this.soilErosion[i] = clamp(
            lerp(this.soilErosion[i], stepErosion, clamp(0.28 * dtPhys, 0.08, 0.75)),
            0,
            1
          );

          const instRunoff = clamp((precipMmStep + meltMm) * 0.08 + this.soilMoisture[i] * 0.5, 0.05, 5.0);
          this.runoff[i] = lerp(this.runoff[i], instRunoff, 0.08);

          if (riverFlow[i] > 0.2) {
            this.soilMoisture[i] = Math.max(this.soilMoisture[i], clamp(0.45 + riverFlow[i] * 0.32, 0.45, 0.92));
          } else if (this.flora.freshwaterWetlandMask[i] > 0.55) {
            // Direct inland lake-margin capillary seepage keeps all shores of a freshwater lake hydrated
            const lakeSeepFloor = clamp(0.38 + this.flora.freshwaterWetlandMask[i] * 0.14, 0.44, 0.52);
            this.soilMoisture[i] = Math.max(this.soilMoisture[i], lakeSeepFloor);
          }
        }

        this.potentialTempC[i] = clamp(theta, -35, 48);
        this.airTempC[i] = clamp(airTemp, -45, 48);
        this.humidityQ[i] = clamp(q, 0.05, 34);
        this.relHumidity[i] = clamp(this.humidityQ[i] / (saturationQ(this.airTempC[i], isLand ? h : 0) || 0.1), 0.03, 1.0);
        this.cloudCover[i] = cloud;
        this.precipRate[i] = precip;
      }
    }

    if (!skipFlora) {
      this.flora.stepHours(
        dtHours,
        this.airTempC,
        this.soilMoisture,
        this.snowDepthCm,
        this.cloudCover,
        this.windVx,
        this.windVz,
        dailyMeanMode ? insolationBase : cal.sunElevationSin,
        dailyMeanMode
      );
    }
  }

  public getBiomeInfo(biomeId: BiomeId) {
    return BIOMES[biomeId] ?? BIOMES[BiomeId.TemperateMeadow];
  }
}

/**
 * Computes travelling alternating synoptic high-pressure ridges and low-pressure storm fronts
 * over ~4-7 day irregular cycles so crisp clear spells alternate cleanly with organised fronts.
 */
function sampleSynopticRegime(
  totalHours: number,
  gridX: number,
  seasonPhase: number
): { front: number; ridge: number } {
  // ~78h west-to-east crossing matches grid advection speed so frontal air stays in phase with its trough
  const d = (totalHours - (gridX / GRID_SIZE) * 78.0) / 24.0;
  const w1 = Math.sin(d * ((Math.PI * 2) / 5.4) + 0.55);
  const w2 = Math.sin(d * ((Math.PI * 2) / 8.9) + 2.15);
  const w3 = Math.cos(d * ((Math.PI * 2) / 3.4) - 0.75);
  const seasonBias = Math.sin(seasonPhase) * 0.08;
  const raw = w1 * 0.60 + w2 * 0.28 + w3 * 0.16 + seasonBias;
  const front = clamp((-raw + 0.08) / 0.72, 0, 1);
  const ridge = clamp((raw - 0.06) / 0.70, 0, 1);
  return { front, ridge };
}

// Precomputed saturation vapor pressure (Tetens) & barometric pressure LUTs
const ES_MIN_T = -50;
const ES_MAX_T = 50;
const ES_STEPS = 400;
const ES_LUT = new Float32Array(ES_STEPS + 1);
for (let i = 0; i <= ES_STEPS; i++) {
  const t = ES_MIN_T + (i / ES_STEPS) * (ES_MAX_T - ES_MIN_T);
  ES_LUT[i] = 6.112 * Math.exp((17.67 * t) / (t + 243.5));
}

const P_MAX_H = 3000;
const P_STEPS = 300;
const P_LUT = new Float32Array(P_STEPS + 1);
for (let i = 0; i <= P_STEPS; i++) {
  const h = (i / P_STEPS) * P_MAX_H;
  P_LUT[i] = 1013.25 * Math.exp(-h / 8400);
}

export function saturationQ(tempC: number, elevationM: number): number {
  const tf = ((clamp(tempC, ES_MIN_T, ES_MAX_T) - ES_MIN_T) / (ES_MAX_T - ES_MIN_T)) * ES_STEPS;
  const ti = tf | 0;
  const es = ti >= ES_STEPS ? ES_LUT[ES_STEPS] : ES_LUT[ti] + (ES_LUT[ti + 1] - ES_LUT[ti]) * (tf - ti);

  const hf = (clamp(elevationM, 0, P_MAX_H) / P_MAX_H) * P_STEPS;
  const hi = hf | 0;
  const pressure = hi >= P_STEPS ? P_LUT[P_STEPS] : P_LUT[hi] + (P_LUT[hi + 1] - P_LUT[hi]) * (hf - hi);

  return clamp((622 * es) / Math.max(200, pressure - es), 0.15, 42);
}

export function computeWindChillC(tempC: number, windSpeedMs: number): number {
  const vKmh = windSpeedMs * 3.6;
  if (tempC > 10 || vKmh < 4.8) return tempC;
  const vp = Math.pow(vKmh, 0.16);
  return 13.12 + 0.6215 * tempC - 11.37 * vp + 0.3965 * tempC * vp;
}

export function windDirectionLabel(vx: number, vz: number): string {
  const fromDeg = (Math.atan2(-vx, vz) * 180) / Math.PI + 360;
  const dirs = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
  return dirs[Math.round(fromDeg / 45) % 8];
}

export function bilerp(arr: Float32Array, size: number, fx: number, fz: number): number {
  const x = clamp(fx, 0, size - 1.0001);
  const z = clamp(fz, 0, size - 1.0001);
  const x0 = Math.floor(x);
  const z0 = Math.floor(z);
  const x1 = x0 + 1;
  const z1 = z0 + 1;
  const tx = x - x0;
  const tz = z - z0;
  const r0 = arr[z0 * size + x0] * (1 - tx) + arr[z0 * size + x1] * tx;
  const r1 = arr[z1 * size + x0] * (1 - tx) + arr[z1 * size + x1] * tx;
  return r0 * (1 - tz) + r1 * tz;
}

export interface ExplainInput {
  elevation: number;
  slope: number;
  lift: number;
  airTempC: number;
  windSpeedMs: number;
  humidity: number;
  cloudCover: number;
  precipRate: number;
  isSnowing: boolean;
  snowDepthCm: number;
  soilMoisture: number;
  riverFlow: number;
  localSunlight: number;
  worldX: number;
  biome: BiomeId;
}

export function explainConditions(s: ExplainInput): string {
  const normX = s.worldX / (GRID_SIZE * CELL_SIZE);

  if (s.elevation <= 0) {
    if (normX < 0.28) {
      return 'Warm western current heats surface air and drives heavy evaporation eastward.';
    }
    if (normX > 0.72) {
      return 'Cold eastern current chills coastal air and suppresses local evaporation.';
    }
    return 'Open sea moderates air temperature and supplies steady moisture to passing winds.';
  }

  if (s.precipRate >= 2.2) {
    if (s.lift > 0.2) {
      return s.isSnowing
        ? 'Storm front forced upslope cools adiabatically, dumping heavy orographic snow.'
        : 'Storm front forced upslope cools adiabatically, dumping heavy orographic rain.';
    }
    return s.isSnowing
      ? 'Active low-pressure storm front drives heavy snowfall across freezing terrain.'
      : 'Active low-pressure storm front unleashes heavy rain, soaking soil and feeding runoff.';
  }

  if (s.precipRate >= 0.25) {
    if (s.lift > 0.18) {
      return s.isSnowing
        ? 'Moist frontal air lifting upslope condenses into steady mountain snowfall.'
        : 'Moist frontal air lifting upslope condenses into steady rain showers.';
    }
    return s.isSnowing
      ? 'Passing storm deck drops light snow below the freezing line.'
      : 'Passing storm front brings steady rain, cooling surface air and replenishing soil.';
  }

  if (s.cloudCover > 0.55 && s.precipRate < 0.2) {
    return s.localSunlight < 0.08
      ? 'Dry overcast night deck traps residual surface warmth without reaching rain saturation.'
      : 'Moody dry overcast cloud deck softens Nordic daylight without reaching rain saturation.';
  }

  if (s.lift < -0.25 && s.humidity < 0.56) {
    return 'Descending leeward air warms and dries out in the rain shadow behind peaks.';
  }

  if (s.biome === BiomeId.AridScrubDesert || (s.biome === BiomeId.RainShadowSteppe && s.humidity < 0.45)) {
    return 'Dry rain-shadow basin; western ridges stripped most moisture from incoming winds.';
  }

  if (s.elevation > 1550) {
    return s.snowDepthCm > 10
      ? 'High-altitude adiabatic cooling preserves deep snowpack and sharp wind chill.'
      : 'High elevation keeps air thin and cold; steep rock sheds moisture quickly.';
  }

  if (s.airTempC > 2 && s.snowDepthCm > 6) {
    return 'Above-freezing air is melting snowpack into saturated soil and river runoff.';
  }

  if (s.riverFlow > 0.45) {
    return 'Downhill drainage concentrates runoff here, keeping surrounding soil damp.';
  }

  if (s.cloudCover < 0.30 && s.localSunlight > 0.40) {
    return 'High-pressure ridge brings crisp clear skies and strong solar heating.';
  }

  if (s.cloudCover < 0.30 && s.localSunlight < 0.08) {
    return 'Crisp clear skies under high pressure let bare ground radiate heat rapidly.';
  }

  if (normX < 0.3 && s.humidity > 0.65) {
    return 'Warm western current feeds humid onshore air toward the coastal hills.';
  }

  if (s.windSpeedMs > 13.5) {
    return 'Strong frontal winds funnel and accelerate across exposed terrain, raising wind chill.';
  }

  return 'Calm conditions under steady continental airflow with balanced heat and moisture.';
}
