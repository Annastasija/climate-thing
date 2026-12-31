import test from 'node:test';
import assert from 'node:assert/strict';
import { Noise2D } from './noise';
import { GRID_SIZE, CELL_SIZE, generateWorld, idx, applyMacroTerraform } from './worldGen';
import { ClimateSim, DAYS_PER_YEAR, saturationQ } from './climateSim';
import { BiomeId } from './biomes';
import { TerrainEditStore, CHUNK_SEGMENTS, VERTEX_SPACING, MAX_EDIT_DELTA } from './terrainEdits';
import {
  sampleLakeBasin,
  sampleNaturalHeight,
  sampleRiverChannel,
  sampleWorldState,
} from './worldQuery';
import { CattailStage, FloraSim, PlantainStage } from './floraSim';

test('Noise2D is deterministic for identical seeds and varies for different seeds', () => {
  const a = new Noise2D('EPOCH-42');
  const b = new Noise2D('EPOCH-42');
  const c = new Noise2D('EPOCH-99');

  for (let i = 0; i < 10; i++) {
    const x = i * 1.37;
    const y = i * 0.83;
    assert.equal(a.sample(x, y), b.sample(x, y));
    assert.equal(a.warpedFbm(x, y), b.warpedFbm(x, y));
    assert.equal(a.ridged(x, y), b.ridged(x, y));
  }
  assert.notEqual(a.sample(2.5, 4.1), c.sample(2.5, 4.1));
});

test('generateWorld produces a continent surrounded by ocean with warm west / cold east currents', () => {
  const world = generateWorld('EPOCH-42');
  assert.equal(world.elevation.length, GRID_SIZE * GRID_SIZE);

  for (let i = 0; i < GRID_SIZE; i++) {
    assert.ok(world.elevation[idx(i, 0)] <= 0);
    assert.ok(world.elevation[idx(i, GRID_SIZE - 1)] <= 0);
    assert.ok(world.elevation[idx(0, i)] <= 0);
    assert.ok(world.elevation[idx(GRID_SIZE - 1, i)] <= 0);
  }

  let maxElev = -Infinity;
  let maxRiver = 0;
  let landCells = 0;
  for (let i = 0; i < world.elevation.length; i++) {
    const h = world.elevation[i];
    if (h > maxElev) maxElev = h;
    if (h > 0) landCells++;
    if (world.riverFlow[i] > maxRiver) maxRiver = world.riverFlow[i];
  }
  assert.ok(landCells > 2000);
  assert.ok(maxElev > 1000 && maxElev <= 2600);
  assert.ok(maxRiver > 0.3);

  const westSst = world.seaSurfaceTempC[idx(4, 64)];
  const eastSst = world.seaSurfaceTempC[idx(GRID_SIZE - 5, 64)];
  assert.ok(westSst > eastSst + 4);
});

test('ClimateSim 1-year fast-forward stays finite, earns diverse biomes, and shows rain shadow', () => {
  const world = generateWorld('EPOCH-42');
  const sim = new ClimateSim(world);
  sim.fastForwardOneYear();

  const seenBiomes = new Set<number>();
  let maxSnow = 0;
  let westPrecipSum = 0;
  let westCount = 0;
  let eastPrecipSum = 0;
  let eastCount = 0;

  for (let z = 0; z < GRID_SIZE; z++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      const i = idx(x, z);
      assert.ok(Number.isFinite(sim.airTempC[i]));
      assert.ok(Number.isFinite(sim.relHumidity[i]));
      assert.ok(Number.isFinite(sim.precipRate[i]));
      assert.ok(Number.isFinite(sim.snowDepthCm[i]));
      seenBiomes.add(sim.biomes[i]);
      if (sim.snowDepthCm[i] > maxSnow) maxSnow = sim.snowDepthCm[i];

      const h = world.elevation[i];
      if (h > 40 && h < 900) {
        if (x < GRID_SIZE * 0.42) {
          westPrecipSum += sim.annualPrecipMm[i];
          westCount++;
        } else if (x > GRID_SIZE * 0.56) {
          eastPrecipSum += sim.annualPrecipMm[i];
          eastCount++;
        }
      }
    }
  }

  assert.ok(seenBiomes.has(BiomeId.DeepOcean));
  assert.ok(seenBiomes.size >= 5);
  assert.ok(maxSnow > 10);
  if (westCount > 10 && eastCount > 10) {
    assert.ok(westPrecipSum / westCount > eastPrecipSum / eastCount);
  }
});

test('ClimateSim calendar rolls through 4 seasons of 28 days cleanly', () => {
  const world = generateWorld('EPOCH-CAL');
  const sim = new ClimateSim(world);
  sim.totalHours = 0;
  assert.equal(sim.getCalendar().seasonName, 'Spring');
  assert.equal(sim.getCalendar().dayOfSeason, 1);

  sim.totalHours = 28 * 24;
  assert.equal(sim.getCalendar().seasonName, 'Summer');
  assert.equal(sim.getCalendar().dayOfSeason, 1);

  sim.totalHours = DAYS_PER_YEAR * 24;
  assert.equal(sim.getCalendar().year, 2);
  assert.equal(sim.getCalendar().seasonName, 'Spring');
});

test('applyMacroTerraform modifies elevation and recomputes slope', () => {
  const world = generateWorld('EPOCH-TERRA');
  const wx = 64 * CELL_SIZE;
  const wz = 64 * CELL_SIZE;
  const before = world.elevation[idx(64, 64)];
  const changed = applyMacroTerraform(world, wx, wz, 600, 400);
  assert.equal(changed, true);
  assert.ok(world.elevation[idx(64, 64)] > before + 200);
});

test('TerrainEditStore clamps offsets to [-5, +5], flattens, and notifies border neighbors', () => {
  const store = new TerrainEditStore();
  const flatBase = () => 100;

  for (let k = 0; k < 20; k++) {
    store.applyBrush('dig', 10, 10, 6, 2.5, 0, flatBase);
  }
  const dug = store.getDelta(10, 10);
  assert.ok(dug <= -MAX_EDIT_DELTA + 0.001 && dug >= -MAX_EDIT_DELTA);

  for (let k = 0; k < 30; k++) {
    store.applyBrush('raise', 10, 10, 6, 2.5, 0, flatBase);
  }
  const raised = store.getDelta(10, 10);
  assert.ok(raised <= MAX_EDIT_DELTA && raised >= MAX_EDIT_DELTA - 0.001);

  for (let k = 0; k < 25; k++) {
    store.applyBrush('flatten', 10, 10, 6, 0.5, 102, flatBase);
  }
  assert.ok(Math.abs(store.getDelta(10, 10) - 2.0) < 0.05);

  const borderCoord = CHUNK_SEGMENTS * VERTEX_SPACING;
  const dirty = store.applyBrush('dig', borderCoord, borderCoord, 3, 1.0, 0, flatBase);
  assert.ok(dirty.has('0,0'));
  assert.ok(dirty.has('1,0'));
  assert.ok(dirty.has('0,1'));
  assert.ok(dirty.has('1,1'));
});

test('sampleWorldState interpolates smoothly and provides valid explanation', () => {
  const world = generateWorld('EPOCH-42');
  const sim = new ClimateSim(world);
  const edits = new TerrainEditStore();
  sim.fastForwardOneYear();

  const s1 = sampleWorldState(sim, edits, 5200, 8192);
  const s2 = sampleWorldState(sim, edits, 5201, 8192);
  assert.ok(Number.isFinite(s1.elevation));
  assert.ok(Math.abs(s1.elevation - s2.elevation) < 2.5);
  assert.ok(s1.explanation.length > 10);
  assert.equal(s1.deltaY, 0);

  edits.applyBrush('dig', 5200, 8192, 4, 2.0, 0, (x, z) => sampleNaturalHeight(world, x, z));
  const s3 = sampleWorldState(sim, edits, 5200, 8192);
  assert.ok(s3.elevation < s1.elevation - 1.0);
});

test('refreshClimateForTerraform preserves calendar and updates annual climate & biomes for raised peaks', () => {
  const world = generateWorld('EPOCH-42');
  const sim = new ClimateSim(world);
  sim.fastForwardOneYear();

  const beforeHours = sim.totalHours;
  const cx = 46;
  const cz = 64;
  const ci = idx(cx, cz);
  const beforeTemp = sim.annualTempC[ci];

  // Raise a tall mountain wall on the western slope
  for (let k = 0; k < 6; k++) {
    applyMacroTerraform(world, cx * CELL_SIZE, cz * CELL_SIZE, 1100, 320, sim.runoff);
  }
  sim.refreshClimateForTerraform(16);

  assert.equal(sim.totalHours, beforeHours);
  assert.ok(sim.annualTempC[ci] < beforeTemp - 3.0);
  assert.ok(
    sim.biomes[ci] === BiomeId.GlacialPeak || sim.biomes[ci] === BiomeId.AlpineTundra
  );
});

test('sampleRiverChannel meanders organically with capped carve depth and smooth sloped banks', () => {
  const world = generateWorld('EPOCH-42');
  const sim = new ClimateSim(world);
  sim.fastForwardOneYear();

  // Locate an active inland river cell and search locally for a point on the warped centreline
  let centerX = -1;
  let centerZ = -1;
  let bestRc = null;
  for (let z = 14; z < GRID_SIZE - 14 && !bestRc; z++) {
    for (let x = 14; x < GRID_SIZE - 14 && !bestRc; x++) {
      const ci = idx(x, z);
      if (world.riverFlow[ci] >= 0.42 && world.riverDownhill[ci] >= 0 && world.elevation[ci] > 25) {
        const bx = (x + 0.5) * CELL_SIZE;
        const bz = (z + 0.5) * CELL_SIZE;
        for (let oz = -20; oz <= 20 && !bestRc; oz += 2) {
          for (let ox = -20; ox <= 20; ox += 2) {
            const rc = sampleRiverChannel(world, bx + ox, bz + oz);
            if (rc && rc.dist < 1.5 && rc.waterY > 10) {
              centerX = bx + ox;
              centerZ = bz + oz;
              bestRc = rc;
              break;
            }
          }
        }
      }
    }
  }
  assert.ok(bestRc !== null, 'Expected to locate a meandering river centreline point');
  assert.ok(bestRc.halfWidth >= 4.5 && bestRc.halfWidth <= 15.5);
  assert.ok(Math.abs(Math.hypot(bestRc.dirX, bestRc.dirZ) - 1.0) < 0.01);

  const bedY = sampleNaturalHeight(world, centerX, centerZ);
  // Recessed concave riverbed sits 1.2m..3.0m below level water surface
  assert.ok(bedY < bestRc.waterY - 1.2 && bedY > bestRc.waterY - 3.1);

  // Sloped bank at halfWidth*2.8 perpendicular to flow rises smoothly above the riverbed
  const perpX = -bestRc.dirZ;
  const perpZ = bestRc.dirX;
  const bankY = sampleNaturalHeight(
    world,
    centerX + perpX * bestRc.halfWidth * 2.8,
    centerZ + perpZ * bestRc.halfWidth * 2.8
  );
  assert.ok(bankY > bedY + 0.8);

  // River shore classification reports shoreType === 'river' on the bank apron
  const edits = new TerrainEditStore();
  const shoreSample = sampleWorldState(
    sim,
    edits,
    centerX + perpX * bestRc.halfWidth * 1.4,
    centerZ + perpZ * bestRc.halfWidth * 1.4
  );
  assert.equal(shoreSample.shoreType, 'river');
  assert.ok(shoreSample.shoreFactor > 0.25);
});

test('generateWorld detects natural inland lakes with carved shallow bowls and lake shore zones', () => {
  const world = generateWorld('EPOCH-42');
  const sim = new ClimateSim(world);
  const edits = new TerrainEditStore();
  sim.fastForwardOneYear();

  assert.ok(world.lakes.length > 0, 'Expected at least one deterministic inland lake');
  const lake = world.lakes[0];
  assert.ok(lake.waterY > 4.0);
  assert.ok(lake.maxDepth >= 1.7 && lake.maxDepth <= 3.4);

  const centerBasin = sampleLakeBasin(world, lake.x, lake.z);
  assert.ok(centerBasin !== null && centerBasin.signedDist < -10);
  const centerBedY = sampleNaturalHeight(world, lake.x, lake.z);
  assert.ok(centerBedY < lake.waterY - 1.2 && centerBedY > lake.waterY - 3.6);

  // Walk radially outward until signedDist is in the 2m..8m lake-shore apron
  let foundLakeShore = false;
  for (let r = 20; r <= 180; r += 3) {
    const sx = lake.x + r;
    const sz = lake.z;
    const lb = sampleLakeBasin(world, sx, sz);
    if (lb && lb.signedDist >= 2.0 && lb.signedDist <= 8.0) {
      const sample = sampleWorldState(sim, edits, sx, sz);
      assert.equal(sample.shoreType, 'lake');
      assert.ok(sample.shoreFactor > 0.25);
      foundLakeShore = true;
      break;
    }
  }
  assert.ok(foundLakeShore, 'Expected lake perimeter to classify as shoreType === "lake"');
});

test('rivers grade flush into inland lakes and ocean coastlines without floating or dirt-lip dams', () => {
  const world = generateWorld('EPOCH-42');

  // 1. Verify across every inland lake that no river channel floats above lakeWaterY inside or at the rim
  let checkedLakeRiverPoints = 0;
  for (const lake of world.lakes) {
    const span = Math.max(lake.radiusX, lake.radiusZ) * 1.3 + 20;
    for (let dz = -span; dz <= span; dz += 12) {
      for (let dx = -span; dx <= span; dx += 12) {
        const wx = lake.x + dx;
        const wz = lake.z + dz;
        const lb = sampleLakeBasin(world, wx, wz, 24.0);
        if (!lb) continue;
        const rc = sampleRiverChannel(world, wx, wz);
        if (!rc || rc.dist > rc.halfWidth) continue;

        checkedLakeRiverPoints++;
        if (lb.signedDist <= 1.5) {
          assert.ok(
            rc.waterY <= lb.waterY + 0.02,
            `Expected river waterY (${rc.waterY}) <= lake waterY (${lb.waterY}) at signedDist=${lb.signedDist}`
          );
        }
        // At a river mouth entering the lake rim, riverbed must stay carved below lakeWaterY (no dirt lip)
        if (lb.signedDist >= -4 && lb.signedDist <= 6 && rc.dist < rc.halfWidth * 0.4) {
          const mouthBedY = sampleNaturalHeight(world, wx, wz);
          assert.ok(
            mouthBedY < lb.waterY - 0.5,
            `Expected river mouth bed (${mouthBedY}) cleanly below lakeWaterY (${lb.waterY})`
          );
        }
      }
    }
  }
  assert.ok(checkedLakeRiverPoints >= 0);

  // 2. Verify rivers draining into ocean cells never float above sea level (0.0m)
  let checkedCoastalMouths = 0;
  for (let z = 2; z < GRID_SIZE - 2; z++) {
    for (let x = 2; x < GRID_SIZE - 2; x++) {
      const ci = idx(x, z);
      const di = world.riverDownhill[ci];
      if (world.riverFlow[ci] >= 0.32 && di >= 0 && world.elevation[ci] > 0.5 && world.elevation[di] <= 0) {
        const tx = di % GRID_SIZE;
        const tz = (di - tx) / GRID_SIZE;
        const seaX = (tx + 0.5) * CELL_SIZE;
        const seaZ = (tz + 0.5) * CELL_SIZE;
        const rc = sampleRiverChannel(world, seaX, seaZ);
        if (rc) {
          assert.ok(rc.waterY <= 0.02, `Expected river waterY (${rc.waterY}) <= 0.02 over sea cell`);
        }
        checkedCoastalMouths++;
      }
    }
  }
  assert.ok(checkedCoastalMouths > 0, 'Expected at least one river draining into the ocean');
});

test('synoptic weather alternates clear spells, dry overcast, and rain fronts with zero scattered-cloud drizzle', () => {
  const world = generateWorld('EPOCH-42');
  const sim = new ClimateSim(world);
  sim.fastForwardOneYear();

  // Locate a flat windward lowland cell
  let targetIdx = -1;
  for (let z = 54; z <= 72 && targetIdx < 0; z++) {
    for (let x = 32; x <= 46; x++) {
      const ci = idx(x, z);
      if (world.elevation[ci] > 8 && world.elevation[ci] < 60 && world.slope[ci] < 0.12) {
        targetIdx = ci;
        break;
      }
    }
  }
  assert.ok(targetIdx >= 0, 'Expected a flat windward lowland cell');

  let clearHours = 0;
  let dryOvercastHours = 0;
  let stormRainHours = 0;
  let peakRain = 0;

  for (let h = 0; h < 24 * 14; h++) {
    sim.stepHours(1);
    const cl = sim.cloudCover[targetIdx];
    const pr = sim.precipRate[targetIdx];

    // Scattered clouds must produce ZERO rain everywhere; dry overcast on flat non-upslope ground must also produce ZERO rain
    const lift = sim.windVx[targetIdx] * world.gradX[targetIdx] + sim.windVz[targetIdx] * world.gradZ[targetIdx];
    if (cl <= 0.55) {
      assert.equal(pr, 0, `Expected 0 rain under scattered cloud=${cl.toFixed(2)}, got ${pr.toFixed(2)}`);
    }
    if (lift <= 0.25 && cl <= 0.66) {
      assert.equal(pr, 0, `Expected 0 rain under flat dry overcast cloud=${cl.toFixed(2)}, got ${pr.toFixed(2)}`);
    }

    if (cl < 0.30 && pr === 0) clearHours++;
    if (cl >= 0.35 && cl <= 0.68 && pr === 0) dryOvercastHours++;
    if (pr >= 0.5) stormRainHours++;
    if (pr > peakRain) peakRain = pr;
  }

  assert.ok(clearHours >= 48, `Expected multi-day clear spells (>=48h), got ${clearHours}h`);
  assert.ok(dryOvercastHours >= 12, `Expected dry overcast hours (>=12h), got ${dryOvercastHours}h`);
  assert.ok(stormRainHours >= 8, `Expected passing storm front rain hours (>=8h), got ${stormRainHours}h`);
  assert.ok(peakRain >= 2.0, `Expected active front rain peak >= 2.0 mm/h, got ${peakRain.toFixed(2)}`);
});

test('FloraSim seeds and germinates Broadleaf Plantain in warm damp valleys while excluding ocean and arid desert', () => {
  const world = generateWorld('EPOCH-42');
  const sim = new ClimateSim(world);
  sim.fastForwardOneYear();

  let activeLandCells = 0;
  let checkedOceanCells = 0;
  let checkedAridCells = 0;

  for (let i = 0; i < GRID_SIZE * GRID_SIZE; i++) {
    const elev = world.elevation[i];
    const cover = sim.flora.plantainCover[i];
    const stage = sim.flora.plantainStage[i] as PlantainStage;
    assert.ok(Number.isFinite(cover) && cover >= 0 && cover <= 1);

    if (elev <= 2.0) {
      assert.equal(cover, 0, 'Ocean/tidal cells must have zero plantain cover');
      assert.equal(stage, PlantainStage.Dormant);
      checkedOceanCells++;
    } else if (sim.soilMoisture[i] < 0.19) {
      assert.equal(cover, 0, 'Arid cells (< 0.19 moisture) must not support living plantain');
      checkedAridCells++;
    }

    if (cover > 0.05 && stage !== PlantainStage.Dormant) {
      activeLandCells++;
    }
  }

  assert.ok(checkedOceanCells > 1000);
  assert.ok(activeLandCells >= 60, `Expected flourishing spring plantain colonies, got ${activeLandCells} cells`);

  // Also verify via sampleWorldState that a colonised cell reports a valid living stage name
  const edits = new TerrainEditStore();
  let foundSample = false;
  for (let z = 12; z < GRID_SIZE - 12 && !foundSample; z++) {
    for (let x = 12; x < GRID_SIZE - 12; x++) {
      const ci = idx(x, z);
      if (
        world.elevation[ci] > 20 &&
        world.slope[ci] < 0.2 &&
        sim.snowDepthCm[ci] < 0.5 &&
        sim.flora.plantainCover[ci] > 0.2 &&
        sim.flora.plantainStage[ci] !== PlantainStage.Dormant
      ) {
        const sample = sampleWorldState(sim, edits, (x + 0.5) * CELL_SIZE, (z + 0.5) * CELL_SIZE);
        if (sample.plantainCover > 0.1 && sample.plantainStage !== PlantainStage.Dormant) {
          assert.ok(sample.plantainStageName.length > 0 && sample.plantainStageName !== 'Dormant');
          foundSample = true;
          break;
        }
      }
    }
  }
  assert.ok(foundSample, 'Expected sampleWorldState to expose active Broadleaf Plantain state');
});

test('FloraSim progresses from Dormant through Sprout, Mature, Flowering, Seeding into natural post-seeding senescence and die-off', () => {
  const world = generateWorld('EPOCH-42');
  const flora = new FloraSim(world);
  const count = GRID_SIZE * GRID_SIZE;

  // Pick a gentle inland cell at moderate elevation
  let targetIdx = -1;
  for (let z = 24; z < GRID_SIZE - 24 && targetIdx < 0; z++) {
    for (let x = 24; x < GRID_SIZE - 24; x++) {
      const ci = idx(x, z);
      if (world.elevation[ci] > 40 && world.elevation[ci] < 400 && world.slope[ci] < 0.15) {
        targetIdx = ci;
        break;
      }
    }
  }
  assert.ok(targetIdx >= 0);

  flora.plantainSeedbank[targetIdx] = 0.45;
  flora.plantainRootstock[targetIdx] = 0.55;
  flora.plantainStage[targetIdx] = PlantainStage.Dormant;

  const temp = new Float32Array(count).fill(17.5); // Mild warm growing weather throughout
  const moist = new Float32Array(count).fill(0.62);
  const snow = new Float32Array(count).fill(0);
  const cloud = new Float32Array(count).fill(0.2);
  const windVx = new Float32Array(count).fill(4.0);
  const windVz = new Float32Array(count).fill(0.0);

  const seenStages: PlantainStage[] = [];
  let seedBeforeSeeding = 0;
  let peakSeedAfterSeeding = 0;

  for (let day = 0; day < 110; day++) {
    flora.stepHours(24, temp, moist, snow, cloud, windVx, windVz, 0.65, true);
    const st = flora.plantainStage[targetIdx] as PlantainStage;
    if (seenStages[seenStages.length - 1] !== st) {
      seenStages.push(st);
    }
    if (st === PlantainStage.Flowering) {
      seedBeforeSeeding = flora.plantainSeedbank[targetIdx];
    }
    if (st === PlantainStage.Seeding || st === PlantainStage.Senescent) {
      peakSeedAfterSeeding = Math.max(peakSeedAfterSeeding, flora.plantainSeedbank[targetIdx]);
    }
    // Stop once natural senescence & withering completes into Dormant
    if (seenStages.includes(PlantainStage.Withered) && st === PlantainStage.Dormant) {
      break;
    }
  }

  assert.ok(seenStages.includes(PlantainStage.Sprout), `Expected Sprout stage, saw ${seenStages}`);
  assert.ok(seenStages.includes(PlantainStage.MatureRosette), `Expected MatureRosette stage, saw ${seenStages}`);
  assert.ok(seenStages.includes(PlantainStage.Flowering), `Expected Flowering stage, saw ${seenStages}`);
  assert.ok(seenStages.includes(PlantainStage.Seeding), `Expected Seeding stage, saw ${seenStages}`);
  assert.ok(seenStages.includes(PlantainStage.Senescent), `Expected natural post-seeding Senescent stage, saw ${seenStages}`);
  assert.ok(seenStages.includes(PlantainStage.Withered), `Expected natural Withered die-off stage, saw ${seenStages}`);
  assert.equal(
    flora.plantainStage[targetIdx],
    PlantainStage.Dormant,
    'Expected plantain to complete natural post-seeding die-off into Dormant even in mild weather'
  );
  assert.equal(flora.plantainCover[targetIdx], 0);
  assert.ok(
    peakSeedAfterSeeding > seedBeforeSeeding + 0.1,
    `Expected Seeding to refill local seedbank (${seedBeforeSeeding.toFixed(2)} -> ${peakSeedAfterSeeding.toFixed(2)})`
  );
});

test('FloraSim disperses seeds downwind and downstream along rivers and withers early under frost or drought', () => {
  const world = generateWorld('EPOCH-42');
  const flora = new FloraSim(world);
  const count = GRID_SIZE * GRID_SIZE;

  // Locate an active inland river cell whose downhill neighbor and +/-X neighbors are inland
  let srcX = -1;
  let srcZ = -1;
  let downIdx = -1;
  for (let z = 18; z < GRID_SIZE - 18 && srcX < 0; z++) {
    for (let x = 18; x < GRID_SIZE - 18; x++) {
      const ci = idx(x, z);
      const di = world.riverDownhill[ci];
      if (
        world.riverFlow[ci] >= 0.4 &&
        di >= 0 &&
        world.elevation[ci] > 20 &&
        world.elevation[ci] < 500 &&
        world.slope[ci] < 0.2 &&
        world.elevation[di] > 10 &&
        world.elevation[idx(x + 1, z)] > 10 &&
        world.elevation[idx(x - 1, z)] > 10 &&
        di !== idx(x - 1, z)
      ) {
        srcX = x;
        srcZ = z;
        downIdx = di;
        break;
      }
    }
  }
  assert.ok(srcX >= 0 && downIdx >= 0, 'Expected an inland river cell for dispersal test');
  const srcIdx = idx(srcX, srcZ);
  const downwindIdx = idx(srcX + 1, srcZ);
  const upwindIdx = idx(srcX - 1, srcZ);

  // Place source cell right at the start of Seeding with lush cover
  flora.plantainCover[srcIdx] = 0.85;
  flora.plantainRootstock[srcIdx] = 0.8;
  flora.plantainSeedbank[srcIdx] = 0.4;
  flora.plantainAge[srcIdx] = 0.74;
  flora.plantainStage[srcIdx] = PlantainStage.Seeding;

  const temp = new Float32Array(count).fill(18.0);
  const moist = new Float32Array(count).fill(0.65);
  const snow = new Float32Array(count).fill(0);
  const cloud = new Float32Array(count).fill(0.2);
  const windVx = new Float32Array(count).fill(9.5); // Strong eastward wind (+X)
  const windVz = new Float32Array(count).fill(0.0);

  for (let d = 0; d < 6; d++) {
    flora.stepHours(24, temp, moist, snow, cloud, windVx, windVz, 0.65, true);
  }

  assert.ok(
    flora.plantainSeedbank[downwindIdx] > flora.plantainSeedbank[upwindIdx] * 2.5,
    `Expected strong downwind seed dispersal (${flora.plantainSeedbank[downwindIdx].toFixed(3)}) >> upwind (${flora.plantainSeedbank[upwindIdx].toFixed(3)})`
  );
  assert.ok(
    flora.plantainSeedbank[downIdx] > flora.plantainSeedbank[upwindIdx] * 2.5,
    `Expected downstream river hydrochory dispersal (${flora.plantainSeedbank[downIdx].toFixed(3)}) >> upwind (${flora.plantainSeedbank[upwindIdx].toFixed(3)})`
  );

  // Verify early hard frost kills living rosettes into Withered -> Dormant before seeding
  const frostCell = idx(srcX - 1, srcZ);
  flora.plantainCover[frostCell] = 0.72;
  flora.plantainRootstock[frostCell] = 0.6;
  flora.plantainAge[frostCell] = 0.32;
  flora.plantainStage[frostCell] = PlantainStage.MatureRosette;
  temp[frostCell] = -5.5;
  snow[frostCell] = 6.0;

  flora.stepHours(48, temp, moist, snow, cloud, windVx, windVz, 0.4, true);
  assert.ok(
    flora.plantainStage[frostCell] === PlantainStage.Withered ||
      flora.plantainStage[frostCell] === PlantainStage.Dormant,
    `Expected hard frost & snow to kill active rosette early, got stage ${flora.plantainStage[frostCell]}`
  );
});

test('FloraSim populates all four climate-adapted turf guilds while excluding ocean cells', () => {
  const world = generateWorld('EPOCH-42');
  const sim = new ClimateSim(world);
  sim.fastForwardOneYear();

  const fl = sim.flora;
  let meadowCells = 0;
  let tundraCells = 0;
  let duneCells = 0;
  let steppeCells = 0;
  let oceanChecked = 0;

  for (let i = 0; i < GRID_SIZE * GRID_SIZE; i++) {
    const elev = world.elevation[i];
    const m = fl.meadowTurf[i];
    const t = fl.tundraTurf[i];
    const d = fl.duneTurf[i];
    const s = fl.steppeTurf[i];
    const v = fl.turfVitality[i];

    assert.ok(Number.isFinite(m) && m >= 0 && m <= 1);
    assert.ok(Number.isFinite(t) && t >= 0 && t <= 1);
    assert.ok(Number.isFinite(d) && d >= 0 && d <= 1);
    assert.ok(Number.isFinite(s) && s >= 0 && s <= 1);
    assert.ok(Number.isFinite(v) && v >= 0 && v <= 1);

    if (elev <= 0.6) {
      assert.equal(m, 0, 'Ocean cells must have zero meadow turf');
      assert.equal(t, 0, 'Ocean cells must have zero tundra turf');
      assert.equal(d, 0, 'Ocean cells must have zero dune turf');
      assert.equal(s, 0, 'Ocean cells must have zero steppe turf');
      oceanChecked++;
    } else {
      if (m > 0.35) meadowCells++;
      if (t > 0.25) tundraCells++;
      if (d > 0.20) duneCells++;
      if (s > 0.25) steppeCells++;
    }
  }

  assert.ok(oceanChecked > 1000, 'Expected substantial ocean area checked');
  assert.ok(meadowCells >= 120, `Expected thriving meadow turf (>=120 cells), got ${meadowCells}`);
  assert.ok(tundraCells >= 40, `Expected alpine/cold tundra turf (>=40 cells), got ${tundraCells}`);
  assert.ok(duneCells >= 25, `Expected coastal dune grass rims (>=25 cells), got ${duneCells}`);
  assert.ok(steppeCells >= 40, `Expected rain-shadow steppe turf (>=40 cells), got ${steppeCells}`);
});

test('FloraSim spreads turf into scarred bare soil from vegetated neighbours and shifts vitality with weather', () => {
  const world = generateWorld('EPOCH-42');
  const flora = new FloraSim(world);
  const count = GRID_SIZE * GRID_SIZE;

  // Locate a flat temperate inland cell whose 4 orthogonal neighbours are also gentle lowland
  let cx = -1;
  let cz = -1;
  for (let z = 20; z < GRID_SIZE - 20 && cx < 0; z++) {
    for (let x = 20; x < GRID_SIZE - 20; x++) {
      const ci = idx(x, z);
      const ok = (k: number) => world.elevation[k] > 30 && world.elevation[k] < 380 && world.slope[k] < 0.16;
      if (ok(ci) && ok(idx(x - 1, z)) && ok(idx(x + 1, z)) && ok(idx(x, z - 1)) && ok(idx(x, z + 1))) {
        cx = x;
        cz = z;
        break;
      }
    }
  }
  assert.ok(cx >= 0, 'Expected a flat inland patch for turf spread test');
  const centerIdx = idx(cx, cz);

  // Lush surrounding neighbours, then scar the center back to bare dirt
  flora.meadowTurf[idx(cx - 1, cz)] = 0.85;
  flora.meadowTurf[idx(cx + 1, cz)] = 0.85;
  flora.meadowTurf[idx(cx, cz - 1)] = 0.85;
  flora.meadowTurf[idx(cx, cz + 1)] = 0.85;
  flora.meadowTurf[centerIdx] = 0.82;
  flora.turfVitality[centerIdx] = 0.75;

  flora.scarTurfAt((cx + 0.5) * CELL_SIZE, (cz + 0.5) * CELL_SIZE, CELL_SIZE * 0.9, 1.0);
  assert.ok(
    flora.meadowTurf[centerIdx] < 0.1,
    `Expected scarTurfAt to strip center turf to bare soil, got ${flora.meadowTurf[centerIdx].toFixed(3)}`
  );

  // Step warm moist days and verify neighbour turf re-colonises the scarred cell
  const temp = new Float32Array(count).fill(16.5);
  const moist = new Float32Array(count).fill(0.64);
  const snow = new Float32Array(count).fill(0);
  const cloud = new Float32Array(count).fill(0.2);
  const windVx = new Float32Array(count).fill(3.5);
  const windVz = new Float32Array(count).fill(0.5);

  const afterScar = flora.meadowTurf[centerIdx];
  for (let d = 0; d < 18; d++) {
    flora.stepHours(24, temp, moist, snow, cloud, windVx, windVz, 0.7, true);
  }
  assert.ok(
    flora.meadowTurf[centerIdx] > afterScar + 0.12,
    `Expected vegetated neighbours to spread turf back into bare cell (${afterScar.toFixed(3)} -> ${flora.meadowTurf[centerIdx].toFixed(3)})`
  );
  const lushVitality = flora.turfVitality[centerIdx];

  // Now impose hot dry drought and confirm turfVitality browns down cleanly
  temp.fill(31.0);
  moist.fill(0.10);
  for (let d = 0; d < 16; d++) {
    flora.stepHours(24, temp, moist, snow, cloud, windVx, windVz, 0.7, true);
  }
  assert.ok(
    flora.turfVitality[centerIdx] < lushVitality - 0.18,
    `Expected hot drought to brown turfVitality (${lushVitality.toFixed(3)} -> ${flora.turfVitality[centerIdx].toFixed(3)})`
  );
});

test('TerrainEditStore dirt scars heal edge-inward in warm damp weather, stall in frost/snow, and stay exposed on sheer dug walls', () => {
  const world = generateWorld('EPOCH-42');
  const count = GRID_SIZE * GRID_SIZE;

  // Locate a gentle temperate lowland spot
  let wx = 0;
  let wz = 0;
  for (let z = 24; z < GRID_SIZE - 24 && wx === 0; z++) {
    for (let x = 24; x < GRID_SIZE - 24; x++) {
      const ci = idx(x, z);
      if (world.elevation[ci] > 28 && world.elevation[ci] < 320 && world.slope[ci] < 0.12) {
        wx = (x + 0.5) * CELL_SIZE;
        wz = (z + 0.5) * CELL_SIZE;
        break;
      }
    }
  }
  assert.ok(wx > 0, 'Expected a gentle lowland test location');

  const edits = new TerrainEditStore();
  edits.applyBrush('dig', wx, wz, 5.2, 0.75);
  const initialCenterScar = edits.getScar(wx, wz);
  const initialRimScar = edits.getScar(wx + 4.0, wz);
  assert.ok(initialCenterScar > 0.7, `Expected fresh dig center scar > 0.7, got ${initialCenterScar.toFixed(3)}`);
  assert.ok(initialRimScar > 0.15, `Expected fresh dig rim scar > 0.15, got ${initialRimScar.toFixed(3)}`);
  assert.ok(edits.activeScarCount > 8);

  const flora = new FloraSim(world);
  flora.meadowTurf.fill(0.75);

  const makeEnv = (tempC: number, moist: number, snowCm: number, precip: number) => ({
    world,
    airTempC: new Float32Array(count).fill(tempC),
    soilMoisture: new Float32Array(count).fill(moist),
    snowDepthCm: new Float32Array(count).fill(snowCm),
    precipRate: new Float32Array(count).fill(precip),
    flora,
  });

  // 1. Freezing weather must stall scar healing completely
  const frozenDirty = edits.stepScarHealing(24 * 14, makeEnv(1.5, 0.65, 0.0, 0.0));
  assert.equal(frozenDirty.size, 0, 'Freezing weather (<= 5°C) must stall scar regrowth');
  assert.equal(edits.getScar(wx, wz), initialCenterScar);

  // 2. Snow-covered ground must stall scar healing even if air warms briefly
  const snowDirty = edits.stepScarHealing(24 * 10, makeEnv(9.0, 0.65, 6.0, 0.0));
  assert.equal(snowDirty.size, 0, 'Snowpack (> 1.5 cm) must stall scar regrowth');
  assert.equal(edits.getScar(wx, wz), initialCenterScar);

  // 3. Warm damp weather heals rims first (edge-inward bias) and rain accelerates recovery
  const dryWarmDirty = edits.stepScarHealing(24 * 12, makeEnv(16.0, 0.58, 0.0, 0.0));
  assert.ok(dryWarmDirty.size > 0, 'Warm damp growing days should heal scarred chunks');
  const rimAfter12d = edits.getScar(wx + 4.0, wz);
  const centerAfter12d = edits.getScar(wx, wz);
  assert.ok(
    rimAfter12d < initialRimScar - 0.12,
    `Expected rim scar to creep back noticeably within 12 damp days (${initialRimScar.toFixed(3)} -> ${rimAfter12d.toFixed(3)})`
  );
  assert.ok(
    centerAfter12d > rimAfter12d,
    `Expected edge-inward healing bias (center ${centerAfter12d.toFixed(3)} > rim ${rimAfter12d.toFixed(3)})`
  );

  // Rainy growing season closes the gentle bowl completely
  edits.stepScarHealing(24 * 45, makeEnv(17.5, 0.72, 0.0, 3.2));
  assert.ok(
    edits.getScar(wx, wz) < 0.08,
    `Expected a full wet growing season to reclaim gentle dug bowl, got ${edits.getScar(wx, wz).toFixed(3)}`
  );

  // 4. Deep sheer vertical pit walls must stay exposed instead of healing over like flat ground
  const cliffEdits = new TerrainEditStore();
  for (let k = 0; k < 10; k++) {
    cliffEdits.applyBrush('dig', wx + 24, wz, 2.6, 1.4);
  }
  const wallX = wx + 24 + 2.0;
  const wallInitial = cliffEdits.getScar(wallX, wz);
  assert.ok(wallInitial > 0.35, `Expected steep dug wall scar > 0.35, got ${wallInitial.toFixed(3)}`);
  cliffEdits.stepScarHealing(24 * 35, makeEnv(17.5, 0.72, 0.0, 2.5));
  const wallAfter = cliffEdits.getScar(wallX, wz);
  assert.ok(
    wallAfter > wallInitial * 0.6,
    `Expected sheer dug cliff wall to stay mostly exposed dirt/rock (${wallInitial.toFixed(3)} -> ${wallAfter.toFixed(3)})`
  );
});

test('FloraSim grassMaturity grows in warm damp weather, stalls/dies back in winter freeze, and mow hooks clip to stubble without bare dirt scars', () => {
  const world = generateWorld('EPOCH-42');
  const flora = new FloraSim(world);
  const count = GRID_SIZE * GRID_SIZE;

  // Locate a gentle fertile valley cell and a high-altitude tundra cell
  let valleyIdx = -1;
  let valleyWx = 0;
  let valleyWz = 0;
  let tundraIdx = -1;
  for (let z = 18; z < GRID_SIZE - 18; z++) {
    for (let x = 18; x < GRID_SIZE - 18; x++) {
      const ci = idx(x, z);
      const elev = world.elevation[ci];
      if (valleyIdx < 0 && elev > 20 && elev < 160 && world.slope[ci] < 0.14 && world.riverFlow[ci] >= 0.25) {
        valleyIdx = ci;
        valleyWx = (x + 0.5) * CELL_SIZE;
        valleyWz = (z + 0.5) * CELL_SIZE;
      }
      if (tundraIdx < 0 && elev > 1150 && elev < 1650 && world.slope[ci] < 0.35) {
        tundraIdx = ci;
      }
    }
  }
  assert.ok(valleyIdx >= 0, 'Expected a fertile lowland river valley cell');
  assert.ok(tundraIdx >= 0, 'Expected a high-altitude alpine tundra cell');

  const tempInit = new Float32Array(count).fill(14.0);
  const moistInit = new Float32Array(count).fill(0.62);
  const snowInit = new Float32Array(count).fill(0.0);
  flora.seedInitialColonies(tempInit, moistInit, snowInit);

  const springStart = flora.grassMaturity[valleyIdx];
  assert.ok(
    springStart >= 0.15 && springStart <= 0.28,
    `Expected post-thaw starting grassMaturity around 0.18-0.25, got ${springStart.toFixed(3)}`
  );

  // 1. Warm damp growing days surge valley grassMaturity toward lush full height, while tundra stays capped low
  const tempWarm = new Float32Array(count).fill(18.5);
  tempWarm[tundraIdx] = 9.0; // Cool alpine summer
  const moistDamp = new Float32Array(count).fill(0.68);
  const snowZero = new Float32Array(count).fill(0.0);
  const cloudLight = new Float32Array(count).fill(0.22);
  const windVx = new Float32Array(count).fill(3.5);
  const windVz = new Float32Array(count).fill(0.5);

  // Seed explicit turf channels so habitat caps are crisp
  flora.meadowTurf[valleyIdx] = 0.92;
  flora.tundraTurf[tundraIdx] = 0.85;
  flora.meadowTurf[tundraIdx] = 0.0;

  for (let d = 0; d < 45; d++) {
    flora.stepHours(24, tempWarm, moistDamp, snowZero, cloudLight, windVx, windVz, 0.7, true);
  }
  const peakValley = flora.grassMaturity[valleyIdx];
  const peakTundra = flora.grassMaturity[tundraIdx];
  assert.ok(
    peakValley > 0.78,
    `Expected warm damp fertile valley grassMaturity to surge > 0.78, got ${peakValley.toFixed(3)}`
  );
  assert.ok(
    peakTundra <= 0.36 && peakTundra < peakValley - 0.35,
    `Expected cold tundra grassMaturity to remain naturally shorter (${peakTundra.toFixed(3)} vs valley ${peakValley.toFixed(3)})`
  );

  // 2. Macro mowGrassAt clips grassMaturity to ~0.15 without stripping meadowTurf to bare dirt
  const turfBeforeMow = flora.meadowTurf[valleyIdx];
  flora.mowGrassAt(valleyWx, valleyWz, 140, 0.15);
  assert.ok(
    flora.grassMaturity[valleyIdx] <= 0.16,
    `Expected mowGrassAt to clip grassMaturity to ~0.15, got ${flora.grassMaturity[valleyIdx].toFixed(3)}`
  );
  assert.equal(
    flora.meadowTurf[valleyIdx],
    turfBeforeMow,
    'Mowing must NOT strip living turf cover to bare dirt'
  );

  // Regrows cleanly over warm damp days
  for (let d = 0; d < 25; d++) {
    flora.stepHours(24, tempWarm, moistDamp, snowZero, cloudLight, windVx, windVz, 0.7, true);
  }
  assert.ok(
    flora.grassMaturity[valleyIdx] > 0.55,
    `Expected mowed macro grass to regrow > 0.55 over 25 warm damp days, got ${flora.grassMaturity[valleyIdx].toFixed(3)}`
  );

  // 3. Winter freeze & snowpack resets/dies back grassMaturity toward winter floor (~0.16)
  const tempFreeze = new Float32Array(count).fill(-4.5);
  const snowDeep = new Float32Array(count).fill(8.0);
  for (let d = 0; d < 25; d++) {
    flora.stepHours(24, tempFreeze, moistDamp, snowDeep, cloudLight, windVx, windVz, 0.35, true);
  }
  assert.ok(
    flora.grassMaturity[valleyIdx] <= 0.24,
    `Expected hard winter frost & snowpack to die back grassMaturity <= 0.24, got ${flora.grassMaturity[valleyIdx].toFixed(3)}`
  );

  // 4. Local high-res TerrainEditStore.applyMowPatch clips local mowFactor to ~0.15 with zero dirt scar & regrows
  const edits = new TerrainEditStore();
  edits.applyMowPatch(valleyWx, valleyWz, 4.5, 1.0);
  assert.equal(edits.getScar(valleyWx, valleyWz), 0, 'Mow patch must leave zero bare dirt scar');
  assert.equal(edits.activeScarCount, 0);
  assert.ok(edits.activeCutCount > 6, `Expected activeCutCount > 6, got ${edits.activeCutCount}`);
  const mowedFactor = edits.getMowFactor(valleyWx, valleyWz);
  assert.ok(
    mowedFactor >= 0.14 && mowedFactor <= 0.22,
    `Expected freshly mowed stubble factor near 0.15, got ${mowedFactor.toFixed(3)}`
  );

  const makeEnv = (tempC: number, moist: number, snowCm: number, precip: number) => ({
    world,
    airTempC: new Float32Array(count).fill(tempC),
    soilMoisture: new Float32Array(count).fill(moist),
    snowDepthCm: new Float32Array(count).fill(snowCm),
    precipRate: new Float32Array(count).fill(precip),
    flora,
  });

  // Winter cold stalls stubble regrowth
  const frozenCutDirty = edits.stepScarHealing(24 * 12, makeEnv(2.0, 0.65, 0.0, 0.0));
  assert.equal(frozenCutDirty.size, 0, 'Cold weather (<= 7°C) must stall mowed stubble regrowth');
  assert.equal(edits.getMowFactor(valleyWx, valleyWz), mowedFactor);

  // Warm damp days regrow mowed stubble all the way back toward 1.0
  const warmCutDirty = edits.stepScarHealing(24 * 18, makeEnv(18.0, 0.68, 0.0, 1.5));
  assert.ok(warmCutDirty.size > 0, 'Warm damp growing days should regrow mowed stubble');
  assert.ok(
    edits.getMowFactor(valleyWx, valleyWz) > 0.85,
    `Expected mowed stubble to regrow > 0.85 over 18 warm damp days, got ${edits.getMowFactor(valleyWx, valleyWz).toFixed(3)}`
  );
});

test('Coastal duneTurf traps windblown sand into positive hummocks while bare coastal sand scours into blowouts and drifts downwind', () => {
  const world = generateWorld('EPOCH-42');
  const flora = new FloraSim(world);
  const count = GRID_SIZE * GRID_SIZE;

  const isNearOcean = (x: number, z: number): boolean => {
    for (let dz = -2; dz <= 2; dz++) {
      for (let dx = -2; dx <= 2; dx++) {
        const nx = x + dx;
        const nz = z + dz;
        if (nx >= 0 && nx < GRID_SIZE && nz >= 0 && nz < GRID_SIZE && world.elevation[idx(nx, nz)] <= 0) {
          return true;
        }
      }
    }
    return false;
  };

  // Find two separated sandy coastal rim cells (one vegetated dune builder, one bare blowout blowing inland)
  let accreteX = -1;
  let accreteZ = -1;
  let blowoutX = -1;
  let blowoutZ = -1;
  let windDirX = 1;
  let windDirZ = 0;
  const dirs: Array<[number, number]> = [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
  ];
  for (let z = 6; z < GRID_SIZE - 6; z++) {
    for (let x = 6; x < GRID_SIZE - 6; x++) {
      const ci = idx(x, z);
      const elev = world.elevation[ci];
      if (
        elev < 2.5 ||
        elev > 13.5 ||
        world.slope[ci] >= 0.28 ||
        world.riverFlow[ci] >= 0.15 ||
        !isNearOcean(x, z)
      ) {
        continue;
      }

      if (accreteX < 0) {
        accreteX = x;
        accreteZ = z;
        continue;
      }

      const dist = Math.hypot(x - accreteX, z - accreteZ);
      if (blowoutX < 0 && dist > 6) {
        for (const [dx, dz] of dirs) {
          const nx = x + dx;
          const nz = z + dz;
          const nElev = world.elevation[idx(nx, nz)];
          if (!isNearOcean(nx, nz) && nElev > 2.0 && nElev <= 26.0) {
            blowoutX = x;
            blowoutZ = z;
            windDirX = dx;
            windDirZ = dz;
            break;
          }
        }
      }
    }
  }

  assert.ok(accreteX >= 0 && blowoutX >= 0, 'Expected two distinct sandy coastal rim cells for dune test');
  const accreteIdx = idx(accreteX, accreteZ);
  const blowoutIdx = idx(blowoutX, blowoutZ);
  const downwindIdx = idx(blowoutX + windDirX, blowoutZ + windDirZ);

  // Set dense dune grass at accrete cell (and neighbours so lateral spread keeps it lush)
  for (let dz = -1; dz <= 1; dz++) {
    for (let dx = -1; dx <= 1; dx++) {
      flora.duneTurf[idx(accreteX + dx, accreteZ + dz)] = 0.85;
      flora.duneTurf[idx(blowoutX + dx, blowoutZ + dz)] = 0.0;
    }
  }
  flora.meadowTurf[downwindIdx] = 0.65;

  const bedrockAccrete = world.elevation[accreteIdx];
  const bedrockBlowout = world.elevation[blowoutIdx];
  const hBeforeAccrete = sampleNaturalHeight(world, (accreteX + 0.5) * CELL_SIZE, (accreteZ + 0.5) * CELL_SIZE);
  const hBeforeBlowout = sampleNaturalHeight(world, (blowoutX + 0.5) * CELL_SIZE, (blowoutZ + 0.5) * CELL_SIZE);

  const temp = new Float32Array(count).fill(15.5);
  const moist = new Float32Array(count).fill(0.32);
  const snow = new Float32Array(count).fill(0.0);
  const cloud = new Float32Array(count).fill(0.2);
  const windVx = new Float32Array(count).fill(14.5 * windDirX);
  const windVz = new Float32Array(count).fill(14.5 * windDirZ);

  for (let d = 0; d < 22; d++) {
    flora.duneTurf[blowoutIdx] = 0.0; // Keep blowout stripped bare throughout windstorm
    flora.stepHours(24, temp, moist, snow, cloud, windVx, windVz, 0.65, true);
  }

  assert.ok(
    flora.duneSandOffset[accreteIdx] > 0.20 && flora.duneSandOffset[accreteIdx] <= 2.2,
    `Expected dense duneTurf in strong wind to trap sand (> 0.20m), got ${flora.duneSandOffset[accreteIdx].toFixed(3)}m`
  );
  assert.ok(
    flora.duneSandOffset[blowoutIdx] < -0.20 && flora.duneSandOffset[blowoutIdx] >= -1.2,
    `Expected bare coastal sand in strong wind to scour a negative blowout (< -0.20m), got ${flora.duneSandOffset[blowoutIdx].toFixed(3)}m`
  );
  assert.ok(
    flora.duneSandOffset[downwindIdx] > 0.05,
    `Expected scoured blowout sand to deposit downwind (> 0.05m), got ${flora.duneSandOffset[downwindIdx].toFixed(3)}m`
  );

  // Bedrock elevation arrays must remain strictly untouched while sampleNaturalHeight reflects dynamic dunes
  assert.equal(world.elevation[accreteIdx], bedrockAccrete);
  assert.equal(world.elevation[blowoutIdx], bedrockBlowout);
  assert.equal(world.elevation[accreteIdx], world.initialElevation[accreteIdx]);
  assert.equal(world.elevation[blowoutIdx], world.initialElevation[blowoutIdx]);

  const hAfterAccrete = sampleNaturalHeight(world, (accreteX + 0.5) * CELL_SIZE, (accreteZ + 0.5) * CELL_SIZE);
  const hAfterBlowout = sampleNaturalHeight(world, (blowoutX + 0.5) * CELL_SIZE, (blowoutZ + 0.5) * CELL_SIZE);
  assert.ok(
    hAfterAccrete > hBeforeAccrete + 0.14,
    `Expected sampleNaturalHeight to lift at accreting dune (${hBeforeAccrete.toFixed(2)} -> ${hAfterAccrete.toFixed(2)})`
  );
  assert.ok(
    hAfterBlowout < hBeforeBlowout - 0.14,
    `Expected sampleNaturalHeight to sink at blowout hollow (${hBeforeBlowout.toFixed(2)} -> ${hAfterBlowout.toFixed(2)})`
  );
});

test('Dense meadowTurf reduces daytime soil moisture evaporation and cuts storm rainfall erosion versus bare dirt', () => {
  const worldVeg = generateWorld('EPOCH-42');
  const worldBare = generateWorld('EPOCH-42');
  const simVeg = new ClimateSim(worldVeg);
  const simBare = new ClimateSim(worldBare);

  // Pick a sloped inland lowland cell outside river floor clamp
  let cell = -1;
  for (let z = 20; z < GRID_SIZE - 20 && cell < 0; z++) {
    for (let x = 20; x < GRID_SIZE - 20; x++) {
      const ci = idx(x, z);
      if (
        worldVeg.elevation[ci] > 45 &&
        worldVeg.elevation[ci] < 240 &&
        worldVeg.slope[ci] > 0.12 &&
        worldVeg.riverFlow[ci] < 0.15
      ) {
        cell = ci;
        break;
      }
    }
  }
  assert.ok(cell >= 0, 'Expected a sloped lowland cell for meadow feedback test');

  // 1. Warm sunny dry days: dense mature meadow shades soil and retains noticeably higher soilMoisture
  for (const sim of [simVeg, simBare]) {
    sim.totalHours = 13 * 24 + 10.0;
    sim.potentialTempC.fill(26.5);
    sim.airTempC.fill(25.0);
    sim.humidityQ.fill(5.5);
    sim.cloudCover.fill(0.0);
    sim.snowDepthCm.fill(0.0);
    sim.soilMoisture.fill(0.65);
    sim.soilErosion.fill(0.0);
  }
  simVeg.flora.meadowTurf.fill(0.92);
  simVeg.flora.grassMaturity.fill(0.95);
  simBare.flora.meadowTurf.fill(0.0);
  simBare.flora.tundraTurf.fill(0.0);
  simBare.flora.duneTurf.fill(0.0);
  simBare.flora.steppeTurf.fill(0.0);

  simVeg.stepHours(36);
  simBare.stepHours(36);

  assert.ok(
    simVeg.soilMoisture[cell] > simBare.soilMoisture[cell] + 0.02,
    `Expected dense meadow shade to retain higher soilMoisture (${simVeg.soilMoisture[cell].toFixed(3)} vs bare ${simBare.soilMoisture[cell].toFixed(3)})`
  );

  // 2. Heavy storm downpour: dense meadow root mat cuts rainfall/runoff erosion significantly
  for (const sim of [simVeg, simBare]) {
    sim.totalHours = 13 * 24 + 12.0;
    sim.cloudCover.fill(0.96);
    sim.snowDepthCm.fill(0.0);
    sim.soilErosion.fill(0.0);
    sim.potentialTempC.fill(18.0);
    for (let i = 0; i < GRID_SIZE * GRID_SIZE; i++) {
      const elev = Math.max(0, sim.world.elevation[i]);
      const t = 18.0 - 0.0065 * elev;
      sim.airTempC[i] = t;
      sim.humidityQ[i] = saturationQ(t, elev) * 0.99;
    }
  }
  simVeg.flora.meadowTurf.fill(0.94);
  simBare.flora.meadowTurf.fill(0.0);

  simVeg.stepHours(6);
  simBare.stepHours(6);

  assert.ok(
    simBare.soilErosion[cell] > 0.05,
    `Expected bare sloped soil to erode under heavy storm rain, got ${simBare.soilErosion[cell].toFixed(3)}`
  );
  assert.ok(
    simVeg.soilErosion[cell] < simBare.soilErosion[cell] * 0.55,
    `Expected meadowTurf roots to cut storm erosion sharply (${simVeg.soilErosion[cell].toFixed(3)} vs bare ${simBare.soilErosion[cell].toFixed(3)})`
  );
});

test('Dense tundraTurf insulates snowpack and retains post-thaw peat moisture, and hot dry senescence builds dryThatch', () => {
  const worldTundra = generateWorld('EPOCH-42');
  const worldBare = generateWorld('EPOCH-42');
  const simTundra = new ClimateSim(worldTundra);
  const simBare = new ClimateSim(worldBare);

  // Pick an upland cool cell outside river clamping
  let cell = -1;
  for (let z = 16; z < GRID_SIZE - 16 && cell < 0; z++) {
    for (let x = 16; x < GRID_SIZE - 16; x++) {
      const ci = idx(x, z);
      if (
        worldTundra.elevation[ci] > 650 &&
        worldTundra.elevation[ci] < 1300 &&
        worldTundra.riverFlow[ci] < 0.15
      ) {
        cell = ci;
        break;
      }
    }
  }
  assert.ok(cell >= 0, 'Expected a high-altitude cool cell for tundra insulation test');

  // 1. Thaw window: tundra moss/sedge slows snowpack melt (~20-25%)
  for (const sim of [simTundra, simBare]) {
    sim.totalHours = 13 * 24 + 10.0;
    sim.potentialTempC.fill(16.5);
    sim.airTempC.fill(10.0);
    sim.humidityQ.fill(5.0);
    sim.cloudCover.fill(0.10);
    sim.snowDepthCm.fill(42.0);
    sim.soilMoisture.fill(0.45);
  }
  simTundra.flora.tundraTurf.fill(0.92);
  simBare.flora.tundraTurf.fill(0.0);
  simBare.flora.meadowTurf.fill(0.0);
  simBare.flora.duneTurf.fill(0.0);
  simBare.flora.steppeTurf.fill(0.0);

  simTundra.stepHours(12);
  simBare.stepHours(12);

  assert.ok(
    simTundra.snowDepthCm[cell] > simBare.snowDepthCm[cell] + 1.5,
    `Expected tundraTurf thermal blanket to slow snowmelt (${simTundra.snowDepthCm[cell].toFixed(2)}cm vs bare ${simBare.snowDepthCm[cell].toFixed(2)}cm)`
  );

  // 2. Post-thaw peat sponge: tundra holds higher soilMoisture than exposed cold soil
  for (const sim of [simTundra, simBare]) {
    sim.snowDepthCm.fill(0.0);
    sim.soilMoisture.fill(0.78);
    sim.potentialTempC.fill(12.0);
    sim.humidityQ.fill(4.0);
    sim.cloudCover.fill(0.08);
  }
  simTundra.flora.tundraTurf.fill(0.92);
  simBare.flora.tundraTurf.fill(0.0);

  simTundra.stepHours(36);
  simBare.stepHours(36);

  assert.ok(
    simTundra.soilMoisture[cell] > simBare.soilMoisture[cell] + 0.03,
    `Expected tundra peat sponge to retain higher post-thaw soilMoisture (${simTundra.soilMoisture[cell].toFixed(3)} vs bare ${simBare.soilMoisture[cell].toFixed(3)})`
  );

  // 3. Hot dry senescence builds wildfire-ready dryThatch on mature steppe/meadow and moist rain decomposes it
  const world = generateWorld('EPOCH-42');
  const flora = new FloraSim(world);
  const count = GRID_SIZE * GRID_SIZE;

  let steppeCell = -1;
  for (let z = 20; z < GRID_SIZE - 20 && steppeCell < 0; z++) {
    for (let x = 20; x < GRID_SIZE - 20; x++) {
      const ci = idx(x, z);
      if (world.elevation[ci] > 60 && world.elevation[ci] < 450 && world.slope[ci] < 0.16) {
        steppeCell = ci;
        break;
      }
    }
  }
  assert.ok(steppeCell >= 0, 'Expected a lowland steppe test cell');

  flora.steppeTurf[steppeCell] = 0.85;
  flora.meadowTurf[steppeCell] = 0.45;
  flora.grassMaturity[steppeCell] = 0.85;
  flora.turfVitality[steppeCell] = 0.20;
  flora.dryThatch[steppeCell] = 0.0;

  const tempHot = new Float32Array(count).fill(28.5);
  const moistDry = new Float32Array(count).fill(0.14);
  const snowZero = new Float32Array(count).fill(0.0);
  const cloudClear = new Float32Array(count).fill(0.08);
  const windVx = new Float32Array(count).fill(7.5);
  const windVz = new Float32Array(count).fill(1.0);

  for (let d = 0; d < 20; d++) {
    flora.stepHours(24, tempHot, moistDry, snowZero, cloudClear, windVx, windVz, 0.78, true);
  }
  const peakThatch = flora.dryThatch[steppeCell];
  assert.ok(
    peakThatch > 0.25,
    `Expected hot dry senescence to build dryThatch > 0.25, got ${peakThatch.toFixed(3)}`
  );

  // Return of cool wet rain gradually decomposes dryThatch
  const tempWet = new Float32Array(count).fill(12.5);
  const moistWet = new Float32Array(count).fill(0.74);
  for (let d = 0; d < 22; d++) {
    flora.stepHours(24, tempWet, moistWet, snowZero, cloudClear, windVx, windVz, 0.55, true);
  }
  assert.ok(
    flora.dryThatch[steppeCell] < peakThatch - 0.15,
    `Expected wet weather to decompose dryThatch (${peakThatch.toFixed(3)} -> ${flora.dryThatch[steppeCell].toFixed(3)})`
  );
});

test('Cattails colonise freshwater lakeshores & slow rivers, cycle through brown heads & standing winter reeds, never spawn in saltwater/desert, and die only on prolonged drought', () => {
  const world = generateWorld('EPOCH-42');
  const sim = new ClimateSim(world);
  sim.fastForwardOneYear();

  let wetlandCattailCells = 0;
  let oceanCattailCells = 0;
  let desertCattailCells = 0;
  let testWetCell = -1;

  for (let z = 0; z < GRID_SIZE; z++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      const ci = idx(x, z);
      const c = sim.flora.cattailCover[ci];
      const elev = world.elevation[ci];
      if (elev <= 0 && c > 0.001) oceanCattailCells++;
      if (sim.biomes[ci] === BiomeId.Desert && world.riverFlow[ci] < 0.2 && c > 0.02) {
        desertCattailCells++;
      }
      if (c > 0.15 && sim.flora.freshwaterWetlandMask[ci] > 0.25) {
        wetlandCattailCells++;
        if (testWetCell < 0 && sim.flora.freshwaterWetlandMask[ci] > 0.55) {
          testWetCell = ci;
        }
      }
    }
  }

  assert.equal(oceanCattailCells, 0, `Expected ZERO cattails in saltwater ocean, found ${oceanCattailCells}`);
  assert.equal(desertCattailCells, 0, `Expected ZERO cattails in dry desert, found ${desertCattailCells}`);
  assert.ok(
    wetlandCattailCells >= 12,
    `Expected wild cattail colonies along freshwater lakes & rivers after 1 year, found ${wetlandCattailCells}`
  );
  assert.ok(testWetCell >= 0, 'Expected a prime freshwater wetland test cell');

  // Isolated 6-stage phenological lifecycle + downwind dispersal + winter standing reeds + desiccation death
  const flora = new FloraSim(world);
  const count = GRID_SIZE * GRID_SIZE;

  // Pick a freshwater wetland cell with another freshwater wetland cell downwind (+x) or downstream
  let srcCell = testWetCell;
  let srcX = srcCell % GRID_SIZE;
  let srcZ = Math.floor(srcCell / GRID_SIZE);
  let targetCell = -1;
  for (let z = 4; z < GRID_SIZE - 4 && targetCell < 0; z++) {
    for (let x = 4; x < GRID_SIZE - 6; x++) {
      const ci = idx(x, z);
      if (flora.freshwaterWetlandMask[ci] > 0.45) {
        const down = world.riverDownhill[ci];
        if (down >= 0 && flora.freshwaterWetlandMask[down] > 0.35) {
          srcCell = ci;
          srcX = x;
          srcZ = z;
          targetCell = down;
          break;
        }
        for (let step = 1; step <= 3; step++) {
          const ni = idx(x + step, z);
          if (flora.freshwaterWetlandMask[ni] > 0.35) {
            srcCell = ci;
            srcX = x;
            srcZ = z;
            targetCell = ni;
            break;
          }
        }
      }
    }
  }
  assert.ok(targetCell >= 0, `Expected a nearby wetland cell for dispersal from (${srcX},${srcZ})`);

  flora.cattailRhizome[srcCell] = 0.72;
  flora.cattailCover[srcCell] = 0.25;
  flora.cattailAge[srcCell] = 0.0;
  flora.cattailStage[srcCell] = CattailStage.WinterReeds;
  flora.cattailRhizome[targetCell] = 0.0;
  flora.cattailCover[targetCell] = 0.0;

  const temp = new Float32Array(count).fill(19.5);
  const moist = new Float32Array(count).fill(0.76);
  const snow = new Float32Array(count).fill(0.0);
  const cloud = new Float32Array(count).fill(0.20);
  const windVx = new Float32Array(count).fill(8.5);
  const windVz = new Float32Array(count).fill(0.0);

  const seen = new Set<CattailStage>();
  for (let d = 0; d < 75; d++) {
    flora.stepHours(24, temp, moist, snow, cloud, windVx, windVz, 0.75, true);
    seen.add(flora.cattailStage[srcCell] as CattailStage);
  }

  assert.ok(seen.has(CattailStage.SpringShoots), 'Expected SpringShoots stage');
  assert.ok(seen.has(CattailStage.TallBlades), 'Expected TallBlades stage');
  assert.ok(seen.has(CattailStage.PollenSpike), 'Expected PollenSpike stage');
  assert.ok(seen.has(CattailStage.BrownHead), 'Expected BrownHead stage');
  assert.ok(seen.has(CattailStage.BurstingFluff), 'Expected BurstingFluff stage');
  assert.ok(
    flora.cattailRhizome[targetCell] > 0.015,
    `Expected bursting fluff to disperse downwind/downstream into wetland neighbour (${flora.cattailRhizome[targetCell].toFixed(4)})`
  );

  // Hard winter freeze + snowpack: cattails must persist as Standing Winter Reeds (NOT vanish to 0!)
  temp.fill(-6.5);
  snow.fill(24.0);
  for (let d = 0; d < 24; d++) {
    flora.stepHours(24, temp, moist, snow, cloud, windVx, windVz, 0.4, true);
  }
  assert.equal(
    flora.cattailStage[srcCell],
    CattailStage.WinterReeds,
    `Expected freezing snowy winter to hold cattails in WinterReeds stage, got ${flora.cattailStage[srcCell]}`
  );
  assert.ok(
    flora.cattailCover[srcCell] > 0.25,
    `Expected standing winter reed cover > 0.25 through snow, got ${flora.cattailCover[srcCell].toFixed(3)}`
  );

  // Spring thaw re-sprouts fresh SpringShoots from perennial rhizomes
  temp.fill(14.5);
  snow.fill(0.0);
  for (let d = 0; d < 8; d++) {
    flora.stepHours(24, temp, moist, snow, cloud, windVx, windVz, 0.72, true);
  }
  assert.ok(
    flora.cattailStage[srcCell] === CattailStage.SpringShoots ||
      flora.cattailStage[srcCell] === CattailStage.TallBlades,
    `Expected spring thaw to re-sprout cattails from rhizome, got stage ${flora.cattailStage[srcCell]}`
  );

  // Prolonged severe desiccation kills rhizomes & cover permanently
  moist.fill(0.08);
  temp.fill(28.0);
  for (let d = 0; d < 90; d++) {
    flora.stepHours(24, temp, moist, snow, cloud, windVx, windVz, 0.8, true);
  }
  assert.ok(
    flora.cattailRhizome[srcCell] < 0.05 && flora.cattailCover[srcCell] < 0.05,
    `Expected prolonged desiccation to kill cattails (rhizome=${flora.cattailRhizome[srcCell].toFixed(3)}, cover=${flora.cattailCover[srcCell].toFixed(3)})`
  );
});

test('Dense emergent cattails cut shoreline/riverbank erosion up to ~70% and retain higher marsh moisture than bare muddy banks', () => {
  const worldA = generateWorld('EPOCH-42');
  const worldB = generateWorld('EPOCH-42');
  const simReeds = new ClimateSim(worldA);
  const simBare = new ClimateSim(worldB);

  let bankCell = -1;
  for (let z = 18; z < GRID_SIZE - 18 && bankCell < 0; z++) {
    for (let x = 18; x < GRID_SIZE - 18; x++) {
      const ci = idx(x, z);
      if (
        worldA.elevation[ci] > 18 &&
        worldA.elevation[ci] < 380 &&
        worldA.riverFlow[ci] >= 0.35 &&
        worldA.slope[ci] > 0.04 &&
        worldA.slope[ci] < 0.22
      ) {
        bankCell = ci;
        break;
      }
    }
  }
  assert.ok(bankCell >= 0, 'Expected a wet riverbank cell for cattail armour test');

  // 1. Storm runoff erosion comparison: dense cattailCover vs bare mud bank
  for (const sim of [simReeds, simBare]) {
    sim.totalHours = 12 * 24 + 12.0;
    sim.potentialTempC.fill(16.0);
    sim.airTempC.fill(15.0);
    sim.humidityQ.fill(15.2);
    sim.cloudCover.fill(0.96);
    sim.snowDepthCm.fill(0.0);
    sim.soilMoisture.fill(0.75);
    sim.soilErosion.fill(0.0);
    sim.flora.meadowTurf.fill(0.0);
    sim.flora.tundraTurf.fill(0.0);
    sim.flora.duneTurf.fill(0.0);
    sim.flora.steppeTurf.fill(0.0);
  }
  simReeds.flora.cattailCover.fill(0.95);
  simBare.flora.cattailCover.fill(0.0);

  simReeds.stepHours(18);
  simBare.stepHours(18);

  const reedsErosion = simReeds.soilErosion[bankCell];
  const bareErosion = simBare.soilErosion[bankCell];
  assert.ok(
    bareErosion > 0.025 && reedsErosion < bareErosion * 0.42,
    `Expected dense cattails to cut bank erosion by >58% (reeds=${reedsErosion.toFixed(4)} vs bare=${bareErosion.toFixed(4)})`
  );

  // 2. Marsh moisture retention comparison on a dry sunny day along a genuine freshwater lake-margin cell
  let shoreCell = -1;
  for (let z = 12; z < GRID_SIZE - 12 && shoreCell < 0; z++) {
    for (let x = 12; x < GRID_SIZE - 12; x++) {
      const ci = idx(x, z);
      if (
        worldA.elevation[ci] > 6 &&
        worldA.elevation[ci] < 380 &&
        worldA.riverFlow[ci] < 0.1 &&
        simReeds.flora.freshwaterWetlandMask[ci] > 0.35
      ) {
        shoreCell = ci;
        break;
      }
    }
  }
  assert.ok(shoreCell >= 0, 'Expected a freshwater lake-margin wetland test cell');

  for (const sim of [simReeds, simBare]) {
    sim.totalHours = 22 * 24 + 12.0;
    sim.potentialTempC.fill(26.5);
    sim.humidityQ.fill(6.0);
    sim.cloudCover.fill(0.08);
    sim.snowDepthCm.fill(0.0);
    sim.soilMoisture.fill(0.82);
  }
  simReeds.flora.cattailRhizome.fill(0.95);
  simReeds.flora.cattailCover.fill(0.95);
  simReeds.flora.cattailAge.fill(0.35);
  simReeds.flora.cattailStage.fill(CattailStage.TallBlades);
  simBare.flora.cattailRhizome.fill(0.0);
  simBare.flora.cattailCover.fill(0.0);
  simBare.flora.cattailStage.fill(CattailStage.Dormant);

  simReeds.stepHours(36);
  simBare.stepHours(36);

  assert.ok(
    simReeds.soilMoisture[shoreCell] > simBare.soilMoisture[shoreCell] + 0.035,
    `Expected cattail reedbeds to retain higher shoreline moisture (reeds=${simReeds.soilMoisture[shoreCell].toFixed(3)} vs bare=${simBare.soilMoisture[shoreCell].toFixed(3)})`
  );
});

test('Meadow canopy competition suppresses Broadleaf Plantain in dense tall grass while keeping it thriving as a pioneer on open/disturbed ground', () => {
  const world = generateWorld('EPOCH-42');
  const floraDense = new FloraSim(world);
  const floraOpen = new FloraSim(world);
  const count = GRID_SIZE * GRID_SIZE;

  // Locate a fertile lowland cell ideal for Broadleaf Plantain
  let cell = -1;
  for (let z = 20; z < GRID_SIZE - 20 && cell < 0; z++) {
    for (let x = 20; x < GRID_SIZE - 20; x++) {
      const ci = idx(x, z);
      if (world.elevation[ci] > 30 && world.elevation[ci] < 240 && world.slope[ci] < 0.10) {
        cell = ci;
        break;
      }
    }
  }
  assert.ok(cell >= 0, 'Expected a fertile lowland cell for plantain competition test');

  for (const f of [floraDense, floraOpen]) {
    f.plantainRootstock[cell] = 0.65;
    f.plantainSeedbank[cell] = 0.65;
    f.plantainCover[cell] = 0.35;
    f.plantainAge[cell] = 0.12;
    f.plantainStage[cell] = PlantainStage.MatureRosette;
  }

  const temp = new Float32Array(count).fill(18.0);
  const moist = new Float32Array(count).fill(0.62);
  const snow = new Float32Array(count).fill(0.0);
  const cloud = new Float32Array(count).fill(0.18);
  const windVx = new Float32Array(count).fill(3.0);
  const windVz = new Float32Array(count).fill(0.5);

  // Step 26 warm moist growing days, maintaining tall dense meadow grass on floraDense
  // vs open/mowed/disturbed sparse ground on floraOpen
  for (let d = 0; d < 26; d++) {
    floraDense.meadowTurf[cell] = 0.90;
    floraDense.grassMaturity[cell] = 0.90;
    floraDense.stepHours(24, temp, moist, snow, cloud, windVx, windVz, 0.78, true);

    floraOpen.meadowTurf[cell] = 0.14;
    floraOpen.grassMaturity[cell] = 0.22;
    floraOpen.stepHours(24, temp, moist, snow, cloud, windVx, windVz, 0.78, true);
  }

  const denseCover = floraDense.plantainCover[cell];
  const openCover = floraOpen.plantainCover[cell];
  assert.ok(
    denseCover <= 0.34,
    `Expected dense tall meadow canopy to cap plantainCover <= 0.34, got ${denseCover.toFixed(3)}`
  );
  assert.ok(
    openCover > denseCover + 0.28,
    `Expected open/disturbed pioneer ground to support far denser plantain (open=${openCover.toFixed(3)} vs dense meadow=${denseCover.toFixed(3)})`
  );
});

test('Cool northern boreal cattails reach PollenSpike by mid-summer, hold a long BrownHead window, linger in BurstingFluff into early frost/light snow, then strip to WinterReeds in deep winter', () => {
  const world = generateWorld('EPOCH-42');
  const flora = new FloraSim(world);
  const count = GRID_SIZE * GRID_SIZE;

  // Locate a prime freshwater wetland cell
  let wetCell = -1;
  for (let z = 8; z < GRID_SIZE - 8 && wetCell < 0; z++) {
    for (let x = 8; x < GRID_SIZE - 8; x++) {
      const ci = idx(x, z);
      if (flora.freshwaterWetlandMask[ci] > 0.55) {
        wetCell = ci;
        break;
      }
    }
  }
  assert.ok(wetCell >= 0, 'Expected a prime freshwater wetland cell for boreal phenology test');

  flora.cattailRhizome[wetCell] = 0.78;
  flora.cattailCover[wetCell] = 0.42;
  flora.cattailAge[wetCell] = 0.0;
  flora.cattailStage[wetCell] = CattailStage.WinterReeds;

  const temp = new Float32Array(count).fill(8.5);
  const moist = new Float32Array(count).fill(0.76);
  const snow = new Float32Array(count).fill(0.0);
  const cloud = new Float32Array(count).fill(0.28);
  const windVx = new Float32Array(count).fill(3.2);
  const windVz = new Float32Array(count).fill(0.8);

  let firstPollenDay = -1;
  let brownHeadDays = 0;
  let autumnFluffDays = 0;
  let earlyFrostFluffDays = 0;

  // 1. Cool boreal Spring (days 0..17, 7.5..10.5°C) + Cool boreal Summer (days 18..47, 11.5..13.5°C)
  //    + Crisp Autumn (days 48..63, 7.5..2.5°C)
  for (let d = 0; d < 64; d++) {
    let dayTemp = 8.0;
    if (d < 18) {
      dayTemp = 7.5 + (d / 18) * 3.0;
    } else if (d < 48) {
      const s = (d - 18) / 30;
      dayTemp = 11.5 + Math.sin(s * Math.PI) * 2.0; // Cool northern boreal summer 11.5..13.5°C
    } else {
      const a = (d - 48) / 16;
      dayTemp = 7.5 - a * 5.0; // Cooling autumn 7.5 -> 2.5°C
    }
    temp.fill(dayTemp);
    flora.stepHours(24, temp, moist, snow, cloud, windVx, windVz, 0.68, true);

    const stage = flora.cattailStage[wetCell] as CattailStage;
    if (stage === CattailStage.PollenSpike && firstPollenDay < 0) firstPollenDay = d;
    if (stage === CattailStage.BrownHead) brownHeadDays++;
    if (stage === CattailStage.BurstingFluff) autumnFluffDays++;
  }

  assert.ok(
    firstPollenDay >= 0 && firstPollenDay <= 32,
    `Expected cool boreal cattails to reach PollenSpike by early-to-mid Summer (<= day 32), got day ${firstPollenDay}`
  );
  assert.ok(
    brownHeadDays >= 18,
    `Expected a long, unmistakable BrownHead window (>= 18 days) even in cool boreal summers, got ${brownHeadDays} days`
  );

  // 2. Cool early frost + light snow (-1.5°C, 5cm snow, light breeze):
  //    Must enter / linger in BurstingFluff for multiple visible days rather than snapping straight to WinterReeds!
  temp.fill(-1.5);
  snow.fill(5.0);
  windVx.fill(3.8);
  windVz.fill(1.0);
  for (let d = 0; d < 12; d++) {
    flora.stepHours(24, temp, moist, snow, cloud, windVx, windVz, 0.45, true);
    if ((flora.cattailStage[wetCell] as CattailStage) === CattailStage.BurstingFluff) {
      earlyFrostFluffDays++;
    }
  }
  assert.ok(
    earlyFrostFluffDays >= 5,
    `Expected BurstingFluff to linger >= 5 days into early frost & light snow, got ${earlyFrostFluffDays} days (autumnFluffDays=${autumnFluffDays}, finalStage=${flora.cattailStage[wetCell]})`
  );

  // 3. Windy deep winter (-8.0°C, 20cm snow, brisk wind) strips fluff down to standing WinterReeds
  temp.fill(-8.0);
  snow.fill(20.0);
  windVx.fill(10.5);
  windVz.fill(2.5);
  for (let d = 0; d < 16; d++) {
    flora.stepHours(24, temp, moist, snow, cloud, windVx, windVz, 0.35, true);
  }
  assert.equal(
    flora.cattailStage[wetCell],
    CattailStage.WinterReeds,
    `Expected windy deep winter to strip stalks to WinterReeds, got stage ${flora.cattailStage[wetCell]}`
  );
  assert.ok(
    flora.cattailCover[wetCell] > 0.25,
    `Expected standing winter reed cover > 0.25 in deep winter, got ${flora.cattailCover[wetCell].toFixed(3)}`
  );
});
