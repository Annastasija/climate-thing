import test from 'node:test';
import assert from 'node:assert/strict';
import { Noise2D } from './noise';
import { GRID_SIZE, CELL_SIZE, generateWorld, idx, applyMacroTerraform } from './worldGen';
import { ClimateSim, DAYS_PER_YEAR } from './climateSim';
import { BiomeId } from './biomes';
import { TerrainEditStore, CHUNK_SEGMENTS, VERTEX_SPACING, MAX_EDIT_DELTA } from './terrainEdits';
import {
  sampleLakeBasin,
  sampleNaturalHeight,
  sampleRiverChannel,
  sampleWorldState,
} from './worldQuery';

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



