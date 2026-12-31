// Live 3D weather driven strictly by sampleWorldState(x, z):
// Directional rain streaks, drifting snow, moving clouds, dynamic FogExp2,
// low-angle golden/storm lighting, and wet-ground specular darkening.

import * as THREE from 'three';
import { CalendarState } from '../sim/climateSim';
import { clamp, lerp } from '../sim/noise';
import { WorldSample } from '../sim/worldQuery';
import { ProceduralTextureSet } from './ProceduralTextures';

const RAIN_COUNT = 1200;
const SNOW_COUNT = 950;
const PRECIP_BOX_XZ = 54;
const PRECIP_BOX_Y = 34;

const _skyClearDay = new THREE.Color(0x6e9bc4);
const _skyGolden = new THREE.Color(0xc98b5c);
const _skyStorm = new THREE.Color(0x4a5562);
const _skyNight = new THREE.Color(0x0c131d);
const _skyCur = new THREE.Color();

const _sunNoon = new THREE.Color(0xfff1d6);
const _sunGolden = new THREE.Color(0xffb469);
const _sunStorm = new THREE.Color(0x9aa8b8);
const _sunMoon = new THREE.Color(0x5b7699);

const _hemiSkyDay = new THREE.Color(0x8db8de);
const _hemiSkyStorm = new THREE.Color(0x606e7d);
const _hemiSkyNight = new THREE.Color(0x1b283a);
const _hemiGroundDay = new THREE.Color(0x4c4338);
const _hemiGroundNight = new THREE.Color(0x12151a);

export class GroundWeather {
  public readonly sunLight: THREE.DirectionalLight;
  public readonly hemiLight: THREE.HemisphereLight;
  public readonly fog: THREE.FogExp2;

  private readonly scene: THREE.Scene;
  private readonly sunDisc: THREE.Mesh;
  private readonly cloudLayerLow: THREE.Mesh;
  private readonly cloudLayerHigh: THREE.Mesh;
  private readonly cloudMatLow: THREE.MeshBasicMaterial;
  private readonly cloudMatHigh: THREE.MeshBasicMaterial;

  private readonly rainLines: THREE.LineSegments;
  private readonly rainPositions: Float32Array;
  private readonly rainOffsets: Float32Array;
  private readonly rainMat: THREE.LineBasicMaterial;

  private readonly snowPoints: THREE.Points;
  private readonly snowPositions: Float32Array;
  private readonly snowOffsets: Float32Array;
  private readonly snowMat: THREE.PointsMaterial;

  private elapsed = 0;

  constructor(scene: THREE.Scene, textures: ProceduralTextureSet, isSoftwareGl: boolean) {
    this.scene = scene;

    this.fog = new THREE.FogExp2(0x6e9bc4, 0.0042);
    scene.fog = this.fog;
    scene.background = new THREE.Color(0x6e9bc4);

    this.sunLight = new THREE.DirectionalLight(0xffd7a1, 2.2);
    this.sunLight.castShadow = !isSoftwareGl;
    this.sunLight.shadow.mapSize.set(1024, 1024);
    const d = 68;
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.camera.near = 10;
    this.sunLight.shadow.camera.far = 360;
    this.sunLight.shadow.bias = -0.0006;
    this.sunLight.shadow.normalBias = 0.03;
    scene.add(this.sunLight);
    scene.add(this.sunLight.target);

    this.hemiLight = new THREE.HemisphereLight(0x8db8de, 0x4c4338, 0.85);
    scene.add(this.hemiLight);

    const discGeo = new THREE.CircleGeometry(22, 16);
    const discMat = new THREE.MeshBasicMaterial({
      color: 0xffe4b5,
      fog: false,
      depthWrite: false,
      transparent: true,
      opacity: 0.9,
    });
    this.sunDisc = new THREE.Mesh(discGeo, discMat);
    this.sunDisc.frustumCulled = false;
    scene.add(this.sunDisc);

    const cloudGeo = new THREE.PlaneGeometry(1600, 1600, 1, 1);
    cloudGeo.rotateX(Math.PI / 2);

    const lowTex = textures.cloudTexture;
    lowTex.repeat.set(3.2, 3.2);
    this.cloudMatLow = new THREE.MeshBasicMaterial({
      map: lowTex,
      color: 0xe6edf5,
      transparent: true,
      opacity: 0.45,
      depthWrite: false,
      fog: true,
      side: THREE.DoubleSide,
    });
    this.cloudLayerLow = new THREE.Mesh(cloudGeo, this.cloudMatLow);
    this.cloudLayerLow.frustumCulled = false;
    scene.add(this.cloudLayerLow);

    const highTex = textures.cloudTexture.clone();
    highTex.repeat.set(5.5, 5.5);
    highTex.needsUpdate = true;
    this.cloudMatHigh = new THREE.MeshBasicMaterial({
      map: highTex,
      color: 0xd0dce8,
      transparent: true,
      opacity: 0.25,
      depthWrite: false,
      fog: true,
      side: THREE.DoubleSide,
    });
    this.cloudLayerHigh = new THREE.Mesh(cloudGeo, this.cloudMatHigh);
    this.cloudLayerHigh.frustumCulled = false;
    scene.add(this.cloudLayerHigh);

    this.rainPositions = new Float32Array(RAIN_COUNT * 2 * 3);
    this.rainOffsets = new Float32Array(RAIN_COUNT * 3);
    for (let i = 0; i < RAIN_COUNT; i++) {
      this.rainOffsets[i * 3] = Math.random() * PRECIP_BOX_XZ;
      this.rainOffsets[i * 3 + 1] = Math.random() * PRECIP_BOX_Y;
      this.rainOffsets[i * 3 + 2] = Math.random() * PRECIP_BOX_XZ;
    }
    const rainGeo = new THREE.BufferGeometry();
    rainGeo.setAttribute('position', new THREE.BufferAttribute(this.rainPositions, 3));
    this.rainMat = new THREE.LineBasicMaterial({
      color: 0xc2d8ea,
      transparent: true,
      opacity: 0,
      depthWrite: false,
    });
    this.rainLines = new THREE.LineSegments(rainGeo, this.rainMat);
    this.rainLines.frustumCulled = false;
    this.rainLines.visible = false;
    scene.add(this.rainLines);

    this.snowPositions = new Float32Array(SNOW_COUNT * 3);
    this.snowOffsets = new Float32Array(SNOW_COUNT * 3);
    for (let i = 0; i < SNOW_COUNT; i++) {
      this.snowOffsets[i * 3] = Math.random() * PRECIP_BOX_XZ;
      this.snowOffsets[i * 3 + 1] = Math.random() * PRECIP_BOX_Y;
      this.snowOffsets[i * 3 + 2] = Math.random() * PRECIP_BOX_XZ;
    }
    const snowGeo = new THREE.BufferGeometry();
    snowGeo.setAttribute('position', new THREE.BufferAttribute(this.snowPositions, 3));
    this.snowMat = new THREE.PointsMaterial({
      map: textures.snowFlakeTexture,
      color: 0xf0f6fc,
      size: 0.42,
      sizeAttenuation: true,
      transparent: true,
      opacity: 0,
      depthWrite: false,
      alphaTest: 0.15,
    });
    this.snowPoints = new THREE.Points(snowGeo, this.snowMat);
    this.snowPoints.frustumCulled = false;
    this.snowPoints.visible = false;
    scene.add(this.snowPoints);
  }

  public update(
    dt: number,
    cameraPos: THREE.Vector3,
    sample: WorldSample,
    calendar: CalendarState,
    onWetness?: (wetness: number) => void
  ): void {
    this.elapsed += dt;
    const { cloudCover, precipRate, isSnowing, windVx, windVz, humidity, soilMoisture } = sample;

    const hourAngle = ((calendar.hourOfDay - 12) / 24) * Math.PI * 2;
    const elevAngle = Math.asin(clamp(calendar.sunElevationSin, -0.95, 0.95));
    const azimuth = hourAngle + Math.PI;
    const sunDist = 180;
    const cosE = Math.cos(Math.max(0.08, Math.abs(elevAngle)));
    const sx = Math.sin(azimuth) * cosE * sunDist;
    const sy = Math.sin(elevAngle) * sunDist;
    const sz = Math.cos(azimuth) * cosE * sunDist * 0.72 + Math.sin(calendar.seasonPhase) * -42;

    const dayFactor = clamp((calendar.sunElevationSin + 0.08) / 0.28, 0, 1);
    const goldenFactor = clamp(1 - Math.abs(calendar.sunElevationSin - 0.16) / 0.24, 0, 1) * dayFactor;
    const stormFactor = clamp(cloudCover * 0.75 + clamp(precipRate / 5, 0, 1) * 0.45, 0, 1);

    const snapX = Math.round(cameraPos.x / 2) * 2;
    const snapZ = Math.round(cameraPos.z / 2) * 2;
    if (calendar.sunElevationSin > -0.05) {
      this.sunLight.position.set(snapX + sx, cameraPos.y + Math.max(18, sy), snapZ + sz);
      this.sunLight.color.copy(_sunNoon).lerp(_sunGolden, goldenFactor).lerp(_sunStorm, stormFactor * 0.78);
      this.sunLight.intensity = lerp(0.18, 2.55, dayFactor) * lerp(1.0, 0.34, stormFactor);
      this.sunDisc.visible = dayFactor > 0.05 && stormFactor < 0.85;
      this.sunDisc.position.set(cameraPos.x + sx * 2.4, cameraPos.y + Math.max(12, sy * 2.4), cameraPos.z + sz * 2.4);
      this.sunDisc.lookAt(cameraPos);
      const dm = this.sunDisc.material as THREE.MeshBasicMaterial;
      dm.color.copy(this.sunLight.color);
      dm.opacity = clamp((1 - stormFactor) * dayFactor * 0.92, 0, 0.92);
    } else {
      this.sunLight.position.set(snapX - sx, cameraPos.y + 95, snapZ - sz);
      this.sunLight.color.copy(_sunMoon);
      this.sunLight.intensity = lerp(0.42, 0.18, stormFactor);
      this.sunDisc.visible = false;
    }
    this.sunLight.target.position.set(snapX, cameraPos.y - 4, snapZ);
    this.sunLight.target.updateMatrixWorld();

    this.hemiLight.color.copy(_hemiSkyDay).lerp(_hemiSkyStorm, stormFactor * 0.72).lerp(_hemiSkyNight, 1 - dayFactor);
    this.hemiLight.groundColor.copy(_hemiGroundDay).lerp(_hemiGroundNight, 1 - dayFactor);
    this.hemiLight.intensity = lerp(0.36, 1.12, dayFactor) * lerp(1.0, 0.9, stormFactor);

    _skyCur
      .copy(_skyClearDay)
      .lerp(_skyGolden, goldenFactor * 0.72)
      .lerp(_skyStorm, stormFactor * 0.82)
      .lerp(_skyNight, 1 - dayFactor);
    (this.scene.background as THREE.Color).copy(_skyCur);
    this.fog.color.copy(_skyCur);
    const baseFog = 0.0028;
    const humidFog = Math.max(0, humidity - 0.55) * 0.0025;
    const stormFog = stormFactor * 0.0055 + (isSnowing && precipRate > 0.4 ? 0.0035 : 0);
    this.fog.density = clamp(baseFog + humidFog + stormFog, 0.0022, 0.0145);

    this.cloudLayerLow.position.set(cameraPos.x, cameraPos.y + 185, cameraPos.z);
    this.cloudLayerHigh.position.set(cameraPos.x, cameraPos.y + 245, cameraPos.z);
    if (this.cloudMatLow.map) {
      this.cloudMatLow.map.offset.x -= windVx * dt * 0.0014;
      this.cloudMatLow.map.offset.y -= windVz * dt * 0.0014;
    }
    if (this.cloudMatHigh.map) {
      this.cloudMatHigh.map.offset.x -= windVx * dt * 0.0009;
      this.cloudMatHigh.map.offset.y -= windVz * dt * 0.0009;
    }
    const cloudShade = lerp(0.95, 0.54, stormFactor) * lerp(0.18, 1.0, dayFactor);
    this.cloudMatLow.color.setRGB(cloudShade, cloudShade * 1.01, Math.min(1, cloudShade * 1.04));
    this.cloudMatHigh.color.setRGB(cloudShade * 0.92, cloudShade * 0.94, cloudShade * 0.98);
    this.cloudMatLow.opacity = clamp((cloudCover - 0.1) * 0.95, 0, 0.88);
    this.cloudMatHigh.opacity = clamp((cloudCover - 0.25) * 0.65, 0, 0.55);

    const wetness =
      clamp(soilMoisture * 0.65 + clamp(precipRate / 3.0, 0, 1) * 0.55, 0, 1) * (isSnowing ? 0.35 : 1.0);
    onWetness?.(wetness);

    const wrap = (v: number, size: number) => ((v % size) + size) % size;
    const halfXZ = PRECIP_BOX_XZ * 0.5;
    const halfY = PRECIP_BOX_Y * 0.5;
    const camBoxY = cameraPos.y + 4;

    const rainIntensity = !isSnowing ? clamp(precipRate / 4.5, 0, 1) : 0;
    if (rainIntensity > 0.03) {
      this.rainLines.visible = true;
      this.rainMat.opacity = clamp(0.18 + rainIntensity * 0.52, 0, 0.72);
      const activeCount = Math.floor(lerp(180, RAIN_COUNT, rainIntensity));
      this.rainLines.geometry.setDrawRange(0, activeCount * 2);

      const fallSpeed = 28;
      const streakDt = 0.055;
      const dxStreak = windVx * streakDt;
      const dyStreak = -fallSpeed * streakDt;
      const dzStreak = windVz * streakDt;

      for (let i = 0; i < activeCount; i++) {
        const oi = i * 3;
        const ox = wrap(this.rainOffsets[oi] + windVx * dt, PRECIP_BOX_XZ);
        const oy = wrap(this.rainOffsets[oi + 1] - fallSpeed * dt, PRECIP_BOX_Y);
        const oz = wrap(this.rainOffsets[oi + 2] + windVz * dt, PRECIP_BOX_XZ);
        this.rainOffsets[oi] = ox;
        this.rainOffsets[oi + 1] = oy;
        this.rainOffsets[oi + 2] = oz;

        // World-space anchored wrap around camera (walking/flying moves through the rain)
        const wx = cameraPos.x + (wrap(ox - cameraPos.x + halfXZ, PRECIP_BOX_XZ) - halfXZ);
        const wy = camBoxY + (wrap(oy - camBoxY + halfY, PRECIP_BOX_Y) - halfY);
        const wz = cameraPos.z + (wrap(oz - cameraPos.z + halfXZ, PRECIP_BOX_XZ) - halfXZ);

        const pi = i * 6;
        this.rainPositions[pi] = wx;
        this.rainPositions[pi + 1] = wy;
        this.rainPositions[pi + 2] = wz;
        this.rainPositions[pi + 3] = wx + dxStreak;
        this.rainPositions[pi + 4] = wy + dyStreak;
        this.rainPositions[pi + 5] = wz + dzStreak;
      }
      (this.rainLines.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    } else {
      this.rainLines.visible = false;
    }

    const snowIntensity = isSnowing ? clamp(precipRate / 3.2, 0, 1) : 0;
    if (snowIntensity > 0.03) {
      this.snowPoints.visible = true;
      this.snowMat.opacity = clamp(0.28 + snowIntensity * 0.62, 0, 0.9);
      const activeCount = Math.floor(lerp(180, SNOW_COUNT, snowIntensity));
      this.snowPoints.geometry.setDrawRange(0, activeCount);

      const fallSpeed = 3.2;

      for (let i = 0; i < activeCount; i++) {
        const oi = i * 3;
        const flutterX = Math.sin(this.elapsed * 2.1 + i * 0.7) * 0.9;
        const flutterZ = Math.cos(this.elapsed * 1.7 + i) * 0.7;
        const ox = wrap(this.snowOffsets[oi] + (windVx * 0.65 + flutterX) * dt, PRECIP_BOX_XZ);
        const oy = wrap(this.snowOffsets[oi + 1] - fallSpeed * dt, PRECIP_BOX_Y);
        const oz = wrap(this.snowOffsets[oi + 2] + (windVz * 0.65 + flutterZ) * dt, PRECIP_BOX_XZ);
        this.snowOffsets[oi] = ox;
        this.snowOffsets[oi + 1] = oy;
        this.snowOffsets[oi + 2] = oz;

        this.snowPositions[oi] = cameraPos.x + (wrap(ox - cameraPos.x + halfXZ, PRECIP_BOX_XZ) - halfXZ);
        this.snowPositions[oi + 1] = camBoxY + (wrap(oy - camBoxY + halfY, PRECIP_BOX_Y) - halfY);
        this.snowPositions[oi + 2] = cameraPos.z + (wrap(oz - cameraPos.z + halfXZ, PRECIP_BOX_XZ) - halfXZ);
      }
      (this.snowPoints.geometry.attributes.position as THREE.BufferAttribute).needsUpdate = true;
    } else {
      this.snowPoints.visible = false;
    }
  }

  public dispose(): void {
    this.sunDisc.geometry.dispose();
    (this.sunDisc.material as THREE.Material).dispose();
    this.cloudLayerLow.geometry.dispose();
    this.cloudMatLow.dispose();
    this.cloudMatHigh.map?.dispose();
    this.cloudMatHigh.dispose();
    this.rainLines.geometry.dispose();
    this.rainMat.dispose();
    this.snowPoints.geometry.dispose();
    this.snowMat.dispose();
  }
}
