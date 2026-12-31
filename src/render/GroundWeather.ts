// Live 3D atmosphere & weather driven strictly by sampleWorldState(x, z):
// - Procedural Rayleigh + Mie sky dome (midday, golden hour, twilight, starry night, storm slate)
// - Radiant sun core + soft radial atmospheric glow hidden smoothly above 72% cloud cover
// - Domain-warped drifting cumulus/stratus cloud domes with sun-facing silver/gold rim lighting
// - Weather-coupled aerial-perspective FogExp2 (2.2km-3.4km clear -> 350m-900m storms)
// - Directional rain streaks & drifting snow activating strictly at precipRate >= 0.25 mm/h

import * as THREE from 'three';
import { CalendarState } from '../sim/climateSim';
import { clamp, lerp, smoothstep } from '../sim/noise';
import { WorldSample } from '../sim/worldQuery';
import { ProceduralTextureSet } from './ProceduralTextures';

const RAIN_COUNT = 1200;
const SNOW_COUNT = 950;
const PRECIP_BOX_XZ = 54;
const PRECIP_BOX_Y = 34;

// Zenith sky palette
const _zenithClearDay = new THREE.Color(0x2862a8);
const _zenithGolden = new THREE.Color(0x2c4b7d);
const _zenithOvercast = new THREE.Color(0x5b6a79);
const _zenithStorm = new THREE.Color(0x29323d);
const _zenithTwilight = new THREE.Color(0x16223b);
const _zenithNight = new THREE.Color(0x060b14);

// Horizon & aerial-perspective haze palette
const _horizClearDay = new THREE.Color(0x9bc4e6);
const _horizGolden = new THREE.Color(0xe69f68);
const _horizOvercast = new THREE.Color(0x8896a4);
const _horizStorm = new THREE.Color(0x47525e);
const _horizTwilight = new THREE.Color(0x5e495f);
const _horizNight = new THREE.Color(0x0d1522);

// Sun & hemisphere light palette
const _sunNoon = new THREE.Color(0xfff5e0);
const _sunGolden = new THREE.Color(0xffb162);
const _sunOvercast = new THREE.Color(0xd4dde6);
const _sunStorm = new THREE.Color(0x8896a4);
const _sunMoon = new THREE.Color(0x5b7699);

const _hemiSkyDay = new THREE.Color(0x8ac0ec);
const _hemiSkyOvercast = new THREE.Color(0x7e8d9c);
const _hemiSkyStorm = new THREE.Color(0x505d6b);
const _hemiSkyNight = new THREE.Color(0x1b283a);
const _hemiGroundDay = new THREE.Color(0x4c4338);
const _hemiGroundNight = new THREE.Color(0x12151a);

// =========================================================================
// 1. PROCEDURAL RAYLEIGH + MIE ATMOSPHERIC SKY DOME SHADER
// =========================================================================
const SKY_VERTEX_SHADER = /* glsl */ `
  varying vec3 vWorldDir;
  void main() {
    vWorldDir = position;
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const SKY_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uZenithColor;
  uniform vec3 uHorizonColor;
  uniform vec3 uSunDir;
  uniform vec3 uSunColor;
  uniform float uDayFactor;
  uniform float uGoldenFactor;
  uniform float uTwilightFactor;
  uniform float uCloudCover;
  uniform float uStormFactor;
  uniform float uSunVis;
  uniform float uTime;

  varying vec3 vWorldDir;

  float skyHash(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  void main() {
    vec3 dir = normalize(vWorldDir);
    float elev = clamp(dir.y, 0.0, 1.0);

    // Smooth Rayleigh zenith-to-horizon scattering curve meeting uHorizonColor seamlessly at elev = 0
    float gradT = pow(elev, mix(0.52, 0.70, uStormFactor));
    vec3 skyCol = mix(uHorizonColor, uZenithColor, gradT);

    // Subtle mid-low aerial-perspective glow that vanishes smoothly right at elev = 0 to match FogExp2
    float lowBand = exp(-elev * 6.5) * smoothstep(0.0, 0.06, elev);
    skyCol = mix(skyCol, uHorizonColor * mix(1.05, 0.98, uStormFactor), lowBand * 0.32);

    vec3 sunD = normalize(uSunDir);
    float sunCos = dot(dir, sunD);
    float sunPos = max(sunCos, 0.0);

    // Broad warm Mie scattering halo & golden-hour horizon blush toward the sun azimuth
    float mieWide = pow(sunPos, 4.5);
    float mieTight = pow(sunPos, 32.0);
    float mieStrength = mix(1.0, 0.22, uStormFactor) * (1.0 - smoothstep(0.55, 0.92, uCloudCover) * 0.72);

    float horizonBand = exp(-elev * 6.5) * smoothstep(0.0, 0.035, elev);
    vec3 warmGlowCol = mix(uSunColor, vec3(1.0, 0.62, 0.32), uGoldenFactor * 0.78 + uTwilightFactor * 0.45);
    float azGlow = horizonBand * pow(max(dot(normalize(vec3(dir.x, 0.0, dir.z) + vec3(0.0001)), normalize(vec3(sunD.x, 0.0, sunD.z) + vec3(0.0001))), 0.0), 3.0);
    skyCol += warmGlowCol * (mieWide * 0.24 + mieTight * 0.40) * mieStrength * clamp(uDayFactor + uTwilightFactor * 0.55, 0.0, 1.0) * smoothstep(-0.01, 0.04, dir.y);
    skyCol += vec3(1.0, 0.54, 0.26) * azGlow * (uGoldenFactor * 0.40 + uTwilightFactor * 0.28) * (1.0 - uStormFactor * 0.85);

    // Crisp luminous solar core wrapped in a radiant atmospheric corona (hidden strictly above cloudCover > 0.72)
    if (uSunVis > 0.002 && sunD.y > -0.06) {
      float corona = pow(sunPos, 320.0) * 1.15 + pow(sunPos, 1100.0) * 1.65;
      float disc = smoothstep(0.99905, 0.99958, sunCos);
      vec3 coreCol = mix(vec3(1.0, 0.96, 0.86), vec3(1.0, 0.84, 0.58), uGoldenFactor * 0.75);
      skyCol += coreCol * (corona + disc * 3.4) * uSunVis * smoothstep(-0.04, 0.06, dir.y);
    }

    // Subtle crisp starfield & cool pale moon opposite the sun on clear nights
    float nightMask = (1.0 - uDayFactor) * (1.0 - smoothstep(0.22, 0.68, uCloudCover));
    if (nightMask > 0.02 && dir.y > 0.03) {
      // Equirectangular star grid
      vec2 starUv = vec2(atan(dir.z, dir.x) * 38.0, asin(elev) * 76.0);
      vec2 cell = floor(starUv);
      vec2 f = fract(starUv) - 0.5;
      float rnd = skyHash(cell);
      if (rnd > 0.986) {
        vec2 jitter = (vec2(skyHash(cell + 17.3), skyHash(cell + 43.1)) - 0.5) * 0.55;
        float dStar = length(f - jitter);
        float twinkle = 0.74 + 0.26 * sin(uTime * (1.8 + rnd * 4.0) + rnd * 91.0);
        float starVal = smoothstep(0.22, 0.03, dStar) * twinkle * smoothstep(0.03, 0.22, dir.y);
        skyCol += vec3(0.80, 0.88, 1.0) * starVal * nightMask * 0.95;
      }

      // Soft silver moon opposite the sun
      vec3 moonDir = normalize(vec3(-sunD.x, max(0.24, -sunD.y * 0.75 + 0.22), -sunD.z));
      float moonCos = dot(dir, moonDir);
      float moonHalo = pow(max(moonCos, 0.0), 64.0) * 0.20;
      float moonDisc = smoothstep(0.99935, 0.99968, moonCos) * 0.95;
      skyCol += vec3(0.76, 0.85, 0.98) * (moonHalo + moonDisc) * nightMask;
    }

    // Below horizon stays matched to uHorizonColor near eye-level so fogged ocean/mountains have zero seam
    if (dir.y < 0.0) {
      float underT = smoothstep(-0.04, -0.30, dir.y);
      skyCol = mix(uHorizonColor, uHorizonColor * 0.86, underT);
    }

    gl_FragColor = vec4(skyCol, 1.0);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

// =========================================================================
// 2. SOFT DOMAIN-WARPED CUMULUS/STRATUS CLOUD DECK SHADER WITH SUN RIM
// =========================================================================
const CLOUD_VERTEX_SHADER = /* glsl */ `
  varying vec3 vLocalPos;
  varying vec3 vWorldPos;
  void main() {
    vLocalPos = position;
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const CLOUD_FRAGMENT_SHADER = /* glsl */ `
  uniform sampler2D uCloudMap;
  uniform vec2 uWindOffset;
  uniform vec3 uSunDir;
  uniform vec3 uSunColor;
  uniform vec3 uHorizonColor;
  uniform float uCloudCover;
  uniform float uOvercastMix;
  uniform float uStormFactor;
  uniform float uDayFactor;
  uniform float uGoldenFactor;
  uniform float uLayerScale;
  uniform float uIsHighLayer;

  varying vec3 vLocalPos;
  varying vec3 vWorldPos;

  float sampleCloudField(vec2 p) {
    // Domain-warped multi-octave billowy cumulus/stratus silhouette using full-range R + warp GB
    vec2 warp = texture2D(uCloudMap, p * 0.48 + vec2(0.17, -0.23)).gb - 0.5;
    vec2 wp = p + warp * 0.16;
    float n1 = texture2D(uCloudMap, wp).r;
    float n2 = texture2D(uCloudMap, wp * 2.15 + vec2(0.31, 0.67) - warp * 0.10).r;
    float n3 = texture2D(uCloudMap, wp * 4.30 + vec2(-0.42, 0.19)).r;
    return n1 * 0.60 + n2 * 0.28 + n3 * 0.12;
  }

  void main() {
    float rDist = length(vLocalPos.xz);
    float edgeFade = 1.0 - smoothstep(1350.0, 3100.0, rDist);
    if (edgeFade <= 0.004 || uCloudCover <= 0.03) discard;

    vec2 baseUv = vWorldPos.xz * uLayerScale + uWindOffset;
    float field = sampleCloudField(baseUv);

    // Sculpt feathery fair-weather cumulus at 0-30%, layered Nordic decks at 35-68%, brooding storm banks at 70%+
    float coverBias = mix(0.74, 0.20, clamp(uCloudCover, 0.0, 1.0));
    float softness = mix(0.28, 0.40, uOvercastMix);
    float density = smoothstep(coverBias - 0.06, coverBias + softness, field);
    density = pow(density, mix(1.15, 0.85, uStormFactor));
    if (uIsHighLayer > 0.5) {
      density *= mix(0.46, 0.64, uOvercastMix);
    }

    float maxAlpha = mix(
      mix(0.42, 0.78, uOvercastMix),
      0.92,
      uStormFactor
    ) * (uIsHighLayer > 0.5 ? 0.64 : 1.0);
    float alpha = clamp(density * maxAlpha * edgeFade, 0.0, 0.94);
    if (alpha <= 0.004) discard;

    // Directional thickness sample toward the sun for soft silver/golden rim lighting & moody storm bellies
    vec3 sunD = normalize(uSunDir);
    vec2 sunStep = normalize(sunD.xz + vec2(0.0001)) * (uIsHighLayer > 0.5 ? 0.026 : 0.038);
    float towardSun = sampleCloudField(baseUv + sunStep);
    float rimLit = clamp((field - towardSun) * 2.2 + 0.54, 0.0, 1.0);
    float thinEdge = 1.0 - smoothstep(0.14, 0.84, density);

    vec3 viewDir = normalize(vWorldPos - cameraPosition);
    float sunForward = pow(max(dot(viewDir, sunD), 0.0), 5.0);

    // Base bright tops & dark rain-bearing bellies
    float dayScale = mix(0.14, 1.0, uDayFactor);
    vec3 litTop = mix(vec3(0.99, 0.99, 1.00), vec3(0.84, 0.87, 0.91), uOvercastMix);
    litTop = mix(litTop, vec3(0.54, 0.58, 0.64), uStormFactor);
    litTop = mix(litTop, vec3(1.0, 0.76, 0.52), uGoldenFactor * (1.0 - uStormFactor * 0.72) * 0.66);

    vec3 belly = mix(vec3(0.75, 0.81, 0.89), vec3(0.56, 0.61, 0.68), uOvercastMix);
    belly = mix(belly, vec3(0.24, 0.28, 0.34), uStormFactor);
    belly = mix(belly, vec3(0.58, 0.44, 0.48), uGoldenFactor * (1.0 - uStormFactor * 0.65) * 0.52);

    float lightMix = clamp(rimLit * 0.66 + thinEdge * 0.34, 0.0, 1.0);
    vec3 cloudCol = mix(belly, litTop, lightMix) * dayScale;

    // Silver-lining / warm golden rim scattering along cloud edges facing the sun
    vec3 rimColor = mix(uSunColor, vec3(1.0, 0.70, 0.40), uGoldenFactor * 0.78);
    float rimGlow = (thinEdge * 0.70 + 0.30) * sunForward * mix(0.75, 0.16, uStormFactor) * uDayFactor;
    cloudCol += rimColor * rimGlow * 0.78;

    // Distant horizon aerial-perspective blend so cloud decks dissolve cleanly into horizon haze
    float horizonTint = smoothstep(900.0, 2850.0, rDist);
    cloudCol = mix(cloudCol, uHorizonColor, horizonTint * 0.86);

    gl_FragColor = vec4(cloudCol, alpha);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

function createCurvedCloudGeometry(radius: number, archDrop: number, segs = 28): THREE.BufferGeometry {
  const geo = new THREE.PlaneGeometry(radius * 2, radius * 2, segs, segs);
  geo.rotateX(Math.PI / 2);
  const pos = geo.attributes.position as THREE.BufferAttribute;
  const rSqMax = radius * radius;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    const r2 = Math.min(x * x + z * z, rSqMax);
    pos.setY(i, -(r2 / rSqMax) * archDrop);
  }
  pos.needsUpdate = true;
  return geo;
}

export class GroundWeather {
  public readonly sunLight: THREE.DirectionalLight;
  public readonly hemiLight: THREE.HemisphereLight;
  public readonly fog: THREE.FogExp2;

  // Exposed live atmosphere colors & sun state for water reflections
  public readonly skyZenithColor = new THREE.Color(0x2862a8);
  public readonly skyHorizonColor = new THREE.Color(0x9bc4e6);
  public readonly sunDirection = new THREE.Vector3(0.4, 0.7, 0.5).normalize();
  public sunVisibility = 1.0;
  public goldenFactor = 0.0;

  private readonly scene: THREE.Scene;
  private readonly skyDome: THREE.Mesh;
  private readonly skyMat: THREE.ShaderMaterial;
  private readonly cloudLayerLow: THREE.Mesh;
  private readonly cloudLayerHigh: THREE.Mesh;
  private readonly cloudMatLow: THREE.ShaderMaterial;
  private readonly cloudMatHigh: THREE.ShaderMaterial;

  private readonly rainLines: THREE.LineSegments;
  private readonly rainPositions: Float32Array;
  private readonly rainOffsets: Float32Array;
  private readonly rainMat: THREE.LineBasicMaterial;

  private readonly snowPoints: THREE.Points;
  private readonly snowPositions: Float32Array;
  private readonly snowOffsets: Float32Array;
  private readonly snowMat: THREE.PointsMaterial;

  private elapsed = 0;
  private cloudOffsetLowX = 0;
  private cloudOffsetLowZ = 0;
  private cloudOffsetHighX = 0;
  private cloudOffsetHighZ = 0;

  constructor(scene: THREE.Scene, textures: ProceduralTextureSet, isSoftwareGl: boolean) {
    this.scene = scene;

    // Pale-blue aerial-perspective fog extending 2.2-3.4km under clear high-pressure skies
    this.fog = new THREE.FogExp2(0x9bc4e6, 0.00058);
    scene.fog = this.fog;
    scene.background = new THREE.Color(0x9bc4e6);

    this.sunLight = new THREE.DirectionalLight(0xfff5e0, 2.45);
    this.sunLight.castShadow = !isSoftwareGl;
    this.sunLight.shadow.mapSize.set(1024, 1024);
    const d = 76;
    this.sunLight.shadow.camera.left = -d;
    this.sunLight.shadow.camera.right = d;
    this.sunLight.shadow.camera.top = d;
    this.sunLight.shadow.camera.bottom = -d;
    this.sunLight.shadow.camera.near = 10;
    this.sunLight.shadow.camera.far = 380;
    this.sunLight.shadow.bias = -0.0006;
    this.sunLight.shadow.normalBias = 0.03;
    scene.add(this.sunLight);
    scene.add(this.sunLight.target);

    this.hemiLight = new THREE.HemisphereLight(0x8ac0ec, 0x4c4338, 0.92);
    scene.add(this.hemiLight);

    // 1. Procedural Rayleigh + Mie sky dome (replaces flat sun circle & solid background)
    const skyGeo = new THREE.SphereGeometry(5200, 32, 20);
    this.skyMat = new THREE.ShaderMaterial({
      uniforms: {
        uZenithColor: { value: this.skyZenithColor.clone() },
        uHorizonColor: { value: this.skyHorizonColor.clone() },
        uSunDir: { value: this.sunDirection.clone() },
        uSunColor: { value: new THREE.Color(0xfff5e0) },
        uDayFactor: { value: 1.0 },
        uGoldenFactor: { value: 0.0 },
        uTwilightFactor: { value: 0.0 },
        uCloudCover: { value: 0.15 },
        uStormFactor: { value: 0.0 },
        uSunVis: { value: 1.0 },
        uTime: { value: 0.0 },
      },
      vertexShader: SKY_VERTEX_SHADER,
      fragmentShader: SKY_FRAGMENT_SHADER,
      side: THREE.BackSide,
      depthWrite: false,
      depthTest: true,
      fog: false,
    });
    this.skyDome = new THREE.Mesh(skyGeo, this.skyMat);
    this.skyDome.frustumCulled = false;
    this.skyDome.renderOrder = -10;
    scene.add(this.skyDome);

    // 2. Curved domain-warped cumulus/stratus cloud decks with sun-facing rim lighting
    const cloudGeo = createCurvedCloudGeometry(3200, 220, 24);
    const makeCloudMat = (layerScale: number, isHigh: number) =>
      new THREE.ShaderMaterial({
        uniforms: {
          uCloudMap: { value: textures.cloudTexture },
          uWindOffset: { value: new THREE.Vector2(0, 0) },
          uSunDir: { value: this.sunDirection.clone() },
          uSunColor: { value: new THREE.Color(0xfff5e0) },
          uHorizonColor: { value: this.skyHorizonColor.clone() },
          uCloudCover: { value: 0.18 },
          uOvercastMix: { value: 0.0 },
          uStormFactor: { value: 0.0 },
          uDayFactor: { value: 1.0 },
          uGoldenFactor: { value: 0.0 },
          uLayerScale: { value: layerScale },
          uIsHighLayer: { value: isHigh },
        },
        vertexShader: CLOUD_VERTEX_SHADER,
        fragmentShader: CLOUD_FRAGMENT_SHADER,
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
        fog: false,
      });

    this.cloudMatLow = makeCloudMat(0.00044, 0.0);
    this.cloudLayerLow = new THREE.Mesh(cloudGeo, this.cloudMatLow);
    this.cloudLayerLow.frustumCulled = false;
    this.cloudLayerLow.renderOrder = -5;
    scene.add(this.cloudLayerLow);

    this.cloudMatHigh = makeCloudMat(0.00072, 1.0);
    this.cloudLayerHigh = new THREE.Mesh(cloudGeo, this.cloudMatHigh);
    this.cloudLayerHigh.frustumCulled = false;
    this.cloudLayerHigh.renderOrder = -6;
    scene.add(this.cloudLayerHigh);

    // 3. Rain streaks (active strictly at precipRate >= 0.25 mm/h)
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

    // 4. Drifting snow flakes (active strictly at precipRate >= 0.25 mm/h)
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

    this.sunDirection.set(sx, sy, sz).normalize();

    const dayFactor = clamp((calendar.sunElevationSin + 0.08) / 0.28, 0, 1);
    const goldenFactor = clamp(1 - Math.abs(calendar.sunElevationSin - 0.15) / 0.25, 0, 1) * dayFactor;
    const twilightFactor = clamp(1 - Math.abs(calendar.sunElevationSin + 0.02) / 0.16, 0, 1) * (1 - dayFactor * 0.55);
    this.goldenFactor = goldenFactor;

    // Distinct 3-regime sky & cloud transitions:
    // 0-30%: clear blue sky, wispy white clouds, strong sun, 2.2-3.4km aerial-perspective visibility
    // 35-68%: moody dry Nordic overcast (grey-white layers, softened daylight, ZERO rain)
    // 70%+: brooding storm slate deck, misty storm fog (350-900m), fully obscured sun
    const overcastMix = smoothstep(0.30, 0.68, cloudCover);
    const stormCloudMix = smoothstep(0.68, 0.88, cloudCover);
    const precipActive = precipRate >= 0.25;
    const precipBoost = precipActive ? clamp((precipRate - 0.25) / 3.8, 0, 1) : 0;
    const stormFactor = clamp(stormCloudMix * 0.84 + precipBoost * 0.34, 0, 1);

    // Sun core & Mie halo visibility: completely obscured once cloudCover > 0.72
    const sunDiscVis = cloudCover > 0.72 ? 0.0 : 1.0 - smoothstep(0.46, 0.72, cloudCover);
    this.sunVisibility = clamp(sunDiscVis * dayFactor, 0, 1);

    // Directional sun / moonlight rig
    const snapX = Math.round(cameraPos.x / 2) * 2;
    const snapZ = Math.round(cameraPos.z / 2) * 2;
    if (calendar.sunElevationSin > -0.05) {
      this.sunLight.position.set(snapX + sx, cameraPos.y + Math.max(18, sy), snapZ + sz);
      this.sunLight.color
        .copy(_sunNoon)
        .lerp(_sunGolden, goldenFactor * (1 - overcastMix * 0.52))
        .lerp(_sunOvercast, overcastMix * 0.72)
        .lerp(_sunStorm, stormFactor * 0.82);
      this.sunLight.intensity =
        lerp(0.18, 2.8, dayFactor) * lerp(1.0, 0.56, overcastMix) * lerp(1.0, 0.36, stormFactor);
    } else {
      this.sunLight.position.set(snapX - sx, cameraPos.y + 95, snapZ - sz);
      this.sunLight.color.copy(_sunMoon);
      this.sunLight.intensity = lerp(0.44, 0.16, Math.max(overcastMix * 0.45, stormFactor));
    }
    this.sunLight.target.position.set(snapX, cameraPos.y - 4, snapZ);
    this.sunLight.target.updateMatrixWorld();

    this.hemiLight.color
      .copy(_hemiSkyDay)
      .lerp(_hemiSkyOvercast, overcastMix * 0.78)
      .lerp(_hemiSkyStorm, stormFactor * 0.82)
      .lerp(_hemiSkyNight, 1 - dayFactor);
    this.hemiLight.groundColor.copy(_hemiGroundDay).lerp(_hemiGroundNight, 1 - dayFactor);
    this.hemiLight.intensity =
      lerp(0.36, 1.16, dayFactor) * lerp(1.0, 0.94, overcastMix) * lerp(1.0, 0.84, stormFactor);

    // Compute live Rayleigh zenith & horizon colors
    this.skyZenithColor
      .copy(_zenithClearDay)
      .lerp(_zenithGolden, goldenFactor * 0.65 * (1 - overcastMix * 0.55))
      .lerp(_zenithOvercast, overcastMix * 0.88)
      .lerp(_zenithStorm, stormFactor * 0.88)
      .lerp(_zenithTwilight, twilightFactor * 0.75)
      .lerp(_zenithNight, (1 - dayFactor) * (1 - twilightFactor * 0.55));

    this.skyHorizonColor
      .copy(_horizClearDay)
      .lerp(_horizGolden, goldenFactor * 0.82 * (1 - overcastMix * 0.62))
      .lerp(_horizOvercast, overcastMix * 0.88)
      .lerp(_horizStorm, stormFactor * 0.88)
      .lerp(_horizTwilight, twilightFactor * 0.72)
      .lerp(_horizNight, (1 - dayFactor) * (1 - twilightFactor * 0.5));

    // Sync scene background & aerial-perspective FogExp2 cleanly to live horizon color
    (this.scene.background as THREE.Color).copy(this.skyHorizonColor);
    this.fog.color.copy(this.skyHorizonColor);

    // Weather-driven distance visibility:
    // Clear high-pressure: density ~0.00046-0.00068 (crisp 2.2km-3.4km aerial-perspective visibility)
    // Dry overcast: density ~0.0010-0.0016 (~950m-1.5km Nordic visibility)
    // Heavy rain / snowstorm: density ~0.0020-0.0044 (~350m-800m moody storm mist)
    const clearBase = 0.00046;
    const humidHaze = Math.max(0, humidity - 0.55) * 0.00042;
    const overcastHaze = overcastMix * 0.00088;
    const stormMist =
      stormFactor * 0.00135 +
      precipBoost * 0.00135 +
      (isSnowing && precipRate >= 0.4 ? 0.0011 : 0);
    this.fog.density = clamp(clearBase + humidHaze + overcastHaze + stormMist, 0.00042, 0.0046);

    // Update procedural sky dome uniforms
    this.skyDome.position.copy(cameraPos);
    const su = this.skyMat.uniforms;
    su.uZenithColor.value.copy(this.skyZenithColor);
    su.uHorizonColor.value.copy(this.skyHorizonColor);
    su.uSunDir.value.copy(this.sunDirection);
    su.uSunColor.value.copy(this.sunLight.color);
    su.uDayFactor.value = dayFactor;
    su.uGoldenFactor.value = goldenFactor;
    su.uTwilightFactor.value = twilightFactor;
    su.uCloudCover.value = cloudCover;
    su.uStormFactor.value = stormFactor;
    su.uSunVis.value = this.sunVisibility;
    su.uTime.value = this.elapsed;

    // Update curved domain-warped cloud domes (high enough to arch cleanly over mountain vistas)
    this.cloudLayerLow.position.set(cameraPos.x, cameraPos.y + 420, cameraPos.z);
    this.cloudLayerHigh.position.set(cameraPos.x, cameraPos.y + 620, cameraPos.z);
    this.cloudOffsetLowX = (this.cloudOffsetLowX - windVx * dt * 0.00046) % 100.0;
    this.cloudOffsetLowZ = (this.cloudOffsetLowZ - windVz * dt * 0.00046) % 100.0;
    this.cloudOffsetHighX = (this.cloudOffsetHighX - windVx * dt * 0.00030) % 100.0;
    this.cloudOffsetHighZ = (this.cloudOffsetHighZ - windVz * dt * 0.00030) % 100.0;

    const clu = this.cloudMatLow.uniforms;
    clu.uWindOffset.value.set(this.cloudOffsetLowX, this.cloudOffsetLowZ);
    clu.uSunDir.value.copy(this.sunDirection);
    clu.uSunColor.value.copy(this.sunLight.color);
    clu.uHorizonColor.value.copy(this.skyHorizonColor);
    clu.uCloudCover.value = cloudCover;
    clu.uOvercastMix.value = overcastMix;
    clu.uStormFactor.value = stormFactor;
    clu.uDayFactor.value = dayFactor;
    clu.uGoldenFactor.value = goldenFactor;

    const chu = this.cloudMatHigh.uniforms;
    chu.uWindOffset.value.set(this.cloudOffsetHighX + 0.37, this.cloudOffsetHighZ - 0.21);
    chu.uSunDir.value.copy(this.sunDirection);
    chu.uSunColor.value.copy(this.sunLight.color);
    chu.uHorizonColor.value.copy(this.skyHorizonColor);
    chu.uCloudCover.value = cloudCover;
    chu.uOvercastMix.value = overcastMix;
    chu.uStormFactor.value = stormFactor;
    chu.uDayFactor.value = dayFactor;
    chu.uGoldenFactor.value = goldenFactor;

    const rainWetBoost = precipActive ? clamp((precipRate - 0.25) / 2.8, 0, 1) * 0.56 : 0;
    const wetness =
      clamp(soilMoisture * 0.60 + rainWetBoost, 0, 1) * (isSnowing ? 0.35 : 1.0);
    onWetness?.(wetness);

    const wrap = (v: number, size: number) => ((v % size) + size) % size;
    const halfXZ = PRECIP_BOX_XZ * 0.5;
    const halfY = PRECIP_BOX_Y * 0.5;
    const camBoxY = cameraPos.y + 4;

    // Rain particles ONLY activate once precipRate >= 0.25 mm/h
    if (!isSnowing && precipRate >= 0.25) {
      const rainLinear = clamp((precipRate - 0.25) / 3.75, 0, 1);
      const rainCurve = Math.pow(rainLinear, 0.72);
      this.rainLines.visible = true;
      this.rainMat.opacity = clamp(lerp(0.15, 0.74, rainCurve), 0, 0.74);
      const activeCount = Math.floor(lerp(65, RAIN_COUNT, rainCurve));
      this.rainLines.geometry.setDrawRange(0, activeCount * 2);

      const fallSpeed = lerp(24, 30, rainCurve);
      const streakDt = lerp(0.044, 0.058, rainCurve);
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

    // Snow flakes ONLY activate once precipRate >= 0.25 mm/h
    if (isSnowing && precipRate >= 0.25) {
      const snowLinear = clamp((precipRate - 0.25) / 3.25, 0, 1);
      const snowCurve = Math.pow(snowLinear, 0.75);
      this.snowPoints.visible = true;
      this.snowMat.opacity = clamp(lerp(0.22, 0.90, snowCurve), 0, 0.90);
      const activeCount = Math.floor(lerp(65, SNOW_COUNT, snowCurve));
      this.snowPoints.geometry.setDrawRange(0, activeCount);

      const fallSpeed = lerp(2.6, 3.6, snowCurve);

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
    this.scene.remove(this.skyDome);
    this.skyDome.geometry.dispose();
    this.skyMat.dispose();
    this.scene.remove(this.cloudLayerLow);
    this.scene.remove(this.cloudLayerHigh);
    this.cloudLayerLow.geometry.dispose();
    this.cloudMatLow.dispose();
    this.cloudMatHigh.dispose();
    this.scene.remove(this.rainLines);
    this.rainLines.geometry.dispose();
    this.rainMat.dispose();
    this.scene.remove(this.snowPoints);
    this.snowPoints.geometry.dispose();
    this.snowMat.dispose();
  }
}
