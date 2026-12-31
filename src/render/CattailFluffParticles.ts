// Ultra-lightweight pooled THREE.Points seed-fluff particle layer (1 draw call, zero per-frame GC).
// Emits soft warm-white cottony seed-fluff specks right off nearby Stage 5 (Bursting Fluff) cattail
// heads (plus sparse stragglers during windy Stage 6 gusts) and drifts them downwind with gentle
// updraft bobbing, turbulent eddies, and smooth alpha fade-in/fade-out.

import * as THREE from 'three';
import { clamp, lerp } from '../sim/noise';

const MAX_FLUFF_PARTICLES = 260;
const MAX_FLUFF_EMITTERS = 256;

export class CattailFluffParticles {
  public readonly points: THREE.Points;

  private readonly geo: THREE.BufferGeometry;
  private readonly mat: THREE.ShaderMaterial;

  // Flat pre-allocated particle pool (zero per-frame allocations)
  private readonly posArr = new Float32Array(MAX_FLUFF_PARTICLES * 3);
  private readonly alphaArr = new Float32Array(MAX_FLUFF_PARTICLES);
  private readonly sizeArr = new Float32Array(MAX_FLUFF_PARTICLES);

  private readonly velX = new Float32Array(MAX_FLUFF_PARTICLES);
  private readonly velY = new Float32Array(MAX_FLUFF_PARTICLES);
  private readonly velZ = new Float32Array(MAX_FLUFF_PARTICLES);
  private readonly age = new Float32Array(MAX_FLUFF_PARTICLES);
  private readonly maxLife = new Float32Array(MAX_FLUFF_PARTICLES);
  private readonly phase = new Float32Array(MAX_FLUFF_PARTICLES);
  private readonly baseSize = new Float32Array(MAX_FLUFF_PARTICLES);
  private readonly active = new Uint8Array(MAX_FLUFF_PARTICLES);

  // Active nearby reedbed head emitters: [x, headTopY, z, intensity]
  private readonly emitterData = new Float32Array(MAX_FLUFF_EMITTERS * 4);
  private emitterCount = 0;
  private totalEmitterWeight = 0;
  private activeCount = 0;
  private spawnAccum = 0;
  private cursor = 0;
  private rngState = 0x5f3759df;

  private readonly posAttr: THREE.BufferAttribute;
  private readonly alphaAttr: THREE.BufferAttribute;
  private readonly sizeAttr: THREE.BufferAttribute;
  private readonly sunColorUniform = { value: new THREE.Color(0xfff6e5) };
  private readonly dayFactorUniform = { value: 1.0 };

  constructor(fluffTexture: THREE.Texture) {
    this.geo = new THREE.BufferGeometry();
    this.posAttr = new THREE.BufferAttribute(this.posArr, 3);
    this.posAttr.setUsage(THREE.DynamicDrawUsage);
    this.alphaAttr = new THREE.BufferAttribute(this.alphaArr, 1);
    this.alphaAttr.setUsage(THREE.DynamicDrawUsage);
    this.sizeAttr = new THREE.BufferAttribute(this.sizeArr, 1);
    this.sizeAttr.setUsage(THREE.DynamicDrawUsage);

    this.geo.setAttribute('position', this.posAttr);
    this.geo.setAttribute('aAlpha', this.alphaAttr);
    this.geo.setAttribute('aSize', this.sizeAttr);
    this.geo.setDrawRange(0, 0);

    this.mat = new THREE.ShaderMaterial({
      uniforms: {
        uMap: { value: fluffTexture },
        uSunColor: this.sunColorUniform,
        uDayFactor: this.dayFactorUniform,
      },
      vertexShader: `
        attribute float aAlpha;
        attribute float aSize;
        varying float vAlpha;
        void main() {
          vAlpha = aAlpha;
          vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
          float dist = max(1.5, -mvPosition.z);
          gl_PointSize = clamp((aSize * 275.0) / dist, 2.8, 26.0);
          gl_Position = projectionMatrix * mvPosition;
        }
      `,
      fragmentShader: `
        uniform sampler2D uMap;
        uniform vec3 uSunColor;
        uniform float uDayFactor;
        varying float vAlpha;
        void main() {
          if (vAlpha <= 0.004) discard;
          vec4 tex = texture2D(uMap, gl_PointCoord);
          float alpha = tex.a * vAlpha;
          if (alpha <= 0.01) discard;
          // Warm creamy daylight glow softening smoothly toward dusk/night
          vec3 lightTint = mix(vec3(0.36, 0.40, 0.50), mix(vec3(0.99, 0.97, 0.92), uSunColor, 0.35), uDayFactor);
          gl_FragColor = vec4(tex.rgb * lightTint, alpha);
        }
      `,
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.NormalBlending,
    });

    this.points = new THREE.Points(this.geo, this.mat);
    this.points.frustumCulled = false;
    this.points.visible = false;
    this.points.renderOrder = 3;
  }

  private rand(): number {
    let x = this.rngState | 0;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.rngState = x;
    return ((x >>> 0) % 100000) / 100000;
  }

  /**
   * Resets emitter slots before repopulating from nearby Stage 5 (BurstingFluff) & Stage 6 reedbeds.
   */
  public clearEmitters(): void {
    this.emitterCount = 0;
    this.totalEmitterWeight = 0;
  }

  /**
   * Registers an active nearby reedbed upper-head emitter point (x, headTopY, z, intensity 0..1).
   */
  public addEmitter(x: number, y: number, z: number, intensity: number): void {
    if (this.emitterCount >= MAX_FLUFF_EMITTERS) return;
    const o = this.emitterCount * 4;
    this.emitterData[o] = x;
    this.emitterData[o + 1] = y;
    this.emitterData[o + 2] = z;
    this.emitterData[o + 3] = intensity;
    this.emitterCount++;
    this.totalEmitterWeight += intensity;
  }

  private spawnParticle(windVx: number, windVz: number, windSpd: number): void {
    if (this.emitterCount === 0) return;

    // Pick a free slot cleanly (or recycle oldest cursor slot if pool is saturated)
    let slot = -1;
    for (let k = 0; k < MAX_FLUFF_PARTICLES; k++) {
      const idx = (this.cursor + k) % MAX_FLUFF_PARTICLES;
      if (this.active[idx] === 0) {
        slot = idx;
        this.cursor = (idx + 1) % MAX_FLUFF_PARTICLES;
        break;
      }
    }
    if (slot < 0) {
      slot = this.cursor;
      this.cursor = (this.cursor + 1) % MAX_FLUFF_PARTICLES;
    }

    // Select an emitter weighted by stage intensity (Stage 5 dominates over sparse Stage 6 stragglers)
    let pick = this.rand() * this.totalEmitterWeight;
    let chosen = 0;
    for (let e = 0; e < this.emitterCount; e++) {
      pick -= this.emitterData[e * 4 + 3];
      if (pick <= 0) {
        chosen = e;
        break;
      }
    }
    const eo = chosen * 4;
    const ex = this.emitterData[eo] + (this.rand() - 0.5) * 0.55;
    const ey = this.emitterData[eo + 1] + (this.rand() - 0.42) * 0.28;
    const ez = this.emitterData[eo + 2] + (this.rand() - 0.5) * 0.55;

    const p3 = slot * 3;
    this.posArr[p3] = ex;
    this.posArr[p3 + 1] = ey;
    this.posArr[p3 + 2] = ez;

    // Buoyant downwind drift plus light swirling eddies & gentle upward thermal lift
    const dragFactor = lerp(0.36, 0.66, this.rand());
    const driftVx = windSpd > 0.3 ? windVx * dragFactor : (this.rand() - 0.5) * 0.7;
    const driftVz = windSpd > 0.3 ? windVz * dragFactor : (this.rand() - 0.5) * 0.7;
    this.velX[slot] = driftVx + (this.rand() - 0.5) * 0.75;
    this.velY[slot] = 0.08 + this.rand() * 0.24 + clamp(windSpd * 0.015, 0, 0.22);
    this.velZ[slot] = driftVz + (this.rand() - 0.5) * 0.75;

    this.age[slot] = 0;
    this.maxLife[slot] = lerp(4.2, 9.0, this.rand());
    this.phase[slot] = this.rand() * Math.PI * 2;
    this.baseSize[slot] = lerp(0.09, 0.21, this.rand());
    this.sizeArr[slot] = this.baseSize[slot];
    this.alphaArr[slot] = 0;
    this.active[slot] = 1;
  }

  /**
   * Advances pooled seed-fluff particles with live wind vector, turbulence, updraft bobbing,
   * smooth fade-in/out, and zero per-frame allocations.
   */
  public update(
    dt: number,
    camX: number,
    camZ: number,
    windVx: number,
    windVz: number,
    sunColor: THREE.Color,
    dayFactor: number
  ): void {
    const safeDt = clamp(dt, 0, 0.1);
    const windSpd = Math.hypot(windVx, windVz);

    // Emit warm-white fuzzy seed specks from nearby active Stage 5 (and windy Stage 6) reedbeds
    if (this.emitterCount > 0 && this.totalEmitterWeight > 0.05) {
      const densityScale = clamp(this.totalEmitterWeight / 18.0, 0.18, 1.45);
      // Noticeably surge emission rate during brisk autumn breezes/gusts
      const windRate = 8.0 + clamp(windSpd, 0, 18.0) * 3.4;
      const emitPerSec = clamp(windRate * densityScale, 6.0, 72.0);
      this.spawnAccum += emitPerSec * safeDt;
      const toSpawn = Math.min(8, Math.floor(this.spawnAccum));
      if (toSpawn > 0) {
        this.spawnAccum -= toSpawn;
        for (let s = 0; s < toSpawn; s++) {
          this.spawnParticle(windVx, windVz, windSpd);
        }
      }
    } else {
      this.spawnAccum = 0;
    }

    let liveCount = 0;
    let highestActive = 0;
    const maxDistSq = 74.0 * 74.0;
    const damp = 1.0 - Math.exp(-safeDt * 1.35);

    for (let i = 0; i < MAX_FLUFF_PARTICLES; i++) {
      if (this.active[i] === 0) {
        this.alphaArr[i] = 0;
        continue;
      }

      const nextAge = this.age[i] + safeDt;
      const life = this.maxLife[i];
      const p3 = i * 3;
      const dxC = this.posArr[p3] - camX;
      const dzC = this.posArr[p3 + 2] - camZ;

      if (nextAge >= life || dxC * dxC + dzC * dzC > maxDistSq) {
        this.active[i] = 0;
        this.alphaArr[i] = 0;
        continue;
      }

      this.age[i] = nextAge;
      const t = nextAge / life;
      const ph = this.phase[i];

      // Gently steer particle velocity toward live wind + buoyant turbulent curls
      const targetVx = windVx * 0.52 + Math.sin(nextAge * 1.45 + ph) * 0.55;
      const targetVz = windVz * 0.52 + Math.cos(nextAge * 1.25 + ph * 1.3) * 0.55;
      const targetVy = Math.sin(nextAge * 1.9 + ph) * 0.24 + (t < 0.45 ? 0.10 : -0.09);

      this.velX[i] = lerp(this.velX[i], targetVx, damp);
      this.velY[i] = lerp(this.velY[i], targetVy, damp);
      this.velZ[i] = lerp(this.velZ[i], targetVz, damp);

      this.posArr[p3] += this.velX[i] * safeDt;
      this.posArr[p3 + 1] += this.velY[i] * safeDt;
      this.posArr[p3 + 2] += this.velZ[i] * safeDt;

      // Smooth fade-in (0..0.16) and gentle fade-out (0.68..1.0)
      const fadeIn = clamp(t / 0.16, 0, 1);
      const fadeOut = clamp((1.0 - t) / 0.32, 0, 1);
      this.alphaArr[i] = fadeIn * fadeOut * 0.86;
      this.sizeArr[i] = this.baseSize[i] * (0.90 + 0.22 * Math.sin(nextAge * 2.6 + ph));

      liveCount++;
      highestActive = i + 1;
    }

    this.activeCount = liveCount;
    this.sunColorUniform.value.copy(sunColor);
    this.dayFactorUniform.value = clamp(dayFactor, 0.15, 1.0);

    if (liveCount > 0) {
      this.points.visible = true;
      this.geo.setDrawRange(0, highestActive);
      this.posAttr.needsUpdate = true;
      this.alphaAttr.needsUpdate = true;
      this.sizeAttr.needsUpdate = true;
    } else {
      this.points.visible = false;
      this.geo.setDrawRange(0, 0);
    }
  }

  /**
   * Pre-warms a modest burst of drifting fluff specks immediately when entering an active
   * Stage 5 reedbed so autumn marshes feel alive from the very first rendered frame.
   */
  public prewarmIfEmpty(windVx: number, windVz: number): void {
    if (this.activeCount > 0 || this.emitterCount === 0 || this.totalEmitterWeight < 0.2) return;
    const windSpd = Math.hypot(windVx, windVz);
    const seedCount = Math.min(72, Math.floor(this.emitterCount * 0.85));
    for (let i = 0; i < seedCount; i++) {
      this.spawnParticle(windVx, windVz, windSpd);
    }
    // Scatter pre-warmed particles along their downwind drift paths cleanly
    for (let i = 0; i < MAX_FLUFF_PARTICLES; i++) {
      if (this.active[i] === 0) continue;
      const frac = this.rand() * 0.72;
      const elapsed = frac * this.maxLife[i];
      this.age[i] = elapsed;
      const p3 = i * 3;
      this.posArr[p3] += this.velX[i] * elapsed * 0.55;
      this.posArr[p3 + 1] += Math.sin(elapsed * 1.4 + this.phase[i]) * 0.35 + frac * 0.35;
      this.posArr[p3 + 2] += this.velZ[i] * elapsed * 0.55;
      this.alphaArr[i] = clamp(frac / 0.16, 0, 1) * clamp((1.0 - frac) / 0.32, 0, 1) * 0.86;
    }
    this.activeCount = seedCount;
    this.points.visible = seedCount > 0;
    this.geo.setDrawRange(0, MAX_FLUFF_PARTICLES);
    this.posAttr.needsUpdate = true;
    this.alphaAttr.needsUpdate = true;
    this.sizeAttr.needsUpdate = true;
  }

  public dispose(): void {
    this.geo.dispose();
    this.mat.dispose();
  }
}
