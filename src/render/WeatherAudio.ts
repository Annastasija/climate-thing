// Subtle procedural Web Audio wind howl + rain patter driven by live climate telemetry.
// Muted by default until explicitly toggled on by a user gesture.

import { clamp } from '../sim/noise';

export class WeatherAudio {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private windGain: GainNode | null = null;
  private windFilter: BiquadFilterNode | null = null;
  private rainGain: GainNode | null = null;
  private rainFilter: BiquadFilterNode | null = null;
  private enabled = false;

  public isEnabled(): boolean {
    return this.enabled;
  }

  public setEnabled(next: boolean): void {
    this.enabled = next;
    if (next) {
      this.ensureInitialized();
      if (this.ctx && this.ctx.state === 'suspended') {
        void this.ctx.resume();
      }
      if (this.masterGain && this.ctx) {
        this.masterGain.gain.setTargetAtTime(0.32, this.ctx.currentTime, 0.18);
      }
    } else if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(0.0, this.ctx.currentTime, 0.14);
    }
  }

  private ensureInitialized(): void {
    if (this.ctx) return;
    const AudioCtx =
      window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;

    try {
      const ctx = new AudioCtx();
      this.ctx = ctx;

      const master = ctx.createGain();
      master.gain.value = 0;
      master.connect(ctx.destination);
      this.masterGain = master;

      const bufferSize = ctx.sampleRate * 2;
      const noiseBuf = ctx.createBuffer(1, bufferSize, ctx.sampleRate);
      const data = noiseBuf.getChannelData(0);
      let b0 = 0;
      let b1 = 0;
      let b2 = 0;
      for (let i = 0; i < bufferSize; i++) {
        const white = Math.random() * 2 - 1;
        b0 = 0.997 * b0 + white * 0.029;
        b1 = 0.985 * b1 + white * 0.032;
        b2 = 0.95 * b2 + white * 0.048;
        data[i] = clamp((b0 + b1 + b2 + white * 0.18) * 1.4, -1, 1);
      }

      const windSrc = ctx.createBufferSource();
      windSrc.buffer = noiseBuf;
      windSrc.loop = true;

      const windFilter = ctx.createBiquadFilter();
      windFilter.type = 'bandpass';
      windFilter.frequency.value = 220;
      windFilter.Q.value = 2.6;

      const windGain = ctx.createGain();
      windGain.gain.value = 0;

      windSrc.connect(windFilter);
      windFilter.connect(windGain);
      windGain.connect(master);
      windSrc.start();

      this.windFilter = windFilter;
      this.windGain = windGain;

      const rainSrc = ctx.createBufferSource();
      rainSrc.buffer = noiseBuf;
      rainSrc.loop = true;

      const rainFilter = ctx.createBiquadFilter();
      rainFilter.type = 'bandpass';
      rainFilter.frequency.value = 1800;
      rainFilter.Q.value = 0.65;

      const rainGain = ctx.createGain();
      rainGain.gain.value = 0;

      rainSrc.connect(rainFilter);
      rainFilter.connect(rainGain);
      rainGain.connect(master);
      rainSrc.start();

      this.rainFilter = rainFilter;
      this.rainGain = rainGain;
    } catch {
      // AudioContext unavailable
    }
  }

  public update(windSpeedMs: number, precipRate: number, isSnowing: boolean): void {
    if (!this.enabled || !this.ctx || !this.windGain || !this.windFilter || !this.rainGain || !this.rainFilter) {
      return;
    }
    const now = this.ctx.currentTime;
    const windNorm = clamp(windSpeedMs / 20, 0, 1);
    this.windGain.gain.setTargetAtTime(0.04 + windNorm * windNorm * 0.52, now, 0.25);
    this.windFilter.frequency.setTargetAtTime(140 + windNorm * 440, now, 0.25);

    const rainNorm = isSnowing ? 0 : clamp(precipRate / 8.0, 0, 1);
    this.rainGain.gain.setTargetAtTime(rainNorm * 0.42, now, 0.25);
    this.rainFilter.frequency.setTargetAtTime(1200 + rainNorm * 1400, now, 0.25);
  }

  public dispose(): void {
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
    }
  }
}
