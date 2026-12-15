/** Web Audio API real-time Multi-track Timeline preview player. */

export interface PlayableClip {
  id: string;
  label: string;
  audio_url: string;
  start_sec: number;
  offset_sec: number;
  duration_sec: number;
  fade_in_sec: number;
  fade_out_sec: number;
  gain_db: number;
}

export interface PlayableTrack {
  id: string;
  name: string;
  track_type: "voice" | "bgm" | "sfx";
  gain_db: number;
  pan: number;
  muted: boolean;
  solo: boolean;
  clips: PlayableClip[];
}

function dbToGain(db: number): number {
  return Math.pow(10, db / 20);
}

export class WebAudioTimelinePlayer {
  private ctx: AudioContext | null = null;
  private bufferCache = new Map<string, AudioBuffer>();
  private activeSources: AudioBufferSourceNode[] = [];
  private rafId: number | null = null;
  private stopTimer: number | null = null;

  private ensureContext(): AudioContext {
    if (!this.ctx || this.ctx.state === "closed") {
      this.ctx = new AudioContext();
    }
    return this.ctx;
  }

  async loadBuffer(baseUrl: string, audioUrl: string): Promise<AudioBuffer> {
    const fullUrl = audioUrl.startsWith("http") ? audioUrl : `${baseUrl}${audioUrl}`;
    const cached = this.bufferCache.get(fullUrl);
    if (cached) return cached;

    const ctx = this.ensureContext();
    const res = await fetch(fullUrl);
    if (!res.ok) {
      throw new Error(`Failed to fetch clip audio: HTTP ${res.status}`);
    }
    const arrayBuf = await res.arrayBuffer();
    const decoded = await ctx.decodeAudioData(arrayBuf);
    this.bufferCache.set(fullUrl, decoded);
    return decoded;
  }

  async play(
    baseUrl: string,
    tracks: PlayableTrack[],
    fromSec: number,
    onTick: (sec: number) => void,
    onEnd: () => void,
  ): Promise<void> {
    this.stop();
    const ctx = this.ensureContext();
    if (ctx.state === "suspended") {
      await ctx.resume();
    }

    const anySolo = tracks.some((t) => t.solo);
    const audibleTracks = tracks.filter((t) => (anySolo ? t.solo : !t.muted));

    // Preload all needed buffers before scheduling
    const bufferMap = new Map<string, AudioBuffer>();
    for (const track of audibleTracks) {
      for (const clip of track.clips) {
        const buf = await this.loadBuffer(baseUrl, clip.audio_url);
        bufferMap.set(clip.id, buf);
      }
    }

    const startCtxTime = ctx.currentTime + 0.04;
    let maxRemainingSec = 0;

    for (const track of audibleTracks) {
      const panner = ctx.createStereoPanner();
      panner.pan.value = Math.max(-1, Math.min(1, track.pan));
      panner.connect(ctx.destination);

      for (const clip of track.clips) {
        const buffer = bufferMap.get(clip.id);
        if (!buffer) continue;

        const clipDur = clip.duration_sec > 0 ? clip.duration_sec : buffer.duration;
        const clipEnd = clip.start_sec + clipDur;
        if (clipEnd <= fromSec) continue;

        const delayFromPlayhead = Math.max(0, clip.start_sec - fromSec);
        const alreadyElapsed = Math.max(0, fromSec - clip.start_sec);
        const playOffset = clip.offset_sec + alreadyElapsed;
        const playDuration = Math.max(0.01, clipDur - alreadyElapsed);

        const source = ctx.createBufferSource();
        source.buffer = buffer;

        const gainNode = ctx.createGain();
        const peakGain = dbToGain(track.gain_db + clip.gain_db);
        const when = startCtxTime + delayFromPlayhead;

        if (clip.fade_in_sec > 0.01 && alreadyElapsed < clip.fade_in_sec) {
          gainNode.gain.setValueAtTime(0.0001, when);
          gainNode.gain.linearRampToValueAtTime(peakGain, when + (clip.fade_in_sec - alreadyElapsed));
        } else {
          gainNode.gain.setValueAtTime(peakGain, when);
        }

        if (clip.fade_out_sec > 0.01 && playDuration > 0.02) {
          const fadeOutStart = Math.max(0, playDuration - clip.fade_out_sec);
          gainNode.gain.setValueAtTime(peakGain, when + fadeOutStart);
          gainNode.gain.linearRampToValueAtTime(0.0001, when + playDuration);
        }

        source.connect(gainNode);
        gainNode.connect(panner);
        source.start(when, playOffset, playDuration);
        this.activeSources.push(source);

        maxRemainingSec = Math.max(maxRemainingSec, delayFromPlayhead + playDuration);
      }
    }

    if (maxRemainingSec <= 0) {
      onEnd();
      return;
    }

    const tick = () => {
      const elapsed = Math.max(0, ctx.currentTime - startCtxTime);
      onTick(fromSec + elapsed);
      if (elapsed < maxRemainingSec) {
        this.rafId = requestAnimationFrame(tick);
      }
    };
    this.rafId = requestAnimationFrame(tick);

    this.stopTimer = window.setTimeout(() => {
      this.stop();
      onEnd();
    }, maxRemainingSec * 1000 + 80);
  }

  stop(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.stopTimer !== null) {
      clearTimeout(this.stopTimer);
      this.stopTimer = null;
    }
    for (const src of this.activeSources) {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // ignore already stopped source
      }
    }
    this.activeSources = [];
  }
}
