import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Tooltip } from "@heroui/react";
import { Pause, Play, Repeat, ZoomIn, ZoomOut } from "lucide-react";

import { useT } from "../app/i18n";
import { useThemeStore } from "../app/theme";

interface AudioWaveformTrimmerProps {
  blob: Blob;
  src: string;
  durationSec: number;
  startSec: number;
  endSec: number;
  maxSpanSec?: number;
  onChange: (nextStart: number, nextEnd: number) => void;
  onDurationResolved?: (dur: number) => void;
}

type DragMode = "start" | "end" | "move";

const ZOOM_STEPS = [1, 2, 4, 8, 16] as const;
const PEAK_COUNT = 600;

function formatTrimTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00.0";
  const mins = Math.floor(sec / 60);
  const rem = sec - mins * 60;
  const whole = Math.floor(rem);
  const tenths = Math.floor((rem - whole) * 10 + 1e-6);
  return `${mins}:${whole.toString().padStart(2, "0")}.${tenths}`;
}

function formatRulerTick(sec: number): string {
  const mins = Math.floor(sec / 60);
  const secs = Math.floor(sec % 60);
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

function roundTenth(val: number): number {
  return Math.round(val * 10) / 10;
}

function computePeaks(buffer: AudioBuffer, bucketCount = PEAK_COUNT): number[] {
  const channels = buffer.numberOfChannels;
  const length = buffer.length;
  if (length === 0 || channels === 0) return new Array(bucketCount).fill(0.15);

  const peaks = new Array<number>(bucketCount).fill(0);
  const step = Math.max(1, Math.floor(length / bucketCount));
  const stride = Math.max(1, Math.floor(step / 48));

  for (let ch = 0; ch < channels; ch++) {
    const data = buffer.getChannelData(ch);
    for (let i = 0; i < bucketCount; i++) {
      const start = Math.floor((i * length) / bucketCount);
      const end = Math.min(length, Math.floor(((i + 1) * length) / bucketCount));
      let maxAmp = 0;
      for (let j = start; j < end; j += stride) {
        const amp = Math.abs(data[j]);
        if (amp > maxAmp) maxAmp = amp;
      }
      if (maxAmp > peaks[i]) peaks[i] = maxAmp;
    }
  }

  const maxPeak = Math.max(...peaks, 0.01);
  return peaks.map((p) => Math.max(0.06, Math.min(1, Math.pow(p / maxPeak, 0.72))));
}

function fallbackPeaks(bucketCount = PEAK_COUNT): number[] {
  return Array.from({ length: bucketCount }, (_, i) => {
    const wave = 0.35 + 0.25 * Math.sin(i * 0.37) + 0.15 * Math.cos(i * 0.89);
    return Math.max(0.12, Math.min(0.85, wave));
  });
}

function pickTickStep(visibleSec: number): number {
  if (visibleSec <= 8) return 1;
  if (visibleSec <= 20) return 2;
  if (visibleSec <= 50) return 5;
  if (visibleSec <= 120) return 10;
  if (visibleSec <= 300) return 30;
  return 60;
}

export function AudioWaveformTrimmer({
  blob,
  src,
  durationSec,
  startSec,
  endSec,
  maxSpanSec = 15,
  onChange,
  onDurationResolved,
}: AudioWaveformTrimmerProps) {
  const { t } = useT();
  const themeMode = useThemeStore((s) => s.mode);

  const viewportRef = useRef<HTMLDivElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const onDurationResolvedRef = useRef(onDurationResolved);
  onDurationResolvedRef.current = onDurationResolved;
  const dragRef = useRef<{
    mode: DragMode;
    startX: number;
    origStart: number;
    origEnd: number;
    moved: boolean;
  } | null>(null);

  const [peaks, setPeaks] = useState<number[]>(() => fallbackPeaks());
  const [decoding, setDecoding] = useState(false);
  const [stageWidth, setStageWidth] = useState(600);
  const [zoomIdx, setZoomIdx] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [loopSelection, setLoopSelection] = useState(false);
  const [playheadSec, setPlayheadSec] = useState(startSec);

  const zoom = ZOOM_STEPS[zoomIdx];
  const safeDuration = Math.max(durationSec, 0.2);
  const minSpan = Math.min(0.5, safeDuration);
  const effectiveMaxSpan = Math.max(minSpan, Math.min(safeDuration, maxSpanSec));
  const clampedStart = Math.max(0, Math.min(startSec, safeDuration - minSpan));
  const clampedEnd = Math.max(
    clampedStart + minSpan,
    Math.min(endSec, clampedStart + effectiveMaxSpan, safeDuration),
  );
  const selectedSpan = Math.max(0, clampedEnd - clampedStart);

  // Decode audio blob into normalized waveform peaks
  useEffect(() => {
    let cancelled = false;
    setDecoding(true);

    const decode = async () => {
      const AudioCtx = window.AudioContext;
      if (!AudioCtx) {
        if (!cancelled) {
          setPeaks(fallbackPeaks());
          setDecoding(false);
        }
        return;
      }

      const ctx = new AudioCtx();
      try {
        const raw = await blob.arrayBuffer();
        const decoded = await ctx.decodeAudioData(raw);
        if (cancelled) return;
        setPeaks(computePeaks(decoded));
        if (decoded.duration > 0 && onDurationResolvedRef.current) {
          onDurationResolvedRef.current(roundTenth(decoded.duration));
        }
      } catch {
        if (!cancelled) setPeaks(fallbackPeaks());
      } finally {
        ctx.close().catch(() => {});
        if (!cancelled) setDecoding(false);
      }
    };

    decode();
    return () => {
      cancelled = true;
    };
  }, [blob]);

  // Reset zoom & playback when media source changes
  useEffect(() => {
    setZoomIdx(0);
    setIsPlaying(false);
    setPlayheadSec(clampedStart);
    const audio = audioRef.current;
    if (audio) {
      audio.pause();
      audio.currentTime = clampedStart;
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [src]);

  // Keep playhead within [start, end] when bounds are edited while paused
  useEffect(() => {
    if (isPlaying) return;
    setPlayheadSec((prev) => {
      if (prev < clampedStart || prev > clampedEnd) {
        if (audioRef.current) audioRef.current.currentTime = clampedStart;
        return clampedStart;
      }
      return prev;
    });
  }, [clampedStart, clampedEnd, isPlaying]);

  // Measure canvas stage width for crisp Retina drawing
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const w = entries[0]?.contentRect.width;
      if (w && w > 0) setStageWidth(w);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [zoom]);

  // Center viewport around active selection when zoom level changes
  useEffect(() => {
    const vp = viewportRef.current;
    if (!vp || zoom === 1) return;
    const midPct = (clampedStart + clampedEnd) / 2 / safeDuration;
    const targetLeft = midPct * vp.scrollWidth - vp.clientWidth / 2;
    vp.scrollTo({ left: Math.max(0, targetLeft), behavior: "smooth" });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [zoom]);

  // Draw ruler + waveform bars on Retina canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const height = 96;
    const width = Math.max(1, Math.floor(stageWidth));
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const styles = getComputedStyle(canvas);
    const accentColor = styles.getPropertyValue("--accent").trim() || "#4f5ee8";
    const mutedColor = styles.getPropertyValue("--muted").trim() || "#6b7280";
    const sepColor = styles.getPropertyValue("--separator").trim() || "rgba(128,128,128,0.2)";

    // Top ruler ticks
    const rulerHeight = 18;
    const tickStep = pickTickStep(safeDuration / zoom);
    ctx.strokeStyle = sepColor;
    ctx.fillStyle = mutedColor;
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textBaseline = "top";
    ctx.beginPath();
    ctx.moveTo(0, rulerHeight);
    ctx.lineTo(width, rulerHeight);
    ctx.stroke();

    for (let sec = 0; sec <= safeDuration + 0.01; sec += tickStep) {
      const x = (sec / safeDuration) * width;
      ctx.beginPath();
      ctx.moveTo(x, rulerHeight - 4);
      ctx.lineTo(x, rulerHeight);
      ctx.stroke();
      if (x + 28 < width) {
        ctx.fillText(formatRulerTick(sec), x + 3, 3);
      }
    }

    // Centered waveform bars
    const waveTop = rulerHeight + 6;
    const waveBottom = height - 6;
    const waveMidY = (waveTop + waveBottom) / 2;
    const maxBarHalf = (waveBottom - waveTop) / 2;

    const barCount = Math.max(48, Math.min(peaks.length, Math.floor(width / 3.5)));
    const slotW = width / barCount;
    const barW = Math.max(1.5, slotW * 0.6);

    for (let i = 0; i < barCount; i++) {
      const peakIdx = Math.min(peaks.length - 1, Math.floor((i / barCount) * peaks.length));
      const amp = peaks[peakIdx];
      const barTime = ((i + 0.5) / barCount) * safeDuration;
      const inRange = barTime >= clampedStart && barTime <= clampedEnd;
      const played = inRange && isPlaying && barTime <= playheadSec;

      const x = i * slotW + (slotW - barW) / 2;
      const halfH = Math.max(2, amp * maxBarHalf);

      if (played) {
        ctx.globalAlpha = 1;
        ctx.fillStyle = accentColor;
      } else if (inRange) {
        ctx.globalAlpha = 0.72;
        ctx.fillStyle = accentColor;
      } else {
        ctx.globalAlpha = 0.28;
        ctx.fillStyle = mutedColor;
      }

      ctx.beginPath();
      ctx.roundRect(x, waveMidY - halfH, barW, halfH * 2, barW / 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }, [clampedEnd, clampedStart, isPlaying, peaks, playheadSec, safeDuration, stageWidth, themeMode, zoom]);

  // 60fps scoped playback loop [clampedStart, clampedEnd]
  useEffect(() => {
    if (!isPlaying) return;
    let raf = 0;

    const tick = () => {
      const audio = audioRef.current;
      if (!audio) return;
      const cur = audio.currentTime;
      if (cur >= clampedEnd) {
        if (loopSelection) {
          audio.currentTime = clampedStart;
          setPlayheadSec(clampedStart);
        } else {
          audio.pause();
          audio.currentTime = clampedStart;
          setPlayheadSec(clampedStart);
          setIsPlaying(false);
          return;
        }
      } else {
        setPlayheadSec(cur);
      }
      raf = requestAnimationFrame(tick);
    };

    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [clampedEnd, clampedStart, isPlaying, loopSelection]);

  const togglePlay = () => {
    const audio = audioRef.current;
    if (!audio) return;
    if (!audio.paused) {
      audio.pause();
      setIsPlaying(false);
      return;
    }
    if (audio.currentTime < clampedStart || audio.currentTime >= clampedEnd - 0.05) {
      audio.currentTime = clampedStart;
      setPlayheadSec(clampedStart);
    }
    audio
      .play()
      .then(() => setIsPlaying(true))
      .catch(() => setIsPlaying(false));
  };

  const timeFromClientX = (clientX: number): number => {
    const el = stageRef.current;
    if (!el) return 0;
    const rect = el.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(rect.width, 1)));
    return ratio * safeDuration;
  };

  const beginDrag = (mode: DragMode, e: React.PointerEvent<HTMLElement>) => {
    e.stopPropagation();
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = {
      mode,
      startX: e.clientX,
      origStart: clampedStart,
      origEnd: clampedEnd,
      moved: false,
    };
  };

  const handleDragMove = (e: React.PointerEvent<HTMLElement>) => {
    const drag = dragRef.current;
    const stage = stageRef.current;
    if (!drag || !stage) return;

    const dxPx = e.clientX - drag.startX;
    if (Math.abs(dxPx) >= 3) drag.moved = true;
    const deltaSec = (dxPx / Math.max(stage.getBoundingClientRect().width, 1)) * safeDuration;

    if (drag.mode === "start") {
      const lowerBound = Math.max(0, drag.origEnd - effectiveMaxSpan);
      const next = roundTenth(
        Math.max(lowerBound, Math.min(drag.origStart + deltaSec, drag.origEnd - minSpan)),
      );
      onChange(next, drag.origEnd);
    } else if (drag.mode === "end") {
      const upperBound = Math.min(safeDuration, drag.origStart + effectiveMaxSpan);
      const next = roundTenth(
        Math.min(upperBound, Math.max(drag.origEnd + deltaSec, drag.origStart + minSpan)),
      );
      onChange(drag.origStart, next);
    } else if (drag.moved) {
      const span = Math.min(effectiveMaxSpan, drag.origEnd - drag.origStart);
      let nextStart = drag.origStart + deltaSec;
      nextStart = Math.max(0, Math.min(nextStart, safeDuration - span));
      const roundedStart = roundTenth(nextStart);
      const roundedEnd = roundTenth(Math.min(safeDuration, roundedStart + span));
      onChange(roundedStart, roundedEnd);
    }
  };

  const finishDrag = (e: React.PointerEvent<HTMLElement>) => {
    const drag = dragRef.current;
    dragRef.current = null;
    if (!drag) return;

    if (drag.mode === "move" && !drag.moved) {
      const clickedSec = roundTenth(
        Math.max(clampedStart, Math.min(timeFromClientX(e.clientX), clampedEnd)),
      );
      setPlayheadSec(clickedSec);
      if (audioRef.current) audioRef.current.currentTime = clickedSec;
    }
  };

  const handleBackdropPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    const clickedSec = timeFromClientX(e.clientX);
    const span = Math.min(effectiveMaxSpan, clampedEnd - clampedStart);
    const nextStart = roundTenth(Math.max(0, Math.min(clickedSec - span / 2, safeDuration - span)));
    const nextEnd = roundTenth(Math.min(safeDuration, nextStart + span));
    onChange(nextStart, nextEnd);
    setPlayheadSec(nextStart);
    if (audioRef.current) audioRef.current.currentTime = nextStart;
  };

  const startPct = (clampedStart / safeDuration) * 100;
  const endPct = (clampedEnd / safeDuration) * 100;
  const widthPct = Math.max(0.5, endPct - startPct);
  const playheadPct = (Math.max(0, Math.min(playheadSec, safeDuration)) / safeDuration) * 100;
  const maxSpanLabel = t("cloneMaxSpanLabel");

  const selectionSummary = useMemo(() => {
    const base = `${formatTrimTime(clampedStart)} → ${formatTrimTime(clampedEnd)} · ${selectedSpan.toFixed(1)}s`;
    return safeDuration > maxSpanSec ? `${base} / ${maxSpanLabel}` : base;
  }, [clampedEnd, clampedStart, maxSpanLabel, maxSpanSec, safeDuration, selectedSpan]);

  return (
    <div className="space-y-2.5">
      <audio
        ref={audioRef}
        src={src}
        preload="metadata"
        onLoadedMetadata={(e) => {
          const dur = e.currentTarget.duration;
          if (Number.isFinite(dur) && dur > 0 && onDurationResolved) {
            onDurationResolved(roundTenth(dur));
          }
        }}
        onEnded={() => setIsPlaying(false)}
      />

      {/* Scrollable Waveform Viewport */}
      <div
        ref={viewportRef}
        className="relative overflow-x-auto rounded-xl border border-separator bg-surface"
      >
        <div
          ref={stageRef}
          onPointerDown={handleBackdropPointerDown}
          style={{ width: `${zoom * 100}%` }}
          className="relative h-24 min-w-full cursor-pointer select-none touch-none"
        >
          <canvas ref={canvasRef} className="pointer-events-none block h-full w-full" />

          {/* Dimmed Scrims Outside Active Selection */}
          <div
            className="pointer-events-none absolute inset-y-0 left-0 bg-background/45"
            style={{ width: `${startPct}%` }}
          />
          <div
            className="pointer-events-none absolute inset-y-0 right-0 bg-background/45"
            style={{ width: `${Math.max(0, 100 - endPct)}%` }}
          />

          {/* Draggable Selection Window [a, b] */}
          <div
            style={{ left: `${startPct}%`, width: `${widthPct}%` }}
            onPointerDown={(e) => beginDrag("move", e)}
            onPointerMove={handleDragMove}
            onPointerUp={finishDrag}
            onPointerCancel={finishDrag}
            className="absolute inset-y-0 cursor-grab border-y-2 border-accent/70 bg-accent/8 active:cursor-grabbing"
          >
            {/* Left Trim Handle (a) */}
            <div
              role="slider"
              aria-label={t("cloneTrimStartLabel")}
              aria-valuemin={0}
              aria-valuemax={clampedEnd}
              aria-valuenow={clampedStart}
              onPointerDown={(e) => beginDrag("start", e)}
              onPointerMove={handleDragMove}
              onPointerUp={finishDrag}
              onPointerCancel={finishDrag}
              className="group absolute inset-y-0 -left-2 z-10 flex w-4 cursor-ew-resize items-center justify-center"
            >
              <span className="h-full w-0.5 bg-accent transition-all group-hover:w-1" />
              <span className="absolute h-6 w-2 rounded-full border border-accent-foreground/40 bg-accent shadow-xs" />
            </div>

            {/* Right Trim Handle (b) */}
            <div
              role="slider"
              aria-label={t("cloneTrimEndLabel")}
              aria-valuemin={clampedStart}
              aria-valuemax={safeDuration}
              aria-valuenow={clampedEnd}
              onPointerDown={(e) => beginDrag("end", e)}
              onPointerMove={handleDragMove}
              onPointerUp={finishDrag}
              onPointerCancel={finishDrag}
              className="group absolute inset-y-0 -right-2 z-10 flex w-4 cursor-ew-resize items-center justify-center"
            >
              <span className="h-full w-0.5 bg-accent transition-all group-hover:w-1" />
              <span className="absolute h-6 w-2 rounded-full border border-accent-foreground/40 bg-accent shadow-xs" />
            </div>
          </div>

          {/* Playhead Needle */}
          <div
            className="pointer-events-none absolute inset-y-0 z-20 w-0.5 bg-foreground"
            style={{ left: `${playheadPct}%` }}
          />
        </div>
      </div>

      {/* Controls Row: Scoped Preview Play, Loop, Selection Timing, Zoom */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" variant="primary" onPress={togglePlay}>
            {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {isPlaying ? t("clonePauseSelection") : t("clonePlaySelection")}
          </Button>

          <Tooltip delay={200}>
            <Button
              isIconOnly
              size="sm"
              variant={loopSelection ? "primary" : "secondary"}
              aria-label={t("cloneLoopSelection")}
              aria-pressed={loopSelection}
              onPress={() => setLoopSelection((prev) => !prev)}
            >
              <Repeat className="h-3.5 w-3.5" />
            </Button>
            <Tooltip.Content>{t("cloneLoopSelection")}</Tooltip.Content>
          </Tooltip>

          <span className="font-mono text-xs font-medium tabular-nums text-foreground">
            {selectionSummary}
          </span>
        </div>

        <div className="flex items-center gap-1">
          <Tooltip delay={200}>
            <Button
              isIconOnly
              size="sm"
              variant="secondary"
              aria-label={t("cloneZoomOut")}
              isDisabled={zoomIdx === 0}
              onPress={() => setZoomIdx((i) => Math.max(0, i - 1))}
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </Button>
            <Tooltip.Content>{t("cloneZoomOut")}</Tooltip.Content>
          </Tooltip>

          <Button
            size="sm"
            variant="ghost"
            onPress={() => setZoomIdx(0)}
            className="min-w-11 px-2 font-mono text-xs tabular-nums text-muted"
          >
            {zoom}x
          </Button>

          <Tooltip delay={200}>
            <Button
              isIconOnly
              size="sm"
              variant="secondary"
              aria-label={t("cloneZoomIn")}
              isDisabled={zoomIdx === ZOOM_STEPS.length - 1}
              onPress={() => setZoomIdx((i) => Math.min(ZOOM_STEPS.length - 1, i + 1))}
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </Button>
            <Tooltip.Content>{t("cloneZoomIn")}</Tooltip.Content>
          </Tooltip>
        </div>
      </div>

      <p className="text-[11px] text-muted">
        {decoding ? t("cloneWaveformDecoding") : t("cloneWaveformHint")}
      </p>
    </div>
  );
}
