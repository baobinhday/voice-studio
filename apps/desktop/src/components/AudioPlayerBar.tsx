import { useEffect, useRef, useState } from "react";
import { Button, Slider, Tooltip, toast } from "@heroui/react";
import { Download, Pause, Play, RotateCcw, Volume2, VolumeX } from "lucide-react";

import { useT } from "../app/i18n";
import { downloadEngineFile } from "../lib/api";

interface AudioPlayerBarProps {
  src: string;
  title?: string;
  subtitle?: string;
  variant?: "docked" | "compact";
  autoPlay?: boolean;
  downloadName?: string;
}

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const mins = Math.floor(sec / 60);
  const secs = Math.floor(sec % 60);
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

export function AudioPlayerBar({
  src,
  title,
  subtitle,
  variant = "compact",
  autoPlay = false,
  downloadName,
}: AudioPlayerBarProps) {
  const { t } = useT();
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [isMuted, setIsMuted] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [isDownloading, setIsDownloading] = useState(false);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;
    setCurrentTime(0);
    setDuration(0);
    setIsPlaying(false);
    audio.load();
    if (autoPlay) {
      audio.play().catch(() => {});
    }
  }, [src, autoPlay]);

  const togglePlay = () => {
    const audio = audioRef.current;
    if (!audio) return;
    if (audio.paused) {
      audio.play().catch(() => {});
    } else {
      audio.pause();
    }
  };

  const toggleMute = () => {
    const audio = audioRef.current;
    if (!audio) return;
    audio.muted = !audio.muted;
    setIsMuted(audio.muted);
  };

  const restart = () => {
    const audio = audioRef.current;
    if (!audio) return;
    audio.currentTime = 0;
    setCurrentTime(0);
    audio.play().catch(() => {});
  };

  const handleSeek = (value: number | number[]) => {
    const audio = audioRef.current;
    if (!audio) return;
    const next = Array.isArray(value) ? value[0] : value;
    audio.currentTime = next;
    setCurrentTime(next);
  };

  const handleDownload = async () => {
    setIsDownloading(true);
    try {
      await downloadEngineFile(src, downloadName);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      toast.danger(t("toastErrorTitle"), { description: message, timeout: 6000 });
    } finally {
      setIsDownloading(false);
    }
  };

  const maxDuration = duration > 0 ? duration : 1;

  return (
    <div
      className={
        variant === "docked"
          ? "flex flex-col gap-2"
          : "flex items-center gap-2 rounded-xl border border-separator bg-surface-secondary/70 px-2.5 py-1.5"
      }
    >
      <audio
        ref={audioRef}
        src={src}
        preload="metadata"
        onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
        onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
        onPlay={() => setIsPlaying(true)}
        onPause={() => setIsPlaying(false)}
        onEnded={() => setIsPlaying(false)}
      />

      {variant === "docked" && (title || subtitle) && (
        <div className="flex items-center justify-between gap-3">
          <div className="min-w-0">
            {title && <div className="truncate text-xs font-medium text-foreground">{title}</div>}
            {subtitle && <div className="truncate text-[11px] text-muted">{subtitle}</div>}
          </div>
          <span className="shrink-0 font-mono text-[11px] tabular-nums text-muted">
            {formatTime(currentTime)} / {formatTime(duration)}
          </span>
        </div>
      )}

      <div className="flex w-full items-center gap-2">
        <Button
          isIconOnly
          size="sm"
          variant={variant === "docked" ? "primary" : "secondary"}
          aria-label={isPlaying ? t("pause") : t("play")}
          onPress={togglePlay}
          className="shrink-0 rounded-full"
        >
          {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
        </Button>

        {variant === "docked" && (
          <Tooltip delay={200}>
            <Button
              isIconOnly
              size="sm"
              variant="ghost"
              aria-label={t("replay")}
              onPress={restart}
              className="shrink-0"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </Button>
            <Tooltip.Content>{t("replay")}</Tooltip.Content>
          </Tooltip>
        )}

        <Slider
          aria-label="Audio progress"
          className="slider-compact slider-inline min-w-24 flex-1"
          minValue={0}
          maxValue={maxDuration}
          step={0.05}
          value={Math.min(currentTime, maxDuration)}
          onChange={handleSeek}
        >
          <Slider.Track>
            <Slider.Fill />
            <Slider.Thumb />
          </Slider.Track>
        </Slider>

        {variant === "compact" && (
          <span className="shrink-0 font-mono text-[11px] tabular-nums text-muted">
            {formatTime(currentTime)}/{formatTime(duration)}
          </span>
        )}

        <Button
          isIconOnly
          size="sm"
          variant="ghost"
          aria-label={isMuted ? t("unmute") : t("mute")}
          onPress={toggleMute}
          className="shrink-0"
        >
          {isMuted ? <VolumeX className="h-3.5 w-3.5 text-muted" /> : <Volume2 className="h-3.5 w-3.5" />}
        </Button>

        <Tooltip delay={200}>
          <Button
            isIconOnly
            size="sm"
            variant="ghost"
            isPending={isDownloading}
            aria-label={t("downloadAudio")}
            onPress={handleDownload}
            className="h-8 w-8 shrink-0 rounded-lg text-muted hover:bg-surface-tertiary hover:text-foreground"
          >
            <Download className="h-3.5 w-3.5" />
          </Button>
          <Tooltip.Content>{t("downloadAudio")}</Tooltip.Content>
        </Tooltip>
      </div>
    </div>
  );
}
