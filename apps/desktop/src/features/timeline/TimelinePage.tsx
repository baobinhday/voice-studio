// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Button,
  Card,
  Chip,
  Input,
  Label,
  ListBox,
  Select,
  Slider,
  Switch,
  toast,
} from "@heroui/react";
import {
  Download,
  Play,
  Plus,
  Save,
  Scissors,
  Square,
  Trash2,
  Upload,
  Volume2,
  VolumeX,
} from "lucide-react";

import { useT } from "../../app/i18n";
import { useNavStore } from "../../app/nav";
import { AudioPlayerBar } from "../../components/AudioPlayerBar";
import {
  apiFetch,
  type GenerationItem,
  type TimelineClip,
  type TimelineProject,
  type TimelineTrack,
  uploadProjectAudio,
  useEngineUrlStore,
} from "../../lib/api";
import { WebAudioTimelinePlayer } from "../../lib/webAudioTimeline";
import { newId } from "../../lib/webCompat";

export function TimelinePage() {
  const { t } = useT();
  const queryClient = useQueryClient();
  const playerRef = useRef<WebAudioTimelinePlayer | null>(null);
  const consumePendingTimelineAsset = useNavStore((s) => s.consumePendingTimelineAsset);
  const pendingTimelineAsset = useNavStore((s) => s.pendingTimelineAsset);

  const [newProjectName, setNewProjectName] = useState("");
  const [selectedProjectId, setSelectedProjectId] = useState("");
  const [tracks, setTracks] = useState<TimelineTrack[]>([]);
  const [selectedClipRef, setSelectedClipRef] = useState<{ trackId: string; clipId: string } | null>(null);
  const [playheadSec, setPlayheadSec] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [pxPerSec, setPxPerSec] = useState(48);
  const [bgmDucking, setBgmDucking] = useState(true);
  const [normalizeLufs, setNormalizeLufs] = useState(true);
  const [exportFormat, setExportFormat] = useState<"wav" | "mp3" | "flac" | "m4b">("mp3");
  const baseUrl = useEngineUrlStore((s) => s.baseUrl);
  const [exportResult, setExportResult] = useState<{
    audio_url: string;
    filename: string;
    duration_sec: number;
  } | null>(null);

  useEffect(() => {
    playerRef.current = new WebAudioTimelinePlayer();
    return () => {
      playerRef.current?.stop();
    };
  }, []);

  const projectsQuery = useQuery({
    queryKey: ["projects"],
    queryFn: () => apiFetch<{ projects: TimelineProject[] }>("/api/v1/projects"),
  });

  const historyQuery = useQuery({
    queryKey: ["generations"],
    queryFn: () => apiFetch<{ generations: GenerationItem[] }>("/api/v1/generations"),
  });

  const projects = projectsQuery.data?.projects ?? [];
  const activeProject =
    projects.find((p) => p.id === selectedProjectId) ?? projects[0] ?? null;

  useEffect(() => {
    if (activeProject) {
      setTracks(activeProject.tracks);
      if (!selectedProjectId) setSelectedProjectId(activeProject.id);
    }
  }, [activeProject?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!pendingTimelineAsset || projectsQuery.isLoading) return;
    const asset = consumePendingTimelineAsset();
    if (!asset) return;

    const attachToProject = async () => {
      try {
        let project = activeProject;
        if (!project) {
          project = await apiFetch<TimelineProject>("/api/v1/projects", {
            method: "POST",
            body: JSON.stringify({ name: "Music Mix" }),
          });
          setSelectedProjectId(project.id);
        }
        const existingTracks = project.tracks;
        const bgmTrack =
          existingTracks.find((tr) => tr.track_type === "bgm") ?? existingTracks[0];
        const newClip: TimelineClip = {
          id: newId(),
          generation_id: null,
          label: asset.label,
          audio_path: asset.audio_path,
          audio_url: asset.audio_url,
          start_sec: 0,
          offset_sec: 0,
          duration_sec: Math.max(0.5, asset.duration_sec || 30),
          fade_in_sec: 0,
          fade_out_sec: 0,
          gain_db: 0,
        };
        const nextTracks: TimelineTrack[] = bgmTrack
          ? existingTracks.map((tr) =>
              tr.id === bgmTrack.id ? { ...tr, clips: [...tr.clips, newClip] } : tr,
            )
          : [
              ...existingTracks,
              {
                id: newId(),
                name: "Music",
                track_type: "bgm",
                order_index: existingTracks.length,
                gain_db: 0,
                pan: 0,
                muted: false,
                solo: false,
                clips: [newClip],
              },
            ];
        const saved = await apiFetch<TimelineProject>(`/api/v1/projects/${project.id}`, {
          method: "PUT",
          body: JSON.stringify({ name: project.name, tracks: nextTracks }),
        });
        setTracks(saved.tracks);
        queryClient.invalidateQueries({ queryKey: ["projects"] });
        toast.success(t("musicSentToTimelineToast"), { description: asset.label });
      } catch (err) {
        toast.danger(t("toastErrorTitle"), {
          description: err instanceof Error ? err.message : "Failed to add to timeline",
          timeout: 6000,
        });
      }
    };
    void attachToProject();
  }, [activeProject, consumePendingTimelineAsset, pendingTimelineAsset, projectsQuery.isLoading, queryClient, t]);

  const createProjectMut = useMutation({
    mutationFn: () =>
      apiFetch<TimelineProject>("/api/v1/projects", {
        method: "POST",
        body: JSON.stringify({ name: newProjectName.trim() || "Untitled" }),
      }),
    onSuccess: (proj) => {
      setNewProjectName("");
      setSelectedProjectId(proj.id);
      setTracks(proj.tracks);
      queryClient.invalidateQueries({ queryKey: ["projects"] });
      toast.success(t("toastProjectCreated"), { description: proj.name });
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const saveProjectMut = useMutation({
    mutationFn: () => {
      if (!activeProject) throw new Error("No active project");
      return apiFetch<TimelineProject>(`/api/v1/projects/${activeProject.id}`, {
        method: "PUT",
        body: JSON.stringify({ name: activeProject.name, tracks }),
      });
    },
    onSuccess: (proj) => {
      setTracks(proj.tracks);
      queryClient.invalidateQueries({ queryKey: ["projects"] });
      toast.success(t("toastProjectSaved"), { description: proj.name });
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const exportMut = useMutation({
    mutationFn: () => {
      if (!activeProject) throw new Error("No active project");
      return apiFetch<{ audio_url: string; filename: string; duration_sec: number }>(
        `/api/v1/projects/${activeProject.id}/export`,
        {
          method: "POST",
          body: JSON.stringify({
            output_format: exportFormat,
            normalize_lufs: normalizeLufs ? -16.0 : null,
            bgm_ducking: bgmDucking,
            tracks,
          }),
        },
      );
    },
    onSuccess: (res) => {
      setExportResult(res);
      toast.success(t("toastExportReady"), { description: res.filename });
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const togglePlay = async () => {
    const player = playerRef.current;
    if (!player) return;
    if (isPlaying) {
      player.stop();
      setIsPlaying(false);
      return;
    }
    try {
      setIsPlaying(true);
      await player.play(
        baseUrl,
        tracks,
        playheadSec,
        (sec) => setPlayheadSec(sec),
        () => setIsPlaying(false),
      );
    } catch (err) {
      setIsPlaying(false);
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : "Audio playback error",
        timeout: 6000,
      });
    }
  };

  const addTrack = (trackType: "voice" | "bgm") => {
    const next: TimelineTrack = {
      id: newId(),
      name: trackType === "bgm" ? `Music ${tracks.length + 1}` : `Voice ${tracks.length + 1}`,
      track_type: trackType,
      order_index: tracks.length,
      gain_db: trackType === "bgm" ? -6.0 : 0.0,
      pan: 0.0,
      muted: false,
      solo: false,
      clips: [],
    };
    setTracks([...tracks, next]);
  };

  const addHistoryClipToFirstVoiceTrack = (gen: GenerationItem) => {
    const targetTrack = tracks.find((tr) => tr.track_type !== "bgm") ?? tracks[0];
    if (!targetTrack) return;
    const endSec = targetTrack.clips.reduce(
      (max, c) => Math.max(max, c.start_sec + c.duration_sec),
      0,
    );
    const clip: TimelineClip = {
      id: newId(),
      generation_id: gen.id,
      label: gen.text_input.slice(0, 28) || gen.filename,
      audio_path: gen.filename,
      audio_url: gen.audio_url,
      start_sec: Number(endSec.toFixed(2)),
      offset_sec: 0,
      duration_sec: Math.max(0.2, gen.duration_sec),
      fade_in_sec: 0.02,
      fade_out_sec: 0.02,
      gain_db: 0,
    };
    setTracks(
      tracks.map((tr) =>
        tr.id === targetTrack.id ? { ...tr, clips: [...tr.clips, clip] } : tr,
      ),
    );
  };

  const handleUploadAsset = async (trackId: string, file: File | undefined) => {
    if (!file || !activeProject) return;
    try {
      const uploaded = await uploadProjectAudio(activeProject.id, file, file.name);
      const clip: TimelineClip = {
        id: newId(),
        generation_id: null,
        label: uploaded.label,
        audio_path: uploaded.audio_path,
        audio_url: uploaded.audio_url,
        start_sec: 0,
        offset_sec: 0,
        duration_sec: Math.max(0.5, uploaded.duration_sec),
        fade_in_sec: 0.2,
        fade_out_sec: 0.4,
        gain_db: 0,
      };
      setTracks(
        tracks.map((tr) => (tr.id === trackId ? { ...tr, clips: [...tr.clips, clip] } : tr)),
      );
    } catch (err) {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : "Upload failed",
        timeout: 6000,
      });
    }
  };

  const selectedClip = selectedClipRef
    ? tracks
        .find((tr) => tr.id === selectedClipRef.trackId)
        ?.clips.find((c) => c.id === selectedClipRef.clipId) ?? null
    : null;

  const updateSelectedClip = (patch: Partial<TimelineClip>) => {
    if (!selectedClipRef) return;
    setTracks(
      tracks.map((tr) =>
        tr.id === selectedClipRef.trackId
          ? {
              ...tr,
              clips: tr.clips.map((c) => (c.id === selectedClipRef.clipId ? { ...c, ...patch } : c)),
            }
          : tr,
      ),
    );
  };

  const splitSelectedClipAtPlayhead = () => {
    if (!selectedClipRef || !selectedClip) return;
    const rel = playheadSec - selectedClip.start_sec;
    if (rel <= 0.1 || rel >= selectedClip.duration_sec - 0.1) return;
    const leftClip: TimelineClip = {
      ...selectedClip,
      duration_sec: Number(rel.toFixed(3)),
    };
    const rightClip: TimelineClip = {
      ...selectedClip,
      id: newId(),
      label: `${selectedClip.label} (2)`,
      start_sec: Number(playheadSec.toFixed(3)),
      offset_sec: Number((selectedClip.offset_sec + rel).toFixed(3)),
      duration_sec: Number((selectedClip.duration_sec - rel).toFixed(3)),
    };
    setTracks(
      tracks.map((tr) =>
        tr.id === selectedClipRef.trackId
          ? {
              ...tr,
              clips: tr.clips.flatMap((c) => (c.id === selectedClip.id ? [leftClip, rightClip] : [c])),
            }
          : tr,
      ),
    );
  };

  const totalSec = Math.max(
    12,
    ...tracks.flatMap((tr) => tr.clips.map((c) => c.start_sec + c.duration_sec + 2)),
  );

  return (
    <div className="mx-auto max-w-6xl space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">{t("timelineTitle")}</h1>
          <p className="mt-1 text-sm text-muted">{t("timelineSubtitle")}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Select
            className="w-48"
            variant="secondary"
            aria-label="Project"
            placeholder={t("noProjectOption")}
            isDisabled={projects.length === 0}
            value={activeProject?.id ?? null}
            onChange={(val) => {
              if (val) setSelectedProjectId(String(val));
            }}
          >
            <Select.Trigger>
              <Select.Value />
              <Select.Indicator />
            </Select.Trigger>
            <Select.Popover>
              <ListBox>
                {projects.map((p) => (
                  <ListBox.Item key={p.id} id={p.id} textValue={p.name}>
                    {p.name}
                    <ListBox.ItemIndicator />
                  </ListBox.Item>
                ))}
              </ListBox>
            </Select.Popover>
          </Select>

          <Input
            variant="secondary"
            aria-label={t("newProjectPlaceholder")}
            value={newProjectName}
            onChange={(e) => setNewProjectName(e.target.value)}
            placeholder={t("newProjectPlaceholder")}
            className="w-44"
          />

          <Button variant="primary" size="sm" onPress={() => createProjectMut.mutate()}>
            <Plus className="h-3.5 w-3.5" />
            {t("createProjectBtn")}
          </Button>

          {activeProject && (
            <Button
              variant="secondary"
              size="sm"
              isPending={saveProjectMut.isPending}
              onPress={() => saveProjectMut.mutate()}
            >
              <Save className="h-3.5 w-3.5" />
              {t("saveProjectBtn")}
            </Button>
          )}
        </div>
      </div>

      {/* Transport Bar */}
      <Card>
        <Card.Content className="flex-row flex-wrap items-center justify-between gap-4 py-3">
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              variant="primary"
              isDisabled={tracks.length === 0}
              onPress={togglePlay}
            >
              {isPlaying ? <Square className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {isPlaying ? t("pause") : t("play")}
            </Button>
            <Button
              size="sm"
              variant="secondary"
              onPress={() => {
                playerRef.current?.stop();
                setIsPlaying(false);
                setPlayheadSec(0);
              }}
            >
              0:00
            </Button>
            <span className="px-2 font-mono text-xs tabular-nums text-muted">
              {playheadSec.toFixed(2)}s
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <Button size="sm" variant="secondary" onPress={() => addTrack("voice")}>
              {t("addVoiceTrackBtn")}
            </Button>
            <Button size="sm" variant="secondary" onPress={() => addTrack("bgm")}>
              {t("addBgmTrackBtn")}
            </Button>

            <Slider
              className="w-28"
              minValue={20}
              maxValue={100}
              step={2}
              value={pxPerSec}
              onChange={(val) => setPxPerSec(Array.isArray(val) ? val[0] : val)}
              aria-label={t("zoomLabel")}
            >
              <Slider.Track>
                <Slider.Fill />
                <Slider.Thumb />
              </Slider.Track>
            </Slider>
          </div>
        </Card.Content>
      </Card>

      {/* Multi-track Lanes */}
      <Card>
        <Card.Content className="space-y-2.5 overflow-x-auto">
          {tracks.map((track) => (
            <div
              key={track.id}
              className="flex min-w-[740px] overflow-hidden rounded-xl border border-separator bg-surface-secondary/50"
            >
              {/* Track Header */}
              <div className="w-56 shrink-0 space-y-2.5 border-r border-separator bg-surface p-3 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate font-semibold text-foreground">{track.name}</span>
                  <Chip size="sm" variant="soft" color="default" className="uppercase">
                    {track.track_type}
                  </Chip>
                </div>

                <div className="flex items-center gap-1.5">
                  <Button
                    isIconOnly
                    size="sm"
                    variant={track.muted ? "danger-soft" : "secondary"}
                    aria-label={t("mute")}
                    onPress={() =>
                      setTracks(
                        tracks.map((tr) =>
                          tr.id === track.id ? { ...tr, muted: !tr.muted } : tr,
                        ),
                      )
                    }
                    className="h-7 w-7"
                  >
                    {track.muted ? <VolumeX className="h-3.5 w-3.5" /> : <Volume2 className="h-3.5 w-3.5" />}
                  </Button>
                  <Button
                    size="sm"
                    variant={track.solo ? "primary" : "secondary"}
                    onPress={() =>
                      setTracks(
                        tracks.map((tr) => (tr.id === track.id ? { ...tr, solo: !tr.solo } : tr)),
                      )
                    }
                    className="h-7 min-w-7 px-2 text-xs font-semibold"
                  >
                    S
                  </Button>
                  {activeProject && (
                    <label className="inline-flex h-7 cursor-pointer items-center gap-1 rounded-lg bg-surface-secondary px-2 text-xs text-foreground hover:bg-surface-tertiary">
                      <Upload className="h-3 w-3" />
                      <input
                        type="file"
                        accept="audio/*"
                        className="hidden"
                        onChange={(e) => handleUploadAsset(track.id, e.target.files?.[0])}
                      />
                    </label>
                  )}
                  <Button
                    isIconOnly
                    size="sm"
                    variant="ghost"
                    aria-label={t("deleteBtn")}
                    onPress={() => setTracks(tracks.filter((tr) => tr.id !== track.id))}
                    className="ml-auto h-7 w-7 text-danger"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </Button>
                </div>

                <Slider
                  aria-label="Track gain"
                  minValue={-24}
                  maxValue={12}
                  step={1}
                  value={track.gain_db}
                  onChange={(val) => {
                    const gain = Array.isArray(val) ? val[0] : val;
                    setTracks(
                      tracks.map((tr) => (tr.id === track.id ? { ...tr, gain_db: gain } : tr)),
                    );
                  }}
                >
                  <div className="flex items-center justify-between text-[11px] text-muted">
                    <span>{t("clipGainLabel")}</span>
                    <span className="font-mono tabular-nums">{track.gain_db.toFixed(0)} dB</span>
                  </div>
                  <Slider.Track className="mt-1">
                    <Slider.Fill />
                    <Slider.Thumb />
                  </Slider.Track>
                </Slider>
              </div>

              {/* Clip Lane */}
              <div
                className="relative h-24 flex-1 overflow-x-auto bg-background/60"
                onClick={(e) => {
                  const rect = e.currentTarget.getBoundingClientRect();
                  const sec = Math.max(
                    0,
                    (e.clientX - rect.left + e.currentTarget.scrollLeft) / pxPerSec,
                  );
                  setPlayheadSec(Number(sec.toFixed(2)));
                }}
              >
                <div style={{ width: `${totalSec * pxPerSec}px` }} className="relative h-full">
                  <div
                    className="pointer-events-none absolute top-0 bottom-0 z-20 w-0.5 bg-accent"
                    style={{ left: `${playheadSec * pxPerSec}px` }}
                  />

                  {track.clips.map((clip) => {
                    const isSelected = selectedClipRef?.clipId === clip.id;
                    return (
                      <button
                        key={clip.id}
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          setSelectedClipRef({ trackId: track.id, clipId: clip.id });
                        }}
                        style={{
                          left: `${clip.start_sec * pxPerSec}px`,
                          width: `${Math.max(40, clip.duration_sec * pxPerSec)}px`,
                        }}
                        className={`absolute top-3 bottom-3 overflow-hidden rounded-lg border px-2.5 text-left text-xs transition-colors ${
                          isSelected
                            ? "border-accent bg-accent/20 text-foreground"
                            : "border-separator bg-surface text-foreground hover:border-accent/40"
                        }`}
                      >
                        <div className="truncate font-medium">{clip.label}</div>
                        <div className="text-[11px] tabular-nums text-muted">
                          {clip.duration_sec.toFixed(1)}s
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          ))}
        </Card.Content>
      </Card>

      {/* Clip Inspector + Insert from History */}
      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <Card.Header>
            <Card.Title className="text-sm">{t("clipInspectorTitle")}</Card.Title>
          </Card.Header>
          <Card.Content>
            {selectedClip && selectedClipRef ? (
              <div className="space-y-4">
                <div className="grid gap-3 sm:grid-cols-2">
                  <div className="flex flex-col gap-2">
                    <Label htmlFor="clip-start">{t("clipStartLabel")}</Label>
                    <Input
                      id="clip-start"
                      fullWidth
                      type="number"
                      step={0.1}
                      min={0}
                      variant="secondary"
                      value={String(selectedClip.start_sec)}
                      onChange={(e) =>
                        updateSelectedClip({ start_sec: Math.max(0, Number(e.target.value)) })
                      }
                    />
                  </div>
                  <div className="flex flex-col gap-2">
                    <Label htmlFor="clip-gain">{t("clipGainLabel")}</Label>
                    <Input
                      id="clip-gain"
                      fullWidth
                      type="number"
                      step={1}
                      min={-24}
                      max={12}
                      variant="secondary"
                      value={String(selectedClip.gain_db)}
                      onChange={(e) => updateSelectedClip({ gain_db: Number(e.target.value) })}
                    />
                  </div>
                  <div className="flex flex-col gap-2">
                    <Label htmlFor="clip-fadein">{t("clipFadeInLabel")}</Label>
                    <Input
                      id="clip-fadein"
                      fullWidth
                      type="number"
                      step={0.05}
                      min={0}
                      variant="secondary"
                      value={String(selectedClip.fade_in_sec)}
                      onChange={(e) =>
                        updateSelectedClip({ fade_in_sec: Math.max(0, Number(e.target.value)) })
                      }
                    />
                  </div>
                  <div className="flex flex-col gap-2">
                    <Label htmlFor="clip-fadeout">{t("clipFadeOutLabel")}</Label>
                    <Input
                      id="clip-fadeout"
                      fullWidth
                      type="number"
                      step={0.05}
                      min={0}
                      variant="secondary"
                      value={String(selectedClip.fade_out_sec)}
                      onChange={(e) =>
                        updateSelectedClip({ fade_out_sec: Math.max(0, Number(e.target.value)) })
                      }
                    />
                  </div>
                </div>

                <div className="flex gap-2">
                  <Button size="sm" variant="secondary" onPress={splitSelectedClipAtPlayhead}>
                    <Scissors className="h-3.5 w-3.5" />
                    {t("splitClipBtn")}
                  </Button>
                  <Button
                    size="sm"
                    variant="danger-soft"
                    onPress={() => {
                      setTracks(
                        tracks.map((tr) =>
                          tr.id === selectedClipRef.trackId
                            ? { ...tr, clips: tr.clips.filter((c) => c.id !== selectedClip.id) }
                            : tr,
                        ),
                      );
                      setSelectedClipRef(null);
                    }}
                  >
                    {t("deleteBtn")}
                  </Button>
                </div>
              </div>
            ) : (
              <p className="text-xs text-muted">{t("clipInspectorEmpty")}</p>
            )}
          </Card.Content>
        </Card>

        <Card>
          <Card.Header>
            <Card.Title className="text-sm">{t("addFromHistoryBtn")}</Card.Title>
          </Card.Header>
          <Card.Content>
            <div className="max-h-44 space-y-2 overflow-y-auto">
              {(historyQuery.data?.generations ?? []).map((g) => (
                <div
                  key={g.id}
                  className="flex items-center justify-between gap-2 rounded-xl bg-surface-secondary/70 px-3 py-2 text-xs"
                >
                  <span className="truncate text-foreground">{g.text_input}</span>
                  <Button
                    size="sm"
                    variant="secondary"
                    onPress={() => addHistoryClipToFirstVoiceTrack(g)}
                  >
                    + {t("addClipBtn")}
                  </Button>
                </div>
              ))}
            </div>
          </Card.Content>
        </Card>
      </div>

      {/* Export Mixdown */}
      <Card>
        <Card.Content className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-4">
              <Switch isSelected={bgmDucking} onChange={setBgmDucking}>
                <Switch.Content>
                  <Switch.Control>
                    <Switch.Thumb />
                  </Switch.Control>
                  {t("bgmDuckingLabel")}
                </Switch.Content>
              </Switch>

              <Switch isSelected={normalizeLufs} onChange={setNormalizeLufs}>
                <Switch.Content>
                  <Switch.Control>
                    <Switch.Thumb />
                  </Switch.Control>
                  {t("lufsLabel")}
                </Switch.Content>
              </Switch>

              <Select
                className="w-28"
                variant="secondary"
                aria-label={t("formatLabel")}
                value={exportFormat}
                onChange={(val) =>
                  setExportFormat((val as "wav" | "mp3" | "flac" | "m4b") || "mp3")
                }
              >
                <Select.Trigger>
                  <Select.Value />
                  <Select.Indicator />
                </Select.Trigger>
                <Select.Popover>
                  <ListBox>
                    <ListBox.Item id="wav" textValue="WAV">
                      WAV
                      <ListBox.ItemIndicator />
                    </ListBox.Item>
                    <ListBox.Item id="mp3" textValue="MP3">
                      MP3
                      <ListBox.ItemIndicator />
                    </ListBox.Item>
                    <ListBox.Item id="flac" textValue="FLAC">
                      FLAC
                      <ListBox.ItemIndicator />
                    </ListBox.Item>
                    <ListBox.Item id="m4b" textValue="M4B">
                      M4B
                      <ListBox.ItemIndicator />
                    </ListBox.Item>
                  </ListBox>
                </Select.Popover>
              </Select>
            </div>

            <Button
              variant="primary"
              isDisabled={!activeProject}
              isPending={exportMut.isPending}
              onPress={() => exportMut.mutate()}
            >
              <Download className="h-4 w-4" />
              {t("exportTimelineBtn")}
            </Button>
          </div>

          {exportResult && (
            <AudioPlayerBar
              variant="docked"
              src={`${baseUrl}${exportResult.audio_url}`}
              title={exportResult.filename}
              subtitle={`${exportResult.duration_sec.toFixed(1)}s`}
              downloadName={exportResult.filename}
            />
          )}
        </Card.Content>
      </Card>
    </div>
  );
}
