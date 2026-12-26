import { type ReactNode, useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Alert, Button, Chip, Input, Skeleton, Spinner, toast } from "@heroui/react";
import {
  ArrowLeft,
  ArrowRight,
  Mic,
  Pause,
  Pencil,
  Play,
  RotateCcw,
  Search,
  Wand2,
} from "lucide-react";

import { useT } from "../../app/i18n";
import { useNavStore } from "../../app/nav";
import { CopyableId } from "../../components/CopyableId";
import { VoiceAvatar } from "../../components/voice/VoiceAvatar";
import { VoicePresetEditModal } from "../../components/voice/VoicePresetEditModal";
import {
  buildVoicePreviewKey,
  useVoicePreviewStore,
} from "../../components/voice/useVoicePreviewPlayer";
import {
  getAccentLabelKey,
  getAgeLabelKey,
  getGenderLabelKey,
  getStyleLabelKey,
  getTimbreLabelKey,
  toUnifiedPresetVoice,
  toUnifiedSavedVoice,
  type UnifiedVoiceOption,
} from "../../components/voice/voiceProfileUtils";
import {
  apiFetch,
  type CatalogModelItem,
  formatBytes,
  type InstalledModel,
  type ModelVoicesResponse,
  setModelDefaultVoice,
  type VoiceProfile,
} from "../../lib/api";
import { capLabelKey, formatCatalogLang, taskLabelKey } from "./modelLabels";

interface InstalledModelDetailProps {
  model: InstalledModel;
  catalogItem?: CatalogModelItem;
  /** Load, update and delete buttons, shared with the installed model list. */
  actions: ReactNode;
  onBack: () => void;
}

export function InstalledModelDetail({
  model,
  catalogItem,
  actions,
  onBack,
}: InstalledModelDetailProps) {
  const { locale, t } = useT();
  const displayName = catalogItem?.name ?? model.hf_repo_id.split("/").pop();
  const summary = locale === "vi" ? catalogItem?.summary_vi : catalogItem?.summary_en;
  const license = model.metadata?.tags
    ?.find((tag) => tag.startsWith("license:"))
    ?.slice("license:".length);
  const capabilities = (model.capabilities ?? []).flatMap((cap) => {
    const key = capLabelKey(cap);
    return key ? [t(key)] : [];
  });

  const facts: Array<[string, ReactNode]> = [
    [t("modelDetailAppId"), <CopyableId value={model.id} />],
    [t("modelDetailRepoId"), <CopyableId value={model.hf_repo_id} />],
    [t("modelDetailTask"), t(taskLabelKey(model.task_type))],
    [t("modelDetailCapabilities"), capabilities.join(", ")],
    [
      t("modelDetailLanguages"),
      catalogItem?.languages.map((lang) => formatCatalogLang(lang, locale)).join(", "),
    ],
    [t("modelDetailLicense"), license],
    [t("modelDetailDriver"), model.driver_id],
    [t("modelDetailRuntime"), [model.runtime, model.native_runtime].filter(Boolean).join(" · ")],
    [t("modelDetailSize"), formatBytes(model.size_bytes)],
    [
      t("modelDetailRam"),
      model.estimated_ram_bytes ? `~${formatBytes(model.estimated_ram_bytes)}` : null,
    ],
    [
      t("modelDetailInstalledAt"),
      model.created_at ? new Date(model.created_at).toLocaleDateString(locale) : null,
    ],
    [t("modelDetailRevision"), <CopyableId value={model.revision_sha} />],
    [t("modelDetailPath"), model.local_path ? <CopyableId value={model.local_path} /> : null],
  ];

  return (
    <div className="space-y-5">
      <div className="space-y-3">
        <Button size="sm" variant="ghost" onPress={onBack}>
          <ArrowLeft className="h-3.5 w-3.5" />
          {t("modelDetailBack")}
        </Button>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0 flex-1 basis-60 space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-base font-semibold text-foreground">{displayName}</h2>
              {model.loaded && (
                <Chip size="sm" variant="soft" color="success">
                  {t("loaded")}
                </Chip>
              )}
            </div>
            {summary && <p className="max-w-prose text-sm text-muted">{summary}</p>}
          </div>
          {actions}
        </div>
      </div>

      <section className="space-y-3">
        <h3 className="text-sm font-semibold text-foreground">{t("modelDetailInfo")}</h3>
        <dl className="grid gap-x-6 gap-y-3 sm:grid-cols-2 xl:grid-cols-3">
          {facts.map(([label, value]) => (
            <div key={label} className="min-w-0 space-y-0.5">
              <dt className="text-[11px] text-muted">{label}</dt>
              <dd className="text-sm break-words text-foreground">
                {value || <span className="text-muted">{t("modelDetailNotSpecified")}</span>}
              </dd>
            </div>
          ))}
        </dl>
      </section>

      {model.task_type === "tts" && <ModelVoices model={model} />}
    </div>
  );
}

function ModelVoices({ model }: { model: InstalledModel }) {
  const { t } = useT();
  const queryClient = useQueryClient();
  const openVoiceCloneCreator = useNavStore((s) => s.openVoiceCloneCreator);
  const openVoiceDesign = useNavStore((s) => s.openVoiceDesign);
  const [search, setSearch] = useState("");
  const [editingVoice, setEditingVoice] = useState<UnifiedVoiceOption | null>(null);

  const canClone = Boolean(model.capabilities?.includes("voice_cloning"));
  const canDesign = Boolean(model.capabilities?.includes("voice_design"));

  const presetsQuery = useQuery({
    queryKey: ["model-voices", model.id],
    queryFn: () => apiFetch<ModelVoicesResponse>(`/api/v1/models/${model.id}/voices`),
  });
  const savedQuery = useQuery({
    queryKey: ["voices", "cloned"],
    queryFn: () => apiFetch<{ voices: VoiceProfile[] }>("/api/v1/voices?type=cloned"),
    enabled: canClone,
  });

  // Some models only report their voices once they are running.
  useEffect(() => {
    if (model.loaded) {
      void queryClient.invalidateQueries({ queryKey: ["model-voices", model.id] });
    }
  }, [model.id, model.loaded, queryClient]);

  const setDefaultMut = useMutation({
    mutationFn: (voice: string | null) => setModelDefaultVoice(model.id, voice),
    onSuccess: async () => {
      await queryClient.invalidateQueries({ queryKey: ["models"] });
      toast.success(t("modelDetailDefaultSaved"));
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const presets = presetsQuery.data?.voices ?? [];
  const saved = savedQuery.data?.voices ?? [];
  const presetOptions = presets.map(toUnifiedPresetVoice);
  const savedOptions = saved.map(toUnifiedSavedVoice);
  const profileIds = new Map(presets.map((v) => [v.id, v.profile_id]));

  const chosen = model.default_voice || null;
  const builtIn = presetOptions.find((v) => v.isDefaultPreset);
  const effectiveDefault = chosen ?? builtIn?.value ?? null;
  const defaultOption = [...presetOptions, ...savedOptions].find(
    (v) => v.value === effectiveDefault,
  );
  const builtInLabel = model.requires_reference_audio
    ? t("modelDetailNoDefault")
    : t("modelDetailBuiltInDefault");

  const query = search.trim().toLowerCase();
  const matches = (v: UnifiedVoiceOption) =>
    [v.displayName, v.rawId, v.description, v.language].join(" ").toLowerCase().includes(query);
  const visiblePresets = presetOptions.filter(matches);
  const visibleSaved = savedOptions.filter(matches);

  const renderVoice = (option: UnifiedVoiceOption) => (
    <VoiceCard
      key={option.value}
      option={option}
      model={model}
      profileId={option.kind === "preset" ? profileIds.get(option.rawId) : undefined}
      isDefault={option.value === effectiveDefault}
      isChosen={option.value === chosen}
      isSaving={setDefaultMut.isPending && setDefaultMut.variables === option.value}
      onSetDefault={() => setDefaultMut.mutate(option.value)}
      onEdit={option.kind === "preset" ? () => setEditingVoice(option) : undefined}
    />
  );

  return (
    <>
      <section className="flex flex-wrap items-center justify-between gap-3 border-y border-separator py-3">
        <div className="min-w-0 space-y-0.5">
          <h3 className="text-sm font-semibold text-foreground">
            {t("modelDetailDefaultVoice")}: {defaultOption?.displayName ?? chosen ?? builtInLabel}
          </h3>
          <p className="text-xs text-muted">{t("modelDetailDefaultHint")}</p>
        </div>
        {chosen && (
          <Button
            size="sm"
            variant="secondary"
            isPending={setDefaultMut.isPending && setDefaultMut.variables === null}
            onPress={() => setDefaultMut.mutate(null)}
          >
            <RotateCcw className="h-3.5 w-3.5" />
            {t("modelDetailResetDefault")}
          </Button>
        )}
      </section>

      {presets.length + saved.length > 6 && (
        <div className="relative max-w-xs">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
          <Input
            fullWidth
            variant="secondary"
            aria-label={t("voicesSearchPlaceholder")}
            placeholder={t("voicesSearchPlaceholder")}
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="pl-8"
          />
        </div>
      )}

      <VoiceSection
        title={t("modelVoicesSection")}
        count={presets.length}
        isLoading={presetsQuery.isLoading}
        isError={presetsQuery.isError}
        onRetry={() => void presetsQuery.refetch()}
        empty={t(model.loaded ? "modelDetailNoVoicesLoaded" : "modelDetailNoVoices")}
      >
        {visiblePresets.map(renderVoice)}
      </VoiceSection>

      {canClone && (
        <VoiceSection
          title={t("modelDetailSavedVoices")}
          count={saved.length}
          isLoading={savedQuery.isLoading}
          isError={savedQuery.isError}
          onRetry={() => void savedQuery.refetch()}
          empty={t("modelDetailNoSaved")}
          action={
            <Button size="sm" variant="secondary" onPress={openVoiceCloneCreator}>
              <Mic className="h-3.5 w-3.5" />
              {t("addVoiceBtn")}
            </Button>
          }
        >
          {visibleSaved.map(renderVoice)}
        </VoiceSection>
      )}

      {canDesign && (
        <section className="flex flex-wrap items-center justify-between gap-3">
          <p className="text-sm text-muted">{t("modelDetailDesignHint")}</p>
          <Button size="sm" variant="secondary" onPress={openVoiceDesign}>
            <Wand2 className="h-3.5 w-3.5" />
            {t("modelDetailOpenDesign")}
          </Button>
        </section>
      )}

      <VoicePresetEditModal
        modelId={model.id}
        voice={editingVoice}
        onClose={() => setEditingVoice(null)}
      />
    </>
  );
}

interface VoiceSectionProps {
  title: string;
  /** Voices before the search filter. */
  count: number;
  isLoading: boolean;
  isError: boolean;
  onRetry: () => void;
  empty: string;
  action?: ReactNode;
  children: ReactNode[];
}

function VoiceSection({
  title,
  count,
  isLoading,
  isError,
  onRetry,
  empty,
  action,
  children,
}: VoiceSectionProps) {
  const { t } = useT();
  return (
    <section className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-foreground">
          {title}
          {count > 0 && ` (${count})`}
        </h3>
        {action}
      </div>
      {isLoading ? (
        <div className="grid gap-3 lg:grid-cols-2" aria-busy="true">
          <Skeleton className="h-32 rounded-xl" />
          <Skeleton className="h-32 rounded-xl" />
        </div>
      ) : isError ? (
        <Alert status="danger">
          <Alert.Indicator />
          <Alert.Content>
            <Alert.Title>{t("modelDetailVoicesError")}</Alert.Title>
          </Alert.Content>
          <Button size="sm" variant="secondary" onPress={onRetry}>
            {t("toastRetryBtn")}
          </Button>
        </Alert>
      ) : children.length > 0 ? (
        <div className="grid gap-3 lg:grid-cols-2">{children}</div>
      ) : (
        <p className="text-sm text-muted">{count > 0 ? t("voicesNoMatches") : empty}</p>
      )}
    </section>
  );
}

interface VoiceCardProps {
  option: UnifiedVoiceOption;
  model: InstalledModel;
  profileId?: string;
  isDefault: boolean;
  /** The user picked this voice, as opposed to the model's own default. */
  isChosen: boolean;
  isSaving: boolean;
  onSetDefault: () => void;
  onEdit?: () => void;
}

function VoiceCard({
  option,
  model,
  profileId,
  isDefault,
  isChosen,
  isSaving,
  onSetDefault,
  onEdit,
}: VoiceCardProps) {
  const { t } = useT();
  const queryClient = useQueryClient();
  const useVoiceInStudio = useNavStore((s) => s.useVoiceInStudio);
  const previewKey = buildVoicePreviewKey(model.id, option);
  const isPlaying = useVoicePreviewStore((s) => s.playingKey === previewKey);
  const isLoadingPreview = useVoicePreviewStore((s) => s.loadingKey === previewKey);
  const togglePreview = useVoicePreviewStore((s) => s.togglePreview);

  const isPreset = option.kind === "preset";
  const hasSample = isPreset || Boolean(option.previewUrl);
  const attributes = [
    getGenderLabelKey(option.gender),
    getAgeLabelKey(option.age),
    getAccentLabelKey(option.accent),
    getTimbreLabelKey(option.timbre),
    getStyleLabelKey(option.style),
  ].flatMap((key) => (key ? [t(key)] : []));

  return (
    <div className="flex flex-col gap-3 rounded-xl border border-separator bg-surface-secondary/20 p-3 sm:p-4">
      <div className="flex items-start gap-3">
        <VoiceAvatar
          name={option.displayName}
          initials={option.initials}
          gender={option.gender}
          kind={option.kind}
          isPlaying={isPlaying}
        />
        <div className="min-w-0 flex-1 space-y-1.5">
          <div className="flex flex-wrap items-center gap-1.5">
            <h4 className="truncate text-sm font-semibold text-foreground">{option.displayName}</h4>
            {isDefault && (
              <Chip size="sm" variant="soft" color="accent">
                {t("modelDetailDefaultVoice")}
              </Chip>
            )}
          </div>
          <p className="text-xs text-muted">{[option.language, ...attributes].join(" · ")}</p>
          {option.description && <p className="text-xs text-muted">{option.description}</p>}
        </div>
        <Button
          isIconOnly
          size="sm"
          variant={isPlaying ? "primary" : "secondary"}
          aria-label={t(isPlaying ? "voicePickerStopBtn" : "voicePickerPlayBtn")}
          isDisabled={!hasSample}
          isPending={isLoadingPreview}
          className="rounded-full"
          onPress={() =>
            void togglePreview({
              option,
              modelId: model.id,
              onCached: () =>
                queryClient.invalidateQueries({ queryKey: ["model-voices", model.id] }),
            })
          }
        >
          {isLoadingPreview ? (
            <Spinner color="current" size="sm" />
          ) : isPlaying ? (
            <Pause className="h-3.5 w-3.5" />
          ) : (
            <Play className="h-3.5 w-3.5" />
          )}
        </Button>
      </div>
      {/* Below the avatar row, so long IDs get the full card width on phones. */}
      <div className="space-y-0.5 sm:pl-13">
        <CopyableId label={t("modelDetailVoiceId")} value={option.rawId} />
        {isPreset && (
          <CopyableId
            label={t("modelDetailApiId")}
            value={`preset:${model.hf_repo_id}:${option.rawId}`}
          />
        )}
        {profileId && <CopyableId label={t("modelDetailProfileId")} value={profileId} />}
        {!hasSample && <p className="text-xs text-warning">{t("modelDetailNeedsSample")}</p>}
      </div>
      <div className="mt-auto flex flex-wrap items-center gap-2">
        {!isChosen && (
          <Button
            size="sm"
            variant="secondary"
            isDisabled={!hasSample}
            isPending={isSaving}
            onPress={onSetDefault}
          >
            {t("modelDetailSetDefault")}
          </Button>
        )}
        <Button
          size="sm"
          variant="ghost"
          onPress={() => useVoiceInStudio(option.value, model.id)}
        >
          <ArrowRight className="h-3.5 w-3.5" />
          {t("useInStudioBtn")}
        </Button>
        {onEdit && (
          <Button
            isIconOnly
            size="sm"
            variant="ghost"
            aria-label={`${t("voiceEditBtn")}: ${option.displayName}`}
            onPress={onEdit}
          >
            <Pencil className="h-3.5 w-3.5" />
          </Button>
        )}
      </div>
    </div>
  );
}
