// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { type ReactNode, useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Button, Chip, Input, Label, Popover, Spinner, toast } from "@heroui/react";
import { Check, ChevronDown, Mic, Pause, Pencil, Play, Search, Star, X } from "lucide-react";

import { useT } from "../../app/i18n";
import { useNavStore } from "../../app/nav";
import {
  apiFetch,
  type InstalledModel,
  type ModelPresetVoice,
  type ModelVoicesResponse,
  updateModelPresetVoiceMeta,
  updateSavedVoiceTags,
  type VoiceProfile,
} from "../../lib/api";
import { buildVoicePreviewKey, useVoicePreviewStore } from "./useVoicePreviewPlayer";
import { VoiceAvatar } from "./VoiceAvatar";
import { VoicePresetEditModal } from "./VoicePresetEditModal";
import {
  buildDefaultVoiceOption,
  getAccentLabelKey,
  getAgeLabelKey,
  getGenderLabelKey,
  getStyleLabelKey,
  getTimbreLabelKey,
  toUnifiedPresetVoice,
  toUnifiedSavedVoice,
  type UnifiedVoiceOption,
} from "./voiceProfileUtils";

type GenderFilter = "all" | "female" | "male";

interface VoiceProfilePickerProps {
  variant?: "card" | "compact";
  surface?: "primary" | "secondary";
  className?: string;
  label?: string;
  headerAction?: ReactNode;
  value: string;
  onChange: (nextValue: string) => void;
  defaultOptionValue?: string;
  defaultOptionLabel?: string;
  allowDefaultOption?: boolean;
  inheritedVoiceValue?: string;
  modelId: string;
  presetVoices: ModelPresetVoice[];
  savedVoices: VoiceProfile[];
  isLoadingVoices?: boolean;
}

export function VoiceProfilePicker({
  variant = "card",
  surface = "secondary",
  className = "",
  label,
  headerAction,
  value,
  onChange,
  defaultOptionValue = "",
  defaultOptionLabel,
  allowDefaultOption = true,
  inheritedVoiceValue,
  modelId,
  presetVoices,
  savedVoices,
  isLoadingVoices = false,
}: VoiceProfilePickerProps) {
  const { t } = useT();
  const openVoiceCloneCreator = useNavStore((s) => s.openVoiceCloneCreator);
  const queryClient = useQueryClient();
  const [isOpen, setIsOpen] = useState(false);
  const [search, setSearch] = useState("");
  const [genderFilter, setGenderFilter] = useState<GenderFilter>("all");
  const [favoritesOnly, setFavoritesOnly] = useState(false);
  const [editingVoice, setEditingVoice] = useState<UnifiedVoiceOption | null>(null);

  const playingKey = useVoicePreviewStore((s) => s.playingKey);
  const loadingKey = useVoicePreviewStore((s) => s.loadingKey);
  const cachedUrls = useVoicePreviewStore((s) => s.cachedUrls);
  const togglePreview = useVoicePreviewStore((s) => s.togglePreview);

  const unifiedPresets = useMemo(
    () => presetVoices.map(toUnifiedPresetVoice),
    [presetVoices],
  );
  const unifiedSaved = useMemo(
    () => savedVoices.map(toUnifiedSavedVoice),
    [savedVoices],
  );

  const totalVoiceCount = unifiedPresets.length + unifiedSaved.length;
  const showFilterBar = totalVoiceCount > 6;

  // Same cache entry the pages use, so this adds no request of its own.
  const modelsQuery = useQuery({
    queryKey: ["models"],
    queryFn: () => apiFetch<{ models: InstalledModel[] }>("/api/v1/models"),
    enabled: Boolean(modelId),
  });
  const modelDefaultVoice =
    modelsQuery.data?.models.find((m) => m.id === modelId)?.default_voice ?? "";
  const effectiveInheritedVoice = inheritedVoiceValue || modelDefaultVoice;
  const modelDefaultName =
    !inheritedVoiceValue && modelDefaultVoice
      ? [...presetVoices.map(toUnifiedPresetVoice), ...savedVoices.map(toUnifiedSavedVoice)].find(
          (v) => v.value === modelDefaultVoice,
        )?.displayName
      : undefined;

  const baseDefaultLabel = defaultOptionLabel || t("defaultVoiceOption");
  const defaultLabel = modelDefaultName
    ? `${baseDefaultLabel}: ${modelDefaultName}`
    : baseDefaultLabel;
  const defaultOption = useMemo(
    () => buildDefaultVoiceOption(defaultLabel),
    [defaultLabel],
  );

  const findByValue = useMemo(() => {
    const map = new Map<string, UnifiedVoiceOption>();
    for (const item of unifiedPresets) map.set(item.value, item);
    for (const item of unifiedSaved) map.set(item.value, item);
    return map;
  }, [unifiedPresets, unifiedSaved]);

  const placeholderOption: UnifiedVoiceOption = useMemo(
    () => ({
      ...defaultOption,
      value: defaultOptionValue,
      displayName: t("selectClonedVoicePlaceholder"),
      description: t("voiceCloneRequiredHint"),
    }),
    [defaultOption, defaultOptionValue, t],
  );

  const activeOption: UnifiedVoiceOption = useMemo(() => {
    if (!value || value === defaultOptionValue) {
      if (!allowDefaultOption) {
        return placeholderOption;
      }
      if (effectiveInheritedVoice) {
        const inherited = findByValue.get(effectiveInheritedVoice);
        if (inherited) {
          return {
            ...inherited,
            value: defaultOptionValue,
            displayName: defaultLabel,
          };
        }
      }
      return { ...defaultOption, value: defaultOptionValue };
    }
    return (
      findByValue.get(value) ??
      (allowDefaultOption ? { ...defaultOption, value: defaultOptionValue } : placeholderOption)
    );
  }, [
    allowDefaultOption,
    defaultLabel,
    defaultOption,
    defaultOptionValue,
    findByValue,
    effectiveInheritedVoice,
    placeholderOption,
    value,
  ]);

  const defaultPreviewTarget: UnifiedVoiceOption = useMemo(() => {
    if (effectiveInheritedVoice) {
      const inherited = findByValue.get(effectiveInheritedVoice);
      if (inherited) return inherited;
    }
    const modelDefault =
      unifiedPresets.find((pv) => pv.isDefaultPreset) ?? unifiedPresets[0];
    if (modelDefault) return modelDefault;
    return defaultOption;
  }, [defaultOption, effectiveInheritedVoice, findByValue, unifiedPresets]);

  const resolveOptionBadges = (opt: UnifiedVoiceOption): string[] => {
    const badges: string[] = [];
    const gKey = getGenderLabelKey(opt.gender);
    if (gKey) badges.push(t(gKey));
    const ageKey = getAgeLabelKey(opt.age);
    if (ageKey) badges.push(t(ageKey));
    const accentKey = getAccentLabelKey(opt.accent);
    if (accentKey) badges.push(t(accentKey));
    const styleKey = getStyleLabelKey(opt.style);
    if (styleKey) badges.push(t(styleKey));
    const timbreKey = getTimbreLabelKey(opt.timbre);
    if (timbreKey) badges.push(t(timbreKey));
    if (opt.language) badges.push(opt.language);
    return badges;
  };

  const matchesSearchAndFilters = (opt: UnifiedVoiceOption): boolean => {
    if (favoritesOnly && !opt.favorite) return false;
    if (genderFilter !== "all" && opt.gender !== genderFilter) return false;
    const q = search.trim().toLowerCase();
    if (!q) return true;
    const badgesText = resolveOptionBadges(opt).join(" ").toLowerCase();
    const haystack = [
      opt.displayName,
      opt.rawId,
      opt.description,
      opt.language,
      badgesText,
    ]
      .join(" ")
      .toLowerCase();
    return haystack.includes(q);
  };

  const sortFavoritesFirst = (items: UnifiedVoiceOption[]): UnifiedVoiceOption[] =>
    [...items].sort((a, b) => Number(b.favorite) - Number(a.favorite));

  const filteredPresets = sortFavoritesFirst(unifiedPresets.filter(matchesSearchAndFilters));
  const filteredSaved = sortFavoritesFirst(unifiedSaved.filter(matchesSearchAndFilters));

  const showDefaultRow =
    allowDefaultOption &&
    !favoritesOnly &&
    genderFilter === "all" &&
    (!search.trim() || defaultLabel.toLowerCase().includes(search.trim().toLowerCase()));

  const handleOpenChange = (open: boolean) => {
    setIsOpen(open);
    if (!open) {
      setSearch("");
      setGenderFilter("all");
      setFavoritesOnly(false);
    }
  };

  const handleSelectOption = (nextVal: string) => {
    onChange(nextVal);
    handleOpenChange(false);
  };

  const handlePlayPreview = (opt: UnifiedVoiceOption) => {
    const target = opt.kind === "default" ? defaultPreviewTarget : opt;
    togglePreview({
      option: target,
      modelId,
      onCached: () => {
        if (modelId) {
          queryClient.invalidateQueries({ queryKey: ["model-voices", modelId] });
        }
      },
    });
  };

  const handleToggleFavorite = async (opt: UnifiedVoiceOption) => {
    const nextFav = !opt.favorite;
    if (opt.kind === "preset") {
      if (!modelId) return;
      const prevData = queryClient.getQueryData<ModelVoicesResponse>(["model-voices", modelId]);
      queryClient.setQueryData<ModelVoicesResponse>(["model-voices", modelId], (old) =>
        old
          ? {
              ...old,
              voices: old.voices.map((v) =>
                v.id === opt.rawId ? { ...v, favorite: nextFav } : v,
              ),
            }
          : old,
      );
      try {
        await updateModelPresetVoiceMeta(modelId, {
          voice_id: opt.rawId,
          favorite: nextFav,
        });
        queryClient.invalidateQueries({ queryKey: ["model-voices", modelId] });
        queryClient.invalidateQueries({ queryKey: ["voices"] });
      } catch (err) {
        if (prevData) {
          queryClient.setQueryData(["model-voices", modelId], prevData);
        }
        toast.danger(t("toastErrorTitle"), {
          description: err instanceof Error ? err.message : String(err),
          timeout: 6000,
        });
      }
      return;
    }

    if (opt.kind === "cloned" || opt.kind === "designed") {
      const targetVoice = savedVoices.find((v) => v.id === opt.rawId);
      if (!targetVoice) return;
      const cleanTags = (targetVoice.tags ?? []).filter((tag) => tag.trim() !== "favorite");
      const nextTags = nextFav ? [...cleanTags, "favorite"] : cleanTags;
      const prevVoices = queryClient.getQueryData<{ voices: VoiceProfile[] }>(["voices"]);
      queryClient.setQueryData<{ voices: VoiceProfile[] }>(["voices"], (old) =>
        old
          ? {
              ...old,
              voices: old.voices.map((v) =>
                v.id === opt.rawId ? { ...v, tags: nextTags } : v,
              ),
            }
          : old,
      );
      try {
        await updateSavedVoiceTags(opt.rawId, nextTags);
        queryClient.invalidateQueries({ queryKey: ["voices"] });
      } catch (err) {
        if (prevVoices) {
          queryClient.setQueryData(["voices"], prevVoices);
        }
        toast.danger(t("toastErrorTitle"), {
          description: err instanceof Error ? err.message : String(err),
          timeout: 6000,
        });
      }
    }
  };

  const activeBadges = resolveOptionBadges(activeOption).slice(0, 4);

  const getKindChipLabel = (opt: UnifiedVoiceOption): string | null => {
    if (modelDefaultVoice && opt.value === modelDefaultVoice) return t("voiceSourceModelDefault");
    if (opt.kind === "cloned") return t("voiceSourceCloned");
    if (opt.kind === "designed") return t("voiceSourceDesigned");
    if (opt.kind === "preset" && opt.isDefaultPreset && !modelDefaultVoice) return t("voiceSourceModelDefault");
    return null;
  };

  const renderVoiceRow = (opt: UnifiedVoiceOption, targetValue: string) => {
    const isSelected = value === targetValue || (!value && targetValue === defaultOptionValue);
    const previewTarget = opt.kind === "default" ? defaultPreviewTarget : opt;
    const key = buildVoicePreviewKey(modelId, previewTarget);
    const isPlaying = playingKey === key;
    const isLoading = loadingKey === key;
    const isReadyCached =
      Boolean(previewTarget.previewUrl) || Boolean(cachedUrls[key]);
    const canPlay =
      previewTarget.kind === "cloned" || previewTarget.kind === "designed"
        ? Boolean(previewTarget.previewUrl)
        : Boolean(modelId);
    const badges = resolveOptionBadges(opt);
    const metaSummary = badges.join(" · ") || opt.description;
    const kindLabel = getKindChipLabel(opt);

    return (
      <div
        key={`${opt.kind}:${opt.value}`}
        className={`group flex items-center gap-1.5 rounded-lg px-2 py-1.5 transition-colors ${
          isSelected ? "bg-accent/10" : "hover:bg-surface-secondary"
        }`}
      >
        <button
          type="button"
          onClick={() => handleSelectOption(targetValue)}
          className="flex min-w-0 flex-1 cursor-pointer items-center gap-2.5 text-left outline-none"
        >
          <VoiceAvatar
            name={opt.displayName}
            initials={opt.initials}
            gender={opt.gender}
            kind={opt.kind}
            size="sm"
            isPlaying={isPlaying}
          />

          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-1.5">
              <span
                className={`truncate text-sm ${
                  isSelected ? "font-semibold text-accent" : "font-medium text-foreground"
                }`}
              >
                {opt.displayName}
              </span>
              {kindLabel && (
                <Chip
                  size="sm"
                  variant="soft"
                  color={
                    opt.kind === "cloned"
                      ? "success"
                      : opt.kind === "designed"
                        ? "accent"
                        : "default"
                  }
                  className="shrink-0 text-[10px]"
                >
                  {kindLabel}
                </Chip>
              )}
              {isSelected && <Check className="h-3.5 w-3.5 shrink-0 text-accent" />}
            </div>

            {metaSummary && (
              <p className="truncate text-[11px] text-muted">{metaSummary}</p>
            )}
          </div>
        </button>

        <div className="flex shrink-0 items-center gap-0.5">
          {opt.kind === "preset" && modelId && (
            <Button
              isIconOnly
              size="sm"
              variant="ghost"
              aria-label={t("voiceEditBtn")}
              onPress={() => {
                setEditingVoice(opt);
                handleOpenChange(false);
              }}
              className={`h-7 w-7 min-w-7 text-muted transition-opacity hover:text-foreground ${
                opt.isCustomized ? "opacity-100 text-accent" : "opacity-0 group-hover:opacity-100 focus-visible:opacity-100"
              }`}
            >
              <Pencil className="h-3 w-3" />
            </Button>
          )}

          {opt.kind !== "default" && (
            <Button
              isIconOnly
              size="sm"
              variant="ghost"
              aria-label={opt.favorite ? t("voiceFavoriteRemove") : t("voiceFavoriteAdd")}
              onPress={() => handleToggleFavorite(opt)}
              className={`h-7 w-7 min-w-7 transition-opacity ${
                opt.favorite
                  ? "text-amber-500 opacity-100"
                  : "text-muted opacity-40 hover:text-amber-500 group-hover:opacity-100 focus-visible:opacity-100"
              }`}
            >
              <Star
                className={`h-3.5 w-3.5 ${opt.favorite ? "fill-amber-400 text-amber-500" : ""}`}
              />
            </Button>
          )}

          <Button
            isIconOnly
            size="sm"
            variant={isPlaying ? "primary" : "ghost"}
            aria-label={isPlaying ? t("voicePickerStopBtn") : t("voicePickerPlayBtn")}
            isDisabled={!canPlay}
            isPending={isLoading}
            onPress={() => handlePlayPreview(opt)}
            className={`h-7 w-7 min-w-7 shrink-0 ${
              isPlaying
                ? "text-accent-foreground"
                : isReadyCached
                  ? "text-accent"
                  : "text-muted hover:text-foreground"
            }`}
          >
            {isLoading ? (
              <Spinner color="current" size="sm" />
            ) : isPlaying ? (
              <Pause className="h-3.5 w-3.5" />
            ) : (
              <Play className="h-3.5 w-3.5" />
            )}
          </Button>
        </div>
      </div>
    );
  };

  return (
    <>
      <Popover isOpen={isOpen} onOpenChange={handleOpenChange}>
        {variant === "card" ? (
          <div className={`flex flex-col gap-2 ${className}`}>
            {(label || headerAction || isLoadingVoices) && (
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  {label && <Label>{label}</Label>}
                  {isLoadingVoices && (
                    <span className="inline-flex items-center gap-1 text-[11px] text-muted">
                      <Spinner size="sm" className="h-3 w-3" />
                      {t("loadingModelVoices")}
                    </span>
                  )}
                </div>
                {headerAction}
              </div>
            )}

            <Popover.Trigger
              aria-label={label || t("selectVoice")}
              className="voice-trigger-card flex w-full cursor-pointer items-center gap-2.5 rounded-[var(--radius-field)] px-2.5 py-2 text-left"
            >
              <VoiceAvatar
                name={activeOption.displayName}
                initials={activeOption.initials}
                gender={activeOption.gender}
                kind={activeOption.kind}
                size="sm"
              />

              <div className="min-w-0 flex-1 space-y-0.5">
                <div className="flex items-center gap-1.5">
                  <span className="truncate text-sm font-semibold text-foreground">
                    {activeOption.displayName}
                  </span>
                  {activeOption.favorite && (
                    <Star className="h-3 w-3 shrink-0 fill-amber-400 text-amber-500" />
                  )}
                </div>
                <div className="truncate text-[11px] text-muted">
                  {activeBadges.length > 0
                    ? activeBadges.join(" · ")
                    : activeOption.description ||
                      getKindChipLabel(activeOption) ||
                      t("voiceSourceDefault")}
                </div>
              </div>

              <ChevronDown
                className={`h-4 w-4 shrink-0 text-muted transition-transform duration-150 ${
                  isOpen ? "rotate-180" : ""
                }`}
              />
            </Popover.Trigger>
          </div>
        ) : (
          <Popover.Trigger
            aria-label={label || t("selectVoice")}
            className={`voice-compact-trigger ${
              surface === "primary" ? "voice-compact-trigger--primary" : ""
            } flex h-9 min-w-0 cursor-pointer items-center justify-between gap-2 rounded-[var(--radius-field)] px-2.5 text-left text-sm ${className}`}
          >
            <span className="flex min-w-0 items-center gap-2">
              <VoiceAvatar
                name={activeOption.displayName}
                initials={activeOption.initials}
                gender={activeOption.gender}
                kind={activeOption.kind}
                size="xs"
              />
              <span className="truncate text-sm text-foreground">
                {activeOption.displayName}
              </span>
            </span>
            <ChevronDown
              className={`h-4 w-4 shrink-0 text-muted transition-transform duration-150 ${
                isOpen ? "rotate-180" : ""
              }`}
            />
          </Popover.Trigger>
        )}

        <Popover.Content
          placement="bottom start"
          offset={6}
          className="w-[356px] max-w-[calc(100vw-2rem)] p-0 sm:w-[392px]"
        >
          <Popover.Dialog className="flex max-h-[430px] flex-col p-0 outline-none">
            {showFilterBar && (
              <div className="space-y-2 border-b border-separator p-2.5">
                <div className="relative">
                  <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-muted" />
                  <Input
                    fullWidth
                    variant="secondary"
                    aria-label={t("voicePickerSearchPlaceholder")}
                    placeholder={t("voicePickerSearchPlaceholder")}
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    className="pl-8 pr-7 text-xs"
                  />
                  {search && (
                    <button
                      type="button"
                      aria-label={t("close")}
                      onClick={() => setSearch("")}
                      className="absolute top-1/2 right-2 -translate-y-1/2 text-muted hover:text-foreground"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-1">
                  {(
                    [
                      { id: "all", label: t("voicePickerGenderAll") },
                      { id: "female", label: t("designGenderFemale") },
                      { id: "male", label: t("designGenderMale") },
                    ] as const
                  ).map((item) => (
                    <Button
                      key={item.id}
                      size="sm"
                      variant={genderFilter === item.id ? "primary" : "secondary"}
                      onPress={() => setGenderFilter(item.id)}
                      className="h-7 px-2.5 text-xs"
                    >
                      {item.label}
                    </Button>
                  ))}

                  <Button
                    size="sm"
                    variant={favoritesOnly ? "primary" : "secondary"}
                    onPress={() => setFavoritesOnly((prev) => !prev)}
                    className="ml-auto h-7 px-2.5 text-xs"
                  >
                    <Star
                      className={`h-3 w-3 ${
                        favoritesOnly
                          ? "fill-current"
                          : "fill-amber-400 text-amber-500"
                      }`}
                    />
                    {t("voicePickerFavoritesFilter")}
                  </Button>
                </div>
              </div>
            )}

            <div className="min-h-0 flex-1 overflow-y-auto p-1.5">
              {showDefaultRow && (
                <div className="space-y-0.5">
                  {renderVoiceRow(defaultOption, defaultOptionValue)}
                </div>
              )}

              {filteredPresets.length > 0 && (
                <div
                  className={
                    showDefaultRow
                      ? "mt-1.5 space-y-0.5 border-t border-separator pt-1.5"
                      : "space-y-0.5"
                  }
                >
                  <div className="px-2 py-1 text-[10px] font-semibold tracking-wide text-muted uppercase">
                    {t("modelVoicesSection")}
                  </div>
                  {filteredPresets.map((pv) => renderVoiceRow(pv, pv.value))}
                </div>
              )}

              {filteredSaved.length > 0 && (
                <div
                  className={
                    showDefaultRow || filteredPresets.length > 0
                      ? "mt-1.5 space-y-0.5 border-t border-separator pt-1.5"
                      : "space-y-0.5"
                  }
                >
                  <div className="px-2 py-1 text-[10px] font-semibold tracking-wide text-muted uppercase">
                    {t("savedVoicesSection")}
                  </div>
                  {filteredSaved.map((sv) => renderVoiceRow(sv, sv.value))}
                </div>
              )}

              {!showDefaultRow &&
                filteredPresets.length === 0 &&
                filteredSaved.length === 0 && (
                  <div className="px-3 py-6 text-center text-xs text-muted">
                    {t("voicePickerEmptyFiltered")}
                  </div>
                )}

              {!isLoadingVoices && totalVoiceCount === 0 && (
                <div className="mt-1.5 space-y-2 border-t border-separator px-1.5 pt-2 pb-1">
                  <p className="px-1 text-[11px] leading-relaxed text-muted">
                    {t("voicePickerNoVoicesHint")}
                  </p>
                  <Button
                    size="sm"
                    variant="secondary"
                    fullWidth
                    onPress={() => {
                      handleOpenChange(false);
                      openVoiceCloneCreator();
                    }}
                  >
                    <Mic className="h-3.5 w-3.5 text-accent" />
                    {t("addVoiceBtn")}
                  </Button>
                </div>
              )}
            </div>
          </Popover.Dialog>
        </Popover.Content>
      </Popover>

      <VoicePresetEditModal
        modelId={modelId}
        voice={editingVoice}
        onClose={() => setEditingVoice(null)}
      />
    </>
  );
}
