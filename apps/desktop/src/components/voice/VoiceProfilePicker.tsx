import { type ReactNode, useMemo, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Button, Chip, Input, Label, Modal, Spinner } from "@heroui/react";
import { Check, ChevronDown, Pause, Play, Search, Volume2, X } from "lucide-react";

import { useT } from "../../app/i18n";
import type { ModelPresetVoice, VoiceProfile } from "../../lib/api";
import { buildVoicePreviewKey, useVoicePreviewStore } from "./useVoicePreviewPlayer";
import { VoiceAvatar } from "./VoiceAvatar";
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

type SourceFilter = "all" | "preset" | "saved";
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
  inheritedVoiceValue,
  modelId,
  presetVoices,
  savedVoices,
  isLoadingVoices = false,
}: VoiceProfilePickerProps) {
  const { t } = useT();
  const queryClient = useQueryClient();
  const [isOpen, setIsOpen] = useState(false);
  const [search, setSearch] = useState("");
  const [sourceFilter, setSourceFilter] = useState<SourceFilter>("all");
  const [genderFilter, setGenderFilter] = useState<GenderFilter>("all");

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

  const defaultLabel = defaultOptionLabel || t("defaultVoiceOption");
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

  const activeOption: UnifiedVoiceOption = useMemo(() => {
    if (!value || value === defaultOptionValue) {
      if (inheritedVoiceValue) {
        const inherited = findByValue.get(inheritedVoiceValue);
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
    return findByValue.get(value) ?? { ...defaultOption, value: defaultOptionValue };
  }, [defaultLabel, defaultOption, defaultOptionValue, findByValue, inheritedVoiceValue, value]);

  const defaultPreviewTarget: UnifiedVoiceOption = useMemo(() => {
    if (inheritedVoiceValue) {
      const inherited = findByValue.get(inheritedVoiceValue);
      if (inherited) return inherited;
    }
    const modelDefault =
      unifiedPresets.find((pv) => pv.isDefaultPreset) ?? unifiedPresets[0];
    if (modelDefault) return modelDefault;
    return defaultOption;
  }, [defaultOption, findByValue, inheritedVoiceValue, unifiedPresets]);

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

  const matchesSearchAndGender = (opt: UnifiedVoiceOption): boolean => {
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

  const filteredPresets = useMemo(() => {
    if (sourceFilter === "saved") return [];
    return unifiedPresets.filter(matchesSearchAndGender);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [genderFilter, search, sourceFilter, unifiedPresets]);

  const filteredSaved = useMemo(() => {
    if (sourceFilter === "preset") return [];
    return unifiedSaved.filter(matchesSearchAndGender);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [genderFilter, search, sourceFilter, unifiedSaved]);

  const showDefaultRow =
    sourceFilter === "all" &&
    genderFilter === "all" &&
    (!search.trim() || defaultLabel.toLowerCase().includes(search.trim().toLowerCase()));

  const handleOpenModal = () => {
    setIsOpen(true);
  };

  const handleOpenChange = (open: boolean) => {
    setIsOpen(open);
    if (!open) {
      setSearch("");
      setSourceFilter("all");
      setGenderFilter("all");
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

  const triggerPlayTarget =
    activeOption.kind === "default" ? defaultPreviewTarget : activeOption;
  const triggerPlayKey = buildVoicePreviewKey(modelId, triggerPlayTarget);
  const isTriggerPlaying = playingKey === triggerPlayKey;
  const isTriggerLoading = loadingKey === triggerPlayKey;
  const canPlayTrigger =
    triggerPlayTarget.kind === "cloned" || triggerPlayTarget.kind === "designed"
      ? Boolean(triggerPlayTarget.previewUrl)
      : Boolean(modelId);

  const activeBadges = resolveOptionBadges(activeOption).slice(0, 4);

  const getKindChipLabel = (opt: UnifiedVoiceOption) => {
    if (opt.kind === "cloned") return t("voiceSourceCloned");
    if (opt.kind === "designed") return t("voiceSourceDesigned");
    if (opt.kind === "preset") {
      return opt.isDefaultPreset ? t("voiceSourceModelDefault") : t("voiceSourceModel");
    }
    return t("voiceSourceDefault");
  };

  const renderVoiceCard = (opt: UnifiedVoiceOption, targetValue: string) => {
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

    return (
      <div
        key={`${opt.kind}:${opt.value}`}
        role="button"
        tabIndex={0}
        onClick={() => handleSelectOption(targetValue)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            handleSelectOption(targetValue);
          }
        }}
        className={`group flex cursor-pointer items-start gap-3 rounded-xl border p-3 text-left transition-all ${
          isSelected
            ? "border-accent bg-accent/5 ring-1 ring-accent/30"
            : "border-separator bg-surface hover:border-accent/45 hover:bg-surface-secondary/50"
        }`}
      >
        <VoiceAvatar
          name={opt.displayName}
          initials={opt.initials}
          gender={opt.gender}
          kind={opt.kind}
          size="md"
          isPlaying={isPlaying}
        />

        <div className="min-w-0 flex-1 space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex min-w-0 items-center gap-1.5">
              <span className="truncate text-sm font-semibold text-foreground">
                {opt.displayName}
              </span>
              {isSelected && (
                <Check className="h-3.5 w-3.5 shrink-0 text-accent" />
              )}
            </div>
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
              {getKindChipLabel(opt)}
            </Chip>
          </div>

          {badges.length > 0 && (
            <div className="flex flex-wrap items-center gap-1">
              {badges.map((badge) => (
                <span
                  key={badge}
                  className="inline-flex items-center rounded-md bg-surface-secondary px-1.5 py-0.5 text-[10px] font-medium text-muted"
                >
                  {badge}
                </span>
              ))}
            </div>
          )}

          {opt.description && (
            <p className="line-clamp-1 text-[11px] text-muted">{opt.description}</p>
          )}
        </div>

        <Button
          isIconOnly
          size="sm"
          variant={isPlaying ? "primary" : "secondary"}
          aria-label={isPlaying ? t("voicePickerStopBtn") : t("voicePickerPlayBtn")}
          isDisabled={!canPlay}
          isPending={isLoading}
          onPress={() => handlePlayPreview(opt)}
          onClick={(e) => e.stopPropagation()}
          className={`shrink-0 ${isReadyCached && !isPlaying ? "text-accent" : ""}`}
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
    );
  };

  return (
    <>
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

          <div
            role="button"
            tabIndex={0}
            aria-label={label || t("selectVoice")}
            onClick={handleOpenModal}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                handleOpenModal();
              }
            }}
            className="voice-trigger-card flex cursor-pointer items-center gap-3 rounded-[var(--radius-field)] px-3 py-2.5 text-left"
          >
            <VoiceAvatar
              name={activeOption.displayName}
              initials={activeOption.initials}
              gender={activeOption.gender}
              kind={activeOption.kind}
              size="md"
              isPlaying={isTriggerPlaying}
            />

            <div className="min-w-0 flex-1 space-y-1">
              <div className="flex items-center gap-1.5">
                <span className="truncate text-sm font-semibold text-foreground">
                  {activeOption.displayName}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-1">
                {activeBadges.length > 0 ? (
                  activeBadges.map((badge) => (
                    <span
                      key={badge}
                      className="inline-flex items-center rounded-md bg-surface-secondary px-1.5 py-0.5 text-[10px] font-medium text-muted"
                    >
                      {badge}
                    </span>
                  ))
                ) : (
                  <span className="truncate text-[11px] text-muted">
                    {activeOption.description || getKindChipLabel(activeOption)}
                  </span>
                )}
              </div>
            </div>

            <div className="flex shrink-0 items-center gap-1.5">
              <Button
                isIconOnly
                size="sm"
                variant={isTriggerPlaying ? "primary" : "secondary"}
                aria-label={
                  isTriggerPlaying ? t("voicePickerStopBtn") : t("voicePickerPlayBtn")
                }
                isDisabled={!canPlayTrigger}
                isPending={isTriggerLoading}
                onPress={() => handlePlayPreview(activeOption)}
                onClick={(e) => e.stopPropagation()}
                className="h-8 w-8"
              >
                {isTriggerLoading ? (
                  <Spinner color="current" size="sm" />
                ) : isTriggerPlaying ? (
                  <Pause className="h-3.5 w-3.5" />
                ) : (
                  <Play className="h-3.5 w-3.5" />
                )}
              </Button>
              <ChevronDown className="h-4 w-4 text-muted" />
            </div>
          </div>
        </div>
      ) : (
        <button
          type="button"
          aria-label={label || t("selectVoice")}
          onClick={handleOpenModal}
          className={`voice-compact-trigger ${
            surface === "primary" ? "voice-compact-trigger--primary" : ""
          } flex h-9 min-w-0 items-center justify-between gap-2 rounded-[var(--radius-field)] px-2.5 text-left text-sm ${className}`}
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
          <ChevronDown className="h-4 w-4 shrink-0 text-muted" />
        </button>
      )}

      <Modal.Backdrop variant="blur" isOpen={isOpen} onOpenChange={handleOpenChange}>
        <Modal.Container placement="center" size="lg">
          <Modal.Dialog className="sm:max-w-2xl">
            <Modal.CloseTrigger />

            <Modal.Header className="pr-8">
              <Modal.Heading>{t("voicePickerModalTitle")}</Modal.Heading>
              <p className="mt-0.5 text-xs text-muted">{t("voicePickerModalSubtitle")}</p>
            </Modal.Header>

            <Modal.Body className="space-y-4">
              {/* Search & Filter Controls */}
              <div className="space-y-2.5">
                <div className="relative">
                  <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-muted" />
                  <Input
                    fullWidth
                    variant="secondary"
                    aria-label={t("voicePickerSearchPlaceholder")}
                    placeholder={t("voicePickerSearchPlaceholder")}
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    className="pl-9 pr-8"
                  />
                  {search && (
                    <button
                      type="button"
                      aria-label={t("close")}
                      onClick={() => setSearch("")}
                      className="absolute top-1/2 right-2.5 -translate-y-1/2 text-muted hover:text-foreground"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    {(
                      [
                        {
                          id: "all",
                          label: t("voicePickerSourceAll"),
                        },
                        {
                          id: "preset",
                          label: `${t("modelVoicesSection")} (${unifiedPresets.length})`,
                        },
                        {
                          id: "saved",
                          label: `${t("savedVoicesSection")} (${unifiedSaved.length})`,
                        },
                      ] as const
                    ).map((item) => (
                      <Button
                        key={item.id}
                        size="sm"
                        variant={sourceFilter === item.id ? "primary" : "secondary"}
                        onPress={() => setSourceFilter(item.id)}
                      >
                        {item.label}
                      </Button>
                    ))}
                  </div>

                  <div className="flex items-center gap-1.5">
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
                      >
                        {item.label}
                      </Button>
                    ))}
                  </div>
                </div>
              </div>

              {/* Scrollable Voice Catalog */}
              <div className="max-h-[54vh] space-y-4 overflow-y-auto pr-1">
                {showDefaultRow && (
                  <div className="space-y-2">
                    {renderVoiceCard(defaultOption, defaultOptionValue)}
                  </div>
                )}

                {filteredPresets.length > 0 && (
                  <div className="space-y-2">
                    <div className="text-[11px] font-semibold tracking-wide text-muted uppercase">
                      {t("modelVoicesSection")} ({filteredPresets.length})
                    </div>
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                      {filteredPresets.map((pv) => renderVoiceCard(pv, pv.value))}
                    </div>
                  </div>
                )}

                {filteredSaved.length > 0 && (
                  <div className="space-y-2">
                    <div className="text-[11px] font-semibold tracking-wide text-muted uppercase">
                      {t("savedVoicesSection")} ({filteredSaved.length})
                    </div>
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                      {filteredSaved.map((sv) => renderVoiceCard(sv, sv.value))}
                    </div>
                  </div>
                )}

                {!showDefaultRow &&
                  filteredPresets.length === 0 &&
                  filteredSaved.length === 0 && (
                    <div className="rounded-xl border border-dashed border-separator py-10 text-center text-xs text-muted">
                      {t("voicePickerEmptyFiltered")}
                    </div>
                  )}
              </div>
            </Modal.Body>

            <Modal.Footer className="items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 text-[11px] text-muted">
                <Volume2 className="h-3.5 w-3.5 shrink-0" />
                {t("voicePickerPreviewHint")}
              </span>
              <Button slot="close" size="sm" variant="secondary">
                {t("close")}
              </Button>
            </Modal.Footer>
          </Modal.Dialog>
        </Modal.Container>
      </Modal.Backdrop>
    </>
  );
}
