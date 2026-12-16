import { type ReactNode, useMemo, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Button, Chip, Input, Label, Popover, Spinner } from "@heroui/react";
import { Check, ChevronDown, Pause, Play, Search, X } from "lucide-react";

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

  const totalVoiceCount = unifiedPresets.length + unifiedSaved.length;
  const showFilterBar = totalVoiceCount > 6;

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

  const filteredPresets = unifiedPresets.filter(matchesSearchAndGender);
  const filteredSaved = unifiedSaved.filter(matchesSearchAndGender);

  const showDefaultRow =
    genderFilter === "all" &&
    (!search.trim() || defaultLabel.toLowerCase().includes(search.trim().toLowerCase()));

  const handleOpenChange = (open: boolean) => {
    setIsOpen(open);
    if (!open) {
      setSearch("");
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

  const getKindChipLabel = (opt: UnifiedVoiceOption): string | null => {
    if (opt.kind === "cloned") return t("voiceSourceCloned");
    if (opt.kind === "designed") return t("voiceSourceDesigned");
    if (opt.kind === "preset" && opt.isDefaultPreset) return t("voiceSourceModelDefault");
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
        className={`flex items-center gap-2 rounded-lg px-2 py-1.5 transition-colors ${
          isSelected
            ? "bg-accent/10"
            : "hover:bg-surface-secondary"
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
              {isSelected && (
                <Check className="h-3.5 w-3.5 shrink-0 text-accent" />
              )}
            </div>

            {metaSummary && (
              <p className="truncate text-[11px] text-muted">{metaSummary}</p>
            )}
          </div>
        </button>

        <Button
          isIconOnly
          size="sm"
          variant={isPlaying ? "primary" : "ghost"}
          aria-label={isPlaying ? t("voicePickerStopBtn") : t("voicePickerPlayBtn")}
          isDisabled={!canPlay}
          isPending={isLoading}
          onPress={() => handlePlayPreview(opt)}
          className={`h-7 w-7 min-w-7 shrink-0 ${
            isReadyCached && !isPlaying ? "text-accent" : "text-muted hover:text-foreground"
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
    );
  };

  return (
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

          <div
            data-open={isOpen ? "true" : undefined}
            className="voice-trigger-card flex items-center gap-2 rounded-[var(--radius-field)] px-2.5 py-2"
          >
            <Popover.Trigger
              aria-label={label || t("selectVoice")}
              className="flex min-w-0 flex-1 cursor-pointer items-center gap-2.5 text-left outline-none"
            >
              <VoiceAvatar
                name={activeOption.displayName}
                initials={activeOption.initials}
                gender={activeOption.gender}
                kind={activeOption.kind}
                size="sm"
                isPlaying={isTriggerPlaying}
              />

              <div className="min-w-0 flex-1 space-y-0.5">
                <div className="truncate text-sm font-semibold text-foreground">
                  {activeOption.displayName}
                </div>
                <div className="truncate text-[11px] text-muted">
                  {activeBadges.length > 0
                    ? activeBadges.join(" · ")
                    : activeOption.description || getKindChipLabel(activeOption) || t("voiceSourceDefault")}
                </div>
              </div>

              <ChevronDown
                className={`h-4 w-4 shrink-0 text-muted transition-transform duration-150 ${
                  isOpen ? "rotate-180" : ""
                }`}
              />
            </Popover.Trigger>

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
              className="h-8 w-8 shrink-0"
            >
              {isTriggerLoading ? (
                <Spinner color="current" size="sm" />
              ) : isTriggerPlaying ? (
                <Pause className="h-3.5 w-3.5" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
            </Button>
          </div>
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
        className="w-[340px] max-w-[calc(100vw-2rem)] p-0 sm:w-[372px]"
      >
        <Popover.Dialog className="flex max-h-[420px] flex-col p-0 outline-none">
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

              <div className="flex items-center gap-1">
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
                  showDefaultRow ? "mt-1.5 space-y-0.5 border-t border-separator pt-1.5" : "space-y-0.5"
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
          </div>
        </Popover.Dialog>
      </Popover.Content>
    </Popover>
  );
}
