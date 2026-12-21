import { Button, Label, Slider } from "@heroui/react";

import { type DictKey, useT } from "../../app/i18n";

export interface VoiceToneValues {
  pitchSemitones: number;
  warmthDb: number;
  brightnessDb: number;
}

export const NEUTRAL_VOICE_TONE: VoiceToneValues = {
  pitchSemitones: 0,
  warmthDb: 0,
  brightnessDb: 0,
};

export const VOICE_TONE_PRESETS: ReadonlyArray<{
  id: string;
  labelKey: DictKey;
  values: VoiceToneValues;
}> = [
  {
    id: "original",
    labelKey: "voiceTonePresetOriginal",
    values: { pitchSemitones: 0, warmthDb: 0, brightnessDb: 0 },
  },
  {
    id: "subtle",
    labelKey: "voiceTonePresetSubtle",
    values: { pitchSemitones: -1.2, warmthDb: 1.5, brightnessDb: 0.5 },
  },
  {
    id: "warm",
    labelKey: "voiceTonePresetWarm",
    values: { pitchSemitones: -2.0, warmthDb: 3.5, brightnessDb: -1.0 },
  },
  {
    id: "bright",
    labelKey: "voiceTonePresetBright",
    values: { pitchSemitones: 1.5, warmthDb: -1.0, brightnessDb: 3.0 },
  },
];

export function isVoiceToneNeutral(tone: VoiceToneValues): boolean {
  return (
    Math.abs(tone.pitchSemitones) < 0.05 &&
    Math.abs(tone.warmthDb) < 0.1 &&
    Math.abs(tone.brightnessDb) < 0.1
  );
}

export function isSameVoiceTone(a: VoiceToneValues, b: VoiceToneValues): boolean {
  return (
    Math.abs(a.pitchSemitones - b.pitchSemitones) < 0.05 &&
    Math.abs(a.warmthDb - b.warmthDb) < 0.1 &&
    Math.abs(a.brightnessDb - b.brightnessDb) < 0.1
  );
}

export function formatVoiceToneBadge(tone: VoiceToneValues): string | null {
  if (isVoiceToneNeutral(tone)) return null;
  if (Math.abs(tone.pitchSemitones) >= 0.05) {
    const sign = tone.pitchSemitones > 0 ? "+" : "";
    return `${sign}${tone.pitchSemitones.toFixed(1)}st`;
  }
  return null;
}

function formatSigned(val: number, decimals: number, unit: string): string {
  const fixed = Math.abs(val) < 0.05 ? (0).toFixed(decimals) : val.toFixed(decimals);
  const sign = val >= 0.05 ? "+" : "";
  return `${sign}${fixed} ${unit}`;
}

interface VoiceToneControlsProps {
  value: VoiceToneValues;
  onChange: (next: VoiceToneValues) => void;
  disabled?: boolean;
  compact?: boolean;
}

export function VoiceToneControls({
  value,
  onChange,
  disabled = false,
  compact = false,
}: VoiceToneControlsProps) {
  const { t } = useT();

  return (
    <div
      className={
        compact
          ? "space-y-2.5 rounded-lg border border-separator bg-surface-secondary/30 p-2.5"
          : "space-y-3 rounded-xl border border-separator bg-surface-secondary/30 p-3.5"
      }
    >
      <div className="space-y-0.5">
        <div className="text-xs font-semibold text-foreground">{t("voiceToneSectionTitle")}</div>
        {!compact && <p className="text-[11px] leading-relaxed text-muted">{t("voiceToneSectionHint")}</p>}
      </div>

      <div className="flex flex-wrap gap-1.5">
        {VOICE_TONE_PRESETS.map((preset) => {
          const active = isSameVoiceTone(value, preset.values);
          return (
            <Button
              key={preset.id}
              type="button"
              size="sm"
              variant={active ? "primary" : "secondary"}
              isDisabled={disabled}
              className="h-6 rounded-full px-2.5 text-[11px]"
              onPress={() => onChange(preset.values)}
            >
              {t(preset.labelKey)}
            </Button>
          );
        })}
      </div>

      <div className={compact ? "space-y-2" : "space-y-2.5"}>
        <Slider
          className="voice-tone-slider"
          minValue={-4}
          maxValue={4}
          step={0.1}
          value={value.pitchSemitones}
          isDisabled={disabled}
          onChange={(val) =>
            onChange({
              ...value,
              pitchSemitones: Array.isArray(val) ? val[0] : val,
            })
          }
        >
          <div className="flex items-center justify-between gap-2 text-[11px]">
            <Label className="text-[11px] font-medium text-foreground">
              {t("voiceTonePitchLabel")}
            </Label>
            <Slider.Output className="font-mono text-[11px] tabular-nums text-muted">
              {formatSigned(value.pitchSemitones, 1, "st")}
            </Slider.Output>
          </div>
          <Slider.Track>
            <Slider.Fill />
            <Slider.Thumb />
          </Slider.Track>
        </Slider>

        <Slider
          className="voice-tone-slider"
          minValue={-6}
          maxValue={6}
          step={0.5}
          value={value.warmthDb}
          isDisabled={disabled}
          onChange={(val) =>
            onChange({
              ...value,
              warmthDb: Array.isArray(val) ? val[0] : val,
            })
          }
        >
          <div className="flex items-center justify-between gap-2 text-[11px]">
            <Label className="text-[11px] font-medium text-foreground">
              {t("voiceToneWarmthLabel")}
            </Label>
            <Slider.Output className="font-mono text-[11px] tabular-nums text-muted">
              {formatSigned(value.warmthDb, 1, "dB")}
            </Slider.Output>
          </div>
          <Slider.Track>
            <Slider.Fill />
            <Slider.Thumb />
          </Slider.Track>
        </Slider>

        <Slider
          className="voice-tone-slider"
          minValue={-6}
          maxValue={6}
          step={0.5}
          value={value.brightnessDb}
          isDisabled={disabled}
          onChange={(val) =>
            onChange({
              ...value,
              brightnessDb: Array.isArray(val) ? val[0] : val,
            })
          }
        >
          <div className="flex items-center justify-between gap-2 text-[11px]">
            <Label className="text-[11px] font-medium text-foreground">
              {t("voiceToneBrightnessLabel")}
            </Label>
            <Slider.Output className="font-mono text-[11px] tabular-nums text-muted">
              {formatSigned(value.brightnessDb, 1, "dB")}
            </Slider.Output>
          </div>
          <Slider.Track>
            <Slider.Fill />
            <Slider.Thumb />
          </Slider.Track>
        </Slider>
      </div>
    </div>
  );
}
