import { useEffect, useRef, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Button,
  Card,
  Chip,
  Input,
  Label,
  ListBox,
  Select,
  Slider,
  Spinner,
  Switch,
  TextArea,
  toast,
} from "@heroui/react";
import { AudioLines, Check, Save, Sparkles, Trash2 } from "lucide-react";

import { useT } from "../../app/i18n";
import { useNavStore } from "../../app/nav";
import { AudioPlayerBar } from "../../components/AudioPlayerBar";
import { LanguagePicker } from "../../components/LanguagePicker";
import {
  type DriverSummary,
  type InstalledModel,
  previewVoiceDesign,
  saveDesignedVoice,
  useEngineUrlStore,
  type VoiceProfile,
} from "../../lib/api";
import {
  AGE_OPTIONS,
  type AgeAttr,
  buildVoiceAttributeTags,
  GENDER_OPTIONS,
  type GenderAttr,
  STYLE_OPTIONS,
  type StyleAttr,
  TIMBRE_OPTIONS,
  type TimbreAttr,
} from "./voiceAttributes";

interface VoiceDesignPanelProps {
  models: InstalledModel[];
  drivers: DriverSummary[];
  onSaved: (voice: VoiceProfile) => void;
}

interface DesignPreset {
  id: string;
  labelKey:
    | "designPresetNarrator"
    | "designPresetAnchor"
    | "designPresetCreator"
    | "designPresetGentle"
    | "designPresetDoc";
  gender: GenderAttr;
  age: AgeAttr;
  timbre: TimbreAttr;
  style: StyleAttr;
  prompt: string;
}

interface DesignTake {
  id: number;
  previewId: string;
  audioUrl: string;
  durationSec: number;
  modelName: string;
  prompt: string;
  previewText: string;
  language: string;
  gender: GenderAttr;
  age: AgeAttr;
  timbre: TimbreAttr;
  style: StyleAttr;
}

const DESIGN_PRESETS: readonly DesignPreset[] = [
  {
    id: "narrator",
    labelKey: "designPresetNarrator",
    gender: "male",
    age: "adult",
    timbre: "warm",
    style: "story",
    prompt: "Warm, rich male voice in his 30s, calm storytelling cadence, clear articulation",
  },
  {
    id: "anchor",
    labelKey: "designPresetAnchor",
    gender: "female",
    age: "adult",
    timbre: "clear",
    style: "news",
    prompt: "Crisp, confident female voice in her 30s, steady broadcast news pacing, clear diction",
  },
  {
    id: "creator",
    labelKey: "designPresetCreator",
    gender: "male",
    age: "young",
    timbre: "bright",
    style: "promo",
    prompt: "Bright, energetic young male voice in his 20s, expressive conversational delivery",
  },
  {
    id: "gentle",
    labelKey: "designPresetGentle",
    gender: "female",
    age: "young",
    timbre: "soft",
    style: "conversational",
    prompt: "Soft, soothing young female voice in her 20s, gentle friendly conversational tone",
  },
  {
    id: "doc",
    labelKey: "designPresetDoc",
    gender: "male",
    age: "mature",
    timbre: "deep",
    style: "documentary",
    prompt: "Deep, authoritative mature male voice in his 40s, composed documentary narration",
  },
];

const AGE_PHRASES: Record<AgeAttr, { male: string; female: string }> = {
  child: {
    male: "young boy voice (around 8–10 years old)",
    female: "young girl voice (around 8–10 years old)",
  },
  teen: {
    male: "teenage boy voice (around 15–17 years old)",
    female: "teenage girl voice (around 15–17 years old)",
  },
  young: {
    male: "young adult male voice in his 20s",
    female: "young adult female voice in her 20s",
  },
  adult: {
    male: "adult male voice in his 30s",
    female: "adult female voice in her 30s",
  },
  mature: {
    male: "middle-aged male voice in his late 40s",
    female: "middle-aged female voice in her late 40s",
  },
  senior: {
    male: "older senior male voice in his 60s",
    female: "older senior female voice in her 60s",
  },
};

const TIMBRE_PHRASES: Record<TimbreAttr, string> = {
  warm: "Warm, resonant",
  clear: "Crisp, clear",
  deep: "Deep, rich",
  bright: "Bright, expressive",
  soft: "Soft, soothing",
};

const STYLE_PHRASES: Record<StyleAttr, string> = {
  story: "calm storytelling cadence",
  conversational: "natural conversational tone",
  news: "steady broadcast pacing",
  promo: "energetic engaging delivery",
  documentary: "composed documentary narration",
  podcast: "engaging podcast host and reviewer delivery",
  educational: "clear, patient instructional pacing",
  dramatic: "dramatic, cinematic trailer intensity",
  playful: "playful, animated, expressive character energy",
  calm: "gentle, slow, soothing ASMR relaxation tone",
};

function composeDesignPrompt(
  gender: GenderAttr,
  age: AgeAttr,
  timbre: TimbreAttr,
  style: StyleAttr,
): string {
  return `${TIMBRE_PHRASES[timbre]} ${AGE_PHRASES[age][gender]}, ${STYLE_PHRASES[style]}, clean articulation`;
}

export function isVoiceDesignModel(model: InstalledModel, driver?: DriverSummary): boolean {
  if (model.task_type !== "tts") return false;
  if (model.driver_id === "cosyvoice") return false;
  if (model.driver_id === "mlx-audio") {
    return /voicedesign|omnivoice|voxcpm/i.test(model.hf_repo_id);
  }
  return Boolean(
    driver?.capabilities?.voice_design ||
      model.driver_id === "qwen3-tts" ||
      model.driver_id === "omnivoice" ||
      model.driver_id === "voxcpm",
  );
}

function shortRepoName(repoId: string): string {
  const parts = repoId.split("/");
  return parts[parts.length - 1] || repoId;
}

export function VoiceDesignPanel({ models, drivers, onSaved }: VoiceDesignPanelProps) {
  const { locale, t } = useT();
  const setActiveTab = useNavStore((s) => s.setActiveTab);
  const queryClient = useQueryClient();
  const baseUrl = useEngineUrlStore((s) => s.baseUrl);

  const designModels = models.filter((m) =>
    isVoiceDesignModel(
      m,
      drivers.find((d) => d.id === m.driver_id),
    ),
  );

  const [selectedModelId, setSelectedModelId] = useState("");
  const activeModel =
    designModels.find((m) => m.id === selectedModelId) ??
    designModels.find((m) => m.loaded) ??
    designModels[0] ??
    null;
  const activeModelId = activeModel?.id ?? "";

  const [gender, setGender] = useState<GenderAttr>("male");
  const [age, setAge] = useState<AgeAttr>("adult");
  const [timbre, setTimbre] = useState<TimbreAttr>("warm");
  const [style, setStyle] = useState<StyleAttr>("story");
  const [designPrompt, setDesignPrompt] = useState(DESIGN_PRESETS[0].prompt);
  const [language, setLanguage] = useState<string>(() => locale);
  const [previewText, setPreviewText] = useState<string>(() => t("designSampleTextDefault"));
  const customPreviewTextRef = useRef(false);
  const [speed, setSpeed] = useState(1.0);

  const [takes, setTakes] = useState<DesignTake[]>([]);
  const [takeCounter, setTakeCounter] = useState(0);
  const [selectedTakeId, setSelectedTakeId] = useState<number | null>(null);
  const [latestGeneratedTakeId, setLatestGeneratedTakeId] = useState<number | null>(null);

  const [voiceName, setVoiceName] = useState("");
  const [voiceDesc, setVoiceDesc] = useState("");
  const [cleanAudio, setCleanAudio] = useState(true);

  useEffect(() => {
    if (!customPreviewTextRef.current) {
      setPreviewText(t("designSampleTextDefault"));
    }
  }, [locale, t]);

  const applyAttributes = (
    nextGender: GenderAttr,
    nextAge: AgeAttr,
    nextTimbre: TimbreAttr,
    nextStyle: StyleAttr,
  ) => {
    setGender(nextGender);
    setAge(nextAge);
    setTimbre(nextTimbre);
    setStyle(nextStyle);
    setDesignPrompt(composeDesignPrompt(nextGender, nextAge, nextTimbre, nextStyle));
  };

  const applyPreset = (preset: DesignPreset) => {
    setGender(preset.gender);
    setAge(preset.age);
    setTimbre(preset.timbre);
    setStyle(preset.style);
    setDesignPrompt(preset.prompt);
  };

  const generateTakeMut = useMutation({
    mutationFn: () =>
      previewVoiceDesign({
        model_id: activeModelId,
        design_prompt: designPrompt.trim(),
        preview_text: previewText.trim(),
        language,
        speed,
      }),
    onSuccess: (res) => {
      const nextNum = takeCounter + 1;
      const newTake: DesignTake = {
        id: nextNum,
        previewId: res.preview_id,
        audioUrl: res.audio_url,
        durationSec: res.duration_sec,
        modelName: activeModel ? shortRepoName(activeModel.hf_repo_id) : res.model_id,
        prompt: res.design_prompt,
        previewText: res.preview_text,
        language,
        gender,
        age,
        timbre,
        style,
      };
      setTakeCounter(nextNum);
      setTakes((prev) => [newTake, ...prev]);
      setSelectedTakeId(nextNum);
      setLatestGeneratedTakeId(nextNum);
    },
    onError: (err) => {
      toast.danger(t("toastErrorTitle"), {
        description: (err as Error).message,
        timeout: 6000,
      });
    },
  });

  const selectedTake = takes.find((item) => item.id === selectedTakeId) ?? takes[0] ?? null;

  const saveVoiceMut = useMutation({
    mutationFn: () => {
      if (!selectedTake) {
        throw new Error(t("designTakesEmpty"));
      }
      return saveDesignedVoice({
        name: voiceName.trim(),
        preview_id: selectedTake.previewId,
        design_prompt: selectedTake.prompt,
        preview_text: selectedTake.previewText,
        language: selectedTake.language,
        description: voiceDesc.trim(),
        clean_audio: cleanAudio,
        tags: buildVoiceAttributeTags({
          gender: selectedTake.gender,
          age: selectedTake.age,
          timbre: selectedTake.timbre,
          style: selectedTake.style,
        }),
      });
    },
    onSuccess: (saved) => {
      queryClient.invalidateQueries({ queryKey: ["voices"] });
      toast.success(t("toastDesignSaved"), { description: saved.name });
      setTakes([]);
      setSelectedTakeId(null);
      setLatestGeneratedTakeId(null);
      setVoiceName("");
      setVoiceDesc("");
      onSaved(saved);
    },
    onError: (err) => {
      toast.danger(t("toastErrorTitle"), {
        description: (err as Error).message,
        timeout: 6000,
      });
    },
  });

  return (
    <div className="space-y-5">
      {designModels.length === 0 && (
        <Alert status="warning">
          <Alert.Indicator />
          <Alert.Content>
            <Alert.Title>{t("designNoModelTitle")}</Alert.Title>
            <Alert.Description>{t("designNoModelBody")}</Alert.Description>
          </Alert.Content>
          <Button size="sm" variant="primary" onPress={() => setActiveTab("models")}>
            {t("goToModelsBtn")}
          </Button>
        </Alert>
      )}

      <div className="grid gap-5 lg:grid-cols-12">
        {/* Left Column: Prompt Designer & Audition Controls */}
        <Card className="lg:col-span-7">
          <Card.Content className="space-y-5">
            {/* Voice Design Model + Language */}
            <div className="grid gap-4 sm:grid-cols-2">
              <Select
                fullWidth
                variant="secondary"
                placeholder={t("noTtsModels")}
                isDisabled={designModels.length === 0}
                value={activeModelId || null}
                onChange={(val) => {
                  if (val) setSelectedModelId(String(val));
                }}
              >
                <Label>{t("designModelLabel")}</Label>
                <Select.Trigger>
                  <Select.Value />
                  <Select.Indicator />
                </Select.Trigger>
                <Select.Popover>
                  <ListBox>
                    {designModels.map((m) => (
                      <ListBox.Item
                        key={m.id}
                        id={m.id}
                        textValue={shortRepoName(m.hf_repo_id)}
                      >
                        {shortRepoName(m.hf_repo_id)}
                        <ListBox.ItemIndicator />
                      </ListBox.Item>
                    ))}
                  </ListBox>
                </Select.Popover>
              </Select>

              <LanguagePicker
                label={t("voiceLangLabel")}
                value={language}
                onChange={setLanguage}
              />
            </div>

            {/* Quick Presets */}
            <div className="space-y-2">
              <Label>{t("designPresetsLabel")}</Label>
              <div className="flex flex-wrap gap-1.5">
                {DESIGN_PRESETS.map((preset) => (
                  <Button
                    key={preset.id}
                    size="sm"
                    variant="secondary"
                    onPress={() => applyPreset(preset)}
                    className="h-7 px-2.5 text-xs"
                  >
                    {t(preset.labelKey)}
                  </Button>
                ))}
              </div>
            </div>

            {/* Guided Attributes */}
            <div className="space-y-2.5">
              <Label>{t("designAttributesLabel")}</Label>
              <div className="grid gap-3 sm:grid-cols-2">
                <Select
                  fullWidth
                  variant="secondary"
                  aria-label={t("designGenderLabel")}
                  value={gender}
                  onChange={(val) => {
                    if (val) applyAttributes(String(val) as GenderAttr, age, timbre, style);
                  }}
                >
                  <Label>{t("designGenderLabel")}</Label>
                  <Select.Trigger>
                    <Select.Value />
                    <Select.Indicator />
                  </Select.Trigger>
                  <Select.Popover>
                    <ListBox>
                      {GENDER_OPTIONS.map((opt) => (
                        <ListBox.Item key={opt.value} id={opt.value} textValue={t(opt.labelKey)}>
                          {t(opt.labelKey)}
                          <ListBox.ItemIndicator />
                        </ListBox.Item>
                      ))}
                    </ListBox>
                  </Select.Popover>
                </Select>

                <Select
                  fullWidth
                  variant="secondary"
                  aria-label={t("designAgeLabel")}
                  value={age}
                  onChange={(val) => {
                    if (val) applyAttributes(gender, String(val) as AgeAttr, timbre, style);
                  }}
                >
                  <Label>{t("designAgeLabel")}</Label>
                  <Select.Trigger>
                    <Select.Value />
                    <Select.Indicator />
                  </Select.Trigger>
                  <Select.Popover>
                    <ListBox>
                      {AGE_OPTIONS.map((opt) => (
                        <ListBox.Item key={opt.value} id={opt.value} textValue={t(opt.labelKey)}>
                          {t(opt.labelKey)}
                          <ListBox.ItemIndicator />
                        </ListBox.Item>
                      ))}
                    </ListBox>
                  </Select.Popover>
                </Select>

                <Select
                  fullWidth
                  variant="secondary"
                  aria-label={t("designTimbreLabel")}
                  value={timbre}
                  onChange={(val) => {
                    if (val) applyAttributes(gender, age, String(val) as TimbreAttr, style);
                  }}
                >
                  <Label>{t("designTimbreLabel")}</Label>
                  <Select.Trigger>
                    <Select.Value />
                    <Select.Indicator />
                  </Select.Trigger>
                  <Select.Popover>
                    <ListBox>
                      {TIMBRE_OPTIONS.map((opt) => (
                        <ListBox.Item key={opt.value} id={opt.value} textValue={t(opt.labelKey)}>
                          {t(opt.labelKey)}
                          <ListBox.ItemIndicator />
                        </ListBox.Item>
                      ))}
                    </ListBox>
                  </Select.Popover>
                </Select>

                <Select
                  fullWidth
                  variant="secondary"
                  aria-label={t("designStyleLabel")}
                  value={style}
                  onChange={(val) => {
                    if (val) applyAttributes(gender, age, timbre, String(val) as StyleAttr);
                  }}
                >
                  <Label>{t("designStyleLabel")}</Label>
                  <Select.Trigger>
                    <Select.Value />
                    <Select.Indicator />
                  </Select.Trigger>
                  <Select.Popover>
                    <ListBox>
                      {STYLE_OPTIONS.map((opt) => (
                        <ListBox.Item key={opt.value} id={opt.value} textValue={t(opt.labelKey)}>
                          {t(opt.labelKey)}
                          <ListBox.ItemIndicator />
                        </ListBox.Item>
                      ))}
                    </ListBox>
                  </Select.Popover>
                </Select>
              </div>
            </div>

            {/* Editable Prompt */}
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="design-prompt-input">{t("designPromptLabel")}</Label>
              <TextArea
                id="design-prompt-input"
                rows={3}
                fullWidth
                variant="secondary"
                value={designPrompt}
                onChange={(e) => setDesignPrompt(e.target.value)}
                placeholder={t("designPromptPlaceholder")}
              />
              <p className="text-xs text-muted">{t("designPromptHint")}</p>
            </div>

            {/* Audition Text + Speed */}
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="design-preview-text">{t("designSampleTextLabel")}</Label>
              <TextArea
                id="design-preview-text"
                rows={3}
                fullWidth
                variant="secondary"
                value={previewText}
                onChange={(e) => {
                  const next = e.target.value;
                  customPreviewTextRef.current = Boolean(next.trim());
                  setPreviewText(next);
                }}
              />
            </div>

            <div className="flex flex-wrap items-end justify-between gap-4 border-t border-separator pt-4">
              <div className="w-48">
                <Slider
                  className="slider-compact w-full"
                  minValue={0.75}
                  maxValue={1.35}
                  step={0.05}
                  value={speed}
                  onChange={(val) => setSpeed(Array.isArray(val) ? val[0] : val)}
                >
                  <Label>{t("speedLabel")}</Label>
                  <Slider.Output className="font-mono text-xs font-medium tabular-nums text-accent">
                    {() => `${speed.toFixed(2)}x`}
                  </Slider.Output>
                  <Slider.Track>
                    <Slider.Fill />
                    <Slider.Thumb />
                  </Slider.Track>
                </Slider>
              </div>

              <Button
                variant="primary"
                isDisabled={!activeModelId || designPrompt.trim().length < 3 || !previewText.trim()}
                isPending={generateTakeMut.isPending}
                onPress={() => generateTakeMut.mutate()}
              >
                {({ isPending }) => (
                  <>
                    {isPending ? <Spinner color="current" size="sm" /> : <Sparkles className="h-4 w-4" />}
                    {isPending ? t("designGeneratingTake") : t("designGenerateTakeBtn")}
                  </>
                )}
              </Button>
            </div>
          </Card.Content>
        </Card>

        {/* Right Column: Audition Takes & Bake Save */}
        <div className="space-y-5 lg:col-span-5">
          <Card>
            <Card.Header className="flex-row items-center justify-between gap-2">
              <Card.Title>{t("designTakesTitle")}</Card.Title>
              {takes.length > 0 && (
                <Chip size="sm" variant="soft" color="accent">
                  {takes.length}
                </Chip>
              )}
            </Card.Header>

            <Card.Content className="space-y-3">
              {takes.length === 0 ? (
                <div className="flex flex-col items-center justify-center gap-2 rounded-xl border border-dashed border-separator py-10 px-4 text-center text-xs text-muted">
                  <AudioLines className="h-6 w-6 text-muted/70" />
                  <p className="max-w-xs leading-relaxed">{t("designTakesEmpty")}</p>
                </div>
              ) : (
                <div className="space-y-3 max-h-[380px] overflow-y-auto pr-1">
                  {takes.map((take) => {
                    const isSelected = selectedTake?.id === take.id;
                    return (
                      <div
                        key={take.id}
                        className={`space-y-2.5 rounded-xl border p-3 transition-colors ${
                          isSelected
                            ? "border-accent bg-accent/6"
                            : "border-separator bg-surface-secondary/40"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex min-w-0 items-center gap-2">
                            <span className="text-xs font-semibold text-foreground">
                              {t("designTakeLabel").replace("{n}", String(take.id))}
                            </span>
                            <Chip size="sm" variant="soft" color="default">
                              {take.durationSec.toFixed(1)}s
                            </Chip>
                            <span className="truncate text-[11px] text-muted">{take.modelName}</span>
                          </div>

                          <div className="flex items-center gap-1.5">
                            <Button
                              size="sm"
                              variant={isSelected ? "primary" : "secondary"}
                              onPress={() => setSelectedTakeId(take.id)}
                              className="h-7 px-2.5 text-xs"
                            >
                              {isSelected ? (
                                <>
                                  <Check className="h-3.5 w-3.5" />
                                  {t("designTakeSelected")}
                                </>
                              ) : (
                                t("designSelectTakeBtn")
                              )}
                            </Button>
                            <Button
                              isIconOnly
                              size="sm"
                              variant="ghost"
                              aria-label={t("deleteBtn")}
                              onPress={() => {
                                setTakes((prev) => prev.filter((x) => x.id !== take.id));
                                if (selectedTakeId === take.id) {
                                  setSelectedTakeId(null);
                                }
                              }}
                              className="h-7 w-7 text-danger"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </Button>
                          </div>
                        </div>

                        <p className="line-clamp-2 text-[11px] italic text-muted">{take.prompt}</p>

                        <AudioPlayerBar
                          variant="docked"
                          src={`${baseUrl}${take.audioUrl}`}
                          autoPlay={take.id === latestGeneratedTakeId}
                          subtitle={`${take.language.toUpperCase()} · ${take.durationSec.toFixed(1)}s`}
                        />
                      </div>
                    );
                  })}
                </div>
              )}
            </Card.Content>
          </Card>

          {/* Bake & Save Selected Take */}
          {selectedTake && (
            <Card>
              <Card.Header>
                <Card.Title>{t("designSaveSectionTitle")}</Card.Title>
                <Card.Description>{t("designSaveBakeHint")}</Card.Description>
              </Card.Header>
              <Card.Content>
                <form
                  className="space-y-4"
                  onSubmit={(e) => {
                    e.preventDefault();
                    if (voiceName.trim()) saveVoiceMut.mutate();
                  }}
                >
                  <div className="flex flex-col gap-1.5">
                    <Label htmlFor="designed-voice-name">{t("voiceNameLabel")}</Label>
                    <Input
                      id="designed-voice-name"
                      fullWidth
                      variant="secondary"
                      value={voiceName}
                      onChange={(e) => setVoiceName(e.target.value)}
                      placeholder={t("voiceNamePlaceholder")}
                    />
                  </div>

                  <div className="flex flex-col gap-1.5">
                    <Label htmlFor="designed-voice-desc">{t("voiceDescLabel")}</Label>
                    <Input
                      id="designed-voice-desc"
                      fullWidth
                      variant="secondary"
                      value={voiceDesc}
                      onChange={(e) => setVoiceDesc(e.target.value)}
                      placeholder={t("voiceDescPlaceholder")}
                    />
                  </div>

                  <Switch isSelected={cleanAudio} onChange={setCleanAudio}>
                    <Switch.Content>
                      <Switch.Control>
                        <Switch.Thumb />
                      </Switch.Control>
                      <Label>{t("cloneCleanAudioLabel")}</Label>
                    </Switch.Content>
                  </Switch>

                  <Button
                    type="submit"
                    variant="primary"
                    fullWidth
                    isDisabled={!voiceName.trim()}
                    isPending={saveVoiceMut.isPending}
                  >
                    {({ isPending }) => (
                      <>
                        {isPending ? (
                          <Spinner color="current" size="sm" />
                        ) : (
                          <Save className="h-4 w-4" />
                        )}
                        {isPending ? t("designSavingBtn") : t("designSaveBtn")}
                      </>
                    )}
                  </Button>
                </form>
              </Card.Content>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
