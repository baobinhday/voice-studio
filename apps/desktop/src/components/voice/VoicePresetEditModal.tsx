import { useEffect, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  Button,
  Input,
  Label,
  ListBox,
  Modal,
  Select,
  Spinner,
  toast,
} from "@heroui/react";
import { RotateCcw } from "lucide-react";

import { useT } from "../../app/i18n";
import {
  AGE_OPTIONS,
  GENDER_OPTIONS,
  STYLE_OPTIONS,
} from "../../features/voices/voiceAttributes";
import { updateModelPresetVoiceMeta, updateVoiceProfileMeta } from "../../lib/api";
import { LanguagePicker } from "../LanguagePicker";
import { VoiceAvatar } from "./VoiceAvatar";
import {
  ACCENT_OPTIONS,
  computeVoiceInitials,
  type UnifiedVoiceOption,
} from "./voiceProfileUtils";
import {
  NEUTRAL_VOICE_TONE,
  VoiceToneControls,
  type VoiceToneValues,
} from "./VoiceToneControls";

interface VoicePresetEditModalProps {
  modelId: string;
  voice: UnifiedVoiceOption | null;
  onClose: () => void;
}

const NONE_VAL = "__none__";

export function VoicePresetEditModal({
  modelId,
  voice,
  onClose,
}: VoicePresetEditModalProps) {
  const { t } = useT();
  const queryClient = useQueryClient();

  const [name, setName] = useState("");
  const [gender, setGender] = useState("");
  const [age, setAge] = useState("");
  const [accent, setAccent] = useState("");
  const [style, setStyle] = useState("");
  const [language, setLanguage] = useState("vi");
  const [description, setDescription] = useState("");
  const [tone, setTone] = useState<VoiceToneValues>(NEUTRAL_VOICE_TONE);

  useEffect(() => {
    if (!voice) return;
    setName(voice.displayName);
    setGender(voice.gender);
    setAge(voice.age);
    setAccent(voice.accent);
    setStyle(voice.style);
    setLanguage(voice.language ? voice.language.toLowerCase() : "vi");
    setDescription(voice.description);
    setTone({
      pitchSemitones: voice.pitchSemitones ?? 0,
      warmthDb: voice.warmthDb ?? 0,
      brightnessDb: voice.brightnessDb ?? 0,
    });
  }, [voice]);

  const isPreset = voice?.kind === "preset";

  const saveMut = useMutation({
    mutationFn: async () => {
      if (!voice) throw new Error("No voice selected");
      const meta = {
        name: name.trim(),
        gender,
        age,
        accent,
        style,
        language,
        description: description.trim(),
        pitch_semitones: tone.pitchSemitones,
        warmth_db: tone.warmthDb,
        brightness_db: tone.brightnessDb,
      };
      if (voice.kind === "preset" && modelId) {
        return updateModelPresetVoiceMeta(modelId, {
          voice_id: voice.rawId,
          ...meta,
        });
      }
      return updateVoiceProfileMeta(voice.rawId, meta);
    },
    onSuccess: () => {
      if (modelId) {
        queryClient.invalidateQueries({ queryKey: ["model-voices", modelId] });
      }
      queryClient.invalidateQueries({ queryKey: ["voices"] });
      toast.success(t("voiceEditSavedToast"));
      onClose();
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const resetMut = useMutation({
    mutationFn: () => {
      if (!voice) throw new Error("No voice selected");
      return updateModelPresetVoiceMeta(modelId, {
        voice_id: voice.rawId,
        reset_meta: true,
      });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["model-voices", modelId] });
      queryClient.invalidateQueries({ queryKey: ["voices"] });
      toast.success(t("voiceEditResetToast"));
      onClose();
    },
    onError: (err: Error) => {
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const isBusy = saveMut.isPending || resetMut.isPending;
  const liveName = name.trim() || voice?.displayName || "";

  return (
    <Modal.Backdrop
      variant="blur"
      isOpen={Boolean(voice)}
      onOpenChange={(open) => {
        if (!open && !isBusy) onClose();
      }}
    >
      <Modal.Container placement="center" size="md">
        <Modal.Dialog className="sm:max-w-lg">
          <Modal.CloseTrigger />

          <Modal.Header className="flex-row items-center gap-3 pr-8">
            {voice && (
              <VoiceAvatar
                name={liveName}
                initials={computeVoiceInitials(liveName)}
                gender={gender}
                kind={voice.kind}
                size="md"
              />
            )}
            <div className="min-w-0">
              <Modal.Heading>{t("voiceEditModalTitle")}</Modal.Heading>
              {voice && (
                <p className="mt-0.5 truncate font-mono text-[11px] text-muted">
                  ID: {voice.rawId}
                </p>
              )}
            </div>
          </Modal.Header>

          <Modal.Body className="space-y-4">
            <div className="flex flex-col gap-1.5">
              <Label>{t("voiceEditNameLabel")}</Label>
              <Input
                fullWidth
                variant="secondary"
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <Select
                fullWidth
                variant="secondary"
                value={gender || NONE_VAL}
                onChange={(val) => setGender(val === NONE_VAL || !val ? "" : String(val))}
              >
                <Label>{t("voiceEditGenderLabel")}</Label>
                <Select.Trigger>
                  <Select.Value />
                  <Select.Indicator />
                </Select.Trigger>
                <Select.Popover>
                  <ListBox>
                    <ListBox.Item id={NONE_VAL} textValue={t("voiceEditNoneOption")}>
                      {t("voiceEditNoneOption")}
                      <ListBox.ItemIndicator />
                    </ListBox.Item>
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
                value={age || NONE_VAL}
                onChange={(val) => setAge(val === NONE_VAL || !val ? "" : String(val))}
              >
                <Label>{t("voiceEditAgeLabel")}</Label>
                <Select.Trigger>
                  <Select.Value />
                  <Select.Indicator />
                </Select.Trigger>
                <Select.Popover>
                  <ListBox>
                    <ListBox.Item id={NONE_VAL} textValue={t("voiceEditNoneOption")}>
                      {t("voiceEditNoneOption")}
                      <ListBox.ItemIndicator />
                    </ListBox.Item>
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
                value={accent || NONE_VAL}
                onChange={(val) => setAccent(val === NONE_VAL || !val ? "" : String(val))}
              >
                <Label>{t("voiceEditAccentLabel")}</Label>
                <Select.Trigger>
                  <Select.Value />
                  <Select.Indicator />
                </Select.Trigger>
                <Select.Popover>
                  <ListBox>
                    <ListBox.Item id={NONE_VAL} textValue={t("voiceEditNoneOption")}>
                      {t("voiceEditNoneOption")}
                      <ListBox.ItemIndicator />
                    </ListBox.Item>
                    {ACCENT_OPTIONS.map((opt) => (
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
                value={style || NONE_VAL}
                onChange={(val) => setStyle(val === NONE_VAL || !val ? "" : String(val))}
              >
                <Label>{t("voiceEditStyleLabel")}</Label>
                <Select.Trigger>
                  <Select.Value />
                  <Select.Indicator />
                </Select.Trigger>
                <Select.Popover>
                  <ListBox>
                    <ListBox.Item id={NONE_VAL} textValue={t("voiceEditNoneOption")}>
                      {t("voiceEditNoneOption")}
                      <ListBox.ItemIndicator />
                    </ListBox.Item>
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

            <LanguagePicker
              label={t("voiceLangLabel")}
              value={language}
              onChange={setLanguage}
            />

            <div className="flex flex-col gap-1.5">
              <Label>{t("voiceEditDescLabel")}</Label>
              <Input
                fullWidth
                variant="secondary"
                value={description}
                onChange={(e) => setDescription(e.target.value)}
              />
            </div>

            <VoiceToneControls value={tone} onChange={setTone} disabled={isBusy} />
          </Modal.Body>

          <Modal.Footer className="items-center justify-between gap-2">
            <div>
              {isPreset && modelId && voice?.isCustomized && (
                <Button
                  size="sm"
                  variant="ghost"
                  isDisabled={isBusy}
                  isPending={resetMut.isPending}
                  onPress={() => resetMut.mutate()}
                  className="text-muted"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  {t("voiceEditResetBtn")}
                </Button>
              )}
            </div>

            <div className="flex items-center gap-2">
              <Button slot="close" size="sm" variant="secondary" isDisabled={isBusy}>
                {t("cancelBtn")}
              </Button>
              <Button
                size="sm"
                variant="primary"
                isDisabled={!name.trim() || isBusy}
                isPending={saveMut.isPending}
                onPress={() => saveMut.mutate()}
              >
                {saveMut.isPending ? <Spinner color="current" size="sm" /> : null}
                {t("voiceEditSaveBtn")}
              </Button>
            </div>
          </Modal.Footer>
        </Modal.Dialog>
      </Modal.Container>
    </Modal.Backdrop>
  );
}
