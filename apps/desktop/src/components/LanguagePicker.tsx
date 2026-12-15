import { useMemo } from "react";
import { ComboBox, Input, Label, ListBox } from "@heroui/react";

import { useT } from "../app/i18n";
import { WORLD_LANGUAGES, type LanguageOption } from "../lib/languages";

interface LanguagePickerProps {
  label: string;
  value: string;
  onChange: (code: string) => void;
  includeAuto?: boolean;
  placeholder?: string;
}

export function LanguagePicker({
  label,
  value,
  onChange,
  includeAuto = false,
  placeholder,
}: LanguagePickerProps) {
  const { t } = useT();
  const autoLabel = t("langAuto");

  const items = useMemo<readonly LanguageOption[]>(() => {
    if (!includeAuto) return WORLD_LANGUAGES;
    return [{ code: "auto", name: autoLabel, label: autoLabel }, ...WORLD_LANGUAGES];
  }, [autoLabel, includeAuto]);

  return (
    <ComboBox
      fullWidth
      variant="secondary"
      menuTrigger="focus"
      allowsEmptyCollection
      selectedKey={value}
      onSelectionChange={(key) => {
        if (key !== null) onChange(String(key));
      }}
      defaultFilter={(textValue, inputValue) =>
        textValue.toLowerCase().includes(inputValue.trim().toLowerCase())
      }
    >
      <Label>{label}</Label>
      <ComboBox.InputGroup>
        <Input placeholder={placeholder ?? t("langSearchPlaceholder")} />
        <ComboBox.Trigger />
      </ComboBox.InputGroup>
      <ComboBox.Popover>
        <ListBox
          className="max-h-64 overflow-y-auto"
          renderEmptyState={() => (
            <div className="px-3 py-2 text-xs text-muted">{t("langNoResults")}</div>
          )}
        >
          {items.map((item) => (
            <ListBox.Item key={item.code} id={item.code} textValue={item.label}>
              {item.label}
              <ListBox.ItemIndicator />
            </ListBox.Item>
          ))}
        </ListBox>
      </ComboBox.Popover>
    </ComboBox>
  );
}
