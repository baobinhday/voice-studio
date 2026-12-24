import { Alert } from "@heroui/react";

import { useT } from "../app/i18n";
import { canRecordMic } from "../lib/webCompat";

/** Explains why recording is impossible when the page is not served over HTTPS or localhost. */
export function MicUnavailableAlert() {
  const { t } = useT();
  if (canRecordMic()) return null;
  return (
    <Alert status="warning">
      <Alert.Indicator />
      <Alert.Content>
        <Alert.Title>{t("micNeedsHttpsTitle")}</Alert.Title>
        <Alert.Description>{t("micNeedsHttpsBody")}</Alert.Description>
      </Alert.Content>
    </Alert>
  );
}
