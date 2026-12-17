import { Alert, Button, Chip, Modal } from "@heroui/react";
import { AlertTriangle, Cpu, MemoryStick, ShieldAlert } from "lucide-react";

import { type DictKey, useT } from "../app/i18n";
import { formatBytes } from "../lib/api";
import type { MemoryRiskAssessment, MemoryRiskReason } from "../lib/memoryGuard";

function reasonToKey(reason: MemoryRiskReason): DictKey {
  switch (reason) {
    case "insufficient_total_ram":
      return "memGuardReasonInsufficientTotal";
    case "low_available_ram":
      return "memGuardReasonLowAvailable";
    case "high_ram_pressure":
      return "memGuardReasonHighPressure";
    case "low_vram_offload":
      return "memGuardReasonLowVramOffload";
    case "cpu_only_slow":
      return "memGuardReasonCpuOnly";
  }
}

export function formatMemoryGuardDescription(
  assessment: MemoryRiskAssessment,
  t: (k: DictKey) => string,
): string {
  const parts: string[] = [
    t("memGuardStatsLine")
      .replace("{required}", formatBytes(assessment.requiredBytes))
      .replace("{available}", formatBytes(assessment.availableBytes))
      .replace("{percent}", String(Math.round(assessment.ramPercent))),
  ];
  if (assessment.hasDiscreteVramWarning && assessment.vramBytes) {
    parts.push(
      t("memGuardVramStatsLine")
        .replace("{vram}", formatBytes(assessment.vramBytes))
        .replace("{required}", formatBytes(assessment.baseRequiredBytes)),
    );
  }
  for (const r of assessment.reasons) {
    parts.push(t(reasonToKey(r)));
  }
  if (assessment.willAutoUnloadCount > 0) {
    parts.push(
      t("memGuardAutoUnloadNote").replace("{models}", assessment.willAutoUnloadNames.join(", ")),
    );
  }
  return parts.join(" ");
}

export function MemoryGuardBanner({
  assessment,
  compact = false,
}: {
  assessment: MemoryRiskAssessment;
  compact?: boolean;
}) {
  const { t } = useT();
  if (assessment.level === "ok") return null;

  const isCritical = assessment.level === "critical";

  return (
    <Alert status={isCritical ? "danger" : "warning"}>
      <Alert.Indicator />
      <Alert.Content className="space-y-1">
        <Alert.Title className="text-xs font-semibold">
          {isCritical ? t("memGuardCritTitle") : t("memGuardWarnTitle")}
        </Alert.Title>
        <Alert.Description className="space-y-1 text-[11px] leading-relaxed">
          <p>
            {t("memGuardStatsLine")
              .replace("{required}", formatBytes(assessment.requiredBytes))
              .replace("{available}", formatBytes(assessment.availableBytes))
              .replace("{percent}", String(Math.round(assessment.ramPercent)))}
          </p>
          {!compact &&
            assessment.reasons.map((r) => (
              <p key={r} className="text-current/90">
                • {t(reasonToKey(r))}
              </p>
            ))}
          {assessment.willAutoUnloadCount > 0 && (
            <p className="font-medium">
              •{" "}
              {t("memGuardAutoUnloadNote").replace(
                "{models}",
                assessment.willAutoUnloadNames.join(", "),
              )}
            </p>
          )}
        </Alert.Description>
      </Alert.Content>
    </Alert>
  );
}

export function MemoryGuardConfirmModal({
  isOpen,
  assessment,
  actionLabel,
  onCancel,
  onConfirm,
}: {
  isOpen: boolean;
  assessment: MemoryRiskAssessment | null;
  actionLabel: string;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  const { t } = useT();

  return (
    <Modal.Backdrop
      variant="blur"
      isOpen={isOpen && assessment !== null}
      onOpenChange={(open) => {
        if (!open) onCancel();
      }}
    >
      <Modal.Container placement="center" size="sm">
        <Modal.Dialog className="sm:max-w-md">
          <Modal.CloseTrigger />
          <Modal.Header>
            <Modal.Icon className="bg-danger-soft text-danger">
              <ShieldAlert className="size-5" />
            </Modal.Icon>
            <Modal.Heading>{t("memGuardCritTitle")}</Modal.Heading>
            <p className="mt-0.5 text-xs text-muted">{t("memGuardModalSubtitle")}</p>
          </Modal.Header>

          {assessment && (
            <Modal.Body className="space-y-3 text-xs">
              <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-separator bg-surface-secondary/50 p-3">
                <Chip size="sm" variant="soft" color="danger">
                  <MemoryStick className="h-3 w-3" />
                  {t("memGuardStatsLine")
                    .replace("{required}", formatBytes(assessment.requiredBytes))
                    .replace("{available}", formatBytes(assessment.availableBytes))
                    .replace("{percent}", String(Math.round(assessment.ramPercent)))}
                </Chip>
                {assessment.vramBytes ? (
                  <Chip size="sm" variant="soft" color="warning">
                    <Cpu className="h-3 w-3" />
                    VRAM {formatBytes(assessment.vramBytes)}
                  </Chip>
                ) : null}
              </div>

              <div className="space-y-1.5 text-muted">
                {assessment.reasons.map((r) => (
                  <p key={r} className="flex items-start gap-1.5 leading-relaxed">
                    <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-warning" />
                    <span>{t(reasonToKey(r))}</span>
                  </p>
                ))}
                {assessment.willAutoUnloadCount > 0 && (
                  <p className="rounded-lg border border-accent/25 bg-accent-soft/20 px-2.5 py-2 text-foreground">
                    {t("memGuardAutoUnloadNote").replace(
                      "{models}",
                      assessment.willAutoUnloadNames.join(", "),
                    )}
                  </p>
                )}
              </div>

              <p className="text-[11px] leading-relaxed text-danger">
                {t("memGuardModalRiskHint")}
              </p>
            </Modal.Body>
          )}

          <Modal.Footer>
            <Button slot="close" variant="secondary">
              {t("installModalCancelBtn")}
            </Button>
            <Button variant="danger" onPress={onConfirm}>
              <AlertTriangle className="h-4 w-4" />
              {actionLabel || t("memGuardContinueBtn")}
            </Button>
          </Modal.Footer>
        </Modal.Dialog>
      </Modal.Container>
    </Modal.Backdrop>
  );
}
