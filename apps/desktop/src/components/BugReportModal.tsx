import { useEffect, useState } from "react";
import { Button, Modal, Spinner, toast } from "@heroui/react";
import { Bug, Check, Copy, ExternalLink } from "lucide-react";

import { useT } from "../app/i18n";
import { openExternalUrl } from "../lib/api";
import {
  submitBugReportToGitHub,
  TELEGRAM_SUPPORT_URL,
  useBugReportModalStore,
} from "../lib/bugReport";

function TelegramIcon({ className = "h-4 w-4" }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" fill="currentColor" className={className} aria-hidden="true">
      <path d="M11.944 0A12 12 0 0 0 0 12a12 12 0 0 0 12 12 12 12 0 0 0 12-12A12 12 0 0 0 12 0a12 12 0 0 0-.056 0zm4.962 7.224c.1-.002.321.023.465.14a.506.506 0 0 1 .171.325c.016.093.036.306.02.472-.18 1.898-.962 6.502-1.36 8.627-.168.9-.499 1.201-.82 1.23-.696.065-1.225-.46-1.9-.902-1.056-.693-1.653-1.124-2.678-1.8-1.185-.78-.417-1.21.258-1.91.177-.184 3.247-2.977 3.307-3.23.007-.032.014-.15-.056-.212s-.174-.041-.249-.024c-.106.024-1.793 1.14-5.061 3.345-.48.33-.913.49-1.302.48-.428-.008-1.252-.241-1.865-.44-.752-.245-1.349-.374-1.297-.789.027-.216.325-.437.893-.663 3.498-1.524 5.83-2.529 6.998-3.014 3.332-1.386 4.025-1.627 4.476-1.635z" />
    </svg>
  );
}

export function BugReportModal() {
  const { t } = useT();
  const isOpen = useBugReportModalStore((s) => s.isOpen);
  const loading = useBugReportModalStore((s) => s.loading);
  const payload = useBugReportModalStore((s) => s.payload);
  const close = useBugReportModalStore((s) => s.close);

  const [bodyText, setBodyText] = useState("");
  const [copied, setCopied] = useState(false);
  const [submittingGithub, setSubmittingGithub] = useState(false);
  const [openingTelegram, setOpeningTelegram] = useState(false);

  useEffect(() => {
    if (payload) {
      setBodyText(payload.fullBody);
      setCopied(false);
    }
  }, [payload]);

  const copyReportText = async (text: string): Promise<boolean> => {
    if (typeof navigator === "undefined" || !navigator.clipboard?.writeText) {
      return false;
    }
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      return false;
    }
  };

  const handleCopy = async () => {
    const ok = await copyReportText(bodyText);
    if (ok) {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    }
  };

  const handleSendGithub = async () => {
    if (!payload) return;
    setSubmittingGithub(true);
    try {
      await submitBugReportToGitHub(payload, bodyText);
    } finally {
      setSubmittingGithub(false);
    }
  };

  const handleOpenTelegram = async () => {
    setOpeningTelegram(true);
    try {
      const ok = await copyReportText(bodyText);
      if (ok) {
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1800);
        toast.success(t("bugReportTelegramCopiedToast"), { timeout: 5000 });
      }
      await openExternalUrl(TELEGRAM_SUPPORT_URL);
    } catch (err) {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : String(err),
        timeout: 6000,
      });
    } finally {
      setOpeningTelegram(false);
    }
  };

  return (
    <Modal.Backdrop
      variant="blur"
      isOpen={isOpen}
      isDismissable={false}
      isKeyboardDismissDisabled
      onOpenChange={(open) => {
        if (!open) close();
      }}
    >
      <Modal.Container placement="center" size="lg">
        <Modal.Dialog className="sm:max-w-2xl">
          <Modal.CloseTrigger />

          <Modal.Header className="flex-row items-center gap-3 pr-6">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-danger/10 text-danger">
              <Bug className="h-5 w-5" />
            </div>
            <div className="min-w-0">
              <Modal.Heading>{t("bugReportModalTitle")}</Modal.Heading>
              <p className="mt-0.5 text-xs text-muted">{t("bugReportModalDesc")}</p>
            </div>
          </Modal.Header>

          <Modal.Body className="space-y-3">
            {loading || !payload ? (
              <div className="flex h-64 flex-col items-center justify-center gap-2 text-xs text-muted">
                <Spinner size="sm" />
                <span>{t("bugReportCollecting")}</span>
              </div>
            ) : (
              <>
                <div className="flex items-center justify-between gap-2 rounded-lg border border-separator bg-surface-secondary/60 px-3 py-2">
                  <span className="min-w-0 truncate font-mono text-xs text-foreground select-text">
                    {payload.title}
                  </span>
                  <Button
                    size="sm"
                    variant="secondary"
                    onPress={() => {
                      void handleCopy();
                    }}
                    className="shrink-0"
                  >
                    {copied ? (
                      <Check className="h-3.5 w-3.5 text-success" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
                    {copied ? t("bugReportCopiedBtn") : t("bugReportCopyBtn")}
                  </Button>
                </div>

                <textarea
                  rows={14}
                  value={bodyText}
                  onChange={(e) => setBodyText(e.target.value)}
                  spellCheck={false}
                  className="w-full min-h-[260px] max-h-[42vh] resize-y rounded-xl border border-separator bg-surface-secondary/60 p-3 font-mono text-xs leading-relaxed text-foreground select-text focus:border-accent focus:outline-none"
                />

                <p className="text-[11px] text-muted">{t("bugReportEditHint")}</p>
              </>
            )}
          </Modal.Body>

          <Modal.Footer className="flex-wrap items-center justify-between gap-2">
            <Button
              size="sm"
              variant="secondary"
              isDisabled={loading || !payload}
              isPending={openingTelegram}
              onPress={() => {
                void handleOpenTelegram();
              }}
            >
              <TelegramIcon className="h-3.5 w-3.5" />
              {t("bugReportOpenTelegram")}
            </Button>

            <div className="flex items-center gap-2">
              <Button
                size="sm"
                variant="primary"
                isDisabled={loading || !payload}
                isPending={submittingGithub}
                onPress={() => {
                  void handleSendGithub();
                }}
              >
                <ExternalLink className="h-3.5 w-3.5" />
                {t("bugReportSendGithub")}
              </Button>
              <Button size="sm" variant="secondary" onPress={close}>
                {t("close")}
              </Button>
            </div>
          </Modal.Footer>
        </Modal.Dialog>
      </Modal.Container>
    </Modal.Backdrop>
  );
}
