// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { useEffect, useState } from "react";
import { Button, Chip, Modal, Spinner, toast } from "@heroui/react";
import { Bug, Coffee, ExternalLink, RefreshCw } from "lucide-react";

import { useT } from "../app/i18n";
import { openExternalUrl } from "../lib/api";
import { reportIssueToGitHub } from "../lib/bugReport";
import {
  APP_VERSION,
  type AvailableReleaseUpdate,
  GITHUB_RELEASES_API_URL,
  GITHUB_RELEASES_PAGE_URL,
  HAS_UPDATE_CHECK,
  isNewerVersion,
} from "../lib/updateCheck";

export const APP_ABOUT_CONFIG = {
  version: APP_VERSION,
  author: "NASA NGUYEN",
  githubUrl: "https://github.com/nasa8x/voice-studio",
  githubDisplay: "github.com/nasa8x/voice-studio",
  license: "Apache-2.0",
  licenseUrl: "https://github.com/nasa8x/voice-studio/blob/main/LICENSE",
  releasesApiUrl: GITHUB_RELEASES_API_URL,
  releasesPageUrl: GITHUB_RELEASES_PAGE_URL,
  // Paste your Buy Me a Coffee / Ko-fi / Sponsor URL here when ready:
  coffeeUrl: "",
} as const;

interface AboutModalProps {
  isOpen: boolean;
  onOpenChange: (open: boolean) => void;
  initialUpdate?: AvailableReleaseUpdate | null;
}

export function AboutModal({ isOpen, onOpenChange, initialUpdate = null }: AboutModalProps) {
  const { t } = useT();
  const [checkingUpdate, setCheckingUpdate] = useState(false);
  const [availableUpdate, setAvailableUpdate] = useState<AvailableReleaseUpdate | null>(
    initialUpdate,
  );

  useEffect(() => {
    if (initialUpdate) {
      setAvailableUpdate(initialUpdate);
    }
  }, [initialUpdate]);

  const handleOpenUrl = (url: string) => {
    openExternalUrl(url).catch((err) => {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : String(err),
        timeout: 6000,
      });
    });
  };

  const handleCoffeePress = () => {
    const target = APP_ABOUT_CONFIG.coffeeUrl.trim();
    if (!target) {
      toast(t("aboutCoffeeComingSoon"));
      return;
    }
    handleOpenUrl(target);
  };

  const handleCheckUpdate = async () => {
    setCheckingUpdate(true);
    try {
      const res = await fetch(APP_ABOUT_CONFIG.releasesApiUrl, {
        headers: { Accept: "application/vnd.github+json" },
      });
      if (res.status === 404) {
        setAvailableUpdate(null);
        toast.success(
          t("aboutUpToDate").replace("{version}", APP_ABOUT_CONFIG.version),
        );
        return;
      }
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data = (await res.json()) as { tag_name?: string; html_url?: string };
      const latestTag = data.tag_name?.trim() || "";
      if (latestTag && isNewerVersion(latestTag, APP_ABOUT_CONFIG.version)) {
        setAvailableUpdate({
          version: latestTag,
          url: data.html_url?.trim() || APP_ABOUT_CONFIG.releasesPageUrl,
        });
        toast.success(
          t("aboutUpdateAvailable").replace("{version}", latestTag),
        );
      } else {
        setAvailableUpdate(null);
        toast.success(
          t("aboutUpToDate").replace("{version}", APP_ABOUT_CONFIG.version),
        );
      }
    } catch (err) {
      toast.danger(t("aboutUpdateCheckFailed"), {
        description: err instanceof Error ? err.message : String(err),
        timeout: 6000,
      });
    } finally {
      setCheckingUpdate(false);
    }
  };

  const capabilities = [
    t("aboutCapTtsClone"),
    t("aboutCapSttSrt"),
    t("aboutCapHfHub"),
    t("aboutCapApiMcp"),
  ];

  return (
    <Modal.Backdrop variant="blur" isOpen={isOpen} onOpenChange={onOpenChange}>
      <Modal.Container placement="center" size="md">
        <Modal.Dialog className="sm:max-w-md">
          <Modal.CloseTrigger />

          <Modal.Header className="flex-row items-center gap-3.5 pr-6">
            <img
              src="/brand/app-icon.svg"
              alt=""
              className="h-11 w-11 shrink-0 drop-shadow-xs"
            />
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <Modal.Heading>{t("aboutProductName")}</Modal.Heading>
                <Chip size="sm" variant="soft" color="accent">
                  v{APP_ABOUT_CONFIG.version}
                </Chip>
              </div>
              <p className="mt-0.5 text-xs text-muted">{t("aboutTagline")}</p>
            </div>
          </Modal.Header>

          <Modal.Body className="space-y-4">
            <p className="text-sm leading-relaxed text-muted">{t("aboutDescription")}</p>

            <div className="flex flex-wrap gap-1.5">
              {capabilities.map((cap) => (
                <Chip key={cap} size="sm" variant="soft" color="default">
                  {cap}
                </Chip>
              ))}
            </div>

            <div className="space-y-2 rounded-xl border border-separator bg-surface-secondary/60 p-3.5 text-xs">
              <div className="flex items-center justify-between gap-3">
                <span className="text-muted">{t("aboutAuthorLabel")}</span>
                <span className="font-semibold text-foreground">{APP_ABOUT_CONFIG.author}</span>
              </div>
              <div className="flex items-center justify-between gap-3">
                <span className="text-muted">{t("aboutRepoLabel")}</span>
                <button
                  type="button"
                  onClick={() => handleOpenUrl(APP_ABOUT_CONFIG.githubUrl)}
                  className="inline-flex items-center gap-1 font-medium text-accent transition-opacity hover:underline"
                >
                  <span>{APP_ABOUT_CONFIG.githubDisplay}</span>
                  <ExternalLink className="h-3 w-3 shrink-0" />
                </button>
              </div>
              <div className="flex items-center justify-between gap-3">
                <span className="text-muted">{t("aboutLicenseLabel")}</span>
                <button
                  type="button"
                  onClick={() => handleOpenUrl(APP_ABOUT_CONFIG.licenseUrl)}
                  className="inline-flex items-center gap-1 font-medium text-accent transition-opacity hover:underline"
                >
                  <span>{APP_ABOUT_CONFIG.license}</span>
                  <ExternalLink className="h-3 w-3 shrink-0" />
                </button>
              </div>
            </div>

            {availableUpdate && (
              <div className="flex items-center justify-between gap-3 rounded-xl border border-accent/30 bg-accent/5 px-3.5 py-2.5 text-xs">
                <span className="font-medium text-foreground">
                  {t("aboutUpdateAvailable").replace("{version}", availableUpdate.version)}
                </span>
                <Button
                  size="sm"
                  variant="primary"
                  onPress={() => handleOpenUrl(availableUpdate.url)}
                >
                  <ExternalLink className="h-3.5 w-3.5" />
                  {t("aboutDownloadUpdateBtn")}
                </Button>
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-2.5">
              <div className="flex items-center gap-2">
                {HAS_UPDATE_CHECK && (
                  <Button
                    variant="secondary"
                    isPending={checkingUpdate}
                    onPress={handleCheckUpdate}
                  >
                    {checkingUpdate ? (
                      <Spinner size="sm" />
                    ) : (
                      <RefreshCw className="h-4 w-4" />
                    )}
                    {checkingUpdate ? t("aboutCheckingUpdate") : t("aboutCheckUpdateBtn")}
                  </Button>
                )}
                <Button
                  variant="secondary"
                  onPress={() => {
                    void reportIssueToGitHub();
                  }}
                >
                  <Bug className="h-4 w-4" />
                  {t("navBarReportBug")}
                </Button>
              </div>
              {APP_ABOUT_CONFIG.coffeeUrl.trim() ? (
                <Button
                  variant="primary"
                  onPress={handleCoffeePress}
                  className="bg-amber-500 text-amber-950 hover:bg-amber-400"
                >
                  <Coffee className="h-4 w-4" />
                  {t("aboutCoffeeBtn")}
                </Button>
              ) : null}
            </div>
          </Modal.Body>

          <Modal.Footer className="items-center justify-between">
            <span className="text-[11px] text-muted">
              {t("aboutFooterNote").replace("{author}", APP_ABOUT_CONFIG.author)}
            </span>
            <Button slot="close" size="sm" variant="secondary">
              {t("close")}
            </Button>
          </Modal.Footer>
        </Modal.Dialog>
      </Modal.Container>
    </Modal.Backdrop>
  );
}
