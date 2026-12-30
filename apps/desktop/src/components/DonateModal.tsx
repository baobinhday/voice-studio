// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { useEffect, useMemo, useState } from "react";
import { Button, Chip, Modal, Tabs, toast } from "@heroui/react";
import {
  Check,
  Coffee,
  Copy,
  ExternalLink,
  Flame,
  Heart,
  Package,
  Pencil,
  QrCode,
  ShieldAlert,
  Soup,
  UtensilsCrossed,
  Wallet,
} from "lucide-react";
import QRCode from "qrcode";

import { useT } from "../app/i18n";
import { openExternalUrl } from "../lib/api";
import { useDonateModalStore } from "../lib/donate";
import {
  DONATE_CONFIG,
  type DonateTierId,
  formatShortVnd,
  formatVndAmount,
  VND_DONATE_TIERS,
} from "../lib/donateConfig";
import { buildVietQrPayload } from "../lib/vietqr";
import { copyText } from "../lib/webCompat";

type DonateTab = "vnd" | "crypto";

function TierIcon({ id, className = "h-4 w-4" }: { id: DonateTierId; className?: string }) {
  switch (id) {
    case "cafe":
      return <Coffee className={className} />;
    case "pho":
      return <Soup className={className} />;
    case "noodles":
      return <Package className={className} />;
    case "buffet":
      return <UtensilsCrossed className={className} />;
    case "hotpot":
      return <Flame className={className} />;
    case "custom":
      return <Pencil className={className} />;
  }
}

function QrCodeSvg({ value, label, size = 164 }: { value: string; label: string; size?: number }) {
  const { pathData, totalSize } = useMemo(() => {
    const qr = QRCode.create(value, { errorCorrectionLevel: "M" });
    const count = qr.modules.size;
    const data = qr.modules.data;
    const margin = 2;
    const parts: string[] = [];
    for (let row = 0; row < count; row += 1) {
      const offset = row * count;
      for (let col = 0; col < count; col += 1) {
        if (data[offset + col]) {
          parts.push(`M${col + margin},${row + margin}h1v1h-1z`);
        }
      }
    }
    return { pathData: parts.join(""), totalSize: count + margin * 2 };
  }, [value]);

  return (
    <svg
      viewBox={`0 0 ${totalSize} ${totalSize}`}
      width={size}
      height={size}
      role="img"
      aria-label={label}
      shapeRendering="crispEdges"
      className="block h-auto w-full"
    >
      <rect width={totalSize} height={totalSize} fill="#ffffff" />
      <path d={pathData} fill="#111827" />
    </svg>
  );
}

export function DonateModal() {
  const { locale, t } = useT();
  const isOpen = useDonateModalStore((s) => s.isOpen);
  const close = useDonateModalStore((s) => s.close);

  const [activeTab, setActiveTab] = useState<DonateTab>(() =>
    locale === "vi" ? "vnd" : "crypto",
  );
  const [selectedTierId, setSelectedTierId] = useState<DonateTierId | null>(null);
  const [customAmountRaw, setCustomAmountRaw] = useState("");
  const [copiedField, setCopiedField] = useState<string | null>(null);

  useEffect(() => {
    if (isOpen) {
      setActiveTab(locale === "vi" ? "vnd" : "crypto");
      setSelectedTierId(null);
      setCustomAmountRaw("");
      setCopiedField(null);
    }
  }, [isOpen, locale]);

  const selectedTier = selectedTierId
    ? VND_DONATE_TIERS.find((tier) => tier.id === selectedTierId) ?? null
    : null;

  const customAmountVnd = useMemo(() => {
    const digits = customAmountRaw.replace(/\D/g, "");
    if (!digits) return null;
    const parsed = Number.parseInt(digits, 10);
    return Number.isFinite(parsed) && parsed > 0 ? Math.min(parsed, 500_000_000) : null;
  }, [customAmountRaw]);

  const effectiveAmountVnd =
    selectedTier === null
      ? null
      : selectedTier.id === "custom"
        ? customAmountVnd
        : selectedTier.amountVnd;

  const effectiveNote = selectedTier ? selectedTier.note : "Ung ho tac gia";

  const vietQrPayload = useMemo(
    () =>
      buildVietQrPayload({
        bankBin: DONATE_CONFIG.vnd.bankBin,
        accountNumber: DONATE_CONFIG.vnd.accountNumber,
        amountVnd: effectiveAmountVnd,
        note: effectiveNote,
      }),
    [effectiveAmountVnd, effectiveNote],
  );

  const handleCopy = async (field: string, value: string) => {
    try {
      await copyText(value);
      setCopiedField(field);
      toast.success(t("donateCopiedToast"), { timeout: 2200 });
      window.setTimeout(() => {
        setCopiedField((prev) => (prev === field ? null : prev));
      }, 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleOpenExternal = (url: string) => {
    openExternalUrl(url).catch((err) => {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : String(err),
        timeout: 6000,
      });
    });
  };

  const nowPaymentsUrl = DONATE_CONFIG.crypto.nowPaymentsUrl.trim();
  const kofiUrl = DONATE_CONFIG.crypto.kofiUrl.trim();

  return (
    <Modal.Backdrop
      variant="blur"
      isOpen={isOpen}
      onOpenChange={(open) => {
        if (!open) close();
      }}
    >
      <Modal.Container placement="center" size="lg">
        <Modal.Dialog className="sm:max-w-[620px]">
          <Modal.CloseTrigger />

          <Modal.Header className="flex-row items-center gap-3 pr-6">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-rose-500/10 text-rose-500">
              <Heart className="h-5 w-5" />
            </div>
            <div className="min-w-0">
              <Modal.Heading>{t("donateModalTitle")}</Modal.Heading>
            </div>
          </Modal.Header>

          <Modal.Body className="space-y-4">
            <p className="text-sm leading-relaxed text-muted">{t("donateModalStory")}</p>

            <Tabs
              selectedKey={activeTab}
              onSelectionChange={(key) => setActiveTab(String(key) as DonateTab)}
              className="w-full"
            >
              <Tabs.ListContainer>
                <Tabs.List aria-label={t("donateModalTitle")} className="w-full">
                  <Tabs.Tab id="vnd" className="flex-1 gap-1.5">
                    <QrCode className="h-3.5 w-3.5" />
                    <span>{t("donateTabVnd")}</span>
                    <Tabs.Indicator />
                  </Tabs.Tab>
                  <Tabs.Tab id="crypto" className="flex-1 gap-1.5">
                    <Wallet className="h-3.5 w-3.5" />
                    <span>{t("donateTabCrypto")}</span>
                    <Tabs.Indicator />
                  </Tabs.Tab>
                </Tabs.List>
              </Tabs.ListContainer>

              <Tabs.Panel id="vnd" className="space-y-3.5 pt-3.5">
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {VND_DONATE_TIERS.map((tier) => {
                    const active = tier.id === selectedTierId;
                    return (
                      <button
                        key={tier.id}
                        type="button"
                        aria-pressed={active}
                        onClick={() =>
                          setSelectedTierId((prev) => (prev === tier.id ? null : tier.id))
                        }
                        className={`flex cursor-pointer items-center justify-between gap-2.5 rounded-xl border px-3 py-2 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                          active
                            ? "border-accent bg-accent/10 text-foreground"
                            : "border-separator bg-surface-secondary/50 text-foreground hover:bg-surface-secondary"
                        }`}
                      >
                        <div className="flex min-w-0 items-center gap-2">
                          <span
                            className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-lg ${
                              active ? "bg-accent/15 text-accent" : "bg-surface text-muted"
                            }`}
                          >
                            <TierIcon id={tier.id} className="h-3.5 w-3.5" />
                          </span>
                          <span className="truncate text-xs font-medium leading-tight">
                            {t(tier.labelKey)}
                          </span>
                        </div>
                        {tier.amountVnd !== null ? (
                          <span
                            className={`shrink-0 font-mono text-xs font-semibold tabular-nums ${
                              active ? "text-accent" : "text-muted"
                            }`}
                          >
                            {formatShortVnd(tier.amountVnd)}
                          </span>
                        ) : null}
                      </button>
                    );
                  })}
                </div>

                {selectedTierId === "custom" && (
                  <div className="space-y-1.5">
                    <label
                      htmlFor="donate-custom-vnd"
                      className="block text-xs font-medium text-foreground"
                    >
                      {t("donateCustomAmountLabel")}
                    </label>
                    <div className="flex items-center gap-2">
                      <input
                        id="donate-custom-vnd"
                        type="text"
                        inputMode="numeric"
                        value={customAmountRaw}
                        onChange={(e) => {
                          const digits = e.target.value.replace(/\D/g, "").slice(0, 9);
                          setCustomAmountRaw(digits);
                        }}
                        placeholder={t("donateCustomAmountPlaceholder")}
                        className="h-9 w-full rounded-lg border border-separator bg-surface-secondary/60 px-3 font-mono text-xs tabular-nums text-foreground placeholder:text-muted focus:border-accent focus:outline-none"
                      />
                      <span className="shrink-0 font-mono text-xs font-semibold text-muted">
                        VND
                      </span>
                    </div>
                  </div>
                )}

                <div className="grid items-center gap-4 rounded-xl border border-separator bg-surface-secondary/40 p-3.5 sm:grid-cols-[176px_1fr]">
                  <div className="mx-auto flex w-[176px] flex-col items-center gap-1.5">
                    <div className="w-full rounded-xl border border-separator/40 bg-white p-2">
                      <QrCodeSvg value={vietQrPayload} label="VietQR Techcombank" size={160} />
                    </div>
                    <span className="text-[11px] font-medium text-muted">
                      VietQR · Napas 24/7
                    </span>
                  </div>

                  <div className="min-w-0 space-y-2.5 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-muted">{t("donateBankLabel")}</span>
                      <span className="font-semibold text-foreground">
                        {DONATE_CONFIG.vnd.bankName}
                      </span>
                    </div>

                    <div className="flex items-center justify-between gap-2">
                      <span className="text-muted">{t("donateAccountNumberLabel")}</span>
                      <div className="flex items-center gap-1.5">
                        <span className="font-mono font-semibold text-foreground select-text">
                          {DONATE_CONFIG.vnd.accountNumber}
                        </span>
                        <Button
                          isIconOnly
                          size="sm"
                          variant="ghost"
                          aria-label={t("donateCopyBtn")}
                          onPress={() => {
                            void handleCopy("account", DONATE_CONFIG.vnd.accountNumber);
                          }}
                          className="h-7 w-7 min-w-7 rounded-md"
                        >
                          {copiedField === "account" ? (
                            <Check className="h-3.5 w-3.5 text-success" />
                          ) : (
                            <Copy className="h-3.5 w-3.5" />
                          )}
                        </Button>
                      </div>
                    </div>

                    <div className="flex items-center justify-between gap-2">
                      <span className="text-muted">{t("donateAccountHolderLabel")}</span>
                      <span className="font-semibold text-foreground">
                        {DONATE_CONFIG.vnd.accountName}
                      </span>
                    </div>

                    <div className="flex items-center justify-between gap-2">
                      <span className="text-muted">{t("donateAmountLabel")}</span>
                      <span className="font-mono font-semibold tabular-nums text-accent">
                        {effectiveAmountVnd
                          ? formatVndAmount(effectiveAmountVnd)
                          : t("donateOpenAmountLabel")}
                      </span>
                    </div>

                    <div className="flex items-start justify-between gap-2 border-t border-separator/70 pt-2">
                      <span className="shrink-0 text-muted">{t("donateTransferNoteLabel")}</span>
                      <div className="flex min-w-0 items-center gap-1.5">
                        <span className="truncate font-mono text-[11px] text-foreground select-text">
                          {effectiveNote}
                        </span>
                        <Button
                          isIconOnly
                          size="sm"
                          variant="ghost"
                          aria-label={t("donateCopyBtn")}
                          onPress={() => {
                            void handleCopy("note", effectiveNote);
                          }}
                          className="h-7 w-7 min-w-7 shrink-0 rounded-md"
                        >
                          {copiedField === "note" ? (
                            <Check className="h-3.5 w-3.5 text-success" />
                          ) : (
                            <Copy className="h-3.5 w-3.5" />
                          )}
                        </Button>
                      </div>
                    </div>

                    <p className="text-[11px] text-muted">{t("donateQrScanHint")}</p>
                  </div>
                </div>
              </Tabs.Panel>

              <Tabs.Panel id="crypto" className="space-y-3.5 pt-3.5">
                <div className="grid items-start gap-4 rounded-xl border border-separator bg-surface-secondary/40 p-3.5 sm:grid-cols-[176px_1fr]">
                  <div className="mx-auto flex w-[176px] flex-col items-center gap-1.5">
                    <div className="w-full rounded-xl border border-separator/40 bg-white p-2">
                      <QrCodeSvg
                        value={DONATE_CONFIG.crypto.evmAddress}
                        label="EVM Wallet QR"
                        size={160}
                      />
                    </div>
                    <span className="text-[11px] font-medium text-muted">
                      ERC-20 / EVM
                    </span>
                  </div>

                  <div className="min-w-0 space-y-3 text-xs">
                    <div className="space-y-1.5">
                      <span className="block text-muted">{t("donateCryptoAddressLabel")}</span>
                      <div className="flex items-center gap-2 rounded-lg border border-separator bg-surface px-2.5 py-2">
                        <span className="min-w-0 flex-1 break-all font-mono text-[11px] leading-snug text-foreground select-text">
                          {DONATE_CONFIG.crypto.evmAddress}
                        </span>
                        <Button
                          size="sm"
                          variant="secondary"
                          onPress={() => {
                            void handleCopy("evm", DONATE_CONFIG.crypto.evmAddress);
                          }}
                          className="shrink-0"
                        >
                          {copiedField === "evm" ? (
                            <Check className="h-3.5 w-3.5 text-success" />
                          ) : (
                            <Copy className="h-3.5 w-3.5" />
                          )}
                          {copiedField === "evm" ? t("donateCopiedBtn") : t("donateCopyBtn")}
                        </Button>
                      </div>
                    </div>

                    <div className="space-y-1.5">
                      <span className="block text-muted">{t("donateCryptoNetworksLabel")}</span>
                      <div className="flex flex-wrap gap-1.5">
                        {DONATE_CONFIG.crypto.networks.map((network) => (
                          <Chip key={network} size="sm" variant="soft" color="default">
                            {network}
                          </Chip>
                        ))}
                      </div>
                    </div>

                    <p className="leading-relaxed text-muted">{t("donateCryptoAnyTokenHint")}</p>

                    <div className="flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-2 text-[11px] leading-relaxed text-amber-800 dark:text-amber-300">
                      <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                      <span>{t("donateCryptoWarning")}</span>
                    </div>
                  </div>
                </div>

                {(nowPaymentsUrl || kofiUrl) && (
                  <div className="flex flex-wrap items-center gap-2">
                    {nowPaymentsUrl && (
                      <Button
                        variant="primary"
                        onPress={() => handleOpenExternal(nowPaymentsUrl)}
                      >
                        <ExternalLink className="h-4 w-4" />
                        {t("donateCryptoNowPaymentsBtn")}
                      </Button>
                    )}
                    {kofiUrl && (
                      <Button
                        variant="secondary"
                        onPress={() => handleOpenExternal(kofiUrl)}
                      >
                        <Coffee className="h-4 w-4" />
                        {t("donateCryptoKofiBtn")}
                      </Button>
                    )}
                  </div>
                )}
              </Tabs.Panel>
            </Tabs>
          </Modal.Body>

          <Modal.Footer className="items-center justify-between gap-2">
            <span className="text-[11px] text-muted">{t("donateFooterThanks")}</span>
            <Button size="sm" variant="secondary" onPress={close}>
              {t("close")}
            </Button>
          </Modal.Footer>
        </Modal.Dialog>
      </Modal.Container>
    </Modal.Backdrop>
  );
}
