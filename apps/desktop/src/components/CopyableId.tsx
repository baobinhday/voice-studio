import { useState } from "react";
import { toast } from "@heroui/react";
import { Check, Copy } from "lucide-react";

import { useT } from "../app/i18n";
import { copyText } from "../lib/webCompat";

/** An identifier shown in full; clicking it copies the value. */
export function CopyableId({ label, value }: { label?: string; value: string }) {
  const { t } = useT();
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await copyText(value);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch (err) {
      toast.danger(t("toastErrorTitle"), {
        description: err instanceof Error ? err.message : String(err),
        timeout: 6000,
      });
    }
  };

  const Icon = copied ? Check : Copy;
  return (
    <button
      type="button"
      aria-label={`${t(copied ? "copiedBtn" : "copyBtn")}: ${label ? `${label} ` : ""}${value}`}
      onClick={() => void handleCopy()}
      className="flex max-w-full cursor-pointer items-start gap-1.5 text-left text-[11px] text-muted hover:text-foreground"
    >
      <span className="min-w-0">
        {label && `${label}: `}
        <span className="font-mono break-all">{value}</span>
      </span>
      <Icon className={`mt-0.5 h-3 w-3 shrink-0 ${copied ? "text-success" : ""}`} />
    </button>
  );
}
