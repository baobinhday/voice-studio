import type { DictKey } from "../app/i18n";

export type DonateTierId = "cafe" | "pho" | "noodles" | "buffet" | "hotpot" | "custom";

export interface VndDonateTier {
  id: DonateTierId;
  amountVnd: number | null;
  note: string;
  labelKey: DictKey;
}

export const DONATE_CONFIG = {
  vnd: {
    bankBin: "970407",
    bankName: "Techcombank",
    accountNumber: "8568565678",
    accountName: "NGUYEN QUANG HUY",
  },
  crypto: {
    evmAddress: "0x23ec5892a502EEeFcD16363d33D013fCC95b6868",
    networks: [
      "Ethereum (ERC-20)",
      "Base",
      "Arbitrum",
      "Optimism",
      "Polygon",
      "BNB Chain (BEP-20)",
    ],
    // Leave empty to hide the button automatically until configured.
    nowPaymentsUrl: "",
    kofiUrl: "",
  },
} as const;

export const VND_DONATE_TIERS: readonly VndDonateTier[] = [
  {
    id: "cafe",
    amountVnd: 30_000,
    note: "Tang ly cafe",
    labelKey: "donateTierCafe",
  },
  {
    id: "pho",
    amountVnd: 50_000,
    note: "Tang bat Pho",
    labelKey: "donateTierPho",
  },
  {
    id: "noodles",
    amountVnd: 100_000,
    note: "Tang thung mi tom",
    labelKey: "donateTierNoodles",
  },
  {
    id: "buffet",
    amountVnd: 500_000,
    note: "Tang bua an Buffet",
    labelKey: "donateTierBuffet",
  },
  {
    id: "hotpot",
    amountVnd: 1_000_000,
    note: "Tang gia dinh ban bua lau",
    labelKey: "donateTierHotpot",
  },
  {
    id: "custom",
    amountVnd: null,
    note: "Ung ho tac gia",
    labelKey: "donateTierCustom",
  },
] as const;

export function formatVndAmount(amount: number): string {
  return `${Math.round(amount).toLocaleString("vi-VN")}₫`;
}

export function formatShortVnd(amount: number): string {
  return `${Math.round(amount / 1000).toLocaleString("vi-VN")}K`;
}
