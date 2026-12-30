/**
 * Pure local NAPAS VietQR EMVCo payload generator with CRC16-CCITT-FALSE.
 */

const NAPAS_GUID = "A000000727";
const ACCOUNT_TRANSFER_SERVICE = "QRIBFTTA";
const CURRENCY_VND = "704";

function tlv(id: string, value: string): string {
  const len = value.length.toString().padStart(2, "0");
  return `${id}${len}${value}`;
}

export function sanitizeVietQrAscii(input: string, maxLen = 50): string {
  return input
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/đ/g, "d")
    .replace(/Đ/g, "D")
    .replace(/[^\x20-\x7E]/g, "")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, maxLen);
}

export function crc16CcittFalse(input: string): string {
  let crc = 0xffff;
  for (let i = 0; i < input.length; i += 1) {
    crc ^= input.charCodeAt(i) << 8;
    for (let bit = 0; bit < 8; bit += 1) {
      if ((crc & 0x8000) !== 0) {
        crc = ((crc << 1) ^ 0x1021) & 0xffff;
      } else {
        crc = (crc << 1) & 0xffff;
      }
    }
  }
  return crc.toString(16).toUpperCase().padStart(4, "0");
}

export interface VietQrPayloadInput {
  bankBin: string;
  accountNumber: string;
  amountVnd?: number | null;
  note?: string;
}

export function buildVietQrPayload({
  bankBin,
  accountNumber,
  amountVnd,
  note,
}: VietQrPayloadInput): string {
  const cleanBin = bankBin.replace(/\D/g, "");
  const cleanAccount = accountNumber.trim();
  const normalizedAmount =
    typeof amountVnd === "number" && Number.isFinite(amountVnd) && amountVnd >= 1
      ? Math.round(amountVnd)
      : 0;
  const isDynamic = normalizedAmount > 0;

  const beneficiary = tlv("00", cleanBin) + tlv("01", cleanAccount);
  const merchantAccount =
    tlv("00", NAPAS_GUID) + tlv("01", beneficiary) + tlv("02", ACCOUNT_TRANSFER_SERVICE);

  const parts = [
    tlv("00", "01"),
    tlv("01", isDynamic ? "12" : "11"),
    tlv("38", merchantAccount),
    tlv("53", CURRENCY_VND),
  ];

  if (isDynamic) {
    parts.push(tlv("54", String(normalizedAmount)));
  }

  parts.push(tlv("58", "VN"));

  const cleanNote = note ? sanitizeVietQrAscii(note, 50) : "";
  if (cleanNote) {
    parts.push(tlv("62", tlv("08", cleanNote)));
  }

  const unsignedPayload = `${parts.join("")}6304`;
  return `${unsignedPayload}${crc16CcittFalse(unsignedPayload)}`;
}
