import type { Locale } from "../app/i18n";

export function LocaleFlag({ locale }: { locale: Locale }) {
  const cls = "h-3.5 w-[21px] shrink-0 rounded-[2px] shadow-[0_0_0_1px_rgba(0,0,0,0.08)]";

  switch (locale) {
    case "vi":
      return (
        <svg viewBox="0 0 24 16" aria-hidden="true" className={cls}>
          <rect width="24" height="16" fill="#DA251D" />
          <polygon
            fill="#FFCD00"
            points="12,3.2 13.15,6.75 16.88,6.75 13.86,8.94 15.02,12.48 12,10.29 8.98,12.48 10.14,8.94 7.12,6.75 10.85,6.75"
          />
        </svg>
      );
    case "zh":
      return (
        <svg viewBox="0 0 24 16" aria-hidden="true" className={cls}>
          <rect width="24" height="16" fill="#DE2910" />
          <polygon
            fill="#FFDE00"
            points="5,2.4 5.7,4.5 7.9,4.5 6.1,5.8 6.8,7.9 5,6.6 3.2,7.9 3.9,5.8 2.1,4.5 4.3,4.5"
          />
          <g fill="#FFDE00">
            <circle cx="9.6" cy="2.6" r="0.65" />
            <circle cx="10.9" cy="4.2" r="0.65" />
            <circle cx="10.9" cy="6.2" r="0.65" />
            <circle cx="9.6" cy="7.8" r="0.65" />
          </g>
        </svg>
      );
    case "ja":
      return (
        <svg viewBox="0 0 24 16" aria-hidden="true" className={cls}>
          <rect width="24" height="16" fill="#FFFFFF" />
          <circle cx="12" cy="8" r="4.4" fill="#BC002D" />
        </svg>
      );
    case "ko":
      return (
        <svg viewBox="0 0 24 16" aria-hidden="true" className={cls}>
          <rect width="24" height="16" fill="#FFFFFF" />
          <path d="M12 4.2a3.8 3.8 0 0 1 0 7.6 1.9 1.9 0 0 1 0-3.8 1.9 1.9 0 0 0 0-3.8Z" fill="#CD2E3A" />
          <path d="M12 11.8a3.8 3.8 0 0 1 0-7.6 1.9 1.9 0 0 1 0 3.8 1.9 1.9 0 0 0 0 3.8Z" fill="#0047A0" />
          <g stroke="#111111" strokeWidth="1.1">
            <line x1="4.4" y1="3.4" x2="6.6" y2="5.2" />
            <line x1="17.4" y1="5.2" x2="19.6" y2="3.4" />
            <line x1="4.4" y1="12.6" x2="6.6" y2="10.8" />
            <line x1="17.4" y1="10.8" x2="19.6" y2="12.6" />
          </g>
        </svg>
      );
    case "es":
      return (
        <svg viewBox="0 0 24 16" aria-hidden="true" className={cls}>
          <rect width="24" height="16" fill="#AA151B" />
          <rect y="4" width="24" height="8" fill="#F1BF00" />
          <rect x="5.2" y="6.2" width="2.2" height="3.6" rx="0.4" fill="#AA151B" />
        </svg>
      );
    case "fr":
      return (
        <svg viewBox="0 0 24 16" aria-hidden="true" className={cls}>
          <rect width="8" height="16" fill="#0055A4" />
          <rect x="8" width="8" height="16" fill="#FFFFFF" />
          <rect x="16" width="8" height="16" fill="#EF4135" />
        </svg>
      );
    case "en":
    default:
      return (
        <svg viewBox="0 0 24 16" aria-hidden="true" className={cls}>
          <rect width="24" height="16" fill="#FFFFFF" />
          <rect y="0" width="24" height="2.29" fill="#B22234" />
          <rect y="4.57" width="24" height="2.29" fill="#B22234" />
          <rect y="9.14" width="24" height="2.29" fill="#B22234" />
          <rect y="13.71" width="24" height="2.29" fill="#B22234" />
          <rect width="10.8" height="8.8" fill="#3C3B6E" />
          <g fill="#FFFFFF">
            <circle cx="2.2" cy="2" r="0.6" />
            <circle cx="5.4" cy="2" r="0.6" />
            <circle cx="8.6" cy="2" r="0.6" />
            <circle cx="3.8" cy="3.6" r="0.6" />
            <circle cx="7.0" cy="3.6" r="0.6" />
            <circle cx="2.2" cy="5.2" r="0.6" />
            <circle cx="5.4" cy="5.2" r="0.6" />
            <circle cx="8.6" cy="5.2" r="0.6" />
            <circle cx="3.8" cy="6.8" r="0.6" />
            <circle cx="7.0" cy="6.8" r="0.6" />
          </g>
        </svg>
      );
  }
}
