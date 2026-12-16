import { AudioLines, AudioWaveform, Mic, Wand2 } from "lucide-react";

import { getVoiceAvatarGradient, type VoiceOptionKind } from "./voiceProfileUtils";

interface VoiceAvatarProps {
  name: string;
  initials: string;
  gender: string;
  kind: VoiceOptionKind;
  size?: "xs" | "sm" | "md" | "lg";
  isPlaying?: boolean;
}

const SIZE_CLASSES: Record<NonNullable<VoiceAvatarProps["size"]>, string> = {
  xs: "h-6 w-6 text-[10px]",
  sm: "h-8 w-8 text-[11px]",
  md: "h-10 w-10 text-xs",
  lg: "h-11 w-11 text-sm",
};

const BADGE_CLASSES: Record<Exclude<VoiceOptionKind, "default">, string> = {
  cloned: "bg-emerald-500 text-white",
  designed: "bg-violet-500 text-white",
  preset: "bg-indigo-500 text-white",
};

export function VoiceAvatar({
  name,
  initials,
  gender,
  kind,
  size = "md",
  isPlaying = false,
}: VoiceAvatarProps) {
  const gradient = getVoiceAvatarGradient(name, gender, kind);
  const showBadge = size !== "xs" && kind !== "default";

  return (
    <div className="relative inline-flex shrink-0 select-none">
      <div
        className={`flex items-center justify-center rounded-full bg-gradient-to-br ${gradient} font-semibold tracking-tight text-white shadow-xs transition-transform duration-150 ${SIZE_CLASSES[size]} ${
          isPlaying ? "ring-2 ring-accent ring-offset-2 ring-offset-surface" : ""
        }`}
      >
        {kind === "default" ? (
          <AudioWaveform className={size === "xs" ? "h-3.5 w-3.5" : "h-4 w-4"} />
        ) : (
          <span>{initials}</span>
        )}
      </div>

      {showBadge && (
        <span
          className={`absolute -right-0.5 -bottom-0.5 flex h-4 w-4 items-center justify-center rounded-full border-2 border-surface ${BADGE_CLASSES[kind]}`}
        >
          {kind === "cloned" ? (
            <Mic className="h-2.5 w-2.5" />
          ) : kind === "designed" ? (
            <Wand2 className="h-2.5 w-2.5" />
          ) : (
            <AudioLines className="h-2.5 w-2.5" />
          )}
        </span>
      )}
    </div>
  );
}
