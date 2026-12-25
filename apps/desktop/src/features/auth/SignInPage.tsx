import { type FormEvent, type ReactNode, useState } from "react";
import {
  Alert,
  Button,
  FieldError,
  Form,
  Input,
  InputGroup,
  Label,
  Skeleton,
  TextField,
} from "@heroui/react";
import { Eye, EyeOff, Moon, Sun } from "lucide-react";

import { SUPPORTED_LOCALES, useT } from "../../app/i18n";
import { useThemeStore } from "../../app/theme";
import { refreshSession, signIn, type SignInResult, useSessionStore } from "../../lib/session";

const ERROR_KEYS = {
  wrong: "signInWrong",
  tooMany: "signInTooMany",
  failed: "signInFailed",
} as const;

function ErrorAlert({ children }: { children: ReactNode }) {
  return (
    <Alert status="danger" role="alert">
      <Alert.Indicator />
      <Alert.Content>
        <Alert.Title>{children}</Alert.Title>
      </Alert.Content>
    </Alert>
  );
}

function SignInForm() {
  const { t } = useT();
  const [showPassword, setShowPassword] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<Exclude<SignInResult, "ok"> | null>(null);

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (pending) return;
    const form = event.currentTarget;
    const data = new FormData(form);
    setPending(true);
    setError(null);
    const result = await signIn(String(data.get("username")), String(data.get("password")));
    if (result === "ok") return;
    setPending(false);
    setError(result);
    form.querySelector<HTMLInputElement>('[name="password"]')?.select();
  };

  return (
    <Form className="flex flex-col gap-4" onSubmit={(event) => void submit(event)}>
      <TextField name="username" autoComplete="username" isRequired autoFocus fullWidth>
        <Label>{t("signInUsername")}</Label>
        <Input variant="secondary" autoCapitalize="none" spellCheck={false} />
        <FieldError>{t("signInUsernameRequired")}</FieldError>
      </TextField>
      <TextField
        name="password"
        type={showPassword ? "text" : "password"}
        autoComplete="current-password"
        isRequired
        fullWidth
      >
        <Label>{t("signInPassword")}</Label>
        <InputGroup variant="secondary" fullWidth>
          <InputGroup.Input />
          <InputGroup.Suffix className="pr-1">
            <Button
              isIconOnly
              size="sm"
              variant="ghost"
              className="h-7 w-7"
              aria-label={t(showPassword ? "signInHidePassword" : "signInShowPassword")}
              onPress={() => setShowPassword((shown) => !shown)}
            >
              {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
            </Button>
          </InputGroup.Suffix>
        </InputGroup>
        <FieldError>{t("signInPasswordRequired")}</FieldError>
      </TextField>
      {error && <ErrorAlert>{t(ERROR_KEYS[error])}</ErrorAlert>}
      <Button type="submit" fullWidth isPending={pending}>
        {t(pending ? "signInPending" : "signInSubmit")}
      </Button>
    </Form>
  );
}

function FormSkeleton() {
  return (
    <div className="flex flex-col gap-4" aria-busy="true">
      <Skeleton className="h-15 rounded-lg" />
      <Skeleton className="h-15 rounded-lg" />
      <Skeleton className="h-9 rounded-lg" />
    </div>
  );
}

function CheckFailed() {
  const { t } = useT();
  const [pending, setPending] = useState(false);
  const retry = async () => {
    setPending(true);
    await refreshSession();
    setPending(false);
  };
  return (
    <div className="flex flex-col gap-4">
      <ErrorAlert>{t("signInFailed")}</ErrorAlert>
      <Button variant="secondary" fullWidth isPending={pending} onPress={() => void retry()}>
        {t("toastRetryBtn")}
      </Button>
    </div>
  );
}

export function SignInPage() {
  const { locale, setLocale, t } = useT();
  const status = useSessionStore((s) => s.status);
  const { resolved: theme, setMode } = useThemeStore();

  return (
    <div className="flex min-h-dvh flex-col bg-background text-foreground">
      <div className="flex items-center justify-end gap-2 p-4">
        <div
          role="group"
          aria-label={t("languageLabel")}
          className="flex gap-1 rounded-lg bg-surface-secondary p-1 text-xs"
        >
          {SUPPORTED_LOCALES.map((opt) => (
            <button
              key={opt.id}
              type="button"
              aria-pressed={locale === opt.id}
              onClick={() => setLocale(opt.id)}
              className={`rounded-md px-2 py-1 font-medium transition-colors ${
                locale === opt.id
                  ? "bg-surface text-foreground shadow-xs"
                  : "text-muted hover:text-foreground"
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
        <Button
          isIconOnly
          size="sm"
          variant="ghost"
          aria-label={t("navBarToggleTheme")}
          onPress={() => setMode(theme === "dark" ? "light" : "dark")}
        >
          {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </Button>
      </div>
      <main className="flex flex-1 items-center justify-center px-4 pb-20">
        <div className="w-full max-w-sm rounded-xl border border-separator bg-surface p-6 shadow-xs">
          <div className="mb-6 flex items-center gap-3">
            <img src="/brand/app-icon.svg" alt="" className="h-10 w-10 shrink-0" />
            <div className="min-w-0">
              <h1 className="text-lg font-semibold leading-tight">{t("signInTitle")}</h1>
              <p className="text-sm text-muted">{t("aboutProductName")}</p>
            </div>
          </div>
          {status === "checking" && <FormSkeleton />}
          {status === "unreachable" && <CheckFailed />}
          {status === "signedOut" && <SignInForm />}
        </div>
      </main>
    </div>
  );
}
