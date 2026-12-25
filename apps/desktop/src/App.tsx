// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
import { useEffect } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Toast } from "@heroui/react";

import { AppShell } from "./app/AppShell";
import { useNavStore } from "./app/nav";
import { useThemeSync } from "./app/theme";
import { AppErrorBoundary } from "./components/AppErrorBoundary";
import { installGlobalErrorReporting } from "./lib/bugReport";
import { refreshSession, useSessionStore } from "./lib/session";
import { SignInPage } from "./features/auth/SignInPage";
import { AudiobookPage } from "./features/audiobook/AudiobookPage";
import { DialoguePage } from "./features/dialogue/DialoguePage";
import { DubbingPage } from "./features/dubbing/DubbingPage";
import { IntegrationsPage } from "./features/integrations/IntegrationsPage";
import { ModelHubPage } from "./features/models/ModelHubPage";
import { MusicPage } from "./features/music/MusicPage";
import { SettingsPage } from "./features/settings/SettingsPage";
import { SpeechToTextPage } from "./features/stt/SpeechToTextPage";
import { StudioPage } from "./features/studio/StudioPage";
import { TimelinePage } from "./features/timeline/TimelinePage";
import { VoicesPage } from "./features/voices/VoicesPage";

const queryClient = new QueryClient();

function WorkspaceContent() {
  const activeTab = useNavStore((s) => s.activeTab);

  return (
    <AppShell>
      {activeTab === "studio" && <StudioPage />}
      {activeTab === "stt" && (
        <div className="min-h-0 flex-1 overflow-y-auto p-6">
          <SpeechToTextPage />
        </div>
      )}
      {activeTab === "dubbing" && <DubbingPage />}
      {activeTab === "dialogue" && <DialoguePage />}
      {activeTab === "audiobook" && <AudiobookPage />}
      {activeTab === "music" && <MusicPage />}
      {activeTab === "voices" && (
        <div className="min-h-0 flex-1 overflow-y-auto p-6">
          <VoicesPage />
        </div>
      )}
      {activeTab === "timeline" && (
        <div className="min-h-0 flex-1 overflow-y-auto p-6">
          <TimelinePage />
        </div>
      )}
      {activeTab === "models" && (
        <div className="min-h-0 flex-1 overflow-y-auto p-6">
          <ModelHubPage />
        </div>
      )}
      {activeTab === "integrations" && (
        <div className="min-h-0 flex-1 overflow-y-auto p-6">
          <IntegrationsPage />
        </div>
      )}
      {activeTab === "settings" && (
        <div className="min-h-0 flex-1 overflow-y-auto p-6">
          <SettingsPage />
        </div>
      )}
    </AppShell>
  );
}

export function App() {
  useThemeSync();
  const session = useSessionStore((s) => s.status);

  useEffect(() => {
    installGlobalErrorReporting();
    void refreshSession();
  }, []);

  return (
    <QueryClientProvider client={queryClient}>
      <Toast.Provider placement="bottom end" />
      <AppErrorBoundary>
        {session === "open" || session === "signedIn" ? <WorkspaceContent /> : <SignInPage />}
      </AppErrorBoundary>
    </QueryClientProvider>
  );
}

export default App;
