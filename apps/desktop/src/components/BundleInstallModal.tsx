import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Button,
  Checkbox,
  Chip,
  Label,
  ListBox,
  Modal,
  Select,
  Spinner,
  toast,
} from "@heroui/react";
import { CheckCircle2, Download, HardDrive, Package, ShieldAlert } from "lucide-react";

import { type DictKey, useT } from "../app/i18n";
import {
  type BundleMissingRequirement,
  type CatalogModelItem,
  type FeatureBundleReadiness,
  apiFetch,
  fetchHfBundles,
  formatBytes,
  installHfBundle,
  useDownloadStore,
} from "../lib/api";
import {
  type BundleDiskSpaceInfo,
  DISK_LOW_REMAINING_WARN_BYTES,
  DISK_SAFETY_BUFFER_BYTES,
  ESTIMATED_PYTHON_VENV_BYTES,
  assessDiskSpace,
  formatDiskGuardMessage,
} from "../lib/diskGuard";

interface BundleInstallModalProps {
  isOpen: boolean;
  onClose: () => void;
  featureId?: string | null;
  repoIds?: string[] | null;
  title?: string;
  bundleReadiness?: Record<string, FeatureBundleReadiness>;
  bundleDiskSpace?: BundleDiskSpaceInfo | null;
}

function taskTitleKey(task: string): DictKey {
  switch (task) {
    case "music":
      return "modelsTaskMusic";
    case "stem":
      return "modelsTaskStem";
    case "svc":
      return "modelsTaskSvc";
    case "stt":
      return "modelsTaskStt";
    default:
      return "modelsTaskTts";
  }
}

function capLabel(cap: string, t: (k: DictKey) => string): string {
  switch (cap) {
    case "vocals":
      return t("capVocals");
    case "instrumental":
      return t("capInstrumental");
    case "music_cover":
      return t("capMusicCover");
    case "music_repaint":
      return t("capMusicRepaint");
    case "stem_2":
      return t("capStem2");
    case "stem_4":
      return t("capStem4");
    case "pitch_shift":
      return t("capPitchShift");
    case "voice_cloning":
      return t("capCloning");
    case "fast":
      return t("capFast");
    default:
      return cap;
  }
}

export function BundleInstallModal({
  isOpen,
  onClose,
  featureId,
  repoIds,
  title,
  bundleReadiness,
  bundleDiskSpace,
}: BundleInstallModalProps) {
  const { locale, t } = useT();
  const queryClient = useQueryClient();
  const [overrides, setOverrides] = useState<Record<string, string>>({});
  const [approvedRemote, setApprovedRemote] = useState(false);
  const [needsRemoteApproval, setNeedsRemoteApproval] = useState(false);
  const [approvedDiskRisk, setApprovedDiskRisk] = useState(false);

  const bundlesQuery = useQuery({
    queryKey: ["hf-bundles"],
    queryFn: fetchHfBundles,
    enabled: isOpen && ((Boolean(featureId) && !bundleReadiness) || !bundleDiskSpace),
  });

  const catalogQuery = useQuery({
    queryKey: ["hf-catalog", "all", false],
    queryFn: () => apiFetch<{ items: CatalogModelItem[] }>("/api/v1/hf/catalog?smooth_only=false"),
    enabled: isOpen && Boolean(repoIds && repoIds.length > 0),
  });

  const effectiveBundles = bundleReadiness ?? bundlesQuery.data?.bundles;
  const effectiveDiskSpace = bundleDiskSpace ?? bundlesQuery.data?.disk_space ?? null;
  const activeBundle = featureId && effectiveBundles ? effectiveBundles[featureId] : undefined;

  useEffect(() => {
    if (isOpen) {
      setOverrides({});
      setApprovedRemote(false);
      setNeedsRemoteApproval(false);
      setApprovedDiskRisk(false);
    }
  }, [isOpen, featureId, repoIds]);

  const requirementRows: BundleMissingRequirement[] = useMemo(() => {
    if (activeBundle) return activeBundle.missing_requirements;
    if (!repoIds || repoIds.length === 0) return [];
    const catalogByRepo = new Map(
      (catalogQuery.data?.items ?? []).map((item) => [item.repo_id.toLowerCase(), item]),
    );
    return repoIds.map((rid) => {
      const cat = catalogByRepo.get(rid.toLowerCase());
      return {
        task: cat?.task_type ?? "music",
        required_capabilities: [],
        default_repo_id: rid,
        candidates: cat
          ? [
              {
                repo_id: cat.repo_id,
                name: cat.name,
                estimated_disk_bytes: cat.estimated_disk_bytes,
                estimated_ram_bytes: cat.estimated_ram_bytes,
                capabilities: cat.capabilities,
                tier: cat.compatibility.tier,
                recommended_driver: cat.recommended_driver,
                native_supported: cat.native_supported,
              },
            ]
          : [
              {
                repo_id: rid,
                name: rid.split("/").pop() || rid,
                estimated_disk_bytes: 0,
                estimated_ram_bytes: 0,
                capabilities: [],
                tier: "compatible",
              },
            ],
      };
    });
  }, [activeBundle, catalogQuery.data?.items, repoIds]);

  const { totalMissingBytes, extraVenvBytes } = useMemo(() => {
    const seen = new Set<string>();
    const seenUnprovDrivers = new Set<string>();
    const unprovSet = new Set(effectiveDiskSpace?.unprovisioned_python_drivers ?? []);
    const perDriverVenvBytes =
      effectiveDiskSpace?.estimated_venv_bytes ?? ESTIMATED_PYTHON_VENV_BYTES;
    let total = 0;
    for (const req of requirementRows) {
      const chosenRepo = overrides[req.task] || req.default_repo_id || "";
      if (!chosenRepo || seen.has(chosenRepo.toLowerCase())) continue;
      seen.add(chosenRepo.toLowerCase());
      const match = req.candidates.find((c) => c.repo_id === chosenRepo) ?? req.candidates[0];
      total += match?.estimated_disk_bytes ?? 0;
      if (
        match &&
        !match.native_supported &&
        match.recommended_driver &&
        unprovSet.has(match.recommended_driver)
      ) {
        seenUnprovDrivers.add(match.recommended_driver);
      }
    }
    return {
      totalMissingBytes: total,
      extraVenvBytes: seenUnprovDrivers.size * perDriverVenvBytes,
    };
  }, [effectiveDiskSpace, overrides, requirementRows]);

  const bundleDiskAssessment = useMemo(
    () =>
      totalMissingBytes + extraVenvBytes > 0
        ? assessDiskSpace(
            effectiveDiskSpace,
            totalMissingBytes,
            extraVenvBytes,
            effectiveDiskSpace?.safety_buffer_bytes ?? DISK_SAFETY_BUFFER_BYTES,
            effectiveDiskSpace?.low_warn_bytes ?? DISK_LOW_REMAINING_WARN_BYTES,
          )
        : null,
    [effectiveDiskSpace, extraVenvBytes, totalMissingBytes],
  );
  const blockedByDisk = bundleDiskAssessment?.level === "danger" && !approvedDiskRisk;

  const installMut = useMutation({
    mutationFn: () =>
      installHfBundle({
        bundle_id: featureId || null,
        repo_ids: repoIds ?? [],
        overrides,
        include_dependencies: true,
        trust_remote_code_approved: approvedRemote,
      }),
    onSuccess: (res) => {
      if (res.plan && res.plan.length > 0) {
        const first = res.plan[0];
        useDownloadStore.getState().setProgress(first.repo_id, "queued", 0, {
          downloaded_bytes: 0,
          total_bytes: first.estimated_disk_bytes ?? 0,
          speed_bytes_per_sec: 0,
          bundle_id: featureId ?? undefined,
          bundle_name: activeBundle
            ? locale === "vi"
              ? activeBundle.name_vi
              : activeBundle.name_en
            : title,
          bundle_step: 1,
          bundle_total: res.plan.length,
        });
      }
      queryClient.invalidateQueries({ queryKey: ["system-status"] });
      queryClient.invalidateQueries({ queryKey: ["hf-catalog"] });
      queryClient.invalidateQueries({ queryKey: ["hf-bundles"] });
      toast.success(t("toastInstallStarted"), {
        description: res.plan.map((p) => p.name).join(" + "),
      });
      onClose();
    },
    onError: (err: Error) => {
      if (err.message.toLowerCase().includes("trust_remote_code")) {
        setNeedsRemoteApproval(true);
        setApprovedRemote(false);
      }
      toast.danger(t("toastErrorTitle"), { description: err.message, timeout: 6000 });
    },
  });

  const displayHeading =
    title ||
    (activeBundle ? (locale === "vi" ? activeBundle.name_vi : activeBundle.name_en) : t("bundleModalTitle"));
  const alreadyReady = Boolean(activeBundle?.ready) && requirementRows.length === 0;

  return (
    <Modal.Backdrop
      variant="blur"
      isOpen={isOpen}
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
    >
      <Modal.Container placement="center" size="md">
        <Modal.Dialog className="sm:max-w-xl">
          <Modal.CloseTrigger />
          <Modal.Header>
            <Modal.Icon className="bg-accent-soft text-accent-soft-foreground">
              <Package className="size-5" />
            </Modal.Icon>
            <Modal.Heading>{displayHeading}</Modal.Heading>
            <p className="mt-0.5 text-xs text-muted">{t("bundleModalSubtitle")}</p>
          </Modal.Header>

          <Modal.Body className="space-y-4">
            {bundlesQuery.isLoading ? (
              <div className="flex items-center justify-center py-8">
                <Spinner />
              </div>
            ) : alreadyReady ? (
              <Alert status="success">
                <Alert.Indicator />
                <Alert.Content>
                  <Alert.Title className="text-xs font-semibold">{t("bundleAlreadyReady")}</Alert.Title>
                </Alert.Content>
              </Alert>
            ) : (
              <>
                <div className="space-y-2.5">
                  {requirementRows.map((req, idx) => {
                    const selectedRepo = overrides[req.task] || req.default_repo_id || "";
                    const selectedCand =
                      req.candidates.find((c) => c.repo_id === selectedRepo) ?? req.candidates[0];
                    return (
                      <div
                        key={`${req.task}-${idx}`}
                        className="space-y-2 rounded-xl border border-separator bg-surface-secondary/50 p-3.5"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <Chip size="sm" variant="soft" color="accent">
                              {t(taskTitleKey(req.task))}
                            </Chip>
                            {req.required_capabilities.map((cap) => (
                              <Chip key={cap} size="sm" variant="soft" color="default">
                                {capLabel(cap, t)}
                              </Chip>
                            ))}
                          </div>
                          {selectedCand && selectedCand.estimated_disk_bytes > 0 && (
                            <span className="inline-flex items-center gap-1 text-xs font-medium text-muted tabular-nums">
                              <HardDrive className="h-3.5 w-3.5" />
                              ~{formatBytes(selectedCand.estimated_disk_bytes)}
                            </span>
                          )}
                        </div>

                        {req.candidates.length > 1 ? (
                          <div className="flex flex-col gap-1">
                            <Label className="text-[11px] text-muted">{t("bundleSelectModelLabel")}</Label>
                            <Select
                              fullWidth
                              variant="secondary"
                              aria-label={t("bundleSelectModelLabel")}
                              value={selectedRepo || null}
                              onChange={(val) => {
                                if (val) {
                                  setOverrides((prev) => ({ ...prev, [req.task]: String(val) }));
                                  setApprovedDiskRisk(false);
                                }
                              }}
                            >
                              <Select.Trigger>
                                <Select.Value />
                                <Select.Indicator />
                              </Select.Trigger>
                              <Select.Popover>
                                <ListBox>
                                  {req.candidates.map((cand) => (
                                    <ListBox.Item key={cand.repo_id} id={cand.repo_id} textValue={cand.name}>
                                      <div className="flex w-full items-center justify-between gap-2">
                                        <span className="truncate">{cand.name}</span>
                                        <span className="shrink-0 text-[11px] text-muted">
                                          ~{formatBytes(cand.estimated_disk_bytes)}
                                        </span>
                                      </div>
                                      <ListBox.ItemIndicator />
                                    </ListBox.Item>
                                  ))}
                                </ListBox>
                              </Select.Popover>
                            </Select>
                          </div>
                        ) : selectedCand ? (
                          <div className="flex items-center justify-between gap-2 text-xs">
                            <span className="font-medium text-foreground">{selectedCand.name}</span>
                            <span className="truncate text-[11px] text-muted">{selectedCand.repo_id}</span>
                          </div>
                        ) : null}
                      </div>
                    );
                  })}
                </div>

                {(totalMissingBytes > 0 || extraVenvBytes > 0) && (
                  <div className="space-y-1 rounded-xl border border-separator bg-surface px-3.5 py-2.5 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-muted">{t("bundleTotalDiskLabel")}</span>
                      <span className="font-semibold text-foreground tabular-nums">
                        ~{formatBytes(totalMissingBytes + extraVenvBytes)}
                      </span>
                    </div>
                    {(extraVenvBytes > 0 || bundleDiskAssessment) && (
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted tabular-nums">
                        <span>
                          {extraVenvBytes > 0
                            ? t("diskGuardVenvShort").replace(
                                "{size}",
                                formatBytes(extraVenvBytes),
                              )
                            : ""}
                        </span>
                        {bundleDiskAssessment && (
                          <span>
                            {t("diskGuardAvailableLabel")}:{" "}
                            {formatBytes(bundleDiskAssessment.available_bytes)}
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                )}

                {bundleDiskAssessment?.level === "danger" && (
                  <Alert status="danger">
                    <Alert.Indicator />
                    <Alert.Content className="space-y-2">
                      <Alert.Title className="flex items-center gap-1.5 text-xs font-semibold">
                        <HardDrive className="h-4 w-4" />
                        {t("diskGuardDangerTitle")}
                      </Alert.Title>
                      <Alert.Description className="text-xs">
                        {formatDiskGuardMessage(
                          t("diskGuardDangerBody"),
                          bundleDiskAssessment,
                          formatBytes,
                        )}
                      </Alert.Description>
                      <Checkbox isSelected={approvedDiskRisk} onChange={setApprovedDiskRisk}>
                        <Checkbox.Content className="text-xs">
                          <Checkbox.Control>
                            <Checkbox.Indicator />
                          </Checkbox.Control>
                          {t("diskGuardAckCheckbox")}
                        </Checkbox.Content>
                      </Checkbox>
                    </Alert.Content>
                  </Alert>
                )}

                {bundleDiskAssessment?.level === "warning" && (
                  <Alert status="warning">
                    <Alert.Indicator />
                    <Alert.Content>
                      <Alert.Title className="flex items-center gap-1.5 text-xs font-semibold">
                        <HardDrive className="h-4 w-4" />
                        {t("diskGuardWarnTitle")}
                      </Alert.Title>
                      <Alert.Description className="text-xs">
                        {formatDiskGuardMessage(
                          t("diskGuardWarnBody"),
                          bundleDiskAssessment,
                          formatBytes,
                        )}
                      </Alert.Description>
                    </Alert.Content>
                  </Alert>
                )}

                {needsRemoteApproval && (
                  <Alert status="danger">
                    <Alert.Indicator />
                    <Alert.Content className="space-y-2">
                      <Alert.Title className="flex items-center gap-1.5 text-xs font-semibold">
                        <ShieldAlert className="h-4 w-4" />
                        {t("hfRemoteCodeBadge")}
                      </Alert.Title>
                      <Alert.Description className="text-xs">
                        {t("hfRemoteCodeWarning")}
                      </Alert.Description>
                      <Checkbox isSelected={approvedRemote} onChange={setApprovedRemote}>
                        <Checkbox.Content className="text-xs">
                          <Checkbox.Control>
                            <Checkbox.Indicator />
                          </Checkbox.Control>
                          {t("bundleApproveTrustNote")}
                        </Checkbox.Content>
                      </Checkbox>
                    </Alert.Content>
                  </Alert>
                )}
              </>
            )}
          </Modal.Body>

          <Modal.Footer>
            <Button slot="close" variant="secondary">
              {t("installModalCancelBtn")}
            </Button>
            {alreadyReady ? (
              <Button variant="primary" onPress={onClose}>
                <CheckCircle2 className="h-4 w-4" />
                {t("close")}
              </Button>
            ) : (
              <Button
                variant="primary"
                isDisabled={
                  requirementRows.length === 0 ||
                  (needsRemoteApproval && !approvedRemote) ||
                  blockedByDisk
                }
                isPending={installMut.isPending}
                onPress={() => installMut.mutate()}
              >
                <Download className="h-4 w-4" />
                {t("bundleInstallConfirmBtn")}
              </Button>
            )}
          </Modal.Footer>
        </Modal.Dialog>
      </Modal.Container>
    </Modal.Backdrop>
  );
}
