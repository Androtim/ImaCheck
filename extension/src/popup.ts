import type {
  ActiveTabInspection,
  ContributeResult,
  DeviceProfile,
  ModelManifestInfo,
  ModelTier,
  ScanMode,
  TabScanStats,
} from './shared/types';
import {
  getExtApi,
  getSettings,
  isSiteEnabled,
  sendRuntimeMessage,
  shouldShowSmartUpdateBanner,
  updateSettings,
} from './shared/webext';

const ext = getExtApi();

function getEl<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el as T;
}

async function getActiveTabInfo(): Promise<{ tabId: number | null; hostname: string }> {
  try {
    const tabs = await ext.tabs.query({ active: true, currentWindow: true });
    const tab = tabs[0];
    if (!tab || tab.id === undefined) return { tabId: null, hostname: '' };
    if (!tab.url || !/^https?:/i.test(tab.url)) {
      return { tabId: tab.id, hostname: '' };
    }
    return { tabId: tab.id, hostname: new URL(tab.url).hostname.toLowerCase() };
  } catch {
    return { tabId: null, hostname: '' };
  }
}

function renderStatsLine(stats: TabScanStats | null): void {
  const total = stats?.scanned ?? 0;
  const aiCount = (stats?.verifiedAi ?? 0) + (stats?.likelyAi ?? 0);
  const el = getEl<HTMLElement>('stats-line');
  el.textContent = aiCount > 0 ? `${total} checked · ${aiCount} AI` : `${total} checked`;
}

function syncSegmentedButtons(mode: ScanMode): void {
  document.querySelectorAll<HTMLButtonElement>('.seg-btn').forEach((btn) => {
    const active = btn.dataset.mode === mode;
    btn.setAttribute('aria-checked', String(active));
  });
}

function renderProfileStatus(
  profile: DeviceProfile | null,
  errorMsg?: string,
): void {
  const pill = getEl<HTMLElement>('token-status-pill');
  const helpLink = getEl<HTMLAnchorElement>('token-help-link');

  if (errorMsg) {
    pill.hidden = false;
    pill.className = 'token-pill error';
    pill.textContent = errorMsg;
    helpLink.hidden = false;
    return;
  }

  if (profile && profile.email) {
    pill.hidden = false;
    pill.className = 'token-pill connected';
    pill.textContent = `Connected as ${profile.email} (${profile.role})`;
    helpLink.hidden = true;
    return;
  }

  pill.hidden = true;
  helpLink.hidden = false;
}

async function initPopup(): Promise<void> {
  const masterToggle = getEl<HTMLInputElement>('master-toggle');
  const siteToggle = getEl<HTMLInputElement>('site-toggle');
  const siteHostTitle = getEl<HTMLElement>('site-toggle-host');
  const updateBanner = getEl<HTMLElement>('update-banner');
  const bannerUpdateBtn = getEl<HTMLButtonElement>('banner-update-btn');
  const bannerDismissBtn = getEl<HTMLButtonElement>('banner-dismiss-btn');
  const openOptionsBtn = getEl<HTMLButtonElement>('open-options');

  const tokenInput = getEl<HTMLInputElement>('device-token-input');
  const connectTokenBtn = getEl<HTMLButtonElement>('connect-token-btn');
  const contribRow = getEl<HTMLElement>('popup-contrib-row');
  const contribLabel = getEl<HTMLElement>('popup-contrib-label');
  const contribRealBtn = getEl<HTMLButtonElement>('contrib-real-btn');
  const contribAiBtn = getEl<HTMLButtonElement>('contrib-ai-btn');
  const contribFeedback = getEl<HTMLElement>('popup-contrib-feedback');

  const [{ tabId, hostname }, settings] = await Promise.all([
    getActiveTabInfo(),
    getSettings(),
  ]);

  masterToggle.checked = settings.masterEnabled;
  if (hostname) {
    siteHostTitle.textContent = hostname;
    siteToggle.disabled = false;
    siteToggle.checked = isSiteEnabled(settings, hostname);
  } else {
    siteHostTitle.textContent = 'Internal page';
    siteToggle.disabled = true;
    siteToggle.checked = false;
  }

  syncSegmentedButtons(settings.defaultMode);

  if (settings.deviceToken) {
    tokenInput.value = settings.deviceToken;
  }
  renderProfileStatus(settings.deviceProfile);

  // Refresh profile silently if token is saved
  if (settings.deviceToken) {
    void sendRuntimeMessage<DeviceProfile>({
      type: 'FETCH_DEVICE_PROFILE',
      token: settings.deviceToken,
    }).then((res) => {
      if (res.ok) {
        renderProfileStatus(res.data);
      }
    });
  }

  if (shouldShowSmartUpdateBanner(settings) && settings.latestManifest) {
    updateBanner.hidden = false;
  }

  let activeInspection: ActiveTabInspection | null = null;
  const syncContributeRow = (hasToken: boolean) => {
    if (hasToken && activeInspection) {
      contribRow.hidden = false;
      contribLabel.textContent = `Contribute (${activeInspection.pillLabel})`;
    } else {
      contribRow.hidden = true;
    }
  };

  if (tabId !== null) {
    const [statsResp, inspResp] = await Promise.all([
      sendRuntimeMessage<TabScanStats | null>({
        type: 'GET_TAB_STATS',
        tabId,
      }),
      sendRuntimeMessage<ActiveTabInspection | null>({
        type: 'GET_ACTIVE_INSPECTION',
        tabId,
      }),
    ]);
    renderStatsLine(statsResp.ok ? statsResp.data : null);
    activeInspection = inspResp.ok ? inspResp.data : null;
    syncContributeRow(Boolean(settings.deviceToken));
  } else {
    renderStatsLine(null);
  }

  masterToggle.addEventListener('change', async () => {
    await updateSettings({ masterEnabled: masterToggle.checked });
  });

  siteToggle.addEventListener('change', async () => {
    if (!hostname) return;
    const latest = await getSettings();
    const overrides = { ...latest.siteOverrides, [hostname]: siteToggle.checked };
    await updateSettings({ siteOverrides: overrides });
  });

  document.querySelectorAll<HTMLButtonElement>('.seg-btn').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const mode = btn.dataset.mode as ScanMode | undefined;
      if (!mode) return;
      syncSegmentedButtons(mode);
      await updateSettings({ defaultMode: mode });
    });
  });

  connectTokenBtn.addEventListener('click', async () => {
    const token = tokenInput.value.trim();
    if (!token) {
      await updateSettings({ deviceToken: '', deviceProfile: null });
      renderProfileStatus(null);
      syncContributeRow(false);
      return;
    }

    connectTokenBtn.disabled = true;
    connectTokenBtn.textContent = '…';
    const resp = await sendRuntimeMessage<DeviceProfile>({
      type: 'FETCH_DEVICE_PROFILE',
      token,
    });
    if (resp.ok) {
      renderProfileStatus(resp.data);
      syncContributeRow(true);
    } else {
      renderProfileStatus(null, resp.error);
    }
    connectTokenBtn.disabled = false;
    connectTokenBtn.textContent = 'Connect';
  });

  const submitPopupContribution = async (label: 'real' | 'ai') => {
    if (!activeInspection) return;
    contribRealBtn.disabled = true;
    contribAiBtn.disabled = true;
    contribFeedback.hidden = false;
    contribFeedback.className = 'row feedback-row';
    contribFeedback.textContent = 'Submitting…';

    const resp = await sendRuntimeMessage<ContributeResult>({
      type: 'CONTRIBUTE_MEDIA',
      label,
      imageBase64Jpeg: activeInspection.imageBase64Jpeg,
      imageUrl: activeInspection.imageUrl,
      sha256Hex: activeInspection.sha256Hex,
      mediaType: activeInspection.mediaType,
      sourceApp: activeInspection.sourceApp || hostname || 'unknown',
      localScore: activeInspection.localScore,
    });

    if (resp.ok && resp.data.ok) {
      contribFeedback.className = resp.data.appliedLive
        ? 'row feedback-row live'
        : 'row feedback-row';
      contribFeedback.textContent = resp.data.statusLabel;
    } else {
      const errMsg = resp.ok ? resp.data.error : resp.error;
      contribFeedback.className = 'row feedback-row err';
      contribFeedback.textContent = errMsg || 'Contribution failed';
    }
    contribRealBtn.disabled = false;
    contribAiBtn.disabled = false;
  };

  contribRealBtn.addEventListener('click', () => void submitPopupContribution('real'));
  contribAiBtn.addEventListener('click', () => void submitPopupContribution('ai'));

  bannerUpdateBtn.addEventListener('click', async () => {
    const latest = await getSettings();
    bannerUpdateBtn.disabled = true;
    bannerUpdateBtn.textContent = 'Updating…';
    const manifestResp = await sendRuntimeMessage<ModelManifestInfo | null>({
      type: 'CHECK_MODEL_MANIFEST',
      force: true,
    });
    if (manifestResp.ok && manifestResp.data) {
      const dlResp = await sendRuntimeMessage<{ version: string; tier: ModelTier }>({
        type: 'DOWNLOAD_MODEL',
        tier: latest.modelTier,
      });
      if (dlResp.ok) {
        updateBanner.hidden = true;
        return;
      }
    }
    bannerUpdateBtn.disabled = false;
    bannerUpdateBtn.textContent = 'Update model';
  });

  bannerDismissBtn.addEventListener('click', async () => {
    const latest = await getSettings();
    const version = latest.latestManifest?.latestVersion;
    if (version) {
      await sendRuntimeMessage({ type: 'DISMISS_UPDATE_BANNER', version });
    }
    updateBanner.hidden = true;
  });

  openOptionsBtn.addEventListener('click', () => {
    void sendRuntimeMessage({ type: 'OPEN_OPTIONS' });
  });
}

document.addEventListener('DOMContentLoaded', () => {
  void initPopup();
});
