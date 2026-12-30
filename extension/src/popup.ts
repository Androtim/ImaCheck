import type {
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

function renderStats(stats: TabScanStats | null, hostname: string): void {
  getEl<HTMLElement>('current-host').textContent = hostname || 'Browser Page';
  getEl<HTMLElement>('total-scanned').textContent = `${stats?.scanned ?? 0} scanned`;
  getEl<HTMLElement>('stat-verified').textContent = String(stats?.verifiedAi ?? 0);
  getEl<HTMLElement>('stat-likely').textContent = String(stats?.likelyAi ?? 0);
  getEl<HTMLElement>('stat-uncertain').textContent = String(stats?.uncertain ?? 0);
  getEl<HTMLElement>('stat-real').textContent = String(stats?.likelyReal ?? 0);
}

async function initPopup(): Promise<void> {
  const masterToggle = getEl<HTMLInputElement>('master-toggle');
  const siteToggle = getEl<HTMLInputElement>('site-toggle');
  const siteHostHint = getEl<HTMLElement>('site-toggle-host');
  const modeSelect = getEl<HTMLSelectElement>('mode-select');
  const checkModelBtn = getEl<HTMLButtonElement>('check-model-btn');
  const modelStatus = getEl<HTMLElement>('model-status');
  const updateBanner = getEl<HTMLElement>('update-banner');
  const updateBannerText = getEl<HTMLElement>('update-banner-text');
  const bannerUpdateBtn = getEl<HTMLButtonElement>('banner-update-btn');
  const bannerDismissBtn = getEl<HTMLButtonElement>('banner-dismiss-btn');
  const openOptionsBtn = getEl<HTMLButtonElement>('open-options');

  const [{ tabId, hostname }, settings] = await Promise.all([
    getActiveTabInfo(),
    getSettings(),
  ]);

  masterToggle.checked = settings.masterEnabled;
  if (hostname) {
    siteHostHint.textContent = hostname;
    siteToggle.disabled = false;
    siteToggle.checked = isSiteEnabled(settings, hostname);
  } else {
    siteHostHint.textContent = 'Unavailable on internal pages';
    siteToggle.disabled = true;
    siteToggle.checked = false;
  }

  modeSelect.value = settings.defaultMode;
  const tierRadio = document.querySelector<HTMLInputElement>(
    `input[name="modelTier"][value="${settings.modelTier}"]`,
  );
  if (tierRadio) tierRadio.checked = true;

  modelStatus.textContent = settings.installedModelVersion
    ? `Active: ${settings.installedModelFilename ?? `ONNX ${settings.installedModelTier ?? settings.modelTier}`} v${settings.installedModelVersion}`
    : 'Active: Built-in Canvas 2D forensic + C2PA/PNG checker';

  if (shouldShowSmartUpdateBanner(settings) && settings.latestManifest) {
    updateBanner.hidden = false;
    updateBannerText.textContent = `v${settings.latestManifest.latestVersion} (${settings.latestManifest.updatesBehind} updates behind) — ${settings.latestManifest.releaseNotes}`;
  }

  if (tabId !== null) {
    const statsResp = await sendRuntimeMessage<TabScanStats | null>({
      type: 'GET_TAB_STATS',
      tabId,
    });
    renderStats(statsResp.ok ? statsResp.data : null, hostname);
  } else {
    renderStats(null, hostname);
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

  modeSelect.addEventListener('change', async () => {
    await updateSettings({ defaultMode: modeSelect.value as ScanMode });
  });

  document
    .querySelectorAll<HTMLInputElement>('input[name="modelTier"]')
    .forEach((radio) => {
      radio.addEventListener('change', async () => {
        if (radio.checked) {
          await updateSettings({ modelTier: radio.value as ModelTier });
        }
      });
    });

  const runModelDownload = async () => {
    const latest = await getSettings();
    checkModelBtn.disabled = true;
    bannerUpdateBtn.disabled = true;
    modelStatus.textContent = 'Checking model manifest…';
    const manifestResp = await sendRuntimeMessage<ModelManifestInfo | null>({
      type: 'CHECK_MODEL_MANIFEST',
      force: true,
    });
    if (!manifestResp.ok || !manifestResp.data) {
      modelStatus.textContent =
        'Manifest unreachable offline — built-in forensic + C2PA engine active.';
      checkModelBtn.disabled = false;
      bannerUpdateBtn.disabled = false;
      return;
    }

    modelStatus.textContent = `Downloading ${latest.modelTier} ONNX v${manifestResp.data.latestVersion}…`;
    const dlResp = await sendRuntimeMessage<{
      version: string;
      tier: ModelTier;
      filename: string;
      sizeBytes: number;
      sha256: string;
    }>({ type: 'DOWNLOAD_MODEL', tier: latest.modelTier });

    if (dlResp.ok) {
      modelStatus.textContent = `Installed: ${dlResp.data.filename} v${dlResp.data.version}`;
      updateBanner.hidden = true;
    } else {
      modelStatus.textContent = dlResp.error;
    }
    checkModelBtn.disabled = false;
    bannerUpdateBtn.disabled = false;
  };

  checkModelBtn.addEventListener('click', () => void runModelDownload());
  bannerUpdateBtn.addEventListener('click', () => void runModelDownload());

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
