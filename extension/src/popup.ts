import type { ModelManifestInfo, ModelTier, ScanMode, TabScanStats } from './shared/types';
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

async function initPopup(): Promise<void> {
  const masterToggle = getEl<HTMLInputElement>('master-toggle');
  const siteToggle = getEl<HTMLInputElement>('site-toggle');
  const siteHostTitle = getEl<HTMLElement>('site-toggle-host');
  const updateBanner = getEl<HTMLElement>('update-banner');
  const bannerUpdateBtn = getEl<HTMLButtonElement>('banner-update-btn');
  const bannerDismissBtn = getEl<HTMLButtonElement>('banner-dismiss-btn');
  const openOptionsBtn = getEl<HTMLButtonElement>('open-options');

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

  if (shouldShowSmartUpdateBanner(settings) && settings.latestManifest) {
    updateBanner.hidden = false;
  }

  if (tabId !== null) {
    const statsResp = await sendRuntimeMessage<TabScanStats | null>({
      type: 'GET_TAB_STATS',
      tabId,
    });
    renderStatsLine(statsResp.ok ? statsResp.data : null);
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
