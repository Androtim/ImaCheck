import { clearOnnxModelCache } from './shared/onnxHook';
import type {
  ImaCheckSettings,
  ModelManifestInfo,
  ModelTier,
  ScanMode,
} from './shared/types';
import {
  getSettings,
  sendRuntimeMessage,
  shouldShowSmartUpdateBanner,
  updateSettings,
} from './shared/webext';

function getEl<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element #${id}`);
  return el as T;
}

function renderSiteRules(settings: ImaCheckSettings): void {
  const list = getEl<HTMLUListElement>('site-rules-list');
  list.replaceChildren();
  const entries = Object.entries(settings.siteOverrides).sort(([a], [b]) =>
    a.localeCompare(b),
  );

  if (entries.length === 0) {
    const empty = document.createElement('li');
    empty.className = 'hint';
    empty.textContent = 'No per-site overrides configured yet.';
    list.append(empty);
    return;
  }

  for (const [host, enabled] of entries) {
    const li = document.createElement('li');
    li.className = 'site-item';

    const label = document.createElement('span');
    label.textContent = `${host} — ${enabled ? 'Enabled' : 'Disabled'}`;

    const removeBtn = document.createElement('button');
    removeBtn.type = 'button';
    removeBtn.className = 'btn-outline';
    removeBtn.textContent = 'Remove';
    removeBtn.addEventListener('click', async () => {
      const latest = await getSettings();
      const nextOverrides = { ...latest.siteOverrides };
      delete nextOverrides[host];
      const updated = await updateSettings({ siteOverrides: nextOverrides });
      renderSiteRules(updated);
    });

    li.append(label, removeBtn);
    list.append(li);
  }
}

async function initOptions(): Promise<void> {
  const form = getEl<HTMLFormElement>('settings-form');
  const master = getEl<HTMLInputElement>('opt-master');
  const mode = getEl<HTMLSelectElement>('opt-mode');
  const autoConsent = getEl<HTMLInputElement>('opt-auto-consent');
  const manifestUrl = getEl<HTMLInputElement>('opt-manifest-url');
  const serverUrl = getEl<HTMLInputElement>('opt-server-url');
  const contributeUrl = getEl<HTMLInputElement>('opt-contribute-url');
  const modelStatus = getEl<HTMLElement>('model-status');
  const saveStatus = getEl<HTMLElement>('save-status');
  const checkDownloadBtn = getEl<HTMLButtonElement>('check-download-btn');
  const clearCacheBtn = getEl<HTMLButtonElement>('clear-cache-btn');

  const smartBanner = getEl<HTMLElement>('smart-update-banner');
  const smartBannerMsg = getEl<HTMLElement>('smart-update-msg');
  const bannerDownloadBtn = getEl<HTMLButtonElement>('banner-download-btn');
  const bannerDismissBtn = getEl<HTMLButtonElement>('banner-dismiss-btn');

  const siteRuleForm = getEl<HTMLFormElement>('site-rule-form');
  const siteHostInput = getEl<HTMLInputElement>('site-host-input');
  const siteRuleState = getEl<HTMLSelectElement>('site-rule-state');

  const settings = await getSettings();
  master.checked = settings.masterEnabled;
  mode.value = settings.defaultMode;
  autoConsent.checked = settings.deepCheckAutoConsent;
  manifestUrl.value = settings.modelManifestUrl;
  serverUrl.value = settings.deepCheckServerUrl;
  contributeUrl.value = settings.contributeUrl;

  const tierRadio = document.querySelector<HTMLInputElement>(
    `input[name="modelTier"][value="${settings.modelTier}"]`,
  );
  if (tierRadio) tierRadio.checked = true;

  modelStatus.textContent = settings.installedModelVersion
    ? `Installed: ${settings.installedModelFilename ?? `ONNX ${settings.installedModelTier ?? settings.modelTier}`} v${settings.installedModelVersion}${settings.installedModelSha256 ? ` (${settings.installedModelSha256.slice(0, 10)}…)` : ''}`
    : 'Using built-in zero-dependency Canvas 2D forensic + C2PA/PNG checker.';

  if (shouldShowSmartUpdateBanner(settings) && settings.latestManifest) {
    smartBanner.hidden = false;
    smartBannerMsg.textContent = `Version ${settings.latestManifest.latestVersion} (${settings.latestManifest.updatesBehind} updates behind). ${settings.latestManifest.releaseNotes}`;
  }

  renderSiteRules(settings);

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const selectedTier =
      document.querySelector<HTMLInputElement>('input[name="modelTier"]:checked')
        ?.value ?? 'lite';

    await updateSettings({
      masterEnabled: master.checked,
      defaultMode: mode.value as ScanMode,
      deepCheckAutoConsent: autoConsent.checked,
      modelTier: selectedTier as ModelTier,
      modelManifestUrl: manifestUrl.value.trim(),
      deepCheckServerUrl: serverUrl.value.trim(),
      contributeUrl: contributeUrl.value.trim(),
    });
    saveStatus.textContent = 'Settings saved.';
    window.setTimeout(() => {
      saveStatus.textContent = '';
    }, 2500);
  });

  const handleModelUpdate = async () => {
    const selectedTier = (
      document.querySelector<HTMLInputElement>('input[name="modelTier"]:checked')
        ?.value ?? 'lite'
    ) as ModelTier;

    await updateSettings({
      modelTier: selectedTier,
      modelManifestUrl: manifestUrl.value.trim(),
    });

    checkDownloadBtn.disabled = true;
    bannerDownloadBtn.disabled = true;
    modelStatus.textContent = 'Checking model manifest…';

    const manifestResp = await sendRuntimeMessage<ModelManifestInfo | null>({
      type: 'CHECK_MODEL_MANIFEST',
      force: true,
    });

    if (!manifestResp.ok || !manifestResp.data) {
      modelStatus.textContent =
        'Manifest unreachable offline. Built-in Canvas 2D forensic + C2PA engine remains active.';
      checkDownloadBtn.disabled = false;
      bannerDownloadBtn.disabled = false;
      return;
    }

    modelStatus.textContent = `Downloading ${selectedTier} ONNX v${manifestResp.data.latestVersion}…`;
    const dlResp = await sendRuntimeMessage<{
      version: string;
      tier: ModelTier;
      filename: string;
      sha256: string;
    }>({ type: 'DOWNLOAD_MODEL', tier: selectedTier });

    if (dlResp.ok) {
      modelStatus.textContent = `Installed: ${dlResp.data.filename} v${dlResp.data.version} (sha256:${dlResp.data.sha256.slice(0, 10)}…)`;
      smartBanner.hidden = true;
    } else {
      modelStatus.textContent = dlResp.error;
    }
    checkDownloadBtn.disabled = false;
    bannerDownloadBtn.disabled = false;
  };

  checkDownloadBtn.addEventListener('click', () => void handleModelUpdate());
  bannerDownloadBtn.addEventListener('click', () => void handleModelUpdate());

  bannerDismissBtn.addEventListener('click', async () => {
    const latest = await getSettings();
    const version = latest.latestManifest?.latestVersion;
    if (version) {
      await sendRuntimeMessage({ type: 'DISMISS_UPDATE_BANNER', version });
    }
    smartBanner.hidden = true;
  });

  clearCacheBtn.addEventListener('click', async () => {
    await clearOnnxModelCache();
    await updateSettings({
      installedModelVersion: null,
      installedModelTier: null,
      installedModelFilename: null,
      installedModelSha256: null,
    });
    modelStatus.textContent =
      'Cleared cached ONNX weights. Reverted to built-in forensic scorer.';
  });

  siteRuleForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const rawHost = siteHostInput.value.trim().toLowerCase();
    if (!rawHost) return;
    const host = rawHost.replace(/^https?:\/\//, '').split('/')[0];
    if (!host) return;

    const latest = await getSettings();
    const nextOverrides = {
      ...latest.siteOverrides,
      [host]: siteRuleState.value === 'true',
    };
    const updated = await updateSettings({ siteOverrides: nextOverrides });
    siteHostInput.value = '';
    renderSiteRules(updated);
  });
}

document.addEventListener('DOMContentLoaded', () => {
  void initOptions();
});
