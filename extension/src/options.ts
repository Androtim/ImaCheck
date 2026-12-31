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
    empty.className = 'site-item-empty';
    empty.textContent = 'No per-site overrides';
    list.append(empty);
    return;
  }

  for (const [host, enabled] of entries) {
    const li = document.createElement('li');
    li.className = 'site-item';

    const label = document.createElement('span');
    label.textContent = `${host} · ${enabled ? 'On' : 'Off'}`;

    const removeBtn = document.createElement('button');
    removeBtn.type = 'button';
    removeBtn.className = 'pill-btn secondary';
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
    ? `${settings.installedModelFilename ?? settings.modelTier} v${settings.installedModelVersion}`
    : 'Built-in forensic + C2PA';

  if (shouldShowSmartUpdateBanner(settings) && settings.latestManifest) {
    smartBanner.hidden = false;
    smartBannerMsg.textContent = `Model v${settings.latestManifest.latestVersion} available`;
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
    saveStatus.textContent = 'Saved';
    window.setTimeout(() => {
      saveStatus.textContent = '';
    }, 2000);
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
    modelStatus.textContent = 'Checking…';

    const manifestResp = await sendRuntimeMessage<ModelManifestInfo | null>({
      type: 'CHECK_MODEL_MANIFEST',
      force: true,
    });

    if (!manifestResp.ok || !manifestResp.data) {
      modelStatus.textContent = 'Offline — built-in scorer active';
      checkDownloadBtn.disabled = false;
      bannerDownloadBtn.disabled = false;
      return;
    }

    modelStatus.textContent = `Downloading v${manifestResp.data.latestVersion}…`;
    const dlResp = await sendRuntimeMessage<{
      version: string;
      tier: ModelTier;
      filename: string;
      sha256: string;
    }>({ type: 'DOWNLOAD_MODEL', tier: selectedTier });

    if (dlResp.ok) {
      modelStatus.textContent = `${dlResp.data.filename} v${dlResp.data.version}`;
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
    modelStatus.textContent = 'Built-in forensic + C2PA';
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
