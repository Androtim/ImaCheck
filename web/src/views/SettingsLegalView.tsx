import React, { useState } from 'react';
import {
  CheckCircle2,
  Cpu,
  Download,
  FileJson,
  Globe,
  Monitor,
  Moon,
  RefreshCw,
  Scale,
  Server,
  Shield,
  Sun,
  Trash2,
  Wifi,
} from 'lucide-react';
import { collection, getDocs, query, where } from 'firebase/firestore';
import type { DeepCheckMode, ModelTier } from '@imacheck/core';
import { useApp } from '../context/AppContext';
import { ConfirmDialog } from '../components/ConfirmDialog';
import {
  downloadAndCacheModel,
  fetchGdprExport,
  fetchModelManifestBundle,
  requestGdprAccountDeletion,
  testServerHealth,
} from '../lib/api';
import { db, handleFirestoreError, OperationType } from '../lib/firebase';
import { formatBytes } from '../lib/forensics';
import { getSystemColorScheme, type ThemePreference } from '../lib/settings';

type LegalTab = 'privacy' | 'model_card' | 'mentions' | 'terms';

export const SettingsLegalView: React.FC = () => {
  const {
    user,
    profile,
    settings,
    updateSettings,
    themePref,
    setThemePref,
    triggerGoogleSignIn,
    signOut,
    pushToast,
  } = useApp();

  const [legalTab, setLegalTab] = useState<LegalTab>('privacy');
  const [serverDraft, setServerDraft] = useState(settings.customServerUrl);
  const [apiKeyDraft, setApiKeyDraft] = useState(settings.customApiKey);
  const [testingHealth, setTestingHealth] = useState(false);
  const [healthStatus, setHealthStatus] = useState<{ ok: boolean; text: string } | null>(null);
  const [downloadingModel, setDownloadingModel] = useState(false);
  const [downloadPct, setDownloadPct] = useState(0);
  const [exportingGdpr, setExportingGdpr] = useState(false);
  const [deleteDialogOpen, setDeleteDialogOpen] = useState(false);
  const [deletingAccount, setDeletingAccount] = useState(false);

  const systemScheme = getSystemColorScheme();

  const handleSaveServerConfig = () => {
    const trimmed = serverDraft.trim().replace(/\/+$/, '');
    if (trimmed && !/^https?:\/\//i.test(trimmed)) {
      pushToast({
        tone: 'warning',
        title: 'Invalid server URL',
        detail: 'Enter a valid https:// URL (or http://localhost for local development).',
      });
      return;
    }
    updateSettings({ customServerUrl: trimmed, customApiKey: apiKeyDraft.trim() });
    pushToast({
      tone: 'success',
      title: trimmed ? 'Custom Deep Check server saved' : 'Restored default server endpoint',
    });
  };

  const handleTestHealth = async () => {
    setTestingHealth(true);
    setHealthStatus(null);
    const res = await testServerHealth(serverDraft, apiKeyDraft);
    setHealthStatus({ ok: res.ok, text: res.message });
    setTestingHealth(false);
  };

  const handleManualModelDownload = async () => {
    setDownloadingModel(true);
    setDownloadPct(8);
    try {
      const bundle = await fetchModelManifestBundle(settings);
      const tier: 'lite' | 'standard' = settings.modelTier === 'standard' ? 'standard' : 'lite';
      const manifest = bundle[tier];
      const res = await downloadAndCacheModel(manifest, settings, setDownloadPct);
      updateSettings({
        installedModelVersion: manifest.version,
        installedModelSequence: manifest.sequenceNumber,
        lastModelPromptAtMs: Date.now(),
        dismissedModelVersion: null,
      });
      pushToast({
        tone: 'success',
        title: `${tier === 'standard' ? 'Standard' : 'Lite'} model ready`,
        detail: `v${manifest.version} verified (${formatBytes(res.sizeBytes)}).`,
      });
    } catch (err: unknown) {
      pushToast({
        tone: 'warning',
        title: 'Model sync did not complete',
        detail: err instanceof Error ? err.message : 'Unable to reach model manifest.',
      });
    } finally {
      setDownloadingModel(false);
    }
  };

  const handleExportGdprData = async () => {
    let activeUser = user;
    if (!activeUser) {
      activeUser = await triggerGoogleSignIn();
      if (!activeUser) return;
    }
    setExportingGdpr(true);
    try {
      const apiRes = await fetchGdprExport(settings);
      let payload = apiRes.ok ? apiRes.data : null;

      if (!payload) {
        // Fallback: assemble user's own authorized records locally
        let subsSnap;
        let appsSnap;
        let histSnap;
        try {
          [subsSnap, appsSnap, histSnap] = await Promise.all([
            getDocs(query(collection(db, 'submissions'), where('ownerId', '==', activeUser.uid))),
            getDocs(
              query(
                collection(db, 'contributorApplications'),
                where('ownerId', '==', activeUser.uid),
              ),
            ),
            getDocs(query(collection(db, 'scanHistory'), where('ownerId', '==', activeUser.uid))),
          ]);
        } catch (err: unknown) {
          handleFirestoreError(err, OperationType.LIST, 'gdprExport');
        }
        payload = {
          exportedAt: new Date().toISOString(),
          account: {
            uid: activeUser.uid,
            email: activeUser.email,
            displayName: activeUser.displayName,
            profile,
          },
          contributorApplications: appsSnap.docs.map((d) => ({ id: d.id, ...d.data() })),
          submissions: subsSnap.docs.map((d) => ({ id: d.id, ...d.data() })),
          scanHistory: histSnap.docs.map((d) => ({ id: d.id, ...d.data() })),
        };
      }

      const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `imacheck-gdpr-export-${new Date().toISOString().slice(0, 10)}.json`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);

      pushToast({
        tone: 'success',
        title: 'GDPR data export downloaded',
        detail: 'Saved as a portable JSON file (GDPR Art. 15 & Art. 20).',
      });
    } catch {
      pushToast({
        tone: 'danger',
        title: 'Export failed',
        detail: 'Unable to export account records right now.',
      });
    } finally {
      setExportingGdpr(false);
    }
  };

  const handleDeleteAccountAndUnlearn = async () => {
    setDeletingAccount(true);
    try {
      const res = await requestGdprAccountDeletion(settings);
      if (!res.ok) {
        pushToast({
          tone: 'warning',
          title: 'Server deletion endpoint unavailable',
          detail:
            res.error ||
            'Connect to the ImaCheck API endpoint to complete full account deletion and mathematical unlearning.',
        });
        return;
      }
      setDeleteDialogOpen(false);
      await signOut();
      pushToast({
        tone: 'success',
        title: 'Account erased & samples unlearned',
        detail: `Removed account records and mathematically unlearned ${res.unlearnedCount ?? 0} submitted sample(s).`,
      });
    } finally {
      setDeletingAccount(false);
    }
  };

  return (
    <div style={{ display: 'grid', gap: '1.35rem' }}>
      <header className="section-header" style={{ marginBottom: 0 }}>
        <div>
          <h1 className="section-title">Settings, Privacy & EU / France Legal Hub</h1>
          <p className="section-subtitle">
            Control local-first scanning behavior, on-device model tiers, custom self-hosted
            endpoints, GDPR self-service rights, and regulatory disclosures.
          </p>
        </div>
      </header>

      {/* 1. Detection Mode & Privacy Policy */}
      <section className="card" aria-label="Default detection mode">
        <div style={{ display: 'grid', gap: '1rem' }}>
          <div>
            <h2 style={{ margin: 0, fontSize: '1.1rem' }}>Default Detection Mode</h2>
            <p style={{ margin: '0.25rem 0 0', fontSize: '0.87rem', color: 'var(--text-muted)' }}>
              All modes automatically fall back to local on-device analysis whenever you are offline
              or reach your daily Deep Check quota.
            </p>
          </div>

          <div className="option-cards" role="radiogroup" aria-label="Default detection mode">
            {(
              [
                {
                  id: 'local_first',
                  title: 'Local-first (Default)',
                  desc: '100% on-device. Images never leave your browser unless you tap Run Deep Check.',
                },
                {
                  id: 'auto_uncertain',
                  title: 'Auto Uncertain',
                  desc: 'Automatically runs an ephemeral RAM Deep Check only when local score falls in 35%–72%.',
                },
                {
                  id: 'auto_always',
                  title: 'Always Deep Check',
                  desc: 'Automatically escalates scans to ephemeral RAM Deep Check when online, with offline fallback.',
                },
              ] as Array<{ id: DeepCheckMode; title: string; desc: string }>
            ).map((opt) => (
              <label key={opt.id} className="option-card">
                <input
                  type="radio"
                  name="deep-check-mode"
                  value={opt.id}
                  checked={settings.deepCheckMode === opt.id}
                  onChange={() => updateSettings({ deepCheckMode: opt.id })}
                />
                <div style={{ display: 'grid', gap: '0.2rem' }}>
                  <strong style={{ fontSize: '0.9rem' }}>{opt.title}</strong>
                  <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>{opt.desc}</span>
                </div>
              </label>
            ))}
          </div>

          <div className="callout callout-accent" style={{ fontSize: '0.83rem' }}>
            <Shield size={17} style={{ flexShrink: 0, marginTop: '0.1rem' }} />
            <span>
              <strong>Ephemeral Processing Notice:</strong> When Deep Check is invoked, image pixels
              are analyzed strictly in volatile memory (RAM) and immediately discarded after the
              response is returned — never written to disk or stored unless you separately submit a
              consented training sample.
            </span>
          </div>
        </div>
      </section>

      {/* 2. On-Device Model Tier, Wi-Fi & Appearance */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))',
          gap: '1.25rem',
        }}
      >
        <section className="card" aria-label="On-device model manager">
          <div style={{ display: 'grid', gap: '0.95rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <h2 style={{ margin: 0, fontSize: '1.08rem', display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
                <Cpu size={17} style={{ color: 'var(--accent)' }} /> Local Model & Updates
              </h2>
              <span className="badge mono">v{settings.installedModelVersion || '1.0.0'}</span>
            </div>

            <div className="mode-switch" role="group" aria-label="Local model tier">
              {(
                [
                  { id: 'lite', label: 'Lite (~12 MB)' },
                  { id: 'standard', label: 'Standard (~32 MB)' },
                ] as Array<{ id: ModelTier; label: string }>
              ).map((t) => (
                <button
                  key={t.id}
                  type="button"
                  aria-pressed={settings.modelTier === t.id}
                  onClick={() => updateSettings({ modelTier: t.id })}
                  style={{ flex: 1 }}
                >
                  {t.label}
                </button>
              ))}
            </div>

            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={settings.wifiOnly}
                onChange={(e) => updateSettings({ wifiOnly: e.target.checked })}
              />
              <span>
                <strong style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
                  <Wifi size={14} /> Wi-Fi only model prompts & downloads
                </strong>
                <span style={{ display: 'block', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                  Smart prompts appear only when ≥ 5 updates behind or ≥ 12 hours elapsed.
                </span>
              </span>
            </label>

            <div>
              <button
                type="button"
                className="btn btn-primary"
                disabled={downloadingModel}
                onClick={() => void handleManualModelDownload()}
              >
                {downloadingModel ? (
                  <>
                    <RefreshCw size={15} /> Downloading ({downloadPct}%)…
                  </>
                ) : (
                  <>
                    <Download size={15} /> Download Latest Model
                  </>
                )}
              </button>
            </div>
          </div>
        </section>

        {/* Appearance (3-State Selector per Modern Web Guidance) */}
        <section className="card" aria-label="Appearance settings">
          <div style={{ display: 'grid', gap: '0.95rem' }}>
            <h2 style={{ margin: 0, fontSize: '1.08rem' }}>Appearance</h2>
            <p style={{ margin: 0, fontSize: '0.85rem', color: 'var(--text-muted)' }}>
              Follow your operating system color scheme or pin Dark / Light mode explicitly.
            </p>
            <div style={{ display: 'grid', gap: '0.55rem' }} role="radiogroup" aria-label="Color theme">
              {(
                [
                  {
                    id: 'system',
                    label: `System (Currently ${systemScheme})`,
                    icon: <Monitor size={15} />,
                  },
                  { id: 'dark', label: 'Dark', icon: <Moon size={15} /> },
                  { id: 'light', label: 'Light', icon: <Sun size={15} /> },
                ] as Array<{ id: ThemePreference; label: string; icon: React.ReactNode }>
              ).map((opt) => (
                <label key={opt.id} className="option-card" style={{ padding: '0.68rem 0.9rem' }}>
                  <input
                    type="radio"
                    name="theme-pref"
                    value={opt.id}
                    checked={themePref === opt.id}
                    onChange={() => setThemePref(opt.id)}
                  />
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.45rem', fontWeight: 600, fontSize: '0.88rem' }}>
                    {opt.icon} {opt.label}
                  </span>
                </label>
              ))}
            </div>
          </div>
        </section>
      </div>

      {/* 3. Custom Self-Hosted Deep Check Server URL */}
      <section className="card" aria-label="Custom Deep Check server">
        <div style={{ display: 'grid', gap: '0.95rem' }}>
          <div>
            <h2 style={{ margin: 0, fontSize: '1.08rem', display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
              <Server size={17} style={{ color: 'var(--accent)' }} /> Custom Deep Check Server URL
              (Self-Hosting)
            </h2>
            <p style={{ margin: '0.25rem 0 0', fontSize: '0.86rem', color: 'var(--text-muted)' }}>
              Point ImaCheck to your own private Deep Check server. Leave blank to use this
              deployment’s default API origin.
            </p>
          </div>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))',
              gap: '0.85rem',
            }}
          >
            <div className="field">
              <label className="field-label" htmlFor="custom-server-url">
                Server Base URL
              </label>
              <input
                id="custom-server-url"
                className="input mono"
                type="url"
                value={serverDraft}
                onChange={(e) => setServerDraft(e.target.value)}
                placeholder="https://imacheck.example.com"
              />
            </div>

            <div className="field">
              <label className="field-label" htmlFor="custom-api-key">
                Optional API Key Header (X-API-Key)
              </label>
              <input
                id="custom-api-key"
                className="input mono"
                type="password"
                value={apiKeyDraft}
                onChange={(e) => setApiKeyDraft(e.target.value)}
                placeholder="Optional bearer / API key"
                autoComplete="off"
              />
            </div>
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.55rem', alignItems: 'center' }}>
            <button type="button" className="btn btn-primary" onClick={handleSaveServerConfig}>
              Save Endpoint
            </button>
            <button
              type="button"
              className="btn"
              disabled={testingHealth}
              onClick={() => void handleTestHealth()}
            >
              <Globe size={15} /> {testingHealth ? 'Testing…' : 'Test Connection'}
            </button>
            {healthStatus && (
              <span className={`badge ${healthStatus.ok ? 'badge-success' : 'badge-danger'}`}>
                {healthStatus.ok && <CheckCircle2 size={13} />} {healthStatus.text}
              </span>
            )}
          </div>
        </div>
      </section>

      {/* 4. GDPR Self-Service */}
      <section className="card" aria-label="GDPR self-service">
        <div style={{ display: 'grid', gap: '0.9rem' }}>
          <div>
            <h2 style={{ margin: 0, fontSize: '1.08rem' }}>
              Your GDPR Data Rights (Art. 15, 17 & 20)
            </h2>
            <p style={{ margin: '0.25rem 0 0', fontSize: '0.86rem', color: 'var(--text-muted)' }}>
              Export all records linked to your account as portable JSON, or permanently delete your
              account and trigger exact mathematical unlearning for every sample you ever submitted.
            </p>
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.65rem' }}>
            <button
              type="button"
              className="btn"
              disabled={exportingGdpr}
              onClick={() => void handleExportGdprData()}
            >
              <FileJson size={15} /> {exportingGdpr ? 'Preparing Export…' : 'Export My Data (JSON)'}
            </button>

            <button
              type="button"
              className="btn btn-danger"
              onClick={async () => {
                if (!user) {
                  const signedIn = await triggerGoogleSignIn();
                  if (!signedIn) return;
                }
                setDeleteDialogOpen(true);
              }}
            >
              <Trash2 size={15} /> Delete My Account & Unlearn All Submissions
            </button>
          </div>
        </div>
      </section>

      {/* 5. Legal & Compliance Tabs */}
      <section className="card" aria-label="Legal and regulatory disclosures">
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.5rem' }}>
          <Scale size={18} style={{ color: 'var(--accent)' }} />
          <h2 style={{ margin: 0, fontSize: '1.1rem' }}>Legal, Privacy & Model Transparency</h2>
        </div>

        <div className="tablist" role="tablist" aria-label="Legal documents">
          <button
            type="button"
            role="tab"
            id="legal-tab-privacy"
            className="tab-btn"
            aria-selected={legalTab === 'privacy'}
            onClick={() => setLegalTab('privacy')}
          >
            Privacy Policy (GDPR / CNIL)
          </button>
          <button
            type="button"
            role="tab"
            id="legal-tab-model"
            className="tab-btn"
            aria-selected={legalTab === 'model_card'}
            onClick={() => setLegalTab('model_card')}
          >
            EU AI Act Model Card
          </button>
          <button
            type="button"
            role="tab"
            id="legal-tab-mentions"
            className="tab-btn"
            aria-selected={legalTab === 'mentions'}
            onClick={() => setLegalTab('mentions')}
          >
            Mentions légales (France)
          </button>
          <button
            type="button"
            role="tab"
            id="legal-tab-terms"
            className="tab-btn"
            aria-selected={legalTab === 'terms'}
            onClick={() => setLegalTab('terms')}
          >
            Terms & OpenFake Attribution
          </button>
        </div>

        <div
          role="tabpanel"
          aria-labelledby="legal-tab-privacy"
          hidden={legalTab !== 'privacy'}
          className="legal-prose"
        >
          <h3>Data Minimization & Zero Silent Uploads (GDPR Art. 5)</h3>
          <p>
            ImaCheck runs Layer 0 provenance parsing and Layer 1 forensic vision analysis strictly
            on your device by default. Raw images, camera frames, and clipboard pastes are never
            transmitted to any server unless you explicitly press <strong>Run Deep Check</strong> or
            opt into an automatic escalation mode.
          </p>
          <h3>Ephemeral Deep Check Processing</h3>
          <p>
            When Deep Check is invoked, image bytes are held strictly in volatile memory (RAM) for
            the duration of inference and discarded immediately upon returning your verdict. No raw
            images from Deep Check are written to disk, logged, or retained.
          </p>
          <h3>Zero Tracking Cookies (CNIL Deliberation 2020-091)</h3>
          <p>
            ImaCheck sets zero third-party advertising, behavioral, or cross-site tracking cookies.
            Local browser storage is used strictly for user-requested functional preferences (theme,
            scan mode, model cache, and custom server URL).
          </p>
          <h3>EU Hosting Residency & Your Rights</h3>
          <ul>
            <li>Primary European hosting region: Belgium, EU (europe-west1).</li>
            <li>
              <strong>Contributor Submissions (Art. 6(1)(a) Explicit Consent):</strong> EXIF and GPS
              metadata are stripped locally before upload. Every submission can be mathematically
              unlearned (exact RLS rank-1 subtraction + k-NN removal + checkpoint manifest
              exclusion) under <strong>GDPR Art. 17</strong>.
            </li>
            <li>
              You may exercise your rights of access, portability, and erasure directly above, or
              lodge a complaint with the French supervisory authority:{' '}
              <a href="https://www.cnil.fr" target="_blank" rel="noopener noreferrer">
                CNIL (www.cnil.fr)
              </a>
              .
            </li>
          </ul>
        </div>

        <div
          role="tabpanel"
          aria-labelledby="legal-tab-model"
          hidden={legalTab !== 'model_card'}
          className="legal-prose"
        >
          <h3>EU AI Act Probabilistic Accuracy Notice (Regulation (EU) 2024/1689)</h3>
          <p>
            All statistical vision scores produced by ImaCheck are{' '}
            <strong>probabilistic indicators</strong>, never definitive proof or legal fact.
            Cryptographic provenance (such as signed C2PA Content Credentials or verified SynthID
            watermarks) is always reported separately from visual ML estimates.
          </p>
          <h3>Calibrated 4-State Verdict Taxonomy</h3>
          <ul>
            <li>
              <strong>Verified AI:</strong> Triggered by verified C2PA AI provenance, strong AI
              generator workflow metadata, or high-confidence SynthID watermark detection.
            </li>
            <li>
              <strong>Likely AI (≥ 72%):</strong> Strong statistical indicators of synthetic origin.
            </li>
            <li>
              <strong>Uncertain (35%–72%):</strong> Ambiguous signals due to heavy social media
              compression, editing, resizing, or cross-domain content.
            </li>
            <li>
              <strong>Likely Real (&lt; 35%):</strong> Visual statistics align with natural camera
              imagery; absence of AI markers does not guarantee authenticity.
            </li>
          </ul>
          <h3>Known Domain Caveats</h3>
          <p>
            Pixel-level forensic accuracy decreases on 3D renders / video games, photographs of
            physical screens (moiré interference), UI screenshots, and heavily re-compressed memes.
            ImaCheck surfaces explicit domain caveats whenever these media types are detected.
          </p>
          <h3>Continuous Learning & Exact Mathematical Unlearning</h3>
          <p>
            Approved community samples update an analytic online classifier (Recursive Least Squares
            + cosine k-NN memory) so revoked or denied samples are removed cleanly via exact
            Sherman-Morrison rank-1 downdate and excluded from future base model rebuilds.
          </p>
        </div>

        <div
          role="tabpanel"
          aria-labelledby="legal-tab-mentions"
          hidden={legalTab !== 'mentions'}
          className="legal-prose"
        >
          <h3>Mentions légales (LCEN — Article 6-III, France)</h3>
          <p>
            <strong>Éditeur de l’application ImaCheck :</strong> Projet open-source ImaCheck
            (éditeur indépendant, France / Union européenne). Contact administratif et exercice des
            droits RGPD : via le portail d’export / suppression intégré dans cette page ou le dépôt
            officiel du projet.
          </p>
          <p>
            <strong>Hébergement (Union européenne) :</strong> Infrastructure cloud européenne située
            en région <span className="mono">europe-west1</span> (Belgique, UE) — Google Cloud EMEA
            Limited, 70 Sir John Rogerson’s Quay, Dublin 2, D02 R296, Irlande.
          </p>
          <p>
            <strong>Données personnelles & réclamation CNIL :</strong> Aucun cookie publicitaire ou
            traceur tiers n’est déposé. Les analyses locales s’exécutent exclusivement sur votre
            appareil. En cas de réclamation, vous pouvez saisir la{' '}
            <a href="https://www.cnil.fr" target="_blank" rel="noopener noreferrer">
              Commission Nationale de l’Informatique et des Libertés (CNIL)
            </a>
            .
          </p>
          <p>
            <strong>Propriété intellectuelle & licences :</strong> Code source publié sous licence
            MIT ; poids de modèles entraînés sur le jeu de données{' '}
            <span className="mono">ComplexDataLab/OpenFake</span> soumis à la licence{' '}
            <span className="mono">CC-BY-NC-4.0</span> (usage non commercial avec attribution).
          </p>
        </div>

        <div
          role="tabpanel"
          aria-labelledby="legal-tab-terms"
          hidden={legalTab !== 'terms'}
          className="legal-prose"
        >
          <h3>Terms of Service</h3>
          <ul>
            <li>
              ImaCheck is provided as an informational authenticity inspection aid. Do not rely on
              probabilistic scores alone for disciplinary, legal, employment, or high-stakes
              decisions without independent human corroboration.
            </li>
            <li>
              Abusive automated scraping, deliberate label poisoning of the contributor queue, or
              submitting illegal / non-consensual imagery will result in immediate account
              throttling or banning and unlearning of all associated submissions.
            </li>
          </ul>
          <h3>Open-Source & Dataset Attribution (Required)</h3>
          <div className="callout callout-accent">
            <div>
              <strong>ComplexDataLab/OpenFake — CC-BY-NC-4.0 Attribution</strong>
              <p style={{ margin: '0.3rem 0 0', fontSize: '0.85rem' }}>
                ImaCheck source code is licensed under the <strong>MIT License</strong>. Detection
                model weights trained or distilled on the{' '}
                <a
                  href="https://huggingface.co/datasets/ComplexDataLab/OpenFake"
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  ComplexDataLab/OpenFake
                </a>{' '}
                dataset are distributed under{' '}
                <strong>
                  Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0)
                </strong>
                . Commercial deployments must retrain or swap in commercially licensed weights via
                ImaCheck’s modular training pipeline.
              </p>
            </div>
          </div>
        </div>
      </section>

      <ConfirmDialog
        open={deleteDialogOpen}
        title="Delete Account & Mathematically Unlearn All Submissions?"
        description="This permanently erases your profile, contributor applications, scan history, and every training sample you submitted — executing exact RLS rank-1 unlearning and excluding all sample IDs from future model checkpoints. This action cannot be undone."
        confirmLabel="Delete Account & Unlearn All"
        danger
        requireTypedPhrase="DELETE"
        busy={deletingAccount}
        onConfirm={handleDeleteAccountAndUnlearn}
        onClose={() => setDeleteDialogOpen(false)}
      />
    </div>
  );
};
