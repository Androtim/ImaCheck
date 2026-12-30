import React, { useEffect, useState } from 'react';
import { ExternalLink } from 'lucide-react';
import { useApp } from '../context/AppContext';

type LegalSection = 'privacy' | 'ai-act' | 'mentions' | 'licenses';

function sectionFromHash(hash: string): LegalSection {
  const clean = hash.replace(/^#/, '').toLowerCase();
  if (clean === 'ai-act' || clean === 'model-card') return 'ai-act';
  if (clean === 'mentions' || clean === 'mentions-legales') return 'mentions';
  if (clean === 'licenses' || clean === 'openfake' || clean === 'terms') return 'licenses';
  return 'privacy';
}

export const LegalView: React.FC = () => {
  const { urlHash, navigate } = useApp();
  const [section, setSection] = useState<LegalSection>(() => sectionFromHash(urlHash));

  useEffect(() => {
    setSection(sectionFromHash(urlHash));
  }, [urlHash]);

  const selectSection = (next: LegalSection) => {
    setSection(next);
    navigate('legal', next);
  };

  return (
    <div className="page-reading">
      <header>
        <h1 className="page-h1">Legal, Privacy &amp; Model Transparency</h1>
        <p className="legal-lede">
          European Union (GDPR / EU AI Act) &amp; French statutory disclosures.
        </p>
      </header>

      {/* Hairline Section Switcher */}
      <div className="hairline-tabs" style={{ marginTop: '24px' }}>
        <div className="hairline-tablist" role="tablist" aria-label="Legal and regulatory sections">
          <button
            type="button"
            role="tab"
            id="legal-tab-privacy"
            className="hairline-tab"
            aria-selected={section === 'privacy'}
            onClick={() => selectSection('privacy')}
          >
            Privacy (GDPR / CNIL)
          </button>
          <button
            type="button"
            role="tab"
            id="legal-tab-ai-act"
            className="hairline-tab"
            aria-selected={section === 'ai-act'}
            onClick={() => selectSection('ai-act')}
          >
            EU AI Act Model Card
          </button>
          <button
            type="button"
            role="tab"
            id="legal-tab-mentions"
            className="hairline-tab"
            aria-selected={section === 'mentions'}
            onClick={() => selectSection('mentions')}
          >
            Mentions légales
          </button>
          <button
            type="button"
            role="tab"
            id="legal-tab-licenses"
            className="hairline-tab"
            aria-selected={section === 'licenses'}
            onClick={() => selectSection('licenses')}
          >
            Licenses &amp; OpenFake
          </button>
        </div>
      </div>

      {/* Section 1: Privacy Policy (GDPR / CNIL) */}
      {section === 'privacy' && (
        <article role="tabpanel" aria-labelledby="legal-tab-privacy" className="legal-article">
        <h2>Data Minimization &amp; Local-First Default</h2>
        <p>
          ImaCheck is operated as an independent open-source media authenticity inspection tool
          maintained by Androtim (France / European Union). By default, Layer 0 provenance parsing
          (C2PA, EXIF, XMP, PNG chunks) and Layer 1 on-device neural inference execute strictly
          inside your browser. Raw photographs, camera frames, and video files never leave your
          device unless you explicitly request an online Deep Check or submit a labeled training
          specimen.
        </p>

        <h2>Ephemeral Deep Check Processing</h2>
        <p>
          When you invoke an optional online Deep Check, uploaded image bytes or extracted video
          keyframe descriptors are processed strictly in volatile server memory (RAM) located in
          the European Union (<span className="mono">europe-west1</span>, Belgium) and discarded
          immediately upon returning your verdict. Raw media sent for Deep Check is never written
          to persistent disk or logged.
        </p>

        <h2>Cookies &amp; Local Storage (CNIL Guidance)</h2>
        <p>
          ImaCheck sets <strong>zero</strong> third-party advertising, behavioral, or cross-site
          tracking cookies and integrates zero third-party analytics SDKs. Browser storage is used
          strictly for user-requested functional settings (theme preference, scan policy, custom
          server URL, cached ONNX weights) and authentication session tokens, which qualify as
          strictly necessary under CNIL Deliberation 2020-091.
        </p>

        <h2>Lawful Bases &amp; Retention (GDPR Art. 6 &amp; Art. 17)</h2>
        <ul>
          <li>
            <strong className="mono">Art. 6(1)(b)</strong> — Ephemeral Deep Check inference
            explicitly requested by the user (retained in RAM for the duration of the HTTP request
            only).
          </li>
          <li>
            <strong className="mono">Art. 6(1)(f)</strong> — Abuse prevention and quota rate
            limiting using ephemeral hashed counters (no raw IP logging).
          </li>
          <li>
            <strong className="mono">Art. 6(1)(a)</strong> — Explicit opt-in consent for Trusted
            Contributor applications and EXIF/GPS-stripped training specimens.
          </li>
        </ul>
        <p>
          Under <strong>GDPR Articles 15, 17, and 20</strong>, signed-in users can export all
          associated records in JSON format or permanently erase their account directly from{' '}
          <span className="mono">/settings</span>. Account deletion triggers{' '}
          <strong>exact mathematical unlearning</strong> (Sherman-Morrison RLS rank-1 subtraction +
          k-NN index removal + immutable checkpoint exclusion) for every specimen you submitted.
        </p>
        <p>
          For GDPR inquiries contact{' '}
          <a href="mailto:androtim2006@gmail.com">androtim2006@gmail.com</a>. You also have the
          right to lodge a complaint with the French supervisory authority:{' '}
          <a href="https://www.cnil.fr" target="_blank" rel="noopener noreferrer">
            CNIL (www.cnil.fr) <ExternalLink size={12} strokeWidth={1.5} />
          </a>
          .
        </p>
        </article>
      )}

      {/* Section 2: EU AI Act Model Card */}
      {section === 'ai-act' && (
        <article role="tabpanel" aria-labelledby="legal-tab-ai-act" className="legal-article">
        <h2>Probabilistic Disclosure (Regulation (EU) 2024/1689 — Art. 50)</h2>
        <p>
          ImaCheck provides synthetic-content provenance reading and statistical forensic
          estimation. All neural probabilities are{' '}
          <strong>advisory probabilistic indicators</strong>, never legal proof or definitive
          certification of origin. Cryptographic Content Credentials (<span className="mono">C2PA</span>)
          and statistical visual estimates are always presented separately and bound to the file’s{' '}
          <span className="mono">SHA-256</span> digest.
        </p>

        <h2>Architecture &amp; Evidence Cascade</h2>
        <ul>
          <li>
            <strong>Layer 0 (Deterministic Provenance):</strong> Parses JUMBF / C2PA assertions,
            IPTC <span className="mono">digitalSourceType</span> URIs, PNG workflow chunks, and
            informational EXIF camera hints locally in 0 ms network time.
          </li>
          <li>
            <strong>Layer 1 (On-Device Neural Backbone):</strong> Quantized{' '}
            <span className="mono">Lite</span> and <span className="mono">Standard</span> ONNX
            student checkpoints verified via SHA-256, with an automatic deterministic 64-dim local
            forensic fallback when offline weights have not been downloaded.
          </li>
          <li>
            <strong>Layer 2 (Optional Online Analytic Head):</strong> High-capacity teacher head
            paired with a Recursive Least Squares (RLS) + cosine k-NN continual learning layer
            supporting exact rank-1 mathematical unlearning.
          </li>
        </ul>

        <h2>Known Failure Modes &amp; Calibration Limits</h2>
        <ul>
          <li>
            <strong>Missing Provenance:</strong> Messaging apps, social platforms, and screenshots
            strip C2PA and EXIF metadata routinely. Absence of credentials never proves an image is
            authentic or synthetic.
          </li>
          <li>
            <strong>Domain Confounders:</strong> UI screenshots, heavily overlaid memes, 3D/game
            renders, and photos of physical screens (moiré interference) degrade pixel-forensic
            accuracy and trigger explicit caveats in the Forensic Dossier.
          </li>
          <li>
            <strong>Unseen Generators &amp; Heavy Recompression:</strong> Novel generative
            architectures or aggressive JPEG/H.264 transcoding can shift predictions toward the{' '}
            <span className="mono">UNCERTAIN (35%–72%)</span> band.
          </li>
        </ul>

        <h2>Human-in-the-Loop Governance</h2>
        <p>
          Community specimens pass through a 2-tier Trusted Contributor workflow with full audit
          logging and retroactive one-click Deny &amp; Unlearn controls in the Operations Console.
        </p>
        </article>
      )}

      {/* Section 3: Complete French Mentions légales */}
      {section === 'mentions' && (
        <article role="tabpanel" aria-labelledby="legal-tab-mentions" className="legal-article">
        <h2>Mentions légales (Loi n° 2004-575 du 21 juin 2004 — LCEN)</h2>
        <dl className="statutory-dl">
          <div className="statutory-row">
            <dt style={{ fontWeight: 600 }}>Éditeur du site</dt>
            <dd style={{ margin: 0, color: 'var(--text-secondary)' }}>
              <strong>Androtim — Projet ImaCheck</strong> (projet open-source indépendant, à but non
              lucratif / non commercial).
            </dd>
          </div>
          <div className="statutory-row">
            <dt style={{ fontWeight: 600 }}>Directeur de la publication</dt>
            <dd style={{ margin: 0, color: 'var(--text-secondary)' }}>
              Androtim (mainteneur principal du projet ImaCheck).
            </dd>
          </div>
          <div className="statutory-row">
            <dt style={{ fontWeight: 600 }}>Contact &amp; RGPD</dt>
            <dd style={{ margin: 0, color: 'var(--text-secondary)' }}>
              <a href="mailto:androtim2006@gmail.com">androtim2006@gmail.com</a> (exercice des
              droits d’accès, portabilité, effacement et désapprentissage mathématique).
            </dd>
          </div>
          <div className="statutory-row">
            <dt style={{ fontWeight: 600 }}>Hébergement</dt>
            <dd style={{ margin: 0, color: 'var(--text-secondary)' }}>
              <strong>Google Cloud EMEA Limited</strong> — région Union européenne{' '}
              <span className="mono">europe-west1</span> (Belgique), 70 Sir John Rogerson’s Quay,
              Dublin 2, D02 R296, Irlande (
              <a href="https://cloud.google.com" target="_blank" rel="noopener noreferrer">
                cloud.google.com
              </a>
              ).
            </dd>
          </div>
          <div className="statutory-row">
            <dt style={{ fontWeight: 600 }}>Propriété intellectuelle</dt>
            <dd style={{ margin: 0, color: 'var(--text-secondary)' }}>
              Code source publié sous licence <span className="mono">MIT</span>. Poids de modèles
              entraînés sur <span className="mono">ComplexDataLab/OpenFake</span> soumis à la
              licence <span className="mono">CC-BY-NC-4.0</span> (usage non commercial avec
              attribution).
            </dd>
          </div>
          <div className="statutory-row">
            <dt style={{ fontWeight: 600 }}>Données personnelles</dt>
            <dd style={{ margin: 0, color: 'var(--text-secondary)' }}>
              Traitement conforme au RGPD (UE 2016/679) et aux recommandations de la{' '}
              <a href="https://www.cnil.fr" target="_blank" rel="noopener noreferrer">
                CNIL
              </a>
              . Aucun traceur publicitaire tiers.
            </dd>
          </div>
        </dl>
        </article>
      )}

      {/* Section 4: Licenses & OpenFake CC-BY-NC-4.0 Attribution */}
      {section === 'licenses' && (
        <article role="tabpanel" aria-labelledby="legal-tab-licenses" className="legal-article">
        <h2>Dataset Attribution — ComplexDataLab/OpenFake</h2>
        <div className="panel panel-pad" style={{ display: 'grid', gap: '8px' }}>
          <span className="instrument-label">REQUIRED ATTRIBUTION · CC-BY-NC-4.0</span>
          <p style={{ color: 'var(--text)', fontSize: '14.5px' }}>
            Detection weights trained, fine-tuned, or distilled on the{' '}
            <a
              href="https://huggingface.co/datasets/ComplexDataLab/OpenFake"
              target="_blank"
              rel="noopener noreferrer"
            >
              ComplexDataLab/OpenFake
            </a>{' '}
            dataset are distributed strictly under{' '}
            <a
              href="https://creativecommons.org/licenses/by-nc/4.0/"
              target="_blank"
              rel="noopener noreferrer"
            >
              Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0){' '}
              <ExternalLink size={12} strokeWidth={1.5} />
            </a>
            .
          </p>
          <p style={{ fontSize: '13.5px', color: 'var(--text-secondary)' }}>
            Commercial use of OpenFake-derived weights is prohibited without independent retraining
            on commercially licensed datasets using ImaCheck’s modular training adapter.
          </p>
        </div>

        <h2>Software License &amp; Standards</h2>
        <ul>
          <li>
            <strong>ImaCheck Source Code:</strong> Licensed under the{' '}
            <span className="mono">MIT License</span>.
          </li>
          <li>
            <strong>Content Credentials (C2PA):</strong> Implements local parsing aligned with the
            open{' '}
            <a href="https://c2pa.org" target="_blank" rel="noopener noreferrer">
              Coalition for Content Provenance and Authenticity (C2PA)
            </a>{' '}
            specification.
          </li>
          <li>
            <strong>Terms of Acceptable Use:</strong> Do not rely solely on probabilistic visual
            estimates for legal, disciplinary, or employment decisions. Automated scraping or
            deliberate label poisoning of the contributor queue results in account suspension and
            unlearning of associated submissions.
          </li>
        </ul>
        </article>
      )}
    </div>
  );
};
