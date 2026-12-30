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
      <h1 className="page-title">Privacy &amp; Legal</h1>

      <div className="legal-tabs" role="tablist" aria-label="Legal sections">
        <button
          type="button"
          role="tab"
          className="legal-tab"
          aria-selected={section === 'privacy'}
          onClick={() => selectSection('privacy')}
        >
          Privacy
        </button>
        <button
          type="button"
          role="tab"
          className="legal-tab"
          aria-selected={section === 'ai-act'}
          onClick={() => selectSection('ai-act')}
        >
          Model Card
        </button>
        <button
          type="button"
          role="tab"
          className="legal-tab"
          aria-selected={section === 'mentions'}
          onClick={() => selectSection('mentions')}
        >
          Mentions légales
        </button>
        <button
          type="button"
          role="tab"
          className="legal-tab"
          aria-selected={section === 'licenses'}
          onClick={() => selectSection('licenses')}
        >
          Licenses
        </button>
      </div>

      {section === 'privacy' && (
        <article role="tabpanel" className="legal-body">
          <h2>Local-first by default</h2>
          <p>
            ImaCheck is an independent open-source media inspection tool maintained by Androtim
            (France / European Union). By default, provenance checks (C2PA, EXIF, PNG metadata) and
            on-device neural inference run strictly inside your browser. Your images and videos
            never leave your device unless you explicitly choose Deep Check or submit a labeled
            training example.
          </p>

          <h2>Ephemeral Deep Check</h2>
          <p>
            When you invoke Deep Check, EXIF-stripped bytes or video keyframe descriptors are
            processed strictly in volatile server memory (RAM) in the European Union (
            <span className="mono">europe-west1</span>, Belgium) and discarded immediately after
            returning your result. Nothing is written to disk or logged.
          </p>

          <h2>Zero tracking cookies (CNIL)</h2>
          <p>
            ImaCheck sets zero third-party advertising, behavioral, or cross-site tracking cookies.
            Browser storage is used strictly for functional preferences (theme, scan mode, local
            model weights) and authentication session tokens, exempt under CNIL Deliberation
            2020-091.
          </p>

          <h2>GDPR rights &amp; exact unlearning</h2>
          <ul>
            <li>
              <strong>Lawful bases (Art. 6):</strong> Art. 6(1)(b) for user-requested Deep Check,
              Art. 6(1)(f) for ephemeral hashed rate limiting, and Art. 6(1)(a) explicit opt-in
              consent for contributor applications and training examples.
            </li>
            <li>
              <strong>Export &amp; Erasure (Art. 15, 17 &amp; 20):</strong> Export all account data
              as JSON or delete your account anytime in Settings. Deletion triggers exact
              mathematical unlearning (Sherman-Morrison RLS rank-1 subtraction + k-NN removal +
              checkpoint exclusion) for every example you submitted.
            </li>
            <li>
              Contact: <a href="mailto:androtim2006@gmail.com">androtim2006@gmail.com</a>. You may
              also contact the French supervisory authority:{' '}
              <a href="https://www.cnil.fr" target="_blank" rel="noopener noreferrer">
                CNIL <ExternalLink size={12} />
              </a>
              .
            </li>
          </ul>
        </article>
      )}

      {section === 'ai-act' && (
        <article role="tabpanel" className="legal-body">
          <h2>EU AI Act Model Card (Regulation (EU) 2024/1689)</h2>
          <p>
            Statistical visual scores produced by ImaCheck are{' '}
            <strong>probabilistic estimates</strong>, never definitive legal proof. Cryptographic
            Content Credentials (<span className="mono">C2PA</span>) are always kept separate from
            neural probabilities.
          </p>

          <h2>How detection works</h2>
          <ul>
            <li>
              <strong>Provenance (Layer 0):</strong> Parses embedded C2PA assertions, IPTC{' '}
              <span className="mono">digitalSourceType</span>, PNG workflow metadata, and
              informational camera EXIF locally.
            </li>
            <li>
              <strong>On-device model (Layer 1):</strong> Quantized ONNX student weights verified
              via SHA-256, with an automatic deterministic local fallback when weights are not yet
              downloaded.
            </li>
            <li>
              <strong>Online analytic head (Layer 2, optional):</strong> Teacher backbone paired
              with a Recursive Least Squares + cosine k-NN online layer supporting exact
              mathematical unlearning.
            </li>
          </ul>

          <h2>Known limitations</h2>
          <ul>
            <li>
              Social platforms and screenshots routinely strip C2PA and EXIF metadata; missing
              credentials never prove authenticity.
            </li>
            <li>
              UI screenshots, memes with text overlays, 3D/game renders, and photos of physical
              screens (moiré) reduce pixel-level accuracy.
            </li>
            <li>
              Heavy recompression or newly released generators may shift results into the Uncertain
              range.
            </li>
          </ul>
        </article>
      )}

      {section === 'mentions' && (
        <article role="tabpanel" className="legal-body">
          <h2>Mentions légales (LCEN — Loi n° 2004-575)</h2>
          <div className="group-list">
            <div className="group-row">
              <span className="row-title">Éditeur</span>
              <span style={{ color: 'var(--text-secondary)', fontSize: '14px' }}>
                Androtim — Projet ImaCheck (open-source indépendant, non commercial)
              </span>
            </div>
            <div className="group-row">
              <span className="row-title">Directeur de publication</span>
              <span style={{ color: 'var(--text-secondary)', fontSize: '14px' }}>Androtim</span>
            </div>
            <div className="group-row">
              <span className="row-title">Contact &amp; RGPD</span>
              <a href="mailto:androtim2006@gmail.com" style={{ fontSize: '14px' }}>
                androtim2006@gmail.com
              </a>
            </div>
            <div className="group-row">
              <span className="row-title">Hébergement</span>
              <span style={{ color: 'var(--text-secondary)', fontSize: '14px', textAlign: 'right' }}>
                Google Cloud EMEA Limited (europe-west1, Belgique, UE) — Dublin 2, Irlande
              </span>
            </div>
            <div className="group-row">
              <span className="row-title">Licences</span>
              <span style={{ color: 'var(--text-secondary)', fontSize: '14px' }}>
                Code MIT · Poids OpenFake CC-BY-NC-4.0
              </span>
            </div>
          </div>
          <p>
            En cas de réclamation relative aux données personnelles, vous pouvez saisir la{' '}
            <a href="https://www.cnil.fr" target="_blank" rel="noopener noreferrer">
              CNIL (www.cnil.fr)
            </a>
            .
          </p>
        </article>
      )}

      {section === 'licenses' && (
        <article role="tabpanel" className="legal-body">
          <h2>ComplexDataLab/OpenFake Attribution (CC-BY-NC-4.0)</h2>
          <p>
            Model weights trained or distilled on{' '}
            <a
              href="https://huggingface.co/datasets/ComplexDataLab/OpenFake"
              target="_blank"
              rel="noopener noreferrer"
            >
              ComplexDataLab/OpenFake
            </a>{' '}
            are licensed under{' '}
            <a
              href="https://creativecommons.org/licenses/by-nc/4.0/"
              target="_blank"
              rel="noopener noreferrer"
            >
              Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0){' '}
              <ExternalLink size={12} />
            </a>
            . Non-commercial use with attribution only.
          </p>

          <h2>Open-source code &amp; terms</h2>
          <ul>
            <li>
              ImaCheck source code is licensed under the <strong>MIT License</strong>.
            </li>
            <li>
              Do not rely solely on probabilistic estimates for legal, disciplinary, or high-stakes
              decisions.
            </li>
            <li>
              Abusive scraping or deliberate label poisoning results in account suspension and
              mathematical unlearning of submitted examples.
            </li>
          </ul>
        </article>
      )}
    </div>
  );
};
