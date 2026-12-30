# EU / France GDPR, CNIL, EU AI Act & Store Compliance Guide

This document provides the compliance architecture, disclosures, legal templates, and store submission checklists for **ImaCheck**.

> **Disclaimer**: This documentation captures engineering and regulatory alignment controls and does not replace formal legal review prior to commercial launch.

---

## 1. GDPR (EU 2016/679) & CNIL (France) Alignment

### Data Controller & Hosting Residency
- **Primary Hosting Region**: Google Cloud `europe-west1` (Belgium, EU) for Cloud Run and Cloud Firestore (`imacheck-db`).
- **Data Minimization (Art. 5(1)(c))**:
  - **Layer 0 & Layer 1** run 100% locally on the user's device. Zero network transmission occurs.
  - **Layer 2 (Cloud Deep Check)** processes uploaded image bytes **strictly in ephemeral RAM** for inference and discards them immediately upon returning the HTTP response.
  - **No Raw PII Logging**: Application logs and aggregate analytics must never store raw IP addresses, user-agent fingerprints, raw images, or full page URLs.

### Lawful Basis & Consent Matrix

| Processing Activity | Lawful Basis (GDPR Art. 6) | Storage & Retention |
|---|---|---|
| Local Layer 0 / Layer 1 detection | N/A (strictly local execution) | Zero server storage |
| Explicit / Auto Layer 2 Deep Check | Art. 6(1)(b) Requested Service / User Action | Ephemeral RAM only (~seconds); zero persistence |
| Rate limiting / Abuse prevention | Art. 6(1)(f) Legitimate Interest (security) | Short-lived hashed rate-limit counters |
| Contributor Sample Submission | **Art. 6(1)(a) Explicit Consent** (opt-in checkbox) | Stored until withdrawn or unlearned |
| Zero-shot aggregate analytics | Anonymized aggregate counters | Non-PII aggregate metrics only |

### Cookies & Local Storage (CNIL Guidelines)
- **Strictly Necessary Exemption (CNIL Deliberation 2020-091)**: Local extension/app preferences (`customServerUrl`, `escalationMode`, `wifiOnlyUpdates`, cached ONNX model blobs) and authentication session tokens strictly required to deliver the user-requested service do not require a cookie banner.
- **No Third-Party Ad/Tracking Cookies**: ImaCheck uses zero ad-tech trackers, zero cross-site pixels, and zero third-party behavioral analytics SDKs.

### Right to Erasure & Exact Mathematical Unlearning (GDPR Art. 17)
- Contributors receive a **Contribution ID** upon submitting a consented sample.
- Upon an erasure request:
  1. The record and any stored artifact in the moderation queue / contributor store are deleted.
  2. The **Analytic Online Head** executes an **exact RLS rank-1 subtraction** and removes the sample's embedding from the **k-NN bank**.
  3. The Contribution ID is added to the **tombstone exclusion list** in the immutable checkpoint manifest so the next Colab LoRA rebuild permanently excludes it from the base weights.

---

## 2. EU AI Act (Regulation (EU) 2024/1689) Probabilistic Disclosures

Under EU AI Act transparency principles for AI-content detection tools:
1. **Probabilistic Framing (Mandatory)**:
   - Detection outputs must always be presented as **statistical estimates**, never as definitive legal proof.
   - Standard UI wording:
     > *"Estimated AI probability: XX% (probabilistic indicator, not definitive proof). Verified cryptographic provenance (C2PA) is shown separately when present."*
2. **Explainability Breakdown**:
   - Clearly separate **Layer 0 (Metadata/C2PA)** assertions from **Layer 1/2 (Vision Model)** scores and **SynthID** watermark status.
3. **Human-in-the-Loop Moderation**:
   - Community contributions are reviewed through the 2-tier Trusted Contributor / Moderator workflow before entering continuous learning.

---

## 3. French *Mentions légales* Template (LCEN Art. 6-III)

Customize and publish at `/legal` (`web/`) before public launch in France/EU:

```markdown
## Mentions légales

**Éditeur du site / de l'application :**
- Nom / Raison sociale : [Nom complet ou Dénomination sociale]
- Statut : [Particulier / Auto-entrepreneur / Société (forme juridique et capital)]
- Adresse : [Adresse postale ou domiciliation]
- Contact : [adresse e-mail de contact]
- Directeur de la publication : [Nom du directeur de publication]
- (Si applicable) SIRET / RCS : [Numéro d'immatriculation]

**Hébergement :**
- Hébergeur : Google Cloud EMEA Limited (Cloud Run & Cloud Firestore — région europe-west1, UE)
- Adresse : 70 Sir John Rogerson's Quay, Dublin 2, D02 R296, Irlande
- Site web : https://cloud.google.com

**Données personnelles & DPO / Contact RGPD :**
- Contact pour l'exercice des droits (accès, rectification, effacement / désapprentissage) : [e-mail RGPD]
- Politique de confidentialité : disponible sur `/privacy`.
- En cas de réclamation, vous pouvez saisir la CNIL (https://www.cnil.fr).

**Licences & Modèles :**
- Code source sous licence MIT.
- Poids de modèles entraînés sur ComplexDataLab/OpenFake soumis à la licence CC-BY-NC-4.0 (usage non commercial).
```

---

## 4. Google Play Store Compliance Checklist (`android/`)

### Prohibited APIs
- **`AccessibilityService`**: **STRICTLY FORBIDDEN**. Never declare or use `BIND_ACCESSIBILITY_SERVICE` in `AndroidManifest.xml`.

### `MediaProjection` & `UsageStatsManager` Rules
- **`MediaProjection`**:
  - Must trigger the standard Android system screen-capture consent dialog (`MediaProjectionManager.createScreenCaptureIntent()`).
  - Must run inside a `foregroundServiceType="mediaProjection"` service with a persistent, visible notification while active and an immediate Stop button.
  - Capture frames are processed **in memory** by Layer 1 ONNX (or Layer 2 only if user-requested) and discarded immediately.
- **`UsageStatsManager` (`PACKAGE_USAGE_STATS`)**:
  - Optional only; if included, must have an explicit pre-permission rationale screen explaining why app context is checked and must remain non-blocking if denied.

### Google Play Data Safety Declaration Summary
- **Images**: Collected? **No** (when using Local-First; ephemeral processing when Deep Check is explicitly triggered, unless user opts into Contributor upload).
- **App Activity / Browsing History**: **Not collected**.
- **Encryption in transit**: **Yes** (HTTPS/TLS enforced; cleartext disabled except optional explicit debug/localhost).
- **Account / Contribution Deletion**: Provide in-app & web URL for deleting contributor account and triggering exact unlearning.

---

## 5. Chrome Web Store (CWS) & Mozilla Add-ons (AMO) Checklists (`extension/`)

### Shared MV3 Security Rules
- [ ] Manifest V3 (`manifest_version: 3`) with minimal host permissions (`activeTab`, `contextMenus`, `storage`, and explicit optional host permissions if passive page scanning is enabled).
- [ ] **Zero remote code**: No `<script src="https://...">`, no `eval()`, no `new Function()`. All ONNX Runtime WASM files are bundled locally inside the extension package.
- [ ] **Shadow DOM isolation**: Inject result badges inside closed/isolated Shadow DOM roots so host page CSS/JS cannot tamper with or spoof ImaCheck badges.
- [ ] **Privacy Disclosure**: Clearly disclose that passive scanning runs locally in-browser and Layer 2 Deep Check transmits only the selected image when triggered by the user or opt-in escalation.

### Mozilla AMO Reproducible Build Checklist
Mozilla AMO reviewers require exact reproducibility when submitting bundled TypeScript/Vite/Rollup extensions:
- [ ] Tag the exact Git commit matching the uploaded `.zip`.
- [ ] Provide exact build instructions (`Node.js` version, `npm ci`, `npm --prefix extension run build:firefox`).
- [ ] Upload the clean source archive (excluding `node_modules/` and `.git/`) alongside the built `extension/dist/firefox` artifact.
- [ ] Confirm output files match deterministically without unverified post-build minifier mutations.
