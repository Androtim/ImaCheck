import { describe, expect, test } from 'bun:test';
import {
  AnalyticOnlineHead,
  IMAGENET_MEAN,
  IMAGENET_STD,
  LIGHTWEIGHT_FEATURE_DIM,
  ONNX_INPUT_SIZE,
  aggregateVideoVerdicts,
  combineVerdict,
  decodeOnnxOutputs,
  detectImageFormat,
  evaluateModelUpdatePrompt,
  extractLightweightImageFeatures,
  parseProvenance,
  rgbaToNchwFloat32,
  shouldEscalateToDeepCheck,
  stripSensitiveMetadata,
  type LocalModelState,
  type MediaType,
  type ModelManifest,
  type ProvenanceResult,
  type VideoFrameSample,
} from '../src/index.js';

const encoder = new TextEncoder();

function concatBytes(parts: ReadonlyArray<Uint8Array>): Uint8Array {
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

function u16be(v: number): Uint8Array {
  return new Uint8Array([(v >>> 8) & 0xff, v & 0xff]);
}

function u32be(v: number): Uint8Array {
  return new Uint8Array([
    (v >>> 24) & 0xff,
    (v >>> 16) & 0xff,
    (v >>> 8) & 0xff,
    v & 0xff,
  ]);
}

function u32le(v: number): Uint8Array {
  return new Uint8Array([
    v & 0xff,
    (v >>> 8) & 0xff,
    (v >>> 16) & 0xff,
    (v >>> 24) & 0xff,
  ]);
}

function makeBox(type: string, payload: Uint8Array): Uint8Array {
  return concatBytes([u32be(8 + payload.length), encoder.encode(type), payload]);
}

function makeDerX509CertStub(innerLen = 28): Uint8Array {
  // ASN.1 DER Certificate SEQUENCE (0x30 0x82 lenHi lenLo) wrapping TBSCertificate SEQUENCE (0x30 ...)
  const tbs = new Uint8Array(innerLen).fill(0xab);
  tbs[0] = 0x30;
  tbs[1] = Math.max(4, innerLen - 2);
  tbs[2] = 0xa0;
  tbs[3] = 0x03;
  tbs[4] = 0x02;
  tbs[5] = 0x01;
  tbs[6] = 0x02;
  return concatBytes([new Uint8Array([0x30, 0x82]), u16be(tbs.length), tbs]);
}

function makeCoseSign1WithX5Chain(): Uint8Array {
  // CBOR Tag 18 (0xD2) + 4-element array (0x84):
  // [0] protected bstr (5 bytes), [1] unprotected map {33 (x5chain): bstr(DER cert)}, [2] null (0xF6), [3] signature bstr (32 bytes)
  const protectedBstr = new Uint8Array([0x44, 0xa1, 0x01, 0x26, 0x00]);
  const cert = makeDerX509CertStub(32);
  const unprotectedMap = concatBytes([
    new Uint8Array([0xa1, 0x18, 0x21, 0x58, cert.length]),
    cert,
  ]);
  const detachedPayload = new Uint8Array([0xf6]);
  const sig = new Uint8Array(32).fill(0x5a);
  const sigBstr = concatBytes([new Uint8Array([0x58, sig.length]), sig]);
  return concatBytes([
    new Uint8Array([0xd2, 0x84]),
    protectedBstr,
    unprotectedMap,
    detachedPayload,
    sigBstr,
  ]);
}

function makeJumbfC2paBox(
  label: string,
  bodyText: string,
  options: { includeClaim?: boolean; includeSignature?: boolean; includeCose?: boolean; includeX509?: boolean } = {},
): Uint8Array {
  const {
    includeClaim = true,
    includeSignature = true,
    includeCose = true,
    includeX509 = true,
  } = options;
  const uuid = new Uint8Array(16).fill(0x11);
  const jumdPayload = concatBytes([
    uuid,
    new Uint8Array([0x03]),
    encoder.encode(`${label}\0`),
  ]);
  const jumd = makeBox('jumd', jumdPayload);
  const c2pa = makeBox('c2pa', encoder.encode(bodyText));
  const children: Uint8Array[] = [jumd, c2pa];

  if (includeClaim) {
    children.push(makeBox('c2cl', encoder.encode(`claim:${bodyText}`)));
  }

  if (includeSignature) {
    if (includeCose && includeX509) {
      children.push(makeBox('c2cs', makeCoseSign1WithX5Chain()));
    } else if (includeCose && !includeX509) {
      // COSE_Sign1 structure without any X.509 cert / x5chain
      const coseNoCert = new Uint8Array([
        0xd2, 0x84, 0x41, 0x00, 0xa0, 0xf6, 0x48, 1, 2, 3, 4, 5, 6, 7, 8,
      ]);
      children.push(makeBox('c2cs', coseNoCert));
    } else {
      children.push(makeBox('c2cs', encoder.encode('unsigned-placeholder')));
    }
  }

  return makeBox('jumb', concatBytes(children));
}

function makeJpegSegment(marker: number, payload: Uint8Array): Uint8Array {
  return concatBytes([
    new Uint8Array([0xff, marker]),
    u16be(2 + payload.length),
    payload,
  ]);
}

function makeMinimalJpeg(extraSegments: Uint8Array[] = []): Uint8Array {
  const soi = new Uint8Array([0xff, 0xd8]);
  const app0 = makeJpegSegment(
    0xe0,
    concatBytes([encoder.encode('JFIF\0'), new Uint8Array([1, 1, 0, 0, 1, 0, 1, 0, 0])]),
  );
  const dqt = makeJpegSegment(0xdb, new Uint8Array(65).fill(1));
  const sof0 = makeJpegSegment(
    0xc0,
    new Uint8Array([8, 0, 8, 0, 8, 1, 1, 0x11, 0]),
  );
  const sosAndPixels = new Uint8Array([
    0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00, 0xaa, 0xbb, 0xcc,
    0xff, 0xd9,
  ]);

  return concatBytes([soi, app0, ...extraSegments, dqt, sof0, sosAndPixels]);
}

function makePngChunk(type: string, data: Uint8Array): Uint8Array {
  const crc = new Uint8Array([0xde, 0xad, 0xbe, 0xef]); // dummy CRC for parser tests
  return concatBytes([u32be(data.length), encoder.encode(type), data, crc]);
}

function makeMinimalPng(extraChunks: Uint8Array[] = []): Uint8Array {
  const sig = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const ihdr = makePngChunk(
    'IHDR',
    new Uint8Array([0, 0, 0, 8, 0, 0, 0, 8, 8, 2, 0, 0, 0]),
  );
  const idat = makePngChunk('IDAT', new Uint8Array([0x78, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01]));
  const iend = makePngChunk('IEND', new Uint8Array(0));
  return concatBytes([sig, ihdr, ...extraChunks, idat, iend]);
}

function makeRiffChunk(fourCC: string, data: Uint8Array): Uint8Array {
  const pad = data.length & 1 ? new Uint8Array([0]) : new Uint8Array(0);
  return concatBytes([encoder.encode(fourCC), u32le(data.length), data, pad]);
}

function makeMinimalWebP(extraChunks: Uint8Array[] = [], withVp8x = false): Uint8Array {
  const chunks: Uint8Array[] = [];
  if (withVp8x) {
    // VP8X flags: EXIF (0x08) | XMP (0x04)
    chunks.push(
      makeRiffChunk(
        'VP8X',
        new Uint8Array([0x0c, 0, 0, 0, 7, 0, 0, 7, 0, 0]),
      ),
    );
  }
  chunks.push(...extraChunks);
  chunks.push(makeRiffChunk('VP8 ', new Uint8Array([0x30, 0x01, 0x00, 0x9d, 0x01, 0x2a, 8, 0, 8, 0])));

  const body = concatBytes(chunks);
  return concatBytes([
    encoder.encode('RIFF'),
    u32le(4 + body.length),
    encoder.encode('WEBP'),
    body,
  ]);
}

function makeTiffExif(make: string, model: string, software?: string): Uint8Array {
  // Little-endian TIFF with IFD0 at offset 8
  const entries: Array<{ tag: number; str: string }> = [
    { tag: 0x010f, str: `${make}\0` },
    { tag: 0x0110, str: `${model}\0` },
  ];
  if (software) entries.push({ tag: 0x0131, str: `${software}\0` });

  const ifdHeaderSize = 2 + entries.length * 12 + 4;
  let dataOffset = 8 + ifdHeaderSize;
  const strPayloads: Uint8Array[] = [];
  const ifdBytes: Uint8Array[] = [new Uint8Array([entries.length, 0])];

  for (const e of entries) {
    const raw = encoder.encode(e.str);
    const entry = new Uint8Array(12);
    entry[0] = e.tag & 0xff;
    entry[1] = (e.tag >>> 8) & 0xff;
    entry[2] = 2; // ASCII
    entry[3] = 0;
    entry.set(u32le(raw.length), 4);
    if (raw.length <= 4) {
      entry.set(raw, 8);
    } else {
      entry.set(u32le(dataOffset), 8);
      strPayloads.push(raw);
      dataOffset += raw.length;
    }
    ifdBytes.push(entry);
  }
  ifdBytes.push(u32le(0)); // next IFD = 0

  const tiffHeader = new Uint8Array([0x49, 0x49, 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00]);
  return concatBytes([
    encoder.encode('Exif\0\0'),
    tiffHeader,
    ...ifdBytes,
    ...strPayloads,
  ]);
}

describe('provenance parser & metadata stripper', () => {
  test('detects JPEG APP11 C2PA JUMBF with c2cl + c2cs COSE_Sign1 + X.509 DER structure', () => {
    const jumb = makeJumbfC2paBox(
      'c2pa.manifest',
      'claim_generator=OpenAI DALL-E 3 actions=c2pa.ai_generated digitalSourceType=trainedAlgorithmicMedia',
    );
    // JPEG-XT APP11 prefix: 'JP' + En(2) + Z(4)
    const app11Payload = concatBytes([
      encoder.encode('JP'),
      new Uint8Array([0, 1, 0, 0, 0, 1]),
      jumb,
    ]);
    const jpeg = makeMinimalJpeg([makeJpegSegment(0xeb, app11Payload)]);

    expect(detectImageFormat(jpeg)).toBe('jpeg');
    const res = parseProvenance(jpeg);
    expect(res.format).toBe('jpeg');
    expect(res.hasC2pa).toBe(true);
    expect(res.c2paSignatureStatus).toBe('signed_structure_present');
    expect(res.hasVerifiedAiProvenance).toBe(true);
    expect(res.c2paClaims).toContain('c2pa.ai_generated');
    expect(res.c2paClaims).toContain('trainedAlgorithmicMedia');
    expect(res.generators).toContain('OpenAI');

    const verdict = combineVerdict(res, { aiProbability: 0.12, mediaType: 'photo' });
    expect(verdict.band).toBe('VERIFIED_AI');
    expect(verdict.caveats.some((c) => /CA trust\/revocation/i.test(c))).toBe(true);
  });

  test('detects PNG caBX C2PA and distinguishes camera C2PA from AI C2PA', () => {
    const aiCabx = makePngChunk(
      'caBX',
      makeJumbfC2paBox(
        'c2pa',
        'Adobe Firefly compositeWithTrainedAlgorithmicMedia',
      ),
    );
    const aiPng = makeMinimalPng([aiCabx]);
    const aiRes = parseProvenance(aiPng);
    expect(aiRes.hasC2pa).toBe(true);
    expect(aiRes.c2paSignatureStatus).toBe('signed_structure_present');
    expect(aiRes.hasVerifiedAiProvenance).toBe(true);
    expect(aiRes.generators).toContain('Adobe Firefly');

    const cameraCabx = makePngChunk(
      'caBX',
      makeJumbfC2paBox('c2pa', 'Leica M11-P digitalCapture c2pa.created'),
    );
    const cameraPng = makeMinimalPng([cameraCabx]);
    const camRes = parseProvenance(cameraPng);
    expect(camRes.hasC2pa).toBe(true);
    expect(camRes.c2paSignatureStatus).toBe('signed_structure_present');
    expect(camRes.hasVerifiedAiProvenance).toBe(false);
    expect(camRes.cameraHints).toContain('Leica');
  });

  test('detects WebP C2PA RIFF chunk with signed structure', () => {
    const webp = makeMinimalWebP([
      makeRiffChunk(
        'C2PA',
        makeJumbfC2paBox('c2pa', 'Google Imagen trainedAlgorithmicMedia'),
      ),
    ]);
    expect(detectImageFormat(webp)).toBe('webp');
    const res = parseProvenance(webp);
    expect(res.hasC2pa).toBe(true);
    expect(res.c2paSignatureStatus).toBe('signed_structure_present');
    expect(res.hasVerifiedAiProvenance).toBe(true);
    expect(res.generators).toContain('Google Imagen');
  });

  test('rejects unsigned JUMBF C2PA containers and spoofed bare trainedAlgorithmicMedia strings from VERIFIED_AI', () => {
    // 1. JUMBF C2PA box missing c2cs signature box
    const noSigJpeg = makeMinimalJpeg([
      makeJpegSegment(
        0xeb,
        makeJumbfC2paBox('c2pa.manifest', 'OpenAI trainedAlgorithmicMedia', {
          includeClaim: true,
          includeSignature: false,
        }),
      ),
    ]);
    const noSigRes = parseProvenance(noSigJpeg);
    expect(noSigRes.hasC2pa).toBe(true);
    expect(noSigRes.c2paSignatureStatus).toBe('unsigned_claim_only');
    expect(noSigRes.hasVerifiedAiProvenance).toBe(false);
    expect(noSigRes.hasStrongAiMetadata).toBe(false);
    const noSigVerdict = combineVerdict(noSigRes, { aiProbability: 0.15, mediaType: 'photo' });
    expect(noSigVerdict.band).toBe('LIKELY_REAL');
    expect(noSigVerdict.caveats.some((c) => /COSE_Sign1/i.test(c))).toBe(true);

    // 2. JUMBF C2PA with c2cl + c2cs + COSE_Sign1 but missing X.509 DER cert
    const noCertPng = makeMinimalPng([
      makePngChunk(
        'caBX',
        makeJumbfC2paBox('c2pa', 'OpenAI c2pa.ai_generated', {
          includeClaim: true,
          includeSignature: true,
          includeCose: true,
          includeX509: false,
        }),
      ),
    ]);
    const noCertRes = parseProvenance(noCertPng);
    expect(noCertRes.c2paSignatureStatus).toBe('unsigned_claim_only');
    expect(noCertRes.hasVerifiedAiProvenance).toBe(false);
    expect(combineVerdict(noCertRes, { aiProbability: 0.2 }).band).toBe('LIKELY_REAL');

    // 3. Spoofed bare "trainedAlgorithmicMedia" string in plain bytes without JUMBF/COSE signature
    const spoofedPlainBytes = encoder.encode('hello world trainedAlgorithmicMedia OpenAI');
    const plainRes = parseProvenance(spoofedPlainBytes);
    expect(plainRes.format).toBe('unknown');
    expect(plainRes.hasC2pa).toBe(false);
    expect(plainRes.c2paSignatureStatus).toBe('unsigned_claim_only');
    expect(plainRes.hasVerifiedAiProvenance).toBe(false);
    expect(plainRes.hasStrongAiMetadata).toBe(false);
    const plainVerdict = combineVerdict(plainRes, { aiProbability: 0.12 });
    expect(plainVerdict.band).not.toBe('VERIFIED_AI');
    expect(plainVerdict.band).toBe('LIKELY_REAL');

    // 4. Spoofed bare "trainedAlgorithmicMedia" pasted into JPEG COM comment bytes
    const spoofedComJpeg = makeMinimalJpeg([
      makeJpegSegment(0xfe, encoder.encode('trainedAlgorithmicMedia c2pa.ai_generated')),
    ]);
    const comRes = parseProvenance(spoofedComJpeg);
    expect(comRes.c2paSignatureStatus).toBe('unsigned_claim_only');
    expect(comRes.hasVerifiedAiProvenance).toBe(false);
    expect(comRes.hasStrongAiMetadata).toBe(false);
    expect(combineVerdict(comRes, { aiProbability: 0.1 }).band).toBe('LIKELY_REAL');
  });

  test('detects ComfyUI, Automatic1111, and Midjourney explicit PNG parameter chunks as VERIFIED_AI', () => {
    const comfyPrompt = JSON.stringify({
      '3': { class_type: 'KSampler', inputs: { steps: 25, cfg: 7.0 } },
      '4': { class_type: 'CheckpointLoaderSimple', inputs: { ckpt_name: 'flux.safetensors' } },
    });
    const tEXtChunk = makePngChunk(
      'tEXt',
      encoder.encode(`prompt\0${comfyPrompt}`),
    );
    const pngComfy = makeMinimalPng([tEXtChunk]);
    const comfyRes = parseProvenance(pngComfy);
    expect(comfyRes.c2paSignatureStatus).toBe('none');
    expect(comfyRes.hasStrongAiMetadata).toBe(true);
    expect(comfyRes.generators).toContain('ComfyUI');
    expect(comfyRes.pngTextEntries['prompt']).toContain('KSampler');
    expect(combineVerdict(comfyRes, { aiProbability: 0.15 }).band).toBe('VERIFIED_AI');

    const a1111Text =
      'a cat astronaut\nNegative prompt: blurry\nSteps: 30, Sampler: Euler a, CFG scale: 7, Seed: 12345';
    const iTXtChunk = makePngChunk(
      'iTXt',
      encoder.encode(`parameters\0\x00\x00\0\0${a1111Text}`),
    );
    const pngA1111 = makeMinimalPng([iTXtChunk]);
    const a1111Res = parseProvenance(pngA1111);
    expect(a1111Res.hasStrongAiMetadata).toBe(true);
    expect(a1111Res.generators).toContain('Automatic1111');
    expect(combineVerdict(a1111Res, { aiProbability: 0.15 }).band).toBe('VERIFIED_AI');

    const mjChunk = makePngChunk(
      'tEXt',
      encoder.encode('Description\0cyberpunk skyline --ar 16:9 --v 6 Job ID: 1234-abcd'),
    );
    const mjRes = parseProvenance(makeMinimalPng([mjChunk]));
    expect(mjRes.hasStrongAiMetadata).toBe(true);
    expect(mjRes.generators).toContain('Midjourney');
    expect(combineVerdict(mjRes, { aiProbability: 0.15 }).band).toBe('VERIFIED_AI');
  });

  test('treats unsigned IPTC XMP DigitalSourceType trainedAlgorithmicMedia as unsigned_claim_only and keeps EXIF camera hints', () => {
    const xmpXml =
      'http://ns.adobe.com/xap/1.0/\0' +
      '<x:xmpmeta><rdf:RDF><rdf:Description iptcExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia" xmp:CreatorTool="Midjourney v6"/></rdf:RDF></x:xmpmeta>';
    const exif = makeTiffExif('SONY', 'ILCE-7RM5', 'Adobe Lightroom');
    const jpeg = makeMinimalJpeg([
      makeJpegSegment(0xe1, encoder.encode(xmpXml)),
      makeJpegSegment(0xe1, exif),
    ]);

    const res = parseProvenance(jpeg);
    expect(res.c2paSignatureStatus).toBe('unsigned_claim_only');
    expect(res.hasStrongAiMetadata).toBe(false);
    expect(res.hasVerifiedAiProvenance).toBe(false);
    expect(res.generators).toContain('Midjourney');
    expect(res.cameraHints.some((c) => c.includes('SONY'))).toBe(true);
    expect(combineVerdict(res, { aiProbability: 0.2 }).band).toBe('LIKELY_REAL');
  });

  test('strips sensitive metadata cleanly across JPEG, PNG, and WebP while preserving pixel payloads', () => {
    // JPEG: APP1 (EXIF+GPS), APP2, APP13, COM should all be stripped; SOS + EOI preserved
    const exif = makeTiffExif('Google', 'Pixel 9 Pro');
    const xmp = encoder.encode(
      'http://ns.adobe.com/xap/1.0/\0<x:xmpmeta iptcExt:DigitalSourceType="trainedAlgorithmicMedia"/>',
    );
    const jpeg = makeMinimalJpeg([
      makeJpegSegment(0xe1, exif),
      makeJpegSegment(0xe1, xmp),
      makeJpegSegment(0xe2, encoder.encode('ICC_PROFILE_DATA')),
      makeJpegSegment(0xed, encoder.encode('Photoshop 3.0 GPS')),
      makeJpegSegment(0xfe, encoder.encode('Secret user comment')),
    ]);

    const strippedJpeg = stripSensitiveMetadata(jpeg);
    expect(detectImageFormat(strippedJpeg)).toBe('jpeg');
    expect(strippedJpeg.length).toBeLessThan(jpeg.length);
    const postJpeg = parseProvenance(strippedJpeg);
    expect(postJpeg.cameraHints.length).toBe(0);
    expect(postJpeg.hasStrongAiMetadata).toBe(false);
    // Verify SOS pixel bytes (0xAA 0xBB 0xCC 0xFF 0xD9) are intact at end
    expect(Array.from(strippedJpeg.slice(-5))).toEqual([0xaa, 0xbb, 0xcc, 0xff, 0xd9]);

    // PNG: strip tEXt, iTXt, eXIf, caBX, tIME while preserving IHDR, tRNS, IDAT, IEND
    const tRns = makePngChunk('tRNS', new Uint8Array([0, 0, 0]));
    const png = makeMinimalPng([
      tRns,
      makePngChunk('tEXt', encoder.encode('parameters\0Steps: 20')),
      makePngChunk('eXIf', makeTiffExif('Canon', 'EOS R5').subarray(6)),
      makePngChunk('tIME', new Uint8Array(7).fill(1)),
    ]);
    const strippedPng = stripSensitiveMetadata(png);
    expect(detectImageFormat(strippedPng)).toBe('png');
    const postPng = parseProvenance(strippedPng);
    expect(postPng.hasStrongAiMetadata).toBe(false);
    expect(Object.keys(postPng.pngTextEntries).length).toBe(0);
    // Stripped PNG should match a clean PNG containing only IHDR + tRNS + IDAT + IEND
    expect(strippedPng).toEqual(makeMinimalPng([tRns]));

    // WebP: strip EXIF, XMP, C2PA and clear VP8X EXIF/XMP bits
    const webp = makeMinimalWebP(
      [
        makeRiffChunk('EXIF', makeTiffExif('Leica', 'Q3')),
        makeRiffChunk('XMP ', encoder.encode('<x:xmpmeta DigitalSourceType="trainedAlgorithmicMedia"/>')),
        makeRiffChunk('C2PA', makeJumbfC2paBox('c2pa', 'OpenAI c2pa.ai_generated')),
      ],
      true,
    );
    const strippedWebp = stripSensitiveMetadata(webp);
    expect(detectImageFormat(strippedWebp)).toBe('webp');
    const postWebp = parseProvenance(strippedWebp);
    expect(postWebp.hasC2pa).toBe(false);
    expect(postWebp.hasStrongAiMetadata).toBe(false);
    expect(postWebp.cameraHints.length).toBe(0);
  });
});

describe('calibrated verdict engine & deep check escalation', () => {
  const emptyProv: ProvenanceResult = {
    format: 'jpeg',
    hasC2pa: false,
    hasVerifiedAiProvenance: false,
    hasStrongAiMetadata: false,
    c2paClaims: [],
    generators: [],
    cameraHints: [],
    pngTextEntries: {},
    signals: [],
    summary: 'None',
  };

  test('calibrates 4-state verdict thresholds and VERIFIED_AI overrides', () => {
    const likelyReal = combineVerdict(emptyProv, { aiProbability: 0.2, mediaType: 'photo' });
    expect(likelyReal.band).toBe('LIKELY_REAL');

    const uncertain = combineVerdict(emptyProv, { aiProbability: 0.55, mediaType: 'photo' });
    expect(uncertain.band).toBe('UNCERTAIN');
    expect(uncertain.caveats.length).toBeGreaterThan(0);

    const likelyAi = combineVerdict(emptyProv, { aiProbability: 0.72, mediaType: 'photo' });
    expect(likelyAi.band).toBe('LIKELY_AI');

    const verifiedC2pa = combineVerdict(
      { ...emptyProv, hasC2pa: true, hasVerifiedAiProvenance: true, generators: ['OpenAI'] },
      { aiProbability: 0.15, mediaType: 'photo' },
    );
    expect(verifiedC2pa.band).toBe('VERIFIED_AI');
    expect(verifiedC2pa.aiProbability).toBeGreaterThanOrEqual(0.95);

    const verifiedSynthId = combineVerdict(
      emptyProv,
      { aiProbability: 0.4, mediaType: 'photo' },
      { aiProbability: 0.8, confidence: 0.9, hasSynthId: true, synthIdConfidence: 0.98 },
    );
    expect(verifiedSynthId.band).toBe('VERIFIED_AI');
  });

  test('adds honest caveats for art_3d_game, photo_of_screen, screenshot_ui, and EXIF camera hints', () => {
    const artVerdict = combineVerdict(emptyProv, { aiProbability: 0.75, mediaType: 'art_3d_game' });
    expect(artVerdict.caveats.some((c) => /3D renders|video game/i.test(c))).toBe(true);

    const screenVerdict = combineVerdict(emptyProv, { aiProbability: 0.5, mediaType: 'photo_of_screen' });
    expect(screenVerdict.caveats.some((c) => /screen|moir/i.test(c))).toBe(true);

    const uiVerdict = combineVerdict(emptyProv, { aiProbability: 0.6, mediaType: 'screenshot_ui' });
    expect(uiVerdict.caveats.some((c) => /UI screenshots/i.test(c))).toBe(true);

    const camVerdict = combineVerdict(
      { ...emptyProv, cameraHints: ['Leica'] },
      { aiProbability: 0.2, mediaType: 'photo' },
    );
    expect(camVerdict.band).toBe('LIKELY_REAL');
    expect(camVerdict.caveats.some((c) => /does not prove/i.test(c))).toBe(true);
  });

  test('implements Local-first / Auto-uncertain / Auto-always with offline & quota fallback', () => {
    const uncertain = combineVerdict(emptyProv, { aiProbability: 0.5 });
    const confidentReal = combineVerdict(emptyProv, { aiProbability: 0.1 });

    expect(shouldEscalateToDeepCheck('local_first', uncertain, true, 10).shouldEscalate).toBe(false);
    expect(shouldEscalateToDeepCheck('auto_uncertain', uncertain, true, 10).shouldEscalate).toBe(true);
    expect(shouldEscalateToDeepCheck('auto_uncertain', confidentReal, true, 10).shouldEscalate).toBe(false);
    expect(shouldEscalateToDeepCheck('auto_always', confidentReal, true, 10).shouldEscalate).toBe(true);

    // Offline & quota fallbacks
    const offline = shouldEscalateToDeepCheck('auto_always', uncertain, false, 10);
    expect(offline.shouldEscalate).toBe(false);
    expect(offline.reason).toBe('offline_fallback');

    const noQuota = shouldEscalateToDeepCheck('auto_always', uncertain, true, 0);
    expect(noQuota.shouldEscalate).toBe(false);
    expect(noQuota.reason).toBe('quota_exhausted_fallback');
  });
});

describe('smart 12h / 5-update model update prompt policy', () => {
  const manifest: ModelManifest = {
    version: '1.0.6',
    tier: 'standard',
    sequenceNumber: 6,
    sizeBytes: 18_500_000,
    releasedAtMs: 1_700_000_000_000,
  };

  const hourMs = 3_600_000;
  const now = 1_700_100_000_000;

  test('enforces 12h cooldown, 5-update override, version dismissal, Wi-Fi preference, and manual metadata', () => {
    const upToDate: LocalModelState = {
      installedVersion: '1.0.6',
      installedSequence: 6,
      tier: 'standard',
      lastPromptedAtMs: null,
      dismissedVersion: null,
      wifiOnly: false,
    };
    expect(evaluateModelUpdatePrompt(upToDate, manifest, now).shouldPrompt).toBe(false);

    // 2 updates behind, prompted 3h ago -> cooldown active
    const cooldownActive: LocalModelState = {
      installedVersion: '1.0.4',
      installedSequence: 4,
      tier: 'standard',
      lastPromptedAtMs: now - 3 * hourMs,
      dismissedVersion: null,
      wifiOnly: false,
    };
    const resCooldown = evaluateModelUpdatePrompt(cooldownActive, manifest, now);
    expect(resCooldown.shouldPrompt).toBe(false);
    expect(resCooldown.reason).toBe('cooldown_active');
    expect(resCooldown.canDownloadManually).toBe(true);
    expect(resCooldown.manualDownload.sizeBytes).toBe(18_500_000);
    expect(resCooldown.manualDownload.updatesBehind).toBe(2);

    // 2 updates behind, prompted 12.5h ago -> prompts
    const cooldownElapsed: LocalModelState = {
      ...cooldownActive,
      lastPromptedAtMs: now - 12.5 * hourMs,
    };
    const resElapsed = evaluateModelUpdatePrompt(cooldownElapsed, manifest, now);
    expect(resElapsed.shouldPrompt).toBe(true);
    expect(resElapsed.reason).toBe('cooldown_elapsed');

    // 5 updates behind, prompted 1h ago -> prompts anyway
    const farBehind: LocalModelState = {
      ...cooldownActive,
      installedVersion: '1.0.1',
      installedSequence: 1,
      lastPromptedAtMs: now - 1 * hourMs,
    };
    const resBehind = evaluateModelUpdatePrompt(farBehind, manifest, now);
    expect(resBehind.shouldPrompt).toBe(true);
    expect(resBehind.reason).toBe('updates_behind_threshold');

    // Dismissed for exact version -> does not prompt, manual download still exposed
    const dismissed: LocalModelState = {
      ...farBehind,
      dismissedVersion: '1.0.6',
    };
    const resDismissed = evaluateModelUpdatePrompt(dismissed, manifest, now);
    expect(resDismissed.shouldPrompt).toBe(false);
    expect(resDismissed.reason).toBe('dismissed_version');
    expect(resDismissed.canDownloadManually).toBe(true);

    // Wi-Fi only respected when off Wi-Fi
    const offWifi: LocalModelState = {
      ...farBehind,
      wifiOnly: true,
      isOnWifi: false,
    };
    const resWifi = evaluateModelUpdatePrompt(offWifi, manifest, now);
    expect(resWifi.shouldPrompt).toBe(false);
    expect(resWifi.reason).toBe('wifi_required');
    expect(resWifi.manualDownload.version).toBe('1.0.6');
  });
});

describe('AnalyticOnlineHead exact unlearning & lightweight image features', () => {
  function deterministicVec(seed: number, dim = 64): number[] {
    const out = new Array<number>(dim);
    let x = seed + 1;
    for (let i = 0; i < dim; i++) {
      x = (x * 1664525 + 1013904223) >>> 0;
      out[i] = ((x / 0xffffffff) - 0.5) * 2;
    }
    return out;
  }

  test('addSample + unlearnSample restores baseline weights and predictions within 1e-6', () => {
    const head = new AnalyticOnlineHead(64, { lambda: 1.0 });
    const query = deterministicVec(99);
    const sample1 = deterministicVec(1);
    const sample2 = deterministicVec(2);
    const sample3 = deterministicVec(3);

    const baseWeights = head.getWeights();
    const basePred = head.predict(query, 0.42);

    // Add one sample and verify prediction changes
    head.addSample('s1', sample1, 1);
    expect(head.size).toBe(1);
    const adaptedPred = head.predict(sample1, 0.42);
    expect(adaptedPred.aiProbability).toBeGreaterThan(0.65);

    // Unlearn and verify exact restoration to baseline
    expect(head.unlearnSample('s1')).toBe(true);
    expect(head.size).toBe(0);
    const restoredWeights = head.getWeights();
    for (let i = 0; i < baseWeights.length; i++) {
      expect(Math.abs(restoredWeights[i]! - baseWeights[i]!)).toBeLessThan(1e-6);
    }
    const restoredPred = head.predict(query, 0.42);
    expect(Math.abs(restoredPred.aiProbability - basePred.aiProbability)).toBeLessThan(1e-6);

    // Multi-sample partial unlearning matches a reference head trained without the unlearned sample
    const reference = new AnalyticOnlineHead(64, { lambda: 1.0 });
    reference.addSample('s1', sample1, 1);
    reference.addSample('s3', sample3, 0);

    head.addSample('s1', sample1, 1);
    head.addSample('s2', sample2, 1);
    head.addSample('s3', sample3, 0);
    expect(head.unlearnSample('s2')).toBe(true);

    const wActual = head.getWeights();
    const wRef = reference.getWeights();
    for (let i = 0; i < wRef.length; i++) {
      expect(Math.abs(wActual[i]! - wRef[i]!)).toBeLessThan(1e-6);
    }

    const pActual = head.predict(query, 0.42);
    const pRef = reference.predict(query, 0.42);
    expect(Math.abs(pActual.aiProbability - pRef.aiProbability)).toBeLessThan(1e-6);
    expect(Math.abs(pActual.ridgeProbability - pRef.ridgeProbability)).toBeLessThan(1e-6);
  });

  test('serializes and deserializes identically including subsequent unlearning', () => {
    const head = new AnalyticOnlineHead(16, { lambda: 0.5, topK: 3 });
    const a = deterministicVec(10, 16);
    const b = deterministicVec(20, 16);
    const q = deterministicVec(30, 16);

    head.addSample('a', a, 1);
    head.addSample('b', b, 0);

    const json = JSON.stringify(head.serialize());
    const restored = AnalyticOnlineHead.deserialize(json);

    expect(restored.size).toBe(2);
    expect(restored.predict(q, 0.5).aiProbability).toBeCloseTo(
      head.predict(q, 0.5).aiProbability,
      10,
    );

    restored.unlearnSample('a');
    head.unlearnSample('a');
    expect(restored.predict(q, 0.5).aiProbability).toBeCloseTo(
      head.predict(q, 0.5).aiProbability,
      10,
    );
  });

  test('extractLightweightImageFeatures produces deterministic 64-dim forensic vectors', () => {
    const w = 32;
    const h = 32;
    const smoothRgba = new Uint8Array(w * h * 4);
    const blockedRgba = new Uint8Array(w * h * 4);

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 4;
        // Smooth gradient
        const grad = Math.floor(((x + y) / (w + h)) * 255);
        smoothRgba[idx] = grad;
        smoothRgba[idx + 1] = grad;
        smoothRgba[idx + 2] = grad;
        smoothRgba[idx + 3] = 255;

        // 8x8 blocked pattern with color noise
        const blockVal = ((Math.floor(x / 8) + Math.floor(y / 8)) % 2) * 180 + 30;
        blockedRgba[idx] = blockVal;
        blockedRgba[idx + 1] = (blockVal + ((x * 7) % 30)) & 0xff;
        blockedRgba[idx + 2] = (blockVal + ((y * 11) % 30)) & 0xff;
        blockedRgba[idx + 3] = 255;
      }
    }

    const f1 = extractLightweightImageFeatures(smoothRgba, w, h);
    const f1Repeat = extractLightweightImageFeatures(smoothRgba, w, h);
    const f2 = extractLightweightImageFeatures(blockedRgba, w, h);

    expect(f1.length).toBe(LIGHTWEIGHT_FEATURE_DIM);
    expect(f2.length).toBe(LIGHTWEIGHT_FEATURE_DIM);
    expect(Array.from(f1)).toEqual(Array.from(f1Repeat));
    for (let i = 0; i < LIGHTWEIGHT_FEATURE_DIM; i++) {
      expect(Number.isFinite(f1[i]!)).toBe(true);
      expect(Number.isFinite(f2[i]!)).toBe(true);
    }
    // 8x8 blockiness metric (index 52) should be noticeably larger on the 8x8 blocked image
    expect(f2[52]!).toBeGreaterThan(f1[52]!);
  });
});

describe('video temporal aggregation (aggregateVideoVerdicts)', () => {
  const emptyProv: ProvenanceResult = {
    format: 'unknown',
    hasC2pa: false,
    hasVerifiedAiProvenance: false,
    hasStrongAiMetadata: false,
    c2paClaims: [],
    generators: [],
    cameraHints: [],
    pngTextEntries: {},
    signals: [],
    summary: 'None',
  };

  function makeFrame(
    frameIndex: number,
    timestampSec: number,
    aiProbability: number,
    mediaType: MediaType = 'photo',
    provOverride?: Partial<ProvenanceResult>,
  ): VideoFrameSample {
    const prov = provOverride ? { ...emptyProv, ...provOverride } : emptyProv;
    return {
      frameIndex,
      timestampSec,
      aiProbability,
      mediaType,
      verdict: combineVerdict(prov, { aiProbability, mediaType }),
    };
  }

  test('handles empty frames cleanly (UNCERTAIN without provenance, VERIFIED_AI with C2PA)', () => {
    const emptyRes = aggregateVideoVerdicts([]);
    expect(emptyRes.verdict).toBe('UNCERTAIN');
    expect(emptyRes.frameCount).toBe(0);
    expect(emptyRes.suspiciousSegments).toEqual([]);
    expect(emptyRes.confidence).toBe(0);

    const verifiedEmpty = aggregateVideoVerdicts([], {
      ...emptyProv,
      hasC2pa: true,
      hasVerifiedAiProvenance: true,
      generators: ['OpenAI'],
    });
    expect(verifiedEmpty.verdict).toBe('VERIFIED_AI');
    expect(verifiedEmpty.aiProbability).toBeGreaterThanOrEqual(0.95);
  });

  test('classifies all-real video as LIKELY_REAL and resists 1 noisy outlier frame', () => {
    const allReal = [0.1, 0.12, 0.08, 0.15, 0.11, 0.09, 0.14, 0.13].map((p, i) =>
      makeFrame(i, i * 1.0, p),
    );
    const resReal = aggregateVideoVerdicts(allReal);
    expect(resReal.verdict).toBe('LIKELY_REAL');
    expect(resReal.aiProbability).toBeLessThan(0.35);
    expect(resReal.suspiciousSegments).toEqual([]);

    // 1 isolated noisy spike out of 10 frames should remain LIKELY_REAL due to trimmed mean + no consecutive bonus
    const oneSpike = [0.1, 0.11, 0.12, 0.85, 0.09, 0.12, 0.1, 0.11, 0.13, 0.1].map(
      (p, i) => makeFrame(i, i * 1.0, p),
    );
    const resSpike = aggregateVideoVerdicts(oneSpike);
    expect(resSpike.verdict).toBe('LIKELY_REAL');
    expect(resSpike.aiProbability).toBeLessThan(0.35);
    expect(resSpike.suspiciousSegments.length).toBe(1);
    expect(resSpike.suspiciousSegments[0]).toEqual({
      startSec: 3,
      endSec: 3,
      peakAiProbability: 0.85,
    });
  });

  test('classifies all-AI video as LIKELY_AI and catches spliced partial-AI clips', () => {
    const allAi = [0.85, 0.9, 0.88, 0.92, 0.86, 0.91].map((p, i) =>
      makeFrame(i, i * 0.5, p),
    );
    const resAi = aggregateVideoVerdicts(allAi);
    expect(resAi.verdict).toBe('LIKELY_AI');
    expect(resAi.aiProbability).toBeGreaterThanOrEqual(0.72);
    expect(resAi.suspiciousSegments).toEqual([
      { startSec: 0, endSec: 2.5, peakAiProbability: 0.92 },
    ]);

    // Spliced AI clip (frames 4..6 out of 10) inside mostly real footage, passed out of order
    const splicedProbs = [0.12, 0.1, 0.11, 0.14, 0.9, 0.93, 0.89, 0.11, 0.1, 0.12];
    const splicedFrames = splicedProbs
      .map((p, i) => makeFrame(i, i * 1.5, p))
      .reverse();
    const resSpliced = aggregateVideoVerdicts(splicedFrames);
    expect(resSpliced.verdict).toBe('LIKELY_AI');
    expect(resSpliced.aiProbability).toBeGreaterThanOrEqual(0.72);
    expect(resSpliced.suspiciousSegments).toEqual([
      { startSec: 6.0, endSec: 9.0, peakAiProbability: 0.93 },
    ]);
    expect(resSpliced.caveats.some((c) => /spliced|segment/i.test(c))).toBe(true);
  });

  test('respects C2PA verified video provenance and adds caveats for art_3d_game / screenshot_ui', () => {
    const frames = [0.15, 0.2, 0.18, 0.22].map((p, i) =>
      makeFrame(i, i * 1.0, p, 'art_3d_game'),
    );

    const verified = aggregateVideoVerdicts(frames, {
      ...emptyProv,
      hasC2pa: true,
      hasVerifiedAiProvenance: true,
      generators: ['Google Imagen'],
    });
    expect(verified.verdict).toBe('VERIFIED_AI');
    expect(verified.dominantMediaType).toBe('art_3d_game');
    expect(verified.caveats.some((c) => /3D renders|video game/i.test(c))).toBe(true);

    const uiFrames = [0.5, 0.52, 0.48, 0.55].map((p, i) =>
      makeFrame(i, i * 1.0, p, 'screenshot_ui'),
    );
    const uiRes = aggregateVideoVerdicts(uiFrames);
    expect(uiRes.dominantMediaType).toBe('screenshot_ui');
    expect(uiRes.verdict).toBe('UNCERTAIN');
    expect(uiRes.caveats.some((c) => /UI\/screen recordings/i.test(c))).toBe(true);
  });

  test('computes inter-frame temporal consistency: consistent, splice_suspected, flicker_detected, and backwards-compatible no-embedding mode', () => {
    const unitEmb = (angle: number): number[] => {
      const vec = new Array<number>(64).fill(0);
      vec[0] = Math.cos(angle);
      vec[1] = Math.sin(angle);
      for (let i = 2; i < 64; i++) vec[i] = 0.05;
      const norm = Math.sqrt(vec.reduce((s, v) => s + v * v, 0));
      return vec.map((v) => v / norm);
    };

    // 1. Consistent real video with stable 64-dim embeddings
    const consistentFrames: VideoFrameSample[] = Array.from({ length: 8 }, (_, i) => ({
      ...makeFrame(i, i * 1.0, 0.1 + (i % 2) * 0.02),
      embedding: unitEmb(0.05 * i),
    }));
    const consistentRes = aggregateVideoVerdicts(consistentFrames);
    expect(consistentRes.verdict).toBe('LIKELY_REAL');
    expect(consistentRes.temporalConsistency).toBeDefined();
    expect(consistentRes.temporalConsistency!.flag).toBe('consistent');
    expect(consistentRes.temporalConsistency!.framesAnalyzed).toBe(8);
    expect(consistentRes.temporalConsistency!.meanEmbeddingJump).toBeLessThan(0.05);
    expect(consistentRes.temporalConsistency!.aiProbabilityVolatility).toBeLessThan(0.05);
    expect(consistentRes.temporalConsistency!.temporalAnomalyScore).toBeLessThan(0.15);
    expect(consistentRes.temporalConsistency!.summary).toContain('consistent across 8 sampled frames');

    // 2. AI-spliced video with sharp probability spike around 0:08
    const spliceFrames: VideoFrameSample[] = [0.1, 0.12, 0.11, 0.13, 0.91, 0.93, 0.89, 0.12].map(
      (p, i) => ({
        ...makeFrame(i, i * 2.0, p),
        embedding: unitEmb(i >= 4 && i <= 6 ? 1.4 : 0.1),
      }),
    );
    const spliceRes = aggregateVideoVerdicts(spliceFrames);
    expect(spliceRes.verdict).toBe('LIKELY_AI');
    expect(spliceRes.temporalConsistency!.flag).toBe('splice_suspected');
    expect(spliceRes.temporalConsistency!.maxJumpTimestampSec).toBe(8);
    expect(spliceRes.temporalConsistency!.summary).toContain('0:08');

    // 3. Flickering AI video with jittery consecutive embeddings (peak jump at t = 6s) and elevated volatility
    const flickerProbs = [0.56, 0.77, 0.54, 0.79, 0.55, 0.78];
    const flickerAngles = [0.0, 0.9, 0.1, 2.2, 0.2, 1.1]; // largest jump at i=3 -> t=6s (cos(2.2 - 0.1))
    const flickerFrames: VideoFrameSample[] = flickerProbs.map((p, i) => ({
      ...makeFrame(i, i * 2.0, p),
      embedding: unitEmb(flickerAngles[i]!),
    }));
    const flickerRes = aggregateVideoVerdicts(flickerFrames);
    expect(flickerRes.temporalConsistency!.flag).toBe('flicker_detected');
    expect(flickerRes.temporalConsistency!.maxJumpTimestampSec).toBe(6);
    expect(flickerRes.temporalConsistency!.meanEmbeddingJump).toBeGreaterThanOrEqual(0.28);
    expect(flickerRes.temporalConsistency!.aiProbabilityVolatility).toBeGreaterThanOrEqual(0.14);
    expect(flickerRes.temporalConsistency!.temporalAnomalyScore).toBeGreaterThan(0.5);
    expect(flickerRes.temporalConsistency!.summary).toContain('0:06');
    expect(flickerRes.caveats.some((c) => /flicker/i.test(c))).toBe(true);

    // 4. Backwards-compatible no-embedding mode & single-frame insufficient_frames
    const oneFrameRes = aggregateVideoVerdicts([makeFrame(0, 0, 0.2)]);
    expect(oneFrameRes.temporalConsistency!.flag).toBe('insufficient_frames');
    expect(oneFrameRes.temporalConsistency!.maxJumpTimestampSec).toBeNull();

    const noEmbFrames = [0.1, 0.12, 0.11, 0.13].map((p, i) => makeFrame(i, i * 1.0, p));
    const noEmbRes = aggregateVideoVerdicts(noEmbFrames);
    expect(noEmbRes.temporalConsistency!.flag).toBe('consistent');
    expect(noEmbRes.temporalConsistency!.meanEmbeddingJump).toBe(0);
    expect(noEmbRes.temporalConsistency!.maxEmbeddingJump).toBe(0);
  });
});

describe('ONNX tensor preprocessing & output decoding', () => {
  test('rgbaToNchwFloat32 produces exact NCHW dimensions and ImageNet-normalized values', () => {
    const w = 320;
    const h = 240;
    const rgba = new Uint8Array(w * h * 4);
    const rByte = 200;
    const gByte = 100;
    const bByte = 50;
    for (let i = 0; i < w * h; i++) {
      rgba[i * 4] = rByte;
      rgba[i * 4 + 1] = gByte;
      rgba[i * 4 + 2] = bByte;
      rgba[i * 4 + 3] = 255;
    }

    const tensor = rgbaToNchwFloat32(rgba, w, h);
    const plane = ONNX_INPUT_SIZE * ONNX_INPUT_SIZE;
    expect(tensor.length).toBe(3 * plane);

    const expectedR = (rByte / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    const expectedG = (gByte / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    const expectedB = (bByte / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];

    expect(tensor[0]!).toBeCloseTo(expectedR, 5);
    expect(tensor[plane - 1]!).toBeCloseTo(expectedR, 5);
    expect(tensor[plane]!).toBeCloseTo(expectedG, 5);
    expect(tensor[2 * plane]!).toBeCloseTo(expectedB, 5);

    // Center-crop verification on non-square image: red center square, blue side bars
    const splitW = 200;
    const splitH = 100;
    const splitRgba = new Uint8Array(splitW * splitH * 4);
    for (let y = 0; y < splitH; y++) {
      for (let x = 0; x < splitW; x++) {
        const idx = (y * splitW + x) * 4;
        const inCenterSquare = x >= 50 && x < 150;
        splitRgba[idx] = inCenterSquare ? 255 : 0;
        splitRgba[idx + 1] = 0;
        splitRgba[idx + 2] = inCenterSquare ? 0 : 255;
        splitRgba[idx + 3] = 255;
      }
    }
    const cropped = rgbaToNchwFloat32(splitRgba, splitW, splitH, 32);
    const maxR = (1 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    const minB = (0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
    expect(cropped[0]!).toBeCloseTo(maxR, 4);
    expect(cropped[2 * 32 * 32]!).toBeCloseTo(minB, 4);
  });

  test('decodeOnnxOutputs applies sigmoid, 5-class softmax summing to 1, and L2-normalizes embedding', () => {
    const rawEmbedding = new Array<number>(64).fill(0).map((_, i) => i + 1);
    const mediaLogits = [0.2, 0.5, -0.3, 2.4, 0.1]; // argmax index 3 -> 'art_3d_game'
    const decoded = decodeOnnxOutputs(1.5, mediaLogits, rawEmbedding, 'v1.2.0-lite');

    const expectedProb = 1 / (1 + Math.exp(-1.5));
    expect(decoded.prediction.aiProbability).toBeCloseTo(expectedProb, 10);
    expect(decoded.prediction.mediaType).toBe('art_3d_game');
    expect(decoded.prediction.modelVersion).toBe('v1.2.0-lite');

    const probSum = Object.values(decoded.mediaTypeProbabilities).reduce(
      (acc, v) => acc + v,
      0,
    );
    expect(probSum).toBeCloseTo(1.0, 10);
    expect(decoded.mediaTypeProbabilities.art_3d_game).toBeGreaterThan(0.6);

    expect(decoded.embedding.length).toBe(64);
    const l2Norm = Math.sqrt(
      decoded.embedding.reduce((acc, v) => acc + v * v, 0),
    );
    expect(l2Norm).toBeCloseTo(1.0, 10);
    expect(decoded.prediction.embedding).toEqual(decoded.embedding);
  });
});

