import type { ProvenanceFinding, ProvenanceResult } from './types';

const ASCII_DECODER = new TextDecoder('latin1');
const UTF8_DECODER = new TextDecoder('utf-8', { fatal: false });

const AI_DIGITAL_SOURCE_MARKERS = [
  'trainedalgorithmicmedia',
  'compositewithtrainedalgorithmicmedia',
  'algorithmicmedia',
  'digitalart',
];

const KNOWN_AI_GENERATORS: Array<{ pattern: RegExp; name: string }> = [
  { pattern: /comfyui/i, name: 'ComfyUI' },
  { pattern: /automatic1111|a1111|sd-webui/i, name: 'Automatic1111 / SD WebUI' },
  { pattern: /stable\s*diffusion|stability\.ai/i, name: 'Stable Diffusion' },
  { pattern: /midjourney/i, name: 'Midjourney' },
  { pattern: /dall[\s\-_]*e/i, name: 'DALL-E' },
  { pattern: /adobe\s*firefly|firefly/i, name: 'Adobe Firefly' },
  { pattern: /novelai/i, name: 'NovelAI' },
  { pattern: /invokeai/i, name: 'InvokeAI' },
  { pattern: /flux\.1|black forest labs/i, name: 'FLUX' },
  { pattern: /imagen/i, name: 'Google Imagen' },
  { pattern: /chatgpt|openai/i, name: 'OpenAI GPT Image' },
  { pattern: /grok|xai/i, name: 'Grok / xAI' },
  { pattern: /c2pa\.ai_generated|c2pa\.actions/i, name: 'C2PA AI Assertion' },
];

const PNG_AI_TEXT_KEYS = new Set([
  'parameters',
  'prompt',
  'workflow',
  'comfyui',
  'sd-metadata',
  'generation_data',
  'dream',
  'comment',
  'source',
]);

function readUint32BE(bytes: Uint8Array, offset: number): number {
  return (
    ((bytes[offset] << 24) |
      (bytes[offset + 1] << 16) |
      (bytes[offset + 2] << 8) |
      bytes[offset + 3]) >>>
    0
  );
}

function readUint32LE(bytes: Uint8Array, offset: number): number {
  return (
    (bytes[offset] |
      (bytes[offset + 1] << 8) |
      (bytes[offset + 2] << 16) |
      (bytes[offset + 3] << 24)) >>>
    0
  );
}

function readUint16BE(bytes: Uint8Array, offset: number): number {
  return ((bytes[offset] << 8) | bytes[offset + 1]) >>> 0;
}

function detectFormat(bytes: Uint8Array): ProvenanceResult['format'] {
  if (bytes.length < 12) return 'unknown';
  // JPEG: FF D8 FF
  if (bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    return 'jpeg';
  }
  // PNG: 89 50 4E 47 0D 0A 1A 0A
  if (
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47 &&
    bytes[4] === 0x0d &&
    bytes[5] === 0x0a &&
    bytes[6] === 0x1a &&
    bytes[7] === 0x0a
  ) {
    return 'png';
  }
  // WebP: RIFF .... WEBP
  if (
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x45 &&
    bytes[10] === 0x42 &&
    bytes[11] === 0x50
  ) {
    return 'webp';
  }
  // ISOBMFF (AVIF / HEIF): .... ftyp
  if (
    bytes[4] === 0x66 &&
    bytes[5] === 0x74 &&
    bytes[6] === 0x79 &&
    bytes[7] === 0x70
  ) {
    return 'isobmff';
  }
  return 'unknown';
}

function matchGenerator(text: string): string | null {
  for (const item of KNOWN_AI_GENERATORS) {
    if (item.pattern.test(text)) return item.name;
  }
  return null;
}

function extractDigitalSourceType(text: string): string | null {
  const m = text.match(
    /(?:DigitalSourceType|digitalSourceType)[^A-Za-z0-9]*(?:https?:\/\/cv\.iptc\.org\/newscodes\/digitalsourcetype\/)?([A-Za-z0-9_\-]+)/i,
  );
  if (m && m[1]) return m[1];
  const lower = text.toLowerCase();
  for (const marker of AI_DIGITAL_SOURCE_MARKERS) {
    if (lower.includes(marker)) return marker;
  }
  if (lower.includes('digitalcapture')) return 'digitalCapture';
  return null;
}

function isAiDigitalSource(dst: string | null): boolean {
  if (!dst) return false;
  const lower = dst.toLowerCase();
  return AI_DIGITAL_SOURCE_MARKERS.some((m) => lower.includes(m));
}

function scanTextPayload(
  text: string,
  findings: ProvenanceFinding[],
  state: {
    hasC2pa: boolean;
    digitalSourceType: string | null;
    generatorName: string | null;
    cameraMakeModel: string | null;
  },
): void {
  if (!text) return;

  const dst = extractDigitalSourceType(text);
  if (dst && !state.digitalSourceType) {
    state.digitalSourceType = dst;
    const aiCertain = isAiDigitalSource(dst);
    findings.push({
      kind: 'xmp_digital_source',
      label: 'IPTC DigitalSourceType',
      detail: dst,
      aiCertain,
      aiHint: aiCertain,
    });
  }

  const gen = matchGenerator(text);
  if (gen && !state.generatorName) {
    state.generatorName = gen;
    findings.push({
      kind: 'software_tag',
      label: 'AI Tool Signature',
      detail: gen,
      aiCertain: state.hasC2pa,
      aiHint: true,
    });
  }

  if (/c2pa\.(claim|signature|assertions|ai_generative_training)|jumb\s*c2pa/i.test(text)) {
    state.hasC2pa = true;
  }

  // Lightweight camera EXIF heuristic if present in XMP/EXIF ASCII strings
  if (!state.cameraMakeModel) {
    const camMatch = text.match(
      /\b(Canon|NIKON CORPORATION|SONY|FUJIFILM|Apple|Samsung|Google|LEICA|OLYMPUS|Panasonic)\b[^\0\r\n]{0,40}/,
    );
    if (camMatch) {
      state.cameraMakeModel = camMatch[0].replace(/[^\x20-\x7E]/g, '').trim();
      findings.push({
        kind: 'camera_exif',
        label: 'Camera EXIF / XMP Tag',
        detail: state.cameraMakeModel,
        aiCertain: false,
        aiHint: false,
      });
    }
  }
}

async function inflateDeflate(data: Uint8Array): Promise<string> {
  if (typeof DecompressionStream === 'undefined') {
    return ASCII_DECODER.decode(data);
  }
  try {
    const ds = new DecompressionStream('deflate');
    const writer = ds.writable.getWriter();
    await writer.write(new Uint8Array(data));
    await writer.close();
    const buf = await new Response(ds.readable).arrayBuffer();
    return UTF8_DECODER.decode(new Uint8Array(buf));
  } catch {
    return ASCII_DECODER.decode(data);
  }
}

async function parsePng(
  bytes: Uint8Array,
  findings: ProvenanceFinding[],
  state: {
    hasC2pa: boolean;
    hasPngGenMetadata: boolean;
    digitalSourceType: string | null;
    generatorName: string | null;
    cameraMakeModel: string | null;
  },
): Promise<void> {
  let offset = 8;
  while (offset + 12 <= bytes.length) {
    const length = readUint32BE(bytes, offset);
    const type = ASCII_DECODER.decode(bytes.subarray(offset + 4, offset + 8));
    const dataStart = offset + 8;
    const dataEnd = Math.min(dataStart + length, bytes.length);

    if (type === 'caBX') {
      state.hasC2pa = true;
      const payload = ASCII_DECODER.decode(bytes.subarray(dataStart, dataEnd));
      findings.push({
        kind: 'c2pa',
        label: 'C2PA Content Credentials (caBX)',
        detail: `Embedded C2PA JUMBF store (${length} bytes)`,
        aiCertain: isAiDigitalSource(extractDigitalSourceType(payload)),
        aiHint: true,
      });
      scanTextPayload(payload, findings, state);
    } else if (type === 'tEXt' || type === 'iTXt' || type === 'zTXt') {
      const chunk = bytes.subarray(dataStart, dataEnd);
      const nulIdx = chunk.indexOf(0);
      if (nulIdx > 0) {
        const key = ASCII_DECODER.decode(chunk.subarray(0, nulIdx)).trim();
        const keyLower = key.toLowerCase();
        let value = '';

        if (type === 'tEXt') {
          value = UTF8_DECODER.decode(chunk.subarray(nulIdx + 1));
        } else if (type === 'zTXt' && nulIdx + 2 < chunk.length) {
          value = await inflateDeflate(chunk.subarray(nulIdx + 2));
        } else if (type === 'iTXt' && nulIdx + 3 < chunk.length) {
          const compressionFlag = chunk[nulIdx + 1];
          // Skip compressionFlag(1), compressionMethod(1), languageTag\0, translatedKeyword\0
          let p = nulIdx + 3;
          const langEnd = chunk.indexOf(0, p);
          if (langEnd !== -1) {
            p = langEnd + 1;
            const transEnd = chunk.indexOf(0, p);
            if (transEnd !== -1) {
              p = transEnd + 1;
              const rawVal = chunk.subarray(p);
              value =
                compressionFlag === 1
                  ? await inflateDeflate(rawVal)
                  : UTF8_DECODER.decode(rawVal);
            }
          }
        }

        if (PNG_AI_TEXT_KEYS.has(keyLower)) {
          // Verify ComfyUI/SD/NovelAI signatures inside the chunk value
          const looksLikeAiPrompt =
            keyLower === 'parameters' ||
            keyLower === 'workflow' ||
            keyLower === 'prompt' ||
            keyLower === 'sd-metadata' ||
            /steps:|sampler:|cfg scale:|seed:|class_type|ksampler/i.test(value);

          if (looksLikeAiPrompt) {
            state.hasPngGenMetadata = true;
            const gen =
              matchGenerator(value) ??
              (keyLower === 'workflow' || /"class_type"/i.test(value)
                ? 'ComfyUI'
                : 'Stable Diffusion / A1111');
            state.generatorName = state.generatorName ?? gen;
            findings.push({
              kind: 'png_ai_chunk',
              label: `PNG ${type} (${key})`,
              detail: `${gen} generation graph/parameters embedded`,
              aiCertain: true,
              aiHint: true,
            });
          }
        }

        scanTextPayload(`${key}: ${value}`, findings, state);
      }
    }

    if (type === 'IEND') break;
    offset = dataEnd + 4; // skip CRC
  }
}

function parseJpeg(
  bytes: Uint8Array,
  findings: ProvenanceFinding[],
  state: {
    hasC2pa: boolean;
    digitalSourceType: string | null;
    generatorName: string | null;
    cameraMakeModel: string | null;
  },
): void {
  let offset = 2; // after FF D8
  while (offset + 4 <= bytes.length) {
    if (bytes[offset] !== 0xff) break;
    const marker = bytes[offset + 1];
    if (marker === 0xda || marker === 0xd9) break; // SOS or EOI
    if (marker === 0x00 || (marker >= 0xd0 && marker <= 0xd7)) {
      offset += 2;
      continue;
    }

    const segLen = readUint16BE(bytes, offset + 2);
    if (segLen < 2) break;
    const segStart = offset + 4;
    const segEnd = Math.min(offset + 2 + segLen, bytes.length);
    const segment = bytes.subarray(segStart, segEnd);

    // APP11 (0xEB): JUMBF / C2PA
    if (marker === 0xeb) {
      const ascii = ASCII_DECODER.decode(segment);
      if (ascii.includes('c2pa') || ascii.includes('jumb')) {
        state.hasC2pa = true;
        const dst = extractDigitalSourceType(ascii);
        findings.push({
          kind: 'c2pa',
          label: 'C2PA Content Credentials (APP11 JUMBF)',
          detail: dst
            ? `C2PA manifest with DigitalSourceType=${dst}`
            : 'C2PA JUMBF container present',
          aiCertain: isAiDigitalSource(dst),
          aiHint: true,
        });
        scanTextPayload(ascii, findings, state);
      }
    } else if (marker === 0xe1 || marker === 0xfe) {
      // APP1 (EXIF / XMP) or COM
      const ascii = UTF8_DECODER.decode(segment);
      scanTextPayload(ascii, findings, state);
    }

    offset = segEnd;
  }
}

function parseWebp(
  bytes: Uint8Array,
  findings: ProvenanceFinding[],
  state: {
    hasC2pa: boolean;
    digitalSourceType: string | null;
    generatorName: string | null;
    cameraMakeModel: string | null;
  },
): void {
  let offset = 12;
  while (offset + 8 <= bytes.length) {
    const fourCC = ASCII_DECODER.decode(bytes.subarray(offset, offset + 4));
    const size = readUint32LE(bytes, offset + 4);
    const dataStart = offset + 8;
    const dataEnd = Math.min(dataStart + size, bytes.length);
    const payload = bytes.subarray(dataStart, dataEnd);

    if (fourCC === 'C2PA' || fourCC === 'JUMB') {
      state.hasC2pa = true;
      const text = UTF8_DECODER.decode(payload);
      findings.push({
        kind: 'c2pa',
        label: `C2PA WebP Chunk (${fourCC})`,
        detail: `Embedded C2PA data (${size} bytes)`,
        aiCertain: isAiDigitalSource(extractDigitalSourceType(text)),
        aiHint: true,
      });
      scanTextPayload(text, findings, state);
    } else if (fourCC === 'EXIF' || fourCC === 'XMP ') {
      scanTextPayload(UTF8_DECODER.decode(payload), findings, state);
    }

    offset = dataEnd + (size % 2);
  }
}

function parseIsobmff(
  bytes: Uint8Array,
  findings: ProvenanceFinding[],
  state: {
    hasC2pa: boolean;
    digitalSourceType: string | null;
    generatorName: string | null;
    cameraMakeModel: string | null;
  },
): void {
  // Scan bounded top-level and metadata regions for 'jumb'/'c2pa'/'XMP' markers
  const maxScan = Math.min(bytes.length, 512 * 1024);
  const text = ASCII_DECODER.decode(bytes.subarray(0, maxScan));
  if (text.includes('c2pa') || text.includes('jumb')) {
    state.hasC2pa = true;
    const dst = extractDigitalSourceType(text);
    findings.push({
      kind: 'c2pa',
      label: 'C2PA ISOBMFF Box (jumb/c2pa)',
      detail: dst
        ? `C2PA box with DigitalSourceType=${dst}`
        : 'C2PA JUMBF box detected in AVIF/HEIF container',
      aiCertain: isAiDigitalSource(dst),
      aiHint: true,
    });
  }
  scanTextPayload(text, findings, state);
}

/**
 * Inspects raw image bytes completely locally without any external dependencies
 * or network calls for C2PA JUMBF/caBX, PNG AI generation chunks, and XMP/EXIF tags.
 */
export async function inspectLocalProvenance(
  bytes: Uint8Array,
): Promise<ProvenanceResult> {
  const format = detectFormat(bytes);
  const findings: ProvenanceFinding[] = [];
  const state = {
    hasC2pa: false,
    hasPngGenMetadata: false,
    digitalSourceType: null as string | null,
    generatorName: null as string | null,
    cameraMakeModel: null as string | null,
  };

  try {
    if (format === 'png') {
      await parsePng(bytes, findings, state);
    } else if (format === 'jpeg') {
      parseJpeg(bytes, findings, state);
    } else if (format === 'webp') {
      parseWebp(bytes, findings, state);
    } else if (format === 'isobmff') {
      parseIsobmff(bytes, findings, state);
    }
  } catch {
    // Graceful fallback if image container is malformed
  }

  const aiVerified = findings.some((f) => f.aiCertain);
  const aiHint = aiVerified || findings.some((f) => f.aiHint);

  let summary = 'No C2PA or AI metadata found (may be stripped by platform).';
  if (aiVerified) {
    const parts: string[] = [];
    if (state.hasC2pa) parts.push('C2PA Content Credentials');
    if (state.hasPngGenMetadata) parts.push('PNG AI Generation Metadata');
    if (state.digitalSourceType && isAiDigitalSource(state.digitalSourceType)) {
      parts.push(`IPTC ${state.digitalSourceType}`);
    }
    if (state.generatorName) parts.push(state.generatorName);
    summary = `Verified AI provenance: ${parts.join(' · ')}`;
  } else if (aiHint && state.generatorName) {
    summary = `AI software tag detected: ${state.generatorName}`;
  } else if (state.hasC2pa && state.digitalSourceType) {
    summary = `C2PA present (${state.digitalSourceType})`;
  } else if (state.cameraMakeModel) {
    summary = `Unsigned EXIF camera tag (${state.cameraMakeModel})`;
  }

  return {
    checked: true,
    format,
    hasC2pa: state.hasC2pa,
    hasPngGenMetadata: state.hasPngGenMetadata,
    digitalSourceType: state.digitalSourceType,
    generatorName: state.generatorName,
    cameraMakeModel: state.cameraMakeModel,
    aiVerified,
    aiHint,
    findings,
    summary,
  };
}
