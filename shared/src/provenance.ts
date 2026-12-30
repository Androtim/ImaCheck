import type {
  ImageFormat,
  ProvenanceResult,
  ProvenanceSignal,
} from './types.js';

const utf8Decoder = new TextDecoder('utf-8', { fatal: false });
const latin1Decoder = new TextDecoder('latin1');

const JPEG_SOI_0 = 0xff;
const JPEG_SOI_1 = 0xd8;

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a] as const;

const AI_C2PA_ASSERTIONS = [
  'c2pa.ai_generated',
  'trainedAlgorithmicMedia',
  'compositeWithTrainedAlgorithmicMedia',
  'algorithmicMedia',
] as const;

const AI_GENERATORS: ReadonlyArray<{ pattern: RegExp; name: string }> = [
  { pattern: /\bAdobe\s+Firefly\b/i, name: 'Adobe Firefly' },
  { pattern: /\bOpenAI\b/i, name: 'OpenAI' },
  { pattern: /\bDALL[·\- ]?E(?:\s*\d+)?\b/i, name: 'DALL-E' },
  { pattern: /\bChatGPT\b/i, name: 'OpenAI' },
  { pattern: /\bMidjourney\b/i, name: 'Midjourney' },
  { pattern: /\bComfyUI\b/i, name: 'ComfyUI' },
  { pattern: /\bAutomatic1111\b|\bA1111\b/i, name: 'Automatic1111' },
  { pattern: /\bNovelAI\b/i, name: 'NovelAI' },
  { pattern: /\bInvokeAI\b/i, name: 'InvokeAI' },
  { pattern: /\bSwarmUI\b/i, name: 'SwarmUI' },
  { pattern: /\bStability\s*AI\b/i, name: 'Stability AI' },
  { pattern: /\bStable\s*Diffusion\b/i, name: 'Stable Diffusion' },
  { pattern: /\bBlack\s*Forest\s*Labs\b/i, name: 'Black Forest Labs' },
  { pattern: /\bFLUX(?:\.\d+)?\b/i, name: 'FLUX' },
  { pattern: /\bImagen(?:\s*\d+)?\b/i, name: 'Google Imagen' },
  { pattern: /\bSynthID\b/i, name: 'Google SynthID' },
  { pattern: /\bIdeogram\b/i, name: 'Ideogram' },
  { pattern: /\bRecraft\b/i, name: 'Recraft' },
  { pattern: /\bRunway\b/i, name: 'Runway' },
  { pattern: /\bBing\s+Image\s+Creator\b/i, name: 'Bing Image Creator' },
];

const CAMERA_BRANDS: ReadonlyArray<{ pattern: RegExp; name: string }> = [
  { pattern: /\bLeica\b/i, name: 'Leica' },
  { pattern: /\bSony\b/i, name: 'Sony' },
  { pattern: /\bPixel(?:\s+\d+[a-zA-Z]*)?\b/i, name: 'Pixel' },
  { pattern: /\bCanon\b/i, name: 'Canon' },
  { pattern: /\bNikon\b/i, name: 'Nikon' },
  { pattern: /\bFujifilm\b/i, name: 'Fujifilm' },
  { pattern: /\bHasselblad\b/i, name: 'Hasselblad' },
  { pattern: /\bApple\b|\biPhone\b/i, name: 'Apple' },
  { pattern: /\bSamsung\b/i, name: 'Samsung' },
  { pattern: /\bPanasonic\b|\bLumix\b/i, name: 'Panasonic' },
];

const SOFTWARE_ENTITIES: ReadonlyArray<{ pattern: RegExp; name: string }> = [
  ...AI_GENERATORS,
  { pattern: /\bGoogle\b/i, name: 'Google' },
  { pattern: /\bAdobe\b/i, name: 'Adobe' },
  ...CAMERA_BRANDS,
];

function readUint16BE(bytes: Uint8Array, offset: number): number {
  return ((bytes[offset] ?? 0) << 8) | (bytes[offset + 1] ?? 0);
}

function readUint16LE(bytes: Uint8Array, offset: number): number {
  return (bytes[offset] ?? 0) | ((bytes[offset + 1] ?? 0) << 8);
}

function readUint32BE(bytes: Uint8Array, offset: number): number {
  return (
    ((bytes[offset] ?? 0) * 0x1000000) +
    (((bytes[offset + 1] ?? 0) << 16) |
      ((bytes[offset + 2] ?? 0) << 8) |
      (bytes[offset + 3] ?? 0))
  );
}

function readUint32LE(bytes: Uint8Array, offset: number): number {
  return (
    ((bytes[offset + 3] ?? 0) * 0x1000000) +
    (((bytes[offset + 2] ?? 0) << 16) |
      ((bytes[offset + 1] ?? 0) << 8) |
      (bytes[offset] ?? 0))
  );
}

function writeUint32LE(buf: Uint8Array, offset: number, value: number): void {
  buf[offset] = value & 0xff;
  buf[offset + 1] = (value >>> 8) & 0xff;
  buf[offset + 2] = (value >>> 16) & 0xff;
  buf[offset + 3] = (value >>> 24) & 0xff;
}

function readAscii(bytes: Uint8Array, start: number, end: number): string {
  const clampedStart = Math.max(0, start);
  const clampedEnd = Math.min(bytes.length, end);
  if (clampedEnd <= clampedStart) return '';
  return latin1Decoder.decode(bytes.subarray(clampedStart, clampedEnd));
}

function indexOfZero(bytes: Uint8Array, start: number, end: number): number {
  for (let i = start; i < end; i++) {
    if (bytes[i] === 0) return i;
  }
  return -1;
}

function concatUint8Arrays(chunks: ReadonlyArray<Uint8Array>): Uint8Array {
  let total = 0;
  for (const chunk of chunks) total += chunk.length;
  const out = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.length;
  }
  return out;
}

/**
 * Extracts contiguous printable ASCII/UTF-8 text spans from binary data (e.g., CBOR/JUMBF boxes).
 */
function extractPrintableStrings(bytes: Uint8Array, minLength = 4): string[] {
  const results: string[] = [];
  let start = -1;

  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i]!;
    const isPrintable =
      (b >= 0x20 && b <= 0x7e) || b === 0x09 || b === 0x0a || b === 0x0d;
    if (isPrintable) {
      if (start === -1) start = i;
    } else {
      if (start !== -1 && i - start >= minLength) {
        const s = utf8Decoder.decode(bytes.subarray(start, i)).trim();
        if (s.length >= minLength) results.push(s);
      }
      start = -1;
    }
  }

  if (start !== -1 && bytes.length - start >= minLength) {
    const s = utf8Decoder.decode(bytes.subarray(start)).trim();
    if (s.length >= minLength) results.push(s);
  }

  return results;
}

/**
 * Detects whether a byte buffer is JPEG, PNG, WebP, or unknown.
 */
export function detectImageFormat(bytes: Uint8Array): ImageFormat {
  if (
    bytes.length >= 3 &&
    bytes[0] === JPEG_SOI_0 &&
    bytes[1] === JPEG_SOI_1 &&
    bytes[2] === 0xff
  ) {
    return 'jpeg';
  }

  if (bytes.length >= PNG_SIGNATURE.length) {
    let isPng = true;
    for (let i = 0; i < PNG_SIGNATURE.length; i++) {
      if (bytes[i] !== PNG_SIGNATURE[i]) {
        isPng = false;
        break;
      }
    }
    if (isPng) return 'png';
  }

  if (
    bytes.length >= 12 &&
    readAscii(bytes, 0, 4) === 'RIFF' &&
    readAscii(bytes, 8, 12) === 'WEBP'
  ) {
    return 'webp';
  }

  return 'unknown';
}

interface JumbfInspection {
  hasJumbfOrC2pa: boolean;
  extractedStrings: string[];
}

function walkJumbfBoxes(
  bytes: Uint8Array,
  start: number,
  end: number,
  depth: number,
  outStrings: string[],
): boolean {
  if (depth > 16 || end - start < 8) return false;
  let foundC2pa = false;
  let offset = start;

  while (offset + 8 <= end) {
    const rawSize = readUint32BE(bytes, offset);
    const boxType = readAscii(bytes, offset + 4, offset + 8);
    let headerSize = 8;
    let boxSize = rawSize;

    if (rawSize === 1) {
      if (offset + 16 > end) break;
      const hi = readUint32BE(bytes, offset + 8);
      const lo = readUint32BE(bytes, offset + 12);
      boxSize = hi * 0x100000000 + lo;
      headerSize = 16;
    } else if (rawSize === 0) {
      boxSize = end - offset;
    }

    if (boxSize < headerSize || offset + boxSize > end) break;

    const payloadStart = offset + headerSize;
    const payloadEnd = offset + boxSize;

    if (
      boxType === 'jumb' ||
      boxType === 'jumd' ||
      boxType === 'c2pa' ||
      boxType === 'c2cl' ||
      boxType === 'c2ma' ||
      boxType === 'c2cs'
    ) {
      foundC2pa = true;
    }

    if (boxType === 'jumb') {
      const childFound = walkJumbfBoxes(
        bytes,
        payloadStart,
        payloadEnd,
        depth + 1,
        outStrings,
      );
      if (childFound) foundC2pa = true;
    } else if (boxType === 'jumd') {
      // jumd: 16-byte UUID + 1-byte toggles + optional null-terminated label
      if (payloadEnd - payloadStart > 17) {
        const labelStrings = extractPrintableStrings(
          bytes.subarray(payloadStart + 17, payloadEnd),
          3,
        );
        for (const s of labelStrings) {
          outStrings.push(s);
          if (s.includes('c2pa')) foundC2pa = true;
        }
      }
    } else {
      const strings = extractPrintableStrings(
        bytes.subarray(payloadStart, payloadEnd),
        4,
      );
      for (const s of strings) {
        outStrings.push(s);
        if (s.includes('c2pa') || s.includes('trainedAlgorithmicMedia')) {
          foundC2pa = true;
        }
      }
    }

    offset += boxSize;
  }

  return foundC2pa;
}

function inspectJumbfPayload(payload: Uint8Array): JumbfInspection {
  const strings: string[] = [];
  let hasJumbf = walkJumbfBoxes(payload, 0, payload.length, 0, strings);

  // Fallback scan if JPEG-XT APP11 header precedes JUMBF box (CI='JP' + En(2) + Z(4) = 8 bytes)
  if (!hasJumbf && payload.length >= 16) {
    if (payload[0] === 0x4a && payload[1] === 0x50) {
      const nestedStrings: string[] = [];
      const foundAfterApp11Header = walkJumbfBoxes(
        payload,
        8,
        payload.length,
        0,
        nestedStrings,
      );
      if (foundAfterApp11Header) {
        hasJumbf = true;
        strings.push(...nestedStrings);
      }
    }
  }

  // Always include raw printable strings so partial/malformed C2PA segments still surface claims
  const rawStrings = extractPrintableStrings(payload, 4);
  for (const s of rawStrings) {
    if (!strings.includes(s)) strings.push(s);
    if (
      s.includes('c2pa') ||
      s.includes('jumb') ||
      s.includes('trainedAlgorithmicMedia')
    ) {
      hasJumbf = true;
    }
  }

  return { hasJumbfOrC2pa: hasJumbf, extractedStrings: strings };
}

function analyzeC2paStrings(
  strings: ReadonlyArray<string>,
  source: string,
  signals: ProvenanceSignal[],
  c2paClaims: Set<string>,
  generators: Set<string>,
  cameraHints: Set<string>,
): { hasAiClaim: boolean } {
  const joined = strings.join('\n');
  let hasAiClaim = false;

  for (const assertion of AI_C2PA_ASSERTIONS) {
    if (joined.includes(assertion)) {
      hasAiClaim = true;
      c2paClaims.add(assertion);
      signals.push({
        kind: 'c2pa',
        source,
        label: assertion,
        value: assertion,
        indicatesAi: true,
        confidence: 1.0,
      });
    }
  }

  for (const otherClaim of ['c2pa.actions', 'c2pa.created', 'c2pa.edited', 'digitalCapture', 'digitalArt']) {
    if (joined.includes(otherClaim)) {
      c2paClaims.add(otherClaim);
    }
  }

  for (const entity of SOFTWARE_ENTITIES) {
    if (!entity.pattern.test(joined)) continue;
    const isAiTool = AI_GENERATORS.some((g) => g.name === entity.name);
    const isCameraBrand = CAMERA_BRANDS.some((c) => c.name === entity.name);

    if (isAiTool) {
      generators.add(entity.name);
      // Named unambiguous AI generators (OpenAI, DALL-E, Adobe Firefly, Midjourney, etc.)
      if (entity.name !== 'Google SynthID' || joined.includes('SynthID')) {
        hasAiClaim = true;
        signals.push({
          kind: 'c2pa',
          source,
          label: `C2PA generator: ${entity.name}`,
          value: entity.name,
          indicatesAi: true,
          confidence: 0.98,
          generator: entity.name,
        });
      }
    } else if (entity.name === 'Google') {
      // Google can be Pixel camera OR Google AI (Imagen/Gemini); only treat as AI if AI assertion or Imagen/Gemini/SynthID present
      generators.add('Google');
      if (/\b(Imagen|Gemini|SynthID)\b/i.test(joined) || hasAiClaim) {
        hasAiClaim = true;
        signals.push({
          kind: 'c2pa',
          source,
          label: 'C2PA generator: Google AI',
          value: 'Google',
          indicatesAi: true,
          confidence: 0.95,
          generator: 'Google',
        });
      } else {
        signals.push({
          kind: 'c2pa',
          source,
          label: 'C2PA software/issuer: Google',
          value: 'Google',
          indicatesAi: false,
          confidence: 0,
          generator: 'Google',
        });
      }
    } else if (entity.name === 'Adobe') {
      generators.add('Adobe');
      if (!joined.includes('Firefly') && !hasAiClaim) {
        signals.push({
          kind: 'c2pa',
          source,
          label: 'C2PA software: Adobe',
          value: 'Adobe',
          indicatesAi: false,
          confidence: 0,
          generator: 'Adobe',
        });
      }
    } else if (isCameraBrand) {
      cameraHints.add(entity.name);
      signals.push({
        kind: 'c2pa',
        source,
        label: `C2PA camera/device hint: ${entity.name}`,
        value: entity.name,
        indicatesAi: false,
        confidence: 0,
      });
    }
  }

  return { hasAiClaim };
}

function analyzeXmpText(
  text: string,
  source: string,
  signals: ProvenanceSignal[],
  generators: Set<string>,
): { hasStrongAi: boolean } {
  let hasStrongAi = false;

  const digitalSourceMatch = text.match(
    /(?:iptcExt:DigitalSourceType|DigitalSourceType)\s*(?:=|>)\s*["']?([^"'<\s]+)/i,
  );
  if (digitalSourceMatch) {
    const val = digitalSourceMatch[1] ?? '';
    const isAiSource =
      /trainedAlgorithmicMedia|compositeWithTrainedAlgorithmicMedia|algorithmicMedia/i.test(
        val,
      );
    if (isAiSource) {
      hasStrongAi = true;
      signals.push({
        kind: 'xmp_iptc',
        source,
        label: 'iptcExt:DigitalSourceType',
        value: val,
        indicatesAi: true,
        confidence: 0.96,
      });
    } else {
      signals.push({
        kind: 'xmp_iptc',
        source,
        label: 'iptcExt:DigitalSourceType',
        value: val,
        indicatesAi: false,
        confidence: 0,
      });
    }
  } else if (/trainedAlgorithmicMedia|compositeWithTrainedAlgorithmicMedia/i.test(text)) {
    hasStrongAi = true;
    signals.push({
      kind: 'xmp_iptc',
      source,
      label: 'IPTC DigitalSourceType (trainedAlgorithmicMedia)',
      value: 'trainedAlgorithmicMedia',
      indicatesAi: true,
      confidence: 0.95,
    });
  }

  const toolRegex =
    /(?:xmp:CreatorTool|tiff:Software|exif:Software|photoshop:Credit|stEvt:softwareAgent)(?:\s*=\s*["']([^"']+)["']|>([^<]+)<)/gi;
  let match: RegExpExecArray | null;
  while ((match = toolRegex.exec(text)) !== null) {
    const val = (match[1] ?? match[2] ?? '').trim();
    if (!val) continue;
    for (const gen of AI_GENERATORS) {
      if (gen.pattern.test(val)) {
        generators.add(gen.name);
        hasStrongAi = true;
        signals.push({
          kind: 'xmp_iptc',
          source,
          label: 'XMP AI Software/CreatorTool',
          value: val,
          indicatesAi: true,
          confidence: 0.9,
          generator: gen.name,
        });
      }
    }
  }

  return { hasStrongAi };
}

function parseExifTiffTags(
  tiffBytes: Uint8Array,
): { make?: string; model?: string; software?: string; processingSoftware?: string } {
  const result: {
    make?: string;
    model?: string;
    software?: string;
    processingSoftware?: string;
  } = {};

  if (tiffBytes.length < 8) return result;
  const endian0 = tiffBytes[0];
  const endian1 = tiffBytes[1];
  let littleEndian: boolean;
  if (endian0 === 0x49 && endian1 === 0x49) {
    littleEndian = true;
  } else if (endian0 === 0x4d && endian1 === 0x4d) {
    littleEndian = false;
  } else {
    return result;
  }

  const read16 = (off: number) =>
    littleEndian ? readUint16LE(tiffBytes, off) : readUint16BE(tiffBytes, off);
  const read32 = (off: number) =>
    littleEndian ? readUint32LE(tiffBytes, off) : readUint32BE(tiffBytes, off);

  if (read16(2) !== 0x002a) return result;
  const ifd0Offset = read32(4);
  if (ifd0Offset < 8 || ifd0Offset + 2 > tiffBytes.length) return result;

  const entryCount = read16(ifd0Offset);
  const maxEntries = Math.min(entryCount, 128);

  for (let i = 0; i < maxEntries; i++) {
    const entryOffset = ifd0Offset + 2 + i * 12;
    if (entryOffset + 12 > tiffBytes.length) break;

    const tag = read16(entryOffset);
    const type = read16(entryOffset + 2);
    const count = read32(entryOffset + 4);

    // Type 2 = ASCII string
    if (type !== 2 || count === 0 || count > 4096) continue;

    let strBytes: Uint8Array;
    if (count <= 4) {
      strBytes = tiffBytes.subarray(entryOffset + 8, entryOffset + 8 + count);
    } else {
      const valueOffset = read32(entryOffset + 8);
      if (valueOffset + count > tiffBytes.length) continue;
      strBytes = tiffBytes.subarray(valueOffset, valueOffset + count);
    }

    const nul = strBytes.indexOf(0);
    const trimmed = nul >= 0 ? strBytes.subarray(0, nul) : strBytes;
    const text = utf8Decoder.decode(trimmed).trim();
    if (!text) continue;

    if (tag === 0x010f) result.make = text;
    else if (tag === 0x0110) result.model = text;
    else if (tag === 0x0131) result.software = text;
    else if (tag === 0x000b) result.processingSoftware = text;
  }

  return result;
}

function analyzeExifBuffer(
  exifPayload: Uint8Array,
  source: string,
  signals: ProvenanceSignal[],
  generators: Set<string>,
  cameraHints: Set<string>,
): { hasStrongAi: boolean } {
  let hasStrongAi = false;
  let tiffSlice = exifPayload;
  if (
    exifPayload.length >= 6 &&
    readAscii(exifPayload, 0, 6) === 'Exif\x00\x00'
  ) {
    tiffSlice = exifPayload.subarray(6);
  }

  const tags = parseExifTiffTags(tiffSlice);
  const cameraParts = [tags.make, tags.model].filter(
    (v): v is string => Boolean(v),
  );
  if (cameraParts.length > 0) {
    const cameraLabel = cameraParts.join(' ');
    cameraHints.add(cameraLabel);
    signals.push({
      kind: 'exif_camera',
      source,
      label: 'EXIF Camera Make/Model (informational only)',
      value: cameraLabel,
      indicatesAi: false,
      confidence: 0,
    });
  }

  for (const sw of [tags.software, tags.processingSoftware]) {
    if (!sw) continue;
    let matchedAi = false;
    for (const gen of AI_GENERATORS) {
      if (gen.pattern.test(sw)) {
        generators.add(gen.name);
        hasStrongAi = true;
        matchedAi = true;
        signals.push({
          kind: 'exif_software',
          source,
          label: 'EXIF Software AI Marker',
          value: sw,
          indicatesAi: true,
          confidence: 0.9,
          generator: gen.name,
        });
      }
    }
    if (!matchedAi) {
      signals.push({
        kind: 'exif_software',
        source,
        label: 'EXIF Software',
        value: sw,
        indicatesAi: false,
        confidence: 0,
      });
    }
  }

  // Fallback ASCII scan inside EXIF in case tags are non-standard or truncated
  const asciiStrings = extractPrintableStrings(exifPayload, 4);
  const joined = asciiStrings.join('\n');
  for (const gen of AI_GENERATORS) {
    if (gen.pattern.test(joined) && !generators.has(gen.name)) {
      generators.add(gen.name);
      hasStrongAi = true;
      signals.push({
        kind: 'exif_software',
        source,
        label: `EXIF ASCII AI marker: ${gen.name}`,
        value: gen.name,
        indicatesAi: true,
        confidence: 0.85,
        generator: gen.name,
      });
    }
  }

  if (cameraParts.length === 0) {
    for (const cam of CAMERA_BRANDS) {
      if (cam.pattern.test(joined) && !cameraHints.has(cam.name)) {
        cameraHints.add(cam.name);
        signals.push({
          kind: 'exif_camera',
          source,
          label: `EXIF Camera Hint: ${cam.name} (informational only)`,
          value: cam.name,
          indicatesAi: false,
          confidence: 0,
        });
      }
    }
  }

  return { hasStrongAi };
}

function analyzePngTextEntry(
  keyword: string,
  text: string,
  source: string,
  signals: ProvenanceSignal[],
  generators: Set<string>,
): { hasStrongAi: boolean } {
  let hasStrongAi = false;
  const lowerKey = keyword.toLowerCase();

  // XMP embedded in PNG iTXt
  if (lowerKey === 'xml:com.adobe.xmp' || text.includes('<x:xmpmeta') || text.includes('DigitalSourceType')) {
    const xmpRes = analyzeXmpText(text, source, signals, generators);
    if (xmpRes.hasStrongAi) hasStrongAi = true;
  }

  // ComfyUI prompt / workflow JSON
  if (
    (lowerKey === 'prompt' || lowerKey === 'workflow') &&
    (text.includes('"class_type"') ||
      text.includes('"KSampler"') ||
      text.includes('"CheckpointLoader') ||
      text.includes('"nodes"') ||
      text.includes('ComfyUI'))
  ) {
    hasStrongAi = true;
    generators.add('ComfyUI');
    signals.push({
      kind: 'png_text',
      source,
      label: `ComfyUI ${keyword}`,
      value: text.slice(0, 240),
      indicatesAi: true,
      confidence: 0.98,
      generator: 'ComfyUI',
    });
    return { hasStrongAi };
  }

  // Automatic1111 / SwarmUI parameters
  if (
    lowerKey === 'parameters' &&
    (text.includes('Steps:') ||
      text.includes('Negative prompt:') ||
      text.includes('Sampler:') ||
      text.includes('CFG scale:') ||
      text.includes('Model:'))
  ) {
    hasStrongAi = true;
    const isSwarm = /SwarmUI|swarm_version/i.test(text);
    const genName = isSwarm ? 'SwarmUI' : 'Automatic1111';
    generators.add(genName);
    signals.push({
      kind: 'png_text',
      source,
      label: `${genName} parameters`,
      value: text.slice(0, 240),
      indicatesAi: true,
      confidence: 0.98,
      generator: genName,
    });
    return { hasStrongAi };
  }

  // InvokeAI
  if (
    lowerKey === 'sd-metadata' ||
    lowerKey === 'invokeai_metadata' ||
    lowerKey === 'dream'
  ) {
    hasStrongAi = true;
    generators.add('InvokeAI');
    signals.push({
      kind: 'png_text',
      source,
      label: `InvokeAI ${keyword}`,
      value: text.slice(0, 240),
      indicatesAi: true,
      confidence: 0.97,
      generator: 'InvokeAI',
    });
    return { hasStrongAi };
  }

  // SwarmUI dedicated key
  if (lowerKey === 'swarm_metadata') {
    hasStrongAi = true;
    generators.add('SwarmUI');
    signals.push({
      kind: 'png_text',
      source,
      label: `SwarmUI ${keyword}`,
      value: text.slice(0, 240),
      indicatesAi: true,
      confidence: 0.97,
      generator: 'SwarmUI',
    });
    return { hasStrongAi };
  }

  // NovelAI
  if (
    (lowerKey === 'software' && /NovelAI/i.test(text)) ||
    (lowerKey === 'source' && /NovelAI|Stable Diffusion/i.test(text)) ||
    (lowerKey === 'comment' &&
      text.includes('"steps"') &&
      text.includes('"sampler"') &&
      text.includes('"uc"'))
  ) {
    hasStrongAi = true;
    generators.add('NovelAI');
    signals.push({
      kind: 'png_text',
      source,
      label: `NovelAI ${keyword}`,
      value: text.slice(0, 240),
      indicatesAi: true,
      confidence: 0.97,
      generator: 'NovelAI',
    });
    return { hasStrongAi };
  }

  // Midjourney
  if (
    /Midjourney/i.test(text) ||
    ((lowerKey === 'description' || lowerKey === 'title') &&
      /(?:--v\s+\d|--ar\s+\d+:\d+|Job ID:\s*[0-9a-f-]+)/i.test(text))
  ) {
    hasStrongAi = true;
    generators.add('Midjourney');
    signals.push({
      kind: 'png_text',
      source,
      label: `Midjourney ${keyword}`,
      value: text.slice(0, 240),
      indicatesAi: true,
      confidence: 0.96,
      generator: 'Midjourney',
    });
    return { hasStrongAi };
  }

  // General AI generator names in PNG text chunks
  for (const gen of AI_GENERATORS) {
    if (gen.pattern.test(text)) {
      hasStrongAi = true;
      generators.add(gen.name);
      signals.push({
        kind: 'png_text',
        source,
        label: `PNG ${keyword} (${gen.name})`,
        value: text.slice(0, 240),
        indicatesAi: true,
        confidence: 0.92,
        generator: gen.name,
      });
    }
  }

  return { hasStrongAi };
}

/**
 * Parses C2PA Content Credentials, PNG tEXt/iTXt AI generator metadata, XMP DigitalSourceType,
 * and EXIF camera/software hints from raw JPEG, PNG, or WebP bytes.
 */
export function parseProvenance(bytes: Uint8Array): ProvenanceResult {
  const format = detectImageFormat(bytes);
  const signals: ProvenanceSignal[] = [];
  const c2paClaims = new Set<string>();
  const generators = new Set<string>();
  const cameraHints = new Set<string>();
  const pngTextEntries: Record<string, string> = {};

  let hasC2pa = false;
  let hasVerifiedAiProvenance = false;
  let hasStrongAiMetadata = false;

  if (format === 'jpeg') {
    const app11Payloads: Uint8Array[] = [];
    let offset = 2;

    while (offset + 2 <= bytes.length) {
      if (bytes[offset] !== 0xff) break;
      while (offset + 1 < bytes.length && bytes[offset + 1] === 0xff) {
        offset++;
      }
      if (offset + 1 >= bytes.length) break;

      const marker = bytes[offset + 1]!;
      if (marker === 0xd9 || marker === 0xda || marker === 0x00) break;

      if ((marker >= 0xd0 && marker <= 0xd8) || marker === 0x01) {
        offset += 2;
        continue;
      }

      if (offset + 4 > bytes.length) break;
      const segLen = readUint16BE(bytes, offset + 2);
      if (segLen < 2 || offset + 2 + segLen > bytes.length) break;

      const payload = bytes.subarray(offset + 4, offset + 2 + segLen);

      if (marker === 0xe1) {
        // APP1: EXIF or XMP
        const header6 = readAscii(payload, 0, 6);
        const header29 = readAscii(payload, 0, 29);
        if (header6 === 'Exif\x00\x00') {
          const res = analyzeExifBuffer(
            payload,
            'jpeg_app1_exif',
            signals,
            generators,
            cameraHints,
          );
          if (res.hasStrongAi) hasStrongAiMetadata = true;
        } else if (
          header29.startsWith('http://ns.adobe.com/xap/1.0/') ||
          payload.length > 0
        ) {
          const xmpText = utf8Decoder.decode(payload);
          if (
            xmpText.includes('xmp') ||
            xmpText.includes('DigitalSourceType') ||
            xmpText.includes('CreatorTool') ||
            xmpText.includes('trainedAlgorithmicMedia')
          ) {
            const res = analyzeXmpText(
              xmpText,
              'jpeg_app1_xmp',
              signals,
              generators,
            );
            if (res.hasStrongAi) hasStrongAiMetadata = true;
          }
        }
      } else if (marker === 0xeb) {
        // APP11: JUMBF / C2PA
        app11Payloads.push(payload);
      } else if (marker === 0xfe) {
        // COM comment segment
        const comment = utf8Decoder.decode(payload).trim();
        for (const gen of AI_GENERATORS) {
          if (gen.pattern.test(comment)) {
            generators.add(gen.name);
            hasStrongAiMetadata = true;
            signals.push({
              kind: 'exif_software',
              source: 'jpeg_com',
              label: `JPEG Comment (${gen.name})`,
              value: comment.slice(0, 240),
              indicatesAi: true,
              confidence: 0.9,
              generator: gen.name,
            });
          }
        }
      }

      offset += 2 + segLen;
    }

    if (app11Payloads.length > 0) {
      // Inspect individual APP11 segments and concatenated JUMBF stream
      const combinedApp11 =
        app11Payloads.length === 1
          ? app11Payloads[0]!
          : concatUint8Arrays(
              app11Payloads.map((seg) =>
                seg.length > 8 && seg[0] === 0x4a && seg[1] === 0x50
                  ? seg.subarray(8)
                  : seg,
              ),
            );
      const jumbf = inspectJumbfPayload(combinedApp11);
      if (jumbf.hasJumbfOrC2pa) hasC2pa = true;

      // Also check individual raw segment strings in case APP11 was unframed
      const allStrings = [...jumbf.extractedStrings];
      if (app11Payloads.length > 1) {
        for (const seg of app11Payloads) {
          for (const s of extractPrintableStrings(seg, 4)) {
            if (!allStrings.includes(s)) allStrings.push(s);
          }
        }
      }

      const c2paAnalysis = analyzeC2paStrings(
        allStrings,
        'c2pa_app11',
        signals,
        c2paClaims,
        generators,
        cameraHints,
      );
      if (c2paAnalysis.hasAiClaim) {
        hasC2pa = true;
        hasVerifiedAiProvenance = true;
      }
    }
  } else if (format === 'png') {
    let offset = 8;
    while (offset + 12 <= bytes.length) {
      const length = readUint32BE(bytes, offset);
      const chunkType = readAscii(bytes, offset + 4, offset + 8);
      if (offset + 12 + length > bytes.length) break;

      const data = bytes.subarray(offset + 8, offset + 8 + length);

      if (chunkType === 'caBX') {
        const jumbf = inspectJumbfPayload(data);
        hasC2pa = true;
        const c2paAnalysis = analyzeC2paStrings(
          jumbf.extractedStrings,
          'c2pa_cabx',
          signals,
          c2paClaims,
          generators,
          cameraHints,
        );
        if (c2paAnalysis.hasAiClaim) hasVerifiedAiProvenance = true;
      } else if (chunkType === 'tEXt') {
        const sep = indexOfZero(data, 0, data.length);
        if (sep > 0) {
          const keyword = latin1Decoder.decode(data.subarray(0, sep));
          const text = latin1Decoder.decode(data.subarray(sep + 1));
          pngTextEntries[keyword] = text;
          const res = analyzePngTextEntry(
            keyword,
            text,
            'png_tEXt',
            signals,
            generators,
          );
          if (res.hasStrongAi) hasStrongAiMetadata = true;
        }
      } else if (chunkType === 'iTXt') {
        const kwSep = indexOfZero(data, 0, data.length);
        if (kwSep > 0 && kwSep + 3 <= data.length) {
          const keyword = latin1Decoder.decode(data.subarray(0, kwSep));
          const compressionFlag = data[kwSep + 1] ?? 0;
          // Skip compressionFlag(1), compressionMethod(1), languageTag\0, translatedKeyword\0
          const langSep = indexOfZero(data, kwSep + 3, data.length);
          if (langSep >= 0) {
            const transSep = indexOfZero(data, langSep + 1, data.length);
            if (transSep >= 0 && compressionFlag === 0) {
              const text = utf8Decoder.decode(data.subarray(transSep + 1));
              pngTextEntries[keyword] = text;
              const res = analyzePngTextEntry(
                keyword,
                text,
                'png_iTXt',
                signals,
                generators,
              );
              if (res.hasStrongAi) hasStrongAiMetadata = true;
            }
          }
        }
      } else if (chunkType === 'eXIf') {
        const res = analyzeExifBuffer(
          data,
          'png_eXIf',
          signals,
          generators,
          cameraHints,
        );
        if (res.hasStrongAi) hasStrongAiMetadata = true;
      }

      offset += 12 + length;
      if (chunkType === 'IEND') break;
    }
  } else if (format === 'webp') {
    let offset = 12;
    while (offset + 8 <= bytes.length) {
      const fourCC = readAscii(bytes, offset, offset + 4);
      const chunkSize = readUint32LE(bytes, offset + 4);
      if (offset + 8 + chunkSize > bytes.length) break;

      const data = bytes.subarray(offset + 8, offset + 8 + chunkSize);

      if (fourCC === 'C2PA' || fourCC === 'c2pa') {
        hasC2pa = true;
        const jumbf = inspectJumbfPayload(data);
        const c2paAnalysis = analyzeC2paStrings(
          jumbf.extractedStrings,
          'c2pa_riff',
          signals,
          c2paClaims,
          generators,
          cameraHints,
        );
        if (c2paAnalysis.hasAiClaim) hasVerifiedAiProvenance = true;
      } else if (fourCC === 'EXIF') {
        const res = analyzeExifBuffer(
          data,
          'webp_exif',
          signals,
          generators,
          cameraHints,
        );
        if (res.hasStrongAi) hasStrongAiMetadata = true;
      } else if (fourCC === 'XMP ') {
        const xmpText = utf8Decoder.decode(data);
        const res = analyzeXmpText(xmpText, 'webp_xmp', signals, generators);
        if (res.hasStrongAi) hasStrongAiMetadata = true;
      }

      const paddedSize = chunkSize + (chunkSize & 1);
      offset += 8 + paddedSize;
    }
  }

  const claimsList = Array.from(c2paClaims);
  const generatorsList = Array.from(generators);
  const cameraList = Array.from(cameraHints);

  let summary = 'No AI provenance or generator metadata detected.';
  if (hasVerifiedAiProvenance) {
    summary = `Verified C2PA AI provenance detected${
      generatorsList.length > 0 ? ` (${generatorsList.join(', ')})` : ''
    }.`;
  } else if (hasStrongAiMetadata) {
    summary = `Strong AI generator metadata detected${
      generatorsList.length > 0 ? ` (${generatorsList.join(', ')})` : ''
    }.`;
  } else if (hasC2pa) {
    summary = `C2PA Content Credentials present without explicit AI generation claim${
      generatorsList.length > 0 ? ` (${generatorsList.join(', ')})` : ''
    }.`;
  } else if (cameraList.length > 0) {
    summary = `Camera EXIF hints found (${cameraList.join(
      ', ',
    )}); informational only and does not prove authenticity.`;
  }

  return {
    format,
    hasC2pa,
    hasVerifiedAiProvenance,
    hasStrongAiMetadata,
    c2paClaims: claimsList,
    generators: generatorsList,
    cameraHints: cameraList,
    pngTextEntries,
    signals,
    summary,
  };
}

/**
 * Strips sensitive/identifying metadata while preserving pixel data:
 * - JPEG: drops APP1 (EXIF/GPS/XMP), APP2 (ICC/FPXR), APP13 (IPTC/Photoshop), and COM segments.
 * - PNG: drops non-critical metadata chunks (preserving critical chunks IHDR/PLTE/IDAT/IEND and pixel transparency tRNS).
 * - WebP: drops EXIF, XMP, and C2PA chunks and clears VP8X EXIF/XMP flags.
 */
export function stripSensitiveMetadata(bytes: Uint8Array): Uint8Array {
  const format = detectImageFormat(bytes);

  if (format === 'jpeg') {
    const keptParts: Uint8Array[] = [bytes.subarray(0, 2)];
    let offset = 2;

    while (offset + 2 <= bytes.length) {
      if (bytes[offset] !== 0xff) {
        keptParts.push(bytes.subarray(offset));
        break;
      }

      const markerStart = offset;
      while (offset + 1 < bytes.length && bytes[offset + 1] === 0xff) {
        offset++;
      }
      if (offset + 1 >= bytes.length) {
        keptParts.push(bytes.subarray(markerStart));
        break;
      }

      const marker = bytes[offset + 1]!;
      // SOS (0xDA) or EOI (0xD9): copy remainder of scan/file verbatim
      if (marker === 0xda || marker === 0xd9) {
        keptParts.push(bytes.subarray(markerStart));
        break;
      }

      // Standalone markers without length
      if ((marker >= 0xd0 && marker <= 0xd8) || marker === 0x01 || marker === 0x00) {
        keptParts.push(bytes.subarray(markerStart, offset + 2));
        offset += 2;
        continue;
      }

      if (offset + 4 > bytes.length) {
        keptParts.push(bytes.subarray(markerStart));
        break;
      }

      const segLen = readUint16BE(bytes, offset + 2);
      if (segLen < 2 || offset + 2 + segLen > bytes.length) {
        keptParts.push(bytes.subarray(markerStart));
        break;
      }

      const segEnd = offset + 2 + segLen;
      const shouldStrip =
        marker === 0xe1 || // APP1 (EXIF / GPS / XMP)
        marker === 0xe2 || // APP2 (ICC / FlashPix)
        marker === 0xed || // APP13 (IPTC / Photoshop)
        marker === 0xfe; // COM (Comment)

      if (!shouldStrip) {
        keptParts.push(bytes.subarray(markerStart, segEnd));
      }

      offset = segEnd;
    }

    return concatUint8Arrays(keptParts);
  }

  if (format === 'png') {
    const keptChunks: Uint8Array[] = [bytes.subarray(0, 8)];
    let offset = 8;

    while (offset + 12 <= bytes.length) {
      const length = readUint32BE(bytes, offset);
      const chunkType = readAscii(bytes, offset + 4, offset + 8);
      if (offset + 12 + length > bytes.length) break;

      const chunkEnd = offset + 12 + length;
      const isCriticalOrPixelAlpha =
        chunkType === 'IHDR' ||
        chunkType === 'PLTE' ||
        chunkType === 'IDAT' ||
        chunkType === 'IEND' ||
        chunkType === 'tRNS';

      if (isCriticalOrPixelAlpha) {
        keptChunks.push(bytes.subarray(offset, chunkEnd));
      }

      offset = chunkEnd;
      if (chunkType === 'IEND') break;
    }

    return concatUint8Arrays(keptChunks);
  }

  if (format === 'webp') {
    const keptChunks: Uint8Array[] = [];
    let offset = 12;

    while (offset + 8 <= bytes.length) {
      const fourCC = readAscii(bytes, offset, offset + 4);
      const chunkSize = readUint32LE(bytes, offset + 4);
      if (offset + 8 + chunkSize > bytes.length) break;

      const paddedSize = chunkSize + (chunkSize & 1);
      const chunkEnd = Math.min(bytes.length, offset + 8 + paddedSize);

      const isSensitive =
        fourCC === 'EXIF' ||
        fourCC === 'XMP ' ||
        fourCC === 'C2PA' ||
        fourCC === 'c2pa';

      if (!isSensitive) {
        if (fourCC === 'VP8X' && chunkSize >= 1) {
          const copy = bytes.slice(offset, chunkEnd);
          // Clear EXIF (bit 3 = 0x08) and XMP (bit 2 = 0x04) flags in VP8X payload byte 0
          copy[8] = (copy[8] ?? 0) & ~(0x08 | 0x04);
          keptChunks.push(copy);
        } else {
          keptChunks.push(bytes.subarray(offset, chunkEnd));
        }
      }

      offset = offset + 8 + paddedSize;
    }

    const body = concatUint8Arrays(keptChunks);
    const out = new Uint8Array(12 + body.length);
    out.set(bytes.subarray(0, 4), 0); // 'RIFF'
    writeUint32LE(out, 4, 4 + body.length);
    out.set(bytes.subarray(8, 12), 8); // 'WEBP'
    out.set(body, 12);
    return out;
  }

  return bytes.slice();
}
