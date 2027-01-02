package io.imacheck.android.provenance

import android.content.ContentResolver
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import io.imacheck.android.model.ProvenanceFinding
import io.imacheck.android.model.ProvenanceReport
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.nio.charset.StandardCharsets
import java.util.zip.Inflater

/**
 * Local zero-network provenance inspector for C2PA JUMBF/caBX (with structural COSE_Sign1 +
 * X.509 certificate validation matching `shared/src/provenance.ts`), PNG ComfyUI/SD chunks,
 * XMP DigitalSourceType, and EXIF camera/GPS metadata, plus PII/EXIF stripper for safe
 * community dataset contributions.
 */
class LocalProvenanceReader {

    private val aiSourceMarkers = listOf(
        "c2pa.ai_generated",
        "trainedalgorithmicmedia",
        "compositewithtrainedalgorithmicmedia",
        "algorithmicmedia",
    )

    private val knownGenerators = listOf(
        Regex("comfyui", RegexOption.IGNORE_CASE) to "ComfyUI",
        Regex("automatic1111|a1111|sd-webui", RegexOption.IGNORE_CASE) to "Automatic1111 / SD WebUI",
        Regex("stable\\s*diffusion|stability\\.ai", RegexOption.IGNORE_CASE) to "Stable Diffusion",
        Regex("midjourney", RegexOption.IGNORE_CASE) to "Midjourney",
        Regex("dall[\\s\\-_]*e", RegexOption.IGNORE_CASE) to "DALL-E",
        Regex("adobe\\s*firefly|firefly", RegexOption.IGNORE_CASE) to "Adobe Firefly",
        Regex("novelai", RegexOption.IGNORE_CASE) to "NovelAI",
        Regex("flux\\.1|black forest labs", RegexOption.IGNORE_CASE) to "FLUX",
        Regex("imagen", RegexOption.IGNORE_CASE) to "Google Imagen",
        Regex("chatgpt|openai", RegexOption.IGNORE_CASE) to "OpenAI GPT Image",
    )

    fun inspectUri(contentResolver: ContentResolver, uri: Uri): ProvenanceReport {
        val bytes = contentResolver.openInputStream(uri)?.use { it.readBytes() }
            ?: return ProvenanceReport(summary = "Unable to read image stream.")
        return inspectBytes(bytes)
    }

    fun inspectBytes(bytes: ByteArray): ProvenanceReport {
        val format = detectFormat(bytes)
        val findings = mutableListOf<ProvenanceFinding>()
        var hasC2pa = false
        var c2paSignatureStatus = "none"
        var hasPngGen = false
        var digitalSourceType: String? = null
        var generatorName: String? = null
        var cameraMakeModel: String? = null
        var hasGpsExif = false

        fun upgradeSignatureStatus(candidate: String) {
            if (candidate == "signed_structure_present") {
                c2paSignatureStatus = "signed_structure_present"
            } else if (candidate == "unsigned_claim_only" && c2paSignatureStatus == "none") {
                c2paSignatureStatus = "unsigned_claim_only"
            }
        }

        // 1. Standard Android ExifInterface pass (camera make/model, software, GPS, unsigned XMP)
        runCatching {
            val exif = ExifInterface(ByteArrayInputStream(bytes))
            val make = exif.getAttribute(ExifInterface.TAG_MAKE)?.trim().orEmpty()
            val model = exif.getAttribute(ExifInterface.TAG_MODEL)?.trim().orEmpty()
            val software = exif.getAttribute(ExifInterface.TAG_SOFTWARE)?.trim().orEmpty()
            val xmp = exif.getAttribute(ExifInterface.TAG_XMP).orEmpty()

            if (make.isNotEmpty() || model.isNotEmpty()) {
                cameraMakeModel = listOf(make, model).filter { it.isNotEmpty() }.joinToString(" ")
                findings += ProvenanceFinding(
                    kind = "camera_exif",
                    title = "Camera EXIF",
                    detail = cameraMakeModel!!,
                    isAiVerified = false,
                )
            }
            if (exif.latLong != null ||
                !exif.getAttribute(ExifInterface.TAG_GPS_LATITUDE).isNullOrBlank() ||
                !exif.getAttribute(ExifInterface.TAG_GPS_LONGITUDE).isNullOrBlank()
            ) {
                hasGpsExif = true
            }
            if (software.isNotEmpty()) {
                matchGenerator(software)?.let { gen ->
                    generatorName = gen
                    findings += ProvenanceFinding(
                        kind = "software_tag",
                        title = "Software Tag",
                        detail = gen,
                        isAiVerified = false,
                    )
                }
            }
            if (xmp.isNotEmpty()) {
                val dst = extractDigitalSourceType(xmp)
                if (dst != null) {
                    digitalSourceType = dst
                    // Bare XMP DigitalSourceType is unsigned — NEVER triggers AI Verified on its own
                    upgradeSignatureStatus("unsigned_claim_only")
                    findings += ProvenanceFinding(
                        kind = "xmp_digital_source",
                        title = "IPTC DigitalSourceType (unsigned)",
                        detail = "$dst — unsigned text claim",
                        isAiVerified = false,
                    )
                }
                if (xmp.contains("c2pa", ignoreCase = true)) {
                    hasC2pa = true
                    upgradeSignatureStatus("unsigned_claim_only")
                }
            }
        }

        // 2. Binary container pass for cryptographically structured C2PA JUMBF/caBX & PNG Gen chunks
        when (format) {
            "png" -> {
                val pngMeta = scanPngChunks(bytes)
                if (pngMeta.hasCabx) {
                    hasC2pa = true
                    upgradeSignatureStatus(pngMeta.c2paSignatureStatus)
                    val isSigned = pngMeta.c2paSignatureStatus == "signed_structure_present"
                    val isVerifiedC2paAi = isSigned && pngMeta.hasAiClaim
                    findings += ProvenanceFinding(
                        kind = "c2pa",
                        title = if (isSigned) "C2PA PNG caBX (Signed Structure)" else "C2PA PNG caBX (Unsigned)",
                        detail = if (isSigned) {
                            "Signed C2PA JUMBF manifest (COSE_Sign1 + X.509)"
                        } else {
                            "Unsigned C2PA claim only (missing COSE_Sign1 / X.509 signature)"
                        },
                        isAiVerified = isVerifiedC2paAi,
                    )
                }
                if (pngMeta.hasGenChunks) {
                    hasPngGen = true
                    generatorName = generatorName ?: pngMeta.generator
                    findings += ProvenanceFinding(
                        kind = "png_ai_chunk",
                        title = "PNG Generation Chunk",
                        detail = "${pngMeta.generator ?: "Stable Diffusion / ComfyUI"} parameters",
                        isAiVerified = true,
                    )
                }
                if (digitalSourceType == null && pngMeta.digitalSourceType != null) {
                    digitalSourceType = pngMeta.digitalSourceType
                }
                if (generatorName == null && pngMeta.generator != null) {
                    generatorName = pngMeta.generator
                }
                if (!pngMeta.hasCabx && !pngMeta.hasGenChunks && pngMeta.digitalSourceType != null) {
                    upgradeSignatureStatus("unsigned_claim_only")
                }
            }

            "jpeg", "webp", "isobmff" -> {
                val bounded = bytes.copyOfRange(0, minOf(bytes.size, 512 * 1024))
                val jumbfPayloads = extractContainerJumbfPayloads(format, bounded)
                var bestJumbf: JumbfInspection? = null
                for (payload in jumbfPayloads) {
                    val insp = inspectJumbfPayload(payload)
                    if (bestJumbf == null || insp.signatureStatus == "signed_structure_present") {
                        bestJumbf = insp
                    }
                    if (insp.signatureStatus == "signed_structure_present") break
                }

                val ascii = String(bounded, StandardCharsets.ISO_8859_1)
                val jumbfStringsJoined = bestJumbf?.extractedStrings?.joinToString("\n").orEmpty()
                val dstFromJumbf = extractDigitalSourceType(jumbfStringsJoined)
                val dstFromAscii = extractDigitalSourceType(ascii)

                if (bestJumbf != null && bestJumbf.hasJumbfOrC2pa) {
                    hasC2pa = true
                    upgradeSignatureStatus(bestJumbf.signatureStatus)
                    val isSigned = bestJumbf.signatureStatus == "signed_structure_present"
                    val dst = dstFromJumbf ?: digitalSourceType
                    if (dst != null) digitalSourceType = dst
                    val hasAiAssertion = hasAiC2paAssertion(jumbfStringsJoined) || isAiDigitalSource(dst)
                    val verified = isSigned && hasAiAssertion
                    findings += ProvenanceFinding(
                        kind = "c2pa",
                        title = if (isSigned) "C2PA JUMBF Container (Signed Structure)" else "C2PA JUMBF (Unsigned)",
                        detail = if (isSigned) {
                            dst?.let { "COSE_Sign1 + X.509 · DigitalSourceType=$it" }
                                ?: "Signed C2PA manifest (COSE_Sign1 + X.509)"
                        } else {
                            "Unsigned claim only (missing COSE_Sign1 / X.509 structure)"
                        },
                        isAiVerified = verified,
                    )
                    if (generatorName == null) {
                        generatorName = matchGenerator(jumbfStringsJoined)
                    }
                } else if (dstFromAscii != null || ascii.contains("c2pa", ignoreCase = true)) {
                    // Bare text/comment/EXIF mention of c2pa or trainedAlgorithmicMedia WITHOUT a signed JUMBF box
                    if (dstFromAscii != null && digitalSourceType == null) {
                        digitalSourceType = dstFromAscii
                    }
                    if (ascii.contains("c2pa", ignoreCase = true)) {
                        hasC2pa = true
                    }
                    upgradeSignatureStatus("unsigned_claim_only")
                    findings += ProvenanceFinding(
                        kind = "c2pa",
                        title = "Unsigned C2PA / DigitalSourceType Text",
                        detail = "Bare text claim without signed JUMBF COSE_Sign1 + X.509 structure (not verified)",
                        isAiVerified = false,
                    )
                }

                if (generatorName == null) {
                    matchGenerator(ascii)?.let { gen ->
                        generatorName = gen
                        findings += ProvenanceFinding(
                            kind = "software_tag",
                            title = "AI Tool Marker",
                            detail = gen,
                            isAiVerified = false,
                        )
                    }
                }
            }
        }

        // CRITICAL: Bare unsigned text claims NEVER trigger aiVerified!
        val aiVerified = findings.any { it.isAiVerified }
        val aiHint = aiVerified || generatorName != null || hasC2pa || isAiDigitalSource(digitalSourceType)

        val summary = when {
            aiVerified -> buildString {
                append("Verified AI provenance")
                generatorName?.let { append(" · $it") }
                digitalSourceType?.let { append(" · $it") }
            }
            c2paSignatureStatus == "unsigned_claim_only" ->
                "Unsigned metadata claim only (not cryptographically structured)"
            aiHint -> "Metadata AI hint detected (${generatorName ?: "C2PA present"})"
            cameraMakeModel != null -> "Unsigned camera EXIF ($cameraMakeModel)"
            else -> "No C2PA or AI generation metadata found."
        }

        return ProvenanceReport(
            format = format,
            hasC2pa = hasC2pa,
            c2paSignatureStatus = c2paSignatureStatus,
            hasPngGenMetadata = hasPngGen,
            digitalSourceType = digitalSourceType,
            generatorName = generatorName,
            cameraMakeModel = cameraMakeModel,
            hasGpsExif = hasGpsExif,
            aiVerified = aiVerified,
            aiHint = aiHint,
            findings = findings,
            summary = summary,
        )
    }

    /**
     * Strips ALL EXIF, GPS coordinates, XMP, ICC profile, and PNG text chunks by decoding
     * to a clean pixel Bitmap and re-encoding as stripped JPEG (quality 92) before any
     * user-consented contribution upload. Falls back to lossless binary container stripping
     * when Bitmap decoding is unavailable (e.g., headless JVM tests or exotic streams).
     */
    fun stripMetadataForContribution(rawBytes: ByteArray): ByteArray? {
        val bitmap = runCatching {
            BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size)
        }.getOrNull()
        if (bitmap != null) {
            return try {
                stripBitmapForContribution(bitmap)
            } finally {
                bitmap.recycle()
            }
        }
        return stripMetadataBinary(rawBytes)
    }

    /**
     * Pure-JVM container-level metadata stripper for JPEG (removes APP1–APP15 & COM segments
     * carrying EXIF/GPS/XMP/C2PA/ICC) and PNG (removes tEXt, iTXt, zTXt, caBX, eXIf chunks).
     */
    fun stripMetadataBinary(rawBytes: ByteArray): ByteArray? {
        return when (detectFormat(rawBytes)) {
            "jpeg" -> stripJpegMetadata(rawBytes)
            "png" -> stripPngMetadata(rawBytes)
            else -> null
        }
    }

    private fun stripJpegMetadata(bytes: ByteArray): ByteArray? {
        if (bytes.size < 4 || bytes[0] != 0xFF.toByte() || bytes[1] != 0xD8.toByte()) return null
        val out = ByteArrayOutputStream(bytes.size)
        out.write(0xFF)
        out.write(0xD8)
        var offset = 2

        while (offset + 1 < bytes.size) {
            while (offset < bytes.size && bytes[offset] != 0xFF.toByte()) {
                offset++
            }
            if (offset + 1 >= bytes.size) break
            while (offset + 1 < bytes.size && bytes[offset + 1] == 0xFF.toByte()) {
                offset++
            }
            if (offset + 1 >= bytes.size) break

            val marker = bytes[offset + 1].toInt() and 0xFF
            if (marker == 0xDA || marker == 0xD9) {
                out.write(bytes, offset, bytes.size - offset)
                return out.toByteArray()
            }
            if (marker in 0xD0..0xD7 || marker == 0x01) {
                out.write(bytes, offset, 2)
                offset += 2
                continue
            }
            if (offset + 3 >= bytes.size) break
            val segLen = ((bytes[offset + 2].toInt() and 0xFF) shl 8) or (bytes[offset + 3].toInt() and 0xFF)
            if (segLen < 2 || offset + 2 + segLen > bytes.size) break

            val isMetadataSegment = (marker in 0xE1..0xEF) || marker == 0xFE
            if (!isMetadataSegment) {
                out.write(bytes, offset, 2 + segLen)
            }
            offset += 2 + segLen
        }
        return out.toByteArray()
    }

    private fun stripPngMetadata(bytes: ByteArray): ByteArray? {
        if (bytes.size < 8) return null
        val out = ByteArrayOutputStream(bytes.size)
        out.write(bytes, 0, 8)
        var offset = 8
        val strippedTypes = setOf("tEXt", "iTXt", "zTXt", "caBX", "eXIf")

        while (offset + 12 <= bytes.size) {
            val length = readUint32BE(bytes, offset)
            val type = String(bytes, offset + 4, 4, StandardCharsets.ISO_8859_1)
            val totalChunk = 12 + length
            if (length < 0 || offset + totalChunk > bytes.size) break
            if (type !in strippedTypes) {
                out.write(bytes, offset, totalChunk)
            }
            offset += totalChunk
            if (type == "IEND") break
        }
        return out.toByteArray()
    }

    fun stripBitmapForContribution(bitmap: Bitmap): ByteArray {
        val out = ByteArrayOutputStream()
        bitmap.compress(Bitmap.CompressFormat.JPEG, 92, out)
        return out.toByteArray()
    }

    // -------------------------------------------------------------------------
    // Hardened C2PA JUMBF + CBOR COSE_Sign1 + ASN.1 DER X.509 Structural Parser
    // -------------------------------------------------------------------------

    internal data class JumbfInspection(
        var hasJumbfBox: Boolean = false,
        var hasJumbfOrC2pa: Boolean = false,
        var hasC2paContext: Boolean = false,
        var hasC2clBox: Boolean = false,
        var hasC2csBox: Boolean = false,
        var hasCoseSign1: Boolean = false,
        var hasX509Chain: Boolean = false,
        var signatureStatus: String = "none",
        val extractedStrings: MutableList<String> = mutableListOf(),
    )

    private data class CborHeader(
        val major: Int,
        val ai: Int,
        val arg: Long,
        val headerLen: Int,
    )

    private fun readUint16BE(bytes: ByteArray, offset: Int): Int =
        ((bytes[offset].toInt() and 0xFF) shl 8) or (bytes[offset + 1].toInt() and 0xFF)

    private fun readUint32BE(bytes: ByteArray, offset: Int): Int =
        ((bytes[offset].toInt() and 0xFF) shl 24) or
            ((bytes[offset + 1].toInt() and 0xFF) shl 16) or
            ((bytes[offset + 2].toInt() and 0xFF) shl 8) or
            (bytes[offset + 3].toInt() and 0xFF)

    private fun readUint32BELong(bytes: ByteArray, offset: Int): Long =
        readUint32BE(bytes, offset).toLong() and 0xFFFFFFFFL

    private fun readAscii(bytes: ByteArray, start: Int, end: Int): String {
        val s = start.coerceAtLeast(0)
        val e = end.coerceAtMost(bytes.size)
        if (e <= s) return ""
        return String(bytes, s, e - s, StandardCharsets.ISO_8859_1)
    }

    private fun extractPrintableStrings(bytes: ByteArray, start: Int = 0, end: Int = bytes.size, minLength: Int = 4): List<String> {
        val results = mutableListOf<String>()
        val lo = start.coerceAtLeast(0)
        val hi = end.coerceAtMost(bytes.size)
        var spanStart = -1
        for (i in lo until hi) {
            val b = bytes[i].toInt() and 0xFF
            val printable = (b in 0x20..0x7E) || b == 0x09 || b == 0x0A || b == 0x0D
            if (printable) {
                if (spanStart == -1) spanStart = i
            } else {
                if (spanStart != -1 && i - spanStart >= minLength) {
                    val str = String(bytes, spanStart, i - spanStart, StandardCharsets.UTF_8).trim()
                    if (str.length >= minLength) results += str
                }
                spanStart = -1
            }
        }
        if (spanStart != -1 && hi - spanStart >= minLength) {
            val str = String(bytes, spanStart, hi - spanStart, StandardCharsets.UTF_8).trim()
            if (str.length >= minLength) results += str
        }
        return results
    }

    private fun readCborHeader(bytes: ByteArray, offset: Int): CborHeader? {
        if (offset < 0 || offset >= bytes.size) return null
        val ib = bytes[offset].toInt() and 0xFF
        val major = ib shr 5
        val ai = ib and 0x1F
        return when {
            ai < 24 -> CborHeader(major, ai, ai.toLong(), 1)
            ai == 24 -> {
                if (offset + 2 > bytes.size) null
                else CborHeader(major, ai, (bytes[offset + 1].toInt() and 0xFF).toLong(), 2)
            }
            ai == 25 -> {
                if (offset + 3 > bytes.size) null
                else CborHeader(major, ai, readUint16BE(bytes, offset + 1).toLong(), 3)
            }
            ai == 26 -> {
                if (offset + 5 > bytes.size) null
                else CborHeader(major, ai, readUint32BELong(bytes, offset + 1), 5)
            }
            ai == 27 -> {
                if (offset + 9 > bytes.size) null
                else {
                    val hi = readUint32BELong(bytes, offset + 1)
                    val lo = readUint32BELong(bytes, offset + 5)
                    CborHeader(major, ai, (hi shl 32) or lo, 9)
                }
            }
            ai == 31 -> CborHeader(major, ai, 0L, 1)
            else -> null
        }
    }

    private fun skipCborItem(bytes: ByteArray, offset: Int, depth: Int = 0): Int {
        if (depth > 24 || offset < 0 || offset >= bytes.size) return -1
        val hdr = readCborHeader(bytes, offset) ?: return -1
        var cur = offset + hdr.headerLen

        if (hdr.major == 0 || hdr.major == 1 || hdr.major == 7) return cur

        if (hdr.major == 2 || hdr.major == 3) {
            if (hdr.ai == 31) {
                while (cur < bytes.size) {
                    if ((bytes[cur].toInt() and 0xFF) == 0xFF) return cur + 1
                    cur = skipCborItem(bytes, cur, depth + 1)
                    if (cur < 0) return -1
                }
                return -1
            }
            val next = cur.toLong() + hdr.arg
            return if (next < 0 || next > bytes.size) -1 else next.toInt()
        }

        if (hdr.major == 4) {
            if (hdr.ai == 31) {
                while (cur < bytes.size) {
                    if ((bytes[cur].toInt() and 0xFF) == 0xFF) return cur + 1
                    cur = skipCborItem(bytes, cur, depth + 1)
                    if (cur < 0) return -1
                }
                return -1
            }
            val count = hdr.arg.coerceAtMost(256L).toInt()
            for (i in 0 until count) {
                cur = skipCborItem(bytes, cur, depth + 1)
                if (cur < 0) return -1
            }
            return cur
        }

        if (hdr.major == 5) {
            if (hdr.ai == 31) {
                while (cur < bytes.size) {
                    if ((bytes[cur].toInt() and 0xFF) == 0xFF) return cur + 1
                    cur = skipCborItem(bytes, cur, depth + 1)
                    if (cur < 0) return -1
                    cur = skipCborItem(bytes, cur, depth + 1)
                    if (cur < 0) return -1
                }
                return -1
            }
            val count = hdr.arg.coerceAtMost(256L).toInt()
            for (i in 0 until count) {
                cur = skipCborItem(bytes, cur, depth + 1)
                if (cur < 0) return -1
                cur = skipCborItem(bytes, cur, depth + 1)
                if (cur < 0) return -1
            }
            return cur
        }

        if (hdr.major == 6) {
            return skipCborItem(bytes, cur, depth + 1)
        }

        return -1
    }

    /**
     * Checks if `bytes` at `offset` starts with an ASN.1 DER X.509 Certificate SEQUENCE
     * (`0x30 0x82 <lenHi> <lenLo> 0x30 ...` or `0x30 0x81 <len> 0x30 ...`).
     */
    private fun isDerX509Sequence(bytes: ByteArray, offset: Int): Boolean {
        if (offset < 0 || offset + 5 > bytes.size) return false
        if ((bytes[offset].toInt() and 0xFF) != 0x30) return false

        val lenByte = bytes[offset + 1].toInt() and 0xFF
        if (lenByte == 0x82) {
            if (offset + 6 > bytes.size) return false
            val seqLen = readUint16BE(bytes, offset + 2)
            if (seqLen < 4 || offset + 4 + seqLen > bytes.size) return false
            return (bytes[offset + 4].toInt() and 0xFF) == 0x30
        }
        if (lenByte == 0x81) {
            if (offset + 5 > bytes.size) return false
            val seqLen = bytes[offset + 2].toInt() and 0xFF
            if (seqLen < 4 || offset + 3 + seqLen > bytes.size) return false
            return (bytes[offset + 3].toInt() and 0xFF) == 0x30
        }
        return false
    }

    private fun scanBufferForDerX509(bytes: ByteArray): Boolean {
        for (i in 0..(bytes.size - 6)) {
            val b0 = bytes[i].toInt() and 0xFF
            val b1 = bytes[i + 1].toInt() and 0xFF
            if (b0 == 0x30 && (b1 == 0x82 || b1 == 0x81) && isDerX509Sequence(bytes, i)) {
                return true
            }
        }
        return false
    }

    private fun inspectCborMapForX5Chain(
        bytes: ByteArray,
        mapOffset: Int,
        depth: Int = 0,
    ): Pair<Boolean, Boolean> {
        if (depth > 8 || mapOffset < 0 || mapOffset >= bytes.size) return false to false
        val hdr = readCborHeader(bytes, mapOffset) ?: return false to false
        if (hdr.major != 5) return false to false

        var hasX5ChainKey = false
        var hasDerCert = false
        var cur = mapOffset + hdr.headerLen
        val maxPairs = if (hdr.ai == 31) 64 else hdr.arg.coerceAtMost(64L).toInt()

        for (i in 0 until maxPairs) {
            if (hdr.ai == 31 && cur < bytes.size && (bytes[cur].toInt() and 0xFF) == 0xFF) break
            val keyHdr = readCborHeader(bytes, cur) ?: break
            val valOffset = skipCborItem(bytes, cur, depth + 1)
            if (valOffset < 0) break

            var isX5Key = false
            if (keyHdr.major == 0 && keyHdr.arg == 33L) {
                // RFC 9360 COSE header parameter 33 = x5chain
                isX5Key = true
            } else if (keyHdr.major == 3 && keyHdr.arg == 7L) {
                val keyStr = readAscii(bytes, cur + keyHdr.headerLen, cur + keyHdr.headerLen + 7)
                if (keyStr == "x5chain") isX5Key = true
            }

            if (isX5Key) {
                hasX5ChainKey = true
                val valHdr = readCborHeader(bytes, valOffset)
                if (valHdr != null) {
                    if (valHdr.major == 2 && valHdr.ai != 31) {
                        val bStart = valOffset + valHdr.headerLen
                        val bEnd = (bStart + valHdr.arg.toInt()).coerceAtMost(bytes.size)
                        if (bEnd > bStart && isDerX509Sequence(bytes.copyOfRange(bStart, bEnd), 0)) {
                            hasDerCert = true
                        }
                    } else if (valHdr.major == 4 && valHdr.ai != 31) {
                        var elemCur = valOffset + valHdr.headerLen
                        val count = valHdr.arg.coerceAtMost(16L).toInt()
                        for (j in 0 until count) {
                            val elemHdr = readCborHeader(bytes, elemCur) ?: break
                            if (elemHdr.major == 2 && elemHdr.ai != 31) {
                                val bStart = elemCur + elemHdr.headerLen
                                val bEnd = (bStart + elemHdr.arg.toInt()).coerceAtMost(bytes.size)
                                if (bEnd > bStart && isDerX509Sequence(bytes.copyOfRange(bStart, bEnd), 0)) {
                                    hasDerCert = true
                                }
                            }
                            val nextElem = skipCborItem(bytes, elemCur, depth + 2)
                            if (nextElem < 0) break
                            elemCur = nextElem
                        }
                    }
                }
            }

            val nextCur = skipCborItem(bytes, valOffset, depth + 1)
            if (nextCur < 0) break
            cur = nextCur
        }

        return hasX5ChainKey to hasDerCert
    }

    private fun inspectC2csSignaturePayload(payload: ByteArray): Pair<Boolean, Boolean> {
        var hasCoseSign1 = false
        var hasX509Chain = false

        for (i in 0..(payload.size - 6)) {
            // CBOR Tag 18 (0xD2) wrapping 4-element CBOR array (0x84)
            if ((payload[i].toInt() and 0xFF) != 0xD2 || (payload[i + 1].toInt() and 0xFF) != 0x84) continue

            val protOffset = i + 2
            val protHdr = readCborHeader(payload, protOffset) ?: continue
            if (protHdr.major != 2) continue
            val unprotOffset = skipCborItem(payload, protOffset)
            if (unprotOffset < 0) continue

            val unprotHdr = readCborHeader(payload, unprotOffset) ?: continue
            if (unprotHdr.major != 5) continue
            val payloadOffset = skipCborItem(payload, unprotOffset)
            if (payloadOffset < 0) continue

            val plHdr = readCborHeader(payload, payloadOffset) ?: continue
            val isDetachedOrBytes = (plHdr.major == 7 && plHdr.ai == 22) || plHdr.major == 2
            if (!isDetachedOrBytes) continue
            val sigOffset = skipCborItem(payload, payloadOffset)
            if (sigOffset < 0) continue

            val sigHdr = readCborHeader(payload, sigOffset) ?: continue
            if (sigHdr.major != 2 || sigHdr.arg <= 0L) continue
            val endOffset = skipCborItem(payload, sigOffset)
            if (endOffset < 0) continue

            hasCoseSign1 = true

            val (unprotHasKey, unprotHasDer) = inspectCborMapForX5Chain(payload, unprotOffset)
            if (unprotHasDer || unprotHasKey) {
                hasX509Chain = unprotHasDer || scanBufferForDerX509(payload)
            }

            if (!hasX509Chain && protHdr.ai != 31 && protHdr.arg > 0L) {
                val pStart = protOffset + protHdr.headerLen
                val pEnd = (pStart + protHdr.arg.toInt()).coerceAtMost(payload.size)
                if (pEnd > pStart) {
                    val (protHasKey, protHasDer) = inspectCborMapForX5Chain(payload.copyOfRange(pStart, pEnd), 0)
                    if (protHasDer || (protHasKey && scanBufferForDerX509(payload))) {
                        hasX509Chain = true
                    }
                }
            }

            if (!hasX509Chain && scanBufferForDerX509(payload)) {
                hasX509Chain = true
            }

            if (hasCoseSign1 && hasX509Chain) break
        }

        return hasCoseSign1 to hasX509Chain
    }

    private fun walkJumbfBoxes(
        bytes: ByteArray,
        start: Int,
        end: Int,
        depth: Int,
        state: JumbfInspection,
        enclosingLabel: String = "",
    ) {
        if (depth > 16 || end - start < 8) return
        var offset = start
        var currentSuperboxLabel = enclosingLabel

        while (offset + 8 <= end) {
            val rawSize = readUint32BELong(bytes, offset)
            val boxType = readAscii(bytes, offset + 4, offset + 8)
            var headerSize = 8
            var boxSize = rawSize

            if (rawSize == 1L) {
                if (offset + 16 > end) break
                val hi = readUint32BELong(bytes, offset + 8)
                val lo = readUint32BELong(bytes, offset + 12)
                boxSize = (hi shl 32) or lo
                headerSize = 16
            } else if (rawSize == 0L) {
                boxSize = (end - offset).toLong()
            }

            if (boxSize < headerSize || offset.toLong() + boxSize > end.toLong()) break

            val payloadStart = offset + headerSize
            val payloadEnd = (offset.toLong() + boxSize).toInt()

            when (boxType) {
                "jumb" -> {
                    state.hasJumbfBox = true
                    state.hasJumbfOrC2pa = true
                    walkJumbfBoxes(bytes, payloadStart, payloadEnd, depth + 1, state, currentSuperboxLabel)
                }
                "jumd" -> {
                    state.hasJumbfOrC2pa = true
                    if (payloadEnd - payloadStart > 17) {
                        val labelStrings = extractPrintableStrings(bytes, payloadStart + 17, payloadEnd, minLength = 3)
                        for (s in labelStrings) {
                            state.extractedStrings += s
                            currentSuperboxLabel = s
                            if (s.contains("c2pa")) state.hasC2paContext = true
                            if (s.startsWith("c2pa.claim")) state.hasC2clBox = true
                            if (s.startsWith("c2pa.signature")) state.hasC2csBox = true
                        }
                    }
                }
                else -> {
                    if (boxType == "c2pa" || boxType == "c2ma" || boxType == "c2cl" || boxType == "c2cs") {
                        state.hasJumbfOrC2pa = true
                        state.hasC2paContext = true
                    }
                    if (boxType == "c2cl") {
                        state.hasC2clBox = true
                    }
                    if (boxType == "c2cs" || currentSuperboxLabel.startsWith("c2pa.signature")) {
                        state.hasC2csBox = true
                        val payloadSlice = bytes.copyOfRange(payloadStart, payloadEnd)
                        val (hasCose, hasX509) = inspectC2csSignaturePayload(payloadSlice)
                        if (hasCose) state.hasCoseSign1 = true
                        if (hasX509) state.hasX509Chain = true
                    }

                    val strings = extractPrintableStrings(bytes, payloadStart, payloadEnd, minLength = 4)
                    for (s in strings) {
                        state.extractedStrings += s
                        if (s.contains("c2pa") || s.contains("trainedAlgorithmicMedia", ignoreCase = true)) {
                            state.hasJumbfOrC2pa = true
                        }
                    }
                }
            }

            offset = payloadEnd
        }
    }

    internal fun inspectJumbfPayload(payload: ByteArray): JumbfInspection {
        val state = JumbfInspection()
        walkJumbfBoxes(payload, 0, payload.size, 0, state)

        // Fallback if JPEG-XT APP11 header precedes JUMBF box (CI='JP' + En(2) + Z(4) = 8 bytes)
        if (!state.hasJumbfBox && payload.size >= 16 &&
            payload[0] == 0x4A.toByte() && payload[1] == 0x50.toByte()
        ) {
            walkJumbfBoxes(payload, 8, payload.size, 0, state)
        }

        val rawStrings = extractPrintableStrings(payload, 0, payload.size, minLength = 4)
        for (s in rawStrings) {
            if (s !in state.extractedStrings) state.extractedStrings += s
            if (s.contains("c2pa") || s.contains("jumb") ||
                s.contains("trainedAlgorithmicMedia", ignoreCase = true)
            ) {
                state.hasJumbfOrC2pa = true
            }
        }

        val isSignedStructurePresent =
            state.hasJumbfBox &&
                state.hasC2paContext &&
                state.hasC2clBox &&
                state.hasC2csBox &&
                state.hasCoseSign1 &&
                state.hasX509Chain

        state.signatureStatus = when {
            isSignedStructurePresent -> "signed_structure_present"
            state.hasJumbfOrC2pa || state.extractedStrings.isNotEmpty() -> "unsigned_claim_only"
            else -> "none"
        }

        return state
    }

    /**
     * Extracts candidate JUMBF payloads from JPEG APP11 segments (reassembling multi-segment
     * JPEG-XT boxes), WebP, or ISOBMFF containers.
     */
    private fun extractContainerJumbfPayloads(format: String, bytes: ByteArray): List<ByteArray> {
        val payloads = mutableListOf<ByteArray>()
        if (format == "jpeg" && bytes.size >= 4 && bytes[0] == 0xFF.toByte() && bytes[1] == 0xD8.toByte()) {
            val app11ByEn = LinkedHashMap<Int, MutableList<Pair<Long, ByteArray>>>()
            var offset = 2
            while (offset + 4 < bytes.size) {
                while (offset < bytes.size && bytes[offset] != 0xFF.toByte()) offset++
                if (offset + 1 >= bytes.size) break
                while (offset + 1 < bytes.size && bytes[offset + 1] == 0xFF.toByte()) offset++
                if (offset + 1 >= bytes.size) break
                val marker = bytes[offset + 1].toInt() and 0xFF
                if (marker == 0xDA || marker == 0xD9) break
                if (marker in 0xD0..0xD7 || marker == 0x01) {
                    offset += 2
                    continue
                }
                if (offset + 4 > bytes.size) break
                val segLen = readUint16BE(bytes, offset + 2)
                if (segLen < 2 || offset + 2 + segLen > bytes.size) break
                if (marker == 0xEB) {
                    // APP11 JPEG-XT JUMBF segment
                    val segData = bytes.copyOfRange(offset + 4, offset + 2 + segLen)
                    if (segData.size >= 8 && segData[0] == 0x4A.toByte() && segData[1] == 0x50.toByte()) {
                        val en = readUint16BE(segData, 2)
                        val z = readUint32BELong(segData, 4)
                        app11ByEn.getOrPut(en) { mutableListOf() } += z to segData.copyOfRange(8, segData.size)
                    } else {
                        payloads += segData
                    }
                }
                offset += 2 + segLen
            }
            for ((_, parts) in app11ByEn) {
                val combined = ByteArrayOutputStream()
                parts.sortedBy { it.first }.forEach { combined.write(it.second) }
                payloads += combined.toByteArray()
            }
        }

        // Also locate any inline JUMBF superbox in WebP / ISOBMFF / non-APP11 containers
        if (payloads.isEmpty()) {
            val jumbOffset = findBoxTypeOffset(bytes, "jumb")
            if (jumbOffset >= 0) {
                payloads += bytes.copyOfRange(jumbOffset, bytes.size)
            }
        }
        return payloads
    }

    private fun findBoxTypeOffset(bytes: ByteArray, type4: String): Int {
        val target = type4.toByteArray(StandardCharsets.ISO_8859_1)
        if (target.size != 4 || bytes.size < 8) return -1
        for (i in 4..(bytes.size - 4)) {
            if (bytes[i] == target[0] &&
                bytes[i + 1] == target[1] &&
                bytes[i + 2] == target[2] &&
                bytes[i + 3] == target[3]
            ) {
                val boxStart = i - 4
                val sz = readUint32BELong(bytes, boxStart)
                if (sz >= 8L && boxStart.toLong() + sz <= bytes.size.toLong()) {
                    return boxStart
                }
            }
        }
        return -1
    }

    private data class PngMetaResult(
        val hasCabx: Boolean,
        val hasGenChunks: Boolean,
        val c2paSignatureStatus: String,
        val hasAiClaim: Boolean,
        val generator: String?,
        val digitalSourceType: String?,
    )

    private fun scanPngChunks(bytes: ByteArray): PngMetaResult {
        var hasCabx = false
        var hasGenChunks = false
        var c2paSigStatus = "none"
        var hasAiClaim = false
        var generator: String? = null
        var digitalSourceType: String? = null

        var offset = 8
        while (offset + 12 <= bytes.size) {
            val length = readUint32BE(bytes, offset)
            val type = String(bytes, offset + 4, 4, StandardCharsets.ISO_8859_1)
            val dataStart = offset + 8
            val dataEnd = dataStart + length
            if (length < 0 || dataEnd + 4 > bytes.size) break

            when (type) {
                "caBX" -> {
                    hasCabx = true
                    val chunkBytes = bytes.copyOfRange(dataStart, dataEnd)
                    val jumbf = inspectJumbfPayload(chunkBytes)
                    if (jumbf.signatureStatus == "signed_structure_present") {
                        c2paSigStatus = "signed_structure_present"
                    } else if (c2paSigStatus == "none") {
                        c2paSigStatus = "unsigned_claim_only"
                    }
                    val joined = jumbf.extractedStrings.joinToString("\n")
                    val dst = extractDigitalSourceType(joined)
                    if (dst != null) digitalSourceType = dst
                    if (hasAiC2paAssertion(joined) || isAiDigitalSource(dst)) {
                        hasAiClaim = true
                    }
                    if (generator == null) generator = matchGenerator(joined)
                }

                "tEXt", "iTXt", "zTXt" -> {
                    val decoded = decodePngTextChunk(type, bytes, dataStart, dataEnd)
                    if (decoded != null) {
                        val (keyword, value) = decoded
                        val kwLower = keyword.lowercase()
                        if (kwLower == "parameters" || kwLower == "prompt" || kwLower == "workflow") {
                            hasGenChunks = true
                            generator = generator ?: when (kwLower) {
                                "workflow", "prompt" -> "ComfyUI"
                                else -> matchGenerator(value) ?: "Stable Diffusion"
                            }
                        } else if (matchGenerator(value) != null) {
                            generator = generator ?: matchGenerator(value)
                        }
                        if (digitalSourceType == null) {
                            digitalSourceType = extractDigitalSourceType(value)
                        }
                    }
                }
            }

            offset = dataEnd + 4
            if (type == "IEND") break
        }

        return PngMetaResult(
            hasCabx = hasCabx,
            hasGenChunks = hasGenChunks,
            c2paSignatureStatus = c2paSigStatus,
            hasAiClaim = hasAiClaim,
            generator = generator,
            digitalSourceType = digitalSourceType,
        )
    }

    private fun decodePngTextChunk(
        type: String,
        bytes: ByteArray,
        start: Int,
        end: Int,
    ): Pair<String, String>? {
        var nul = start
        while (nul < end && bytes[nul] != 0.toByte()) nul++
        if (nul >= end) return null
        val keyword = String(bytes, start, nul - start, StandardCharsets.ISO_8859_1)

        return when (type) {
            "tEXt" -> keyword to String(bytes, nul + 1, end - (nul + 1), StandardCharsets.ISO_8859_1)
            "zTXt" -> {
                if (nul + 2 >= end) return null
                val inflated = inflateBytes(bytes, nul + 2, end) ?: return null
                keyword to String(inflated, StandardCharsets.UTF_8)
            }
            "iTXt" -> {
                if (nul + 3 >= end) return null
                val compressionFlag = bytes[nul + 1].toInt() and 0xFF
                var p = nul + 3
                while (p < end && bytes[p] != 0.toByte()) p++
                p++
                while (p < end && bytes[p] != 0.toByte()) p++
                p++
                if (p > end) return null
                val text = if (compressionFlag == 1) {
                    val inflated = inflateBytes(bytes, p, end) ?: return null
                    String(inflated, StandardCharsets.UTF_8)
                } else {
                    String(bytes, p, end - p, StandardCharsets.UTF_8)
                }
                keyword to text
            }
            else -> null
        }
    }

    private fun inflateBytes(bytes: ByteArray, start: Int, end: Int): ByteArray? = runCatching {
        val inflater = Inflater()
        inflater.setInput(bytes, start, end - start)
        val out = ByteArrayOutputStream()
        val buf = ByteArray(2048)
        var total = 0
        while (!inflater.finished() && total < 256 * 1024) {
            val count = inflater.inflate(buf)
            if (count <= 0) break
            out.write(buf, 0, count)
            total += count
        }
        inflater.end()
        out.toByteArray()
    }.getOrNull()

    private fun detectFormat(bytes: ByteArray): String {
        if (bytes.size >= 8 &&
            bytes[0] == 0x89.toByte() && bytes[1] == 0x50.toByte() &&
            bytes[2] == 0x4E.toByte() && bytes[3] == 0x47.toByte()
        ) return "png"
        if (bytes.size >= 3 &&
            bytes[0] == 0xFF.toByte() && bytes[1] == 0xD8.toByte() && bytes[2] == 0xFF.toByte()
        ) return "jpeg"
        if (bytes.size >= 12 &&
            String(bytes, 0, 4, StandardCharsets.ISO_8859_1) == "RIFF" &&
            String(bytes, 8, 4, StandardCharsets.ISO_8859_1) == "WEBP"
        ) return "webp"
        if (bytes.size >= 12 &&
            String(bytes, 4, 4, StandardCharsets.ISO_8859_1) == "ftyp"
        ) return "isobmff"
        return "unknown"
    }

    private fun extractDigitalSourceType(text: String): String? {
        val regex = Regex(
            "(?:digitalsourcetype/|DigitalSourceType[\"=:>\\s]+)([a-zA-Z0-9_\\-]+)",
            RegexOption.IGNORE_CASE,
        )
        val matched = regex.find(text)?.groupValues?.getOrNull(1)?.lowercase()
        if (matched != null) return matched
        val lower = text.lowercase()
        return aiSourceMarkers.firstOrNull { lower.contains(it) }
    }

    private fun hasAiC2paAssertion(text: String): Boolean {
        val lower = text.lowercase()
        return aiSourceMarkers.any { lower.contains(it) }
    }

    private fun isAiDigitalSource(dst: String?): Boolean {
        if (dst == null) return false
        val lower = dst.lowercase()
        return aiSourceMarkers.any { lower.contains(it) }
    }

    private fun matchGenerator(text: String): String? =
        knownGenerators.firstOrNull { (regex, _) -> regex.containsMatchIn(text) }?.second
}
