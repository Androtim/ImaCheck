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
 * Local zero-network provenance inspector for C2PA JUMBF/caBX, PNG ComfyUI/SD chunks,
 * XMP DigitalSourceType, and EXIF camera/GPS metadata, plus PII/EXIF stripper for safe
 * community dataset contributions.
 */
class LocalProvenanceReader {

    private val aiSourceMarkers = listOf(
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
        var hasPngGen = false
        var digitalSourceType: String? = null
        var generatorName: String? = null
        var cameraMakeModel: String? = null
        var hasGpsExif = false

        // 1. Standard Android ExifInterface pass (camera make/model, software, GPS presence)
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
                    val verified = isAiDigitalSource(dst)
                    findings += ProvenanceFinding(
                        kind = "xmp_digital_source",
                        title = "IPTC DigitalSourceType",
                        detail = dst,
                        isAiVerified = verified,
                    )
                }
                if (xmp.contains("c2pa", ignoreCase = true)) {
                    hasC2pa = true
                }
            }
        }

        // 2. Binary container pass for C2PA JUMBF/caBX & PNG ComfyUI/SD chunks
        when (format) {
            "png" -> {
                val pngMeta = scanPngChunks(bytes)
                if (pngMeta.hasCabx) {
                    hasC2pa = true
                    findings += ProvenanceFinding(
                        kind = "c2pa",
                        title = "C2PA PNG caBX",
                        detail = "Embedded C2PA Content Credentials chunk",
                        isAiVerified = pngMeta.aiVerified,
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
            }

            "jpeg", "webp", "isobmff" -> {
                val bounded = bytes.copyOfRange(0, minOf(bytes.size, 512 * 1024))
                val ascii = String(bounded, StandardCharsets.ISO_8859_1)
                if (ascii.contains("c2pa") || ascii.contains("jumb")) {
                    hasC2pa = true
                    val dst = digitalSourceType ?: extractDigitalSourceType(ascii)
                    digitalSourceType = dst
                    val verified = isAiDigitalSource(dst)
                    findings += ProvenanceFinding(
                        kind = "c2pa",
                        title = "C2PA JUMBF Container",
                        detail = dst?.let { "DigitalSourceType=$it" } ?: "C2PA manifest present",
                        isAiVerified = verified,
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

        val aiVerified = findings.any { it.isAiVerified } || isAiDigitalSource(digitalSourceType)
        val aiHint = aiVerified || generatorName != null || hasC2pa

        val summary = when {
            aiVerified -> buildString {
                append("Verified AI provenance")
                generatorName?.let { append(" · $it") }
                digitalSourceType?.let { append(" · $it") }
            }
            aiHint -> "Metadata AI hint detected (${generatorName ?: "C2PA present"})"
            cameraMakeModel != null -> "Unsigned camera EXIF ($cameraMakeModel)"
            else -> "No C2PA or AI generation metadata found."
        }

        return ProvenanceReport(
            format = format,
            hasC2pa = hasC2pa,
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
            // Skip any fill 0xFF bytes before marker
            while (offset < bytes.size && bytes[offset] != 0xFF.toByte()) {
                offset++
            }
            if (offset + 1 >= bytes.size) break
            while (offset + 1 < bytes.size && bytes[offset + 1] == 0xFF.toByte()) {
                offset++
            }
            if (offset + 1 >= bytes.size) break

            val marker = bytes[offset + 1].toInt() and 0xFF
            // Start of Scan (SOS) or EOI: copy rest of entropy-coded bitstream verbatim
            if (marker == 0xDA || marker == 0xD9) {
                out.write(bytes, offset, bytes.size - offset)
                return out.toByteArray()
            }
            // Standalone markers without length (RST0..RST7, TEM)
            if (marker in 0xD0..0xD7 || marker == 0x01) {
                out.write(bytes, offset, 2)
                offset += 2
                continue
            }
            if (offset + 3 >= bytes.size) break
            val segLen = ((bytes[offset + 2].toInt() and 0xFF) shl 8) or (bytes[offset + 3].toInt() and 0xFF)
            if (segLen < 2 || offset + 2 + segLen > bytes.size) break

            // Strip APP1..APP15 (0xE1..0xEF: EXIF, GPS, XMP, JUMBF/C2PA, ICC, IPTC) and COM (0xFE)
            // Keep APP0 (0xE0 JFIF) and all SOF/DQT/DHT/DRI segments
            val shouldStrip = (marker in 0xE1..0xEF) || marker == 0xFE
            if (!shouldStrip) {
                out.write(bytes, offset, 2 + segLen)
            }
            offset += 2 + segLen
        }
        return out.toByteArray()
    }

    private fun stripPngMetadata(bytes: ByteArray): ByteArray? {
        if (bytes.size < 8) return null
        val strippedTypes = setOf("tEXt", "iTXt", "zTXt", "caBX", "eXIf", "iCCP")
        val out = ByteArrayOutputStream(bytes.size)
        out.write(bytes, 0, 8) // PNG signature
        var offset = 8
        while (offset + 12 <= bytes.size) {
            val len = readUInt32BE(bytes, offset).toInt()
            if (len < 0 || offset + 12 + len > bytes.size) break
            val type = String(bytes, offset + 4, 4, StandardCharsets.US_ASCII)
            val totalChunkLen = 12 + len
            if (type !in strippedTypes) {
                out.write(bytes, offset, totalChunkLen)
            }
            offset += totalChunkLen
            if (type == "IEND") break
        }
        return out.toByteArray()
    }

    fun stripBitmapForContribution(bitmap: Bitmap): ByteArray {
        val out = ByteArrayOutputStream()
        // Re-encoding from Bitmap produces a clean JFIF stream with zero EXIF/GPS/XMP tags
        bitmap.compress(Bitmap.CompressFormat.JPEG, 92, out)
        return out.toByteArray()
    }

    private data class PngScanResult(
        val hasCabx: Boolean,
        val hasGenChunks: Boolean,
        val aiVerified: Boolean,
        val generator: String?,
        val digitalSourceType: String?,
    )

    private fun scanPngChunks(bytes: ByteArray): PngScanResult {
        var offset = 8
        var hasCabx = false
        var hasGen = false
        var aiVerified = false
        var generator: String? = null
        var dst: String? = null

        while (offset + 12 <= bytes.size) {
            val len = readUInt32BE(bytes, offset).toInt()
            if (len < 0 || offset + 12 + len > bytes.size) break
            val type = String(bytes, offset + 4, 4, StandardCharsets.US_ASCII)
            val dataStart = offset + 8
            val dataEnd = dataStart + len

            when (type) {
                "caBX" -> {
                    hasCabx = true
                    val text = String(bytes, dataStart, len, StandardCharsets.ISO_8859_1)
                    dst = dst ?: extractDigitalSourceType(text)
                    if (isAiDigitalSource(dst)) aiVerified = true
                }
                "tEXt", "iTXt", "zTXt" -> {
                    val chunk = bytes.copyOfRange(dataStart, dataEnd)
                    val nul = chunk.indexOf(0)
                    if (nul > 0) {
                        val key = String(chunk, 0, nul, StandardCharsets.US_ASCII).lowercase()
                        val value = when (type) {
                            "tEXt" -> String(chunk, nul + 1, chunk.size - nul - 1, StandardCharsets.UTF_8)
                            "zTXt" -> if (nul + 2 < chunk.size) inflateZlib(chunk.copyOfRange(nul + 2, chunk.size)) else ""
                            else -> String(chunk, nul + 1, chunk.size - nul - 1, StandardCharsets.UTF_8)
                        }
                        if (key in setOf("parameters", "prompt", "workflow", "comfyui", "sd-metadata")) {
                            hasGen = true
                            aiVerified = true
                            generator = generator ?: matchGenerator(value) ?: if (key == "workflow" || value.contains("class_type")) "ComfyUI" else "Stable Diffusion"
                        }
                        dst = dst ?: extractDigitalSourceType(value)
                        if (isAiDigitalSource(dst)) aiVerified = true
                    }
                }
                "IEND" -> break
            }
            offset = dataEnd + 4
        }
        return PngScanResult(hasCabx, hasGen, aiVerified, generator, dst)
    }

    private fun inflateZlib(data: ByteArray): String {
        return runCatching {
            val inflater = Inflater()
            inflater.setInput(data)
            val buf = ByteArray(4096)
            val out = ByteArrayOutputStream()
            while (!inflater.finished()) {
                val count = inflater.inflate(buf)
                if (count == 0) break
                out.write(buf, 0, count)
            }
            inflater.end()
            out.toString(StandardCharsets.UTF_8.name())
        }.getOrDefault("")
    }

    private fun detectFormat(bytes: ByteArray): String {
        if (bytes.size < 12) return "unknown"
        if (bytes[0] == 0xFF.toByte() && bytes[1] == 0xD8.toByte() && bytes[2] == 0xFF.toByte()) return "jpeg"
        if (bytes[0] == 0x89.toByte() && bytes[1] == 0x50.toByte() && bytes[2] == 0x4E.toByte() && bytes[3] == 0x47.toByte()) return "png"
        if (bytes[0] == 0x52.toByte() && bytes[1] == 0x49.toByte() && bytes[8] == 0x57.toByte() && bytes[9] == 0x45.toByte()) return "webp"
        if (bytes[4] == 0x66.toByte() && bytes[5] == 0x74.toByte() && bytes[6] == 0x79.toByte() && bytes[7] == 0x70.toByte()) return "isobmff"
        return "unknown"
    }

    private fun matchGenerator(text: String): String? =
        knownGenerators.firstOrNull { (regex, _) -> regex.containsMatchIn(text) }?.second

    private fun extractDigitalSourceType(text: String): String? {
        val lower = text.lowercase()
        return aiSourceMarkers.firstOrNull { lower.contains(it) }
            ?: if (lower.contains("digitalcapture")) "digitalCapture" else null
    }

    private fun isAiDigitalSource(dst: String?): Boolean =
        dst != null && aiSourceMarkers.any { dst.lowercase().contains(it) }

    private fun readUInt32BE(bytes: ByteArray, offset: Int): Long =
        ((bytes[offset].toLong() and 0xFF) shl 24) or
            ((bytes[offset + 1].toLong() and 0xFF) shl 16) or
            ((bytes[offset + 2].toLong() and 0xFF) shl 8) or
            (bytes[offset + 3].toLong() and 0xFF)
}
