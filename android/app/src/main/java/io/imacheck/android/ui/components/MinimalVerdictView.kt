package io.imacheck.android.ui.components

import android.content.res.Configuration
import android.graphics.Bitmap
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import io.imacheck.android.ml.DeepCheckClient
import io.imacheck.android.ml.VideoTemporalAggregator
import io.imacheck.android.model.CalibratedState
import io.imacheck.android.model.VerdictResult
import io.imacheck.android.model.VideoScanResult
import io.imacheck.android.ui.theme.ImaCheckPalette

fun verdictHeadline(verdict: VerdictResult): String = when (verdict.state) {
    CalibratedState.VERIFIED_AI -> "AI Generated"
    CalibratedState.LIKELY_AI -> "AI Generated · ${verdict.aiPercent}%"
    CalibratedState.LIKELY_REAL -> "Likely Real · ${(100 - verdict.aiPercent).coerceIn(1, 99)}%"
    CalibratedState.UNCERTAIN -> "Uncertain"
}

fun verdictPlainLine(verdict: VerdictResult, isVideo: Boolean): String = when (verdict.state) {
    CalibratedState.VERIFIED_AI ->
        verdict.provenance.generatorName?.let { "Verified AI metadata from $it." }
            ?: "Verified AI provenance signature found."
    CalibratedState.LIKELY_AI ->
        if (isVideo) "Multiple keyframes show strong AI patterns."
        else "Strong synthetic visual patterns detected."
    CalibratedState.LIKELY_REAL ->
        if (isVideo) "Keyframes look consistent with a real video."
        else "Looks consistent with a real capture."
    CalibratedState.UNCERTAIN ->
        "Mixed signals — could be edited, compressed, or AI."
}

/**
 * Adaptive minimal verdict view:
 * - Portrait: clean vertical scroll column with rounded preview on top.
 * - Landscape: true 2-pane split Row — Left (46%) full-height rounded preview, Right (54%)
 *   independently scrollable verdict, actions, Contribute, and collapsible Details.
 */
@Composable
fun MinimalVerdictView(
    verdict: VerdictResult,
    previewBitmap: Bitmap? = null,
    videoResult: VideoScanResult? = null,
    primaryActionLabel: String = "Check another",
    onPrimaryAction: () -> Unit,
    isCloudChecking: Boolean = false,
    cloudStatusNote: String? = null,
    onManualDeepCheck: (() -> Unit)? = null,
    onQuickContribute: ((String) -> Unit)? = null,
    quickContributeBusy: Boolean = false,
    quickContributeFeedback: String? = null,
    onContribute: (() -> Unit)? = null,
    contributeStatus: String? = null,
    modifier: Modifier = Modifier,
) {
    val isLandscape = LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE
    val hasPreview = previewBitmap != null && !previewBitmap.isRecycled

    if (isLandscape && hasPreview) {
        Row(
            modifier = modifier.fillMaxSize(),
            horizontalArrangement = Arrangement.spacedBy(20.dp),
            verticalAlignment = Alignment.Top,
        ) {
            // Left pane (46%): full-height rounded preview (never crushed!)
            Box(
                modifier = Modifier
                    .weight(0.46f)
                    .fillMaxHeight()
                    .clip(RoundedCornerShape(20.dp))
                    .background(MaterialTheme.colorScheme.surfaceVariant),
                contentAlignment = Alignment.Center,
            ) {
                Image(
                    bitmap = previewBitmap!!.asImageBitmap(),
                    contentDescription = "Checked media preview",
                    contentScale = ContentScale.Fit,
                    modifier = Modifier.fillMaxSize(),
                )
            }

            // Right pane (54%): independently scrollable verdict, actions, details
            Column(
                modifier = Modifier
                    .weight(0.54f)
                    .fillMaxHeight()
                    .verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                VerdictContentColumn(
                    verdict = verdict,
                    videoResult = videoResult,
                    primaryActionLabel = primaryActionLabel,
                    onPrimaryAction = onPrimaryAction,
                    isCloudChecking = isCloudChecking,
                    cloudStatusNote = cloudStatusNote,
                    onManualDeepCheck = onManualDeepCheck,
                    onQuickContribute = onQuickContribute,
                    quickContributeBusy = quickContributeBusy,
                    quickContributeFeedback = quickContributeFeedback,
                    onContribute = onContribute,
                    contributeStatus = contributeStatus,
                )
                Spacer(Modifier.height(8.dp))
            }
        }
    } else {
        Column(
            modifier = modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            if (hasPreview) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .heightIn(min = 180.dp, max = 280.dp)
                        .clip(RoundedCornerShape(20.dp))
                        .background(MaterialTheme.colorScheme.surfaceVariant),
                    contentAlignment = Alignment.Center,
                ) {
                    Image(
                        bitmap = previewBitmap!!.asImageBitmap(),
                        contentDescription = "Checked media preview",
                        contentScale = ContentScale.Crop,
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = 180.dp, max = 280.dp),
                    )
                }
            }

            VerdictContentColumn(
                verdict = verdict,
                videoResult = videoResult,
                primaryActionLabel = primaryActionLabel,
                onPrimaryAction = onPrimaryAction,
                isCloudChecking = isCloudChecking,
                cloudStatusNote = cloudStatusNote,
                onManualDeepCheck = onManualDeepCheck,
                onQuickContribute = onQuickContribute,
                quickContributeBusy = quickContributeBusy,
                quickContributeFeedback = quickContributeFeedback,
                onContribute = onContribute,
                contributeStatus = contributeStatus,
            )
            Spacer(Modifier.height(16.dp))
        }
    }
}

@Composable
private fun VerdictContentColumn(
    verdict: VerdictResult,
    videoResult: VideoScanResult?,
    primaryActionLabel: String,
    onPrimaryAction: () -> Unit,
    isCloudChecking: Boolean,
    cloudStatusNote: String?,
    onManualDeepCheck: (() -> Unit)?,
    onQuickContribute: ((String) -> Unit)?,
    quickContributeBusy: Boolean,
    quickContributeFeedback: String?,
    onContribute: (() -> Unit)?,
    contributeStatus: String?,
) {
    val darkTheme = isSystemInDarkTheme()
    val accent = ImaCheckPalette.forVerdict(verdict.state, darkTheme = darkTheme)
    var detailsExpanded by rememberSaveable(verdict.timestampMs) { mutableStateOf(false) }

    val barProgress = when (verdict.state) {
        CalibratedState.VERIFIED_AI -> 0.99f
        CalibratedState.LIKELY_AI -> (verdict.aiPercent / 100f).coerceIn(0.68f, 1f)
        CalibratedState.LIKELY_REAL -> ((100 - verdict.aiPercent) / 100f).coerceIn(0.66f, 1f)
        CalibratedState.UNCERTAIN -> 0.50f
    }

    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(20.dp),
        color = MaterialTheme.colorScheme.surfaceVariant,
    ) {
        Column(
            modifier = Modifier.padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text(
                text = verdictHeadline(verdict),
                style = MaterialTheme.typography.titleLarge,
                color = accent,
                fontWeight = FontWeight.Bold,
            )

            LinearProgressIndicator(
                progress = { barProgress },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(6.dp)
                    .clip(CircleShape),
                color = accent,
                trackColor = MaterialTheme.colorScheme.outline,
                strokeCap = StrokeCap.Round,
            )

            Text(
                text = verdictPlainLine(verdict, isVideo = videoResult != null),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )

            if (isCloudChecking) {
                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    CircularProgressIndicator(
                        strokeWidth = 2.dp,
                        modifier = Modifier.size(14.dp),
                    )
                    Text(
                        text = "Checking Cloud Teacher…",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            } else if (!cloudStatusNote.isNullOrBlank()) {
                Text(
                    text = cloudStatusNote,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }

    // Compact 1-tap Contribute row (Real | AI) for signed-in contributors & admins
    if (onQuickContribute != null) {
        val realColor = if (darkTheme) ImaCheckPalette.VerdictRealDark else ImaCheckPalette.VerdictRealLight
        val aiColor = if (darkTheme) ImaCheckPalette.VerdictAiDark else ImaCheckPalette.VerdictAiLight
        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(16.dp),
            color = MaterialTheme.colorScheme.surfaceVariant,
        ) {
            Column(
                modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "Contribute:",
                        style = MaterialTheme.typography.titleSmall,
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    OutlinedButton(
                        onClick = { onQuickContribute("real") },
                        enabled = !quickContributeBusy,
                        shape = CircleShape,
                        border = BorderStroke(1.dp, realColor.copy(alpha = 0.65f)),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = realColor),
                        modifier = Modifier.weight(1f),
                    ) {
                        Text("Real", fontWeight = FontWeight.SemiBold)
                    }
                    OutlinedButton(
                        onClick = { onQuickContribute("ai") },
                        enabled = !quickContributeBusy,
                        shape = CircleShape,
                        border = BorderStroke(1.dp, aiColor.copy(alpha = 0.65f)),
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = aiColor),
                        modifier = Modifier.weight(1f),
                    ) {
                        Text("AI", fontWeight = FontWeight.SemiBold)
                    }
                }
                if (quickContributeFeedback != null) {
                    Text(
                        text = quickContributeFeedback,
                        style = MaterialTheme.typography.bodySmall,
                        color = realColor,
                        fontWeight = FontWeight.Medium,
                    )
                }
            }
        }
    }

    val isCloudUpgraded = verdict.mlScore.delegateUsed == "Cloud"
    val showManualDeepCheck = onManualDeepCheck != null &&
        !isCloudUpgraded &&
        !verdict.provenance.aiVerified

    if (showManualDeepCheck) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Button(
                onClick = onPrimaryAction,
                shape = CircleShape,
                modifier = Modifier
                    .weight(1f)
                    .height(50.dp),
            ) {
                Text(text = primaryActionLabel, style = MaterialTheme.typography.labelLarge)
            }
            FilledTonalButton(
                onClick = { onManualDeepCheck?.invoke() },
                enabled = !isCloudChecking,
                shape = CircleShape,
                modifier = Modifier.height(50.dp),
            ) {
                Text(
                    text = if (isCloudChecking) "Checking…" else "Deep Check",
                    style = MaterialTheme.typography.labelLarge,
                )
            }
        }
    } else if (isCloudUpgraded) {
        val greenAccent = if (darkTheme) ImaCheckPalette.VerdictRealDark else ImaCheckPalette.VerdictRealLight
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Button(
                onClick = onPrimaryAction,
                shape = CircleShape,
                modifier = Modifier
                    .weight(1f)
                    .height(50.dp),
            ) {
                Text(text = primaryActionLabel, style = MaterialTheme.typography.labelLarge)
            }
            Surface(
                shape = CircleShape,
                color = ImaCheckPalette.SwitchActiveGreen.copy(alpha = if (darkTheme) 0.16f else 0.12f),
                border = BorderStroke(1.dp, ImaCheckPalette.SwitchActiveGreen.copy(alpha = 0.55f)),
            ) {
                Text(
                    text = "Cloud Teacher ✓",
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.SemiBold,
                    color = greenAccent,
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 14.dp),
                )
            }
        }
    } else {
        Button(
            onClick = onPrimaryAction,
            shape = CircleShape,
            modifier = Modifier
                .fillMaxWidth()
                .height(50.dp),
        ) {
            Text(text = primaryActionLabel, style = MaterialTheme.typography.labelLarge)
        }
    }

    // Collapsed-by-default Details disclosure
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(16.dp),
        color = MaterialTheme.colorScheme.surfaceVariant,
    ) {
        Column(modifier = Modifier.fillMaxWidth()) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable { detailsExpanded = !detailsExpanded }
                    .padding(horizontal = 18.dp, vertical = 14.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = if (detailsExpanded) "Details ▴" else "Details ▾",
                    style = MaterialTheme.typography.titleSmall,
                    color = MaterialTheme.colorScheme.onSurface,
                )
                Text(
                    text = "${verdict.mlScore.delegateUsed} · ${verdict.mlScore.elapsedMs}ms",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }

            AnimatedVisibility(visible = detailsExpanded) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(start = 18.dp, end = 18.dp, bottom = 16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    HorizontalDivider(color = MaterialTheme.colorScheme.outline)

                    DetailRow("Engine", DeepCheckClient.formatEngineLabel(verdict.mlScore))
                    if (verdict.mlScore.sourceWidth > 0 && verdict.mlScore.sourceHeight > 0) {
                        val cropSummary = if (verdict.mlScore.nativeResolutionCrops > 0) {
                            "${verdict.mlScore.sourceWidth}×${verdict.mlScore.sourceHeight} · " +
                                "${verdict.mlScore.cropCount} crops (${verdict.mlScore.nativeResolutionCrops} native 1:1)"
                        } else {
                            "${verdict.mlScore.sourceWidth}×${verdict.mlScore.sourceHeight} · ${verdict.mlScore.cropCount} crop"
                        }
                        DetailRow("Sampling", cropSummary)
                    }
                    DetailRow("Media type", verdict.mlScore.mediaType.label)
                    DetailRow("AI score", "${verdict.aiPercent}%")
                    DetailRow("Elapsed", "${verdict.mlScore.elapsedMs} ms")
                    DetailRow("Provenance", verdict.provenance.summary)
                    if (verdict.provenance.c2paSignatureStatus != "none") {
                        val c2paLabel = when (verdict.provenance.c2paSignatureStatus) {
                            "signed_structure_present" -> "Signed structure present (COSE + X.509)"
                            "unsigned_claim_only" -> "Unsigned claim only (not verified)"
                            else -> verdict.provenance.c2paSignatureStatus
                        }
                        DetailRow("C2PA Signature", c2paLabel)
                    }

                    if (verdict.provenance.findings.isNotEmpty()) {
                        verdict.provenance.findings.forEach { f ->
                            Text(
                                text = "• ${f.title}: ${f.detail}",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }

                    if (videoResult != null) {
                        HorizontalDivider(color = MaterialTheme.colorScheme.outline)
                        DetailRow(
                            "Keyframes",
                            "${videoResult.sampledFrames} frames · ${VideoTemporalAggregator.formatTimestampMs(videoResult.durationMs)}",
                        )
                        DetailRow(
                            "Trimmed / Peak",
                            "${(videoResult.trimmedMeanAiProb * 100).toInt()}% / ${(videoResult.peakAiProb * 100).toInt()}%",
                        )
                        val tc = videoResult.temporalConsistency
                        val temporalBadge = when (tc.temporalFlag) {
                            "splice_suspected" -> "Splice suspected"
                            "flicker_detected" -> "Flicker detected"
                            else -> "Consistent"
                        }
                        DetailRow("Temporal", temporalBadge)
                        Text(
                            text = tc.temporalSummary,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        if (videoResult.suspiciousSegments.isNotEmpty()) {
                            Text(
                                text = "Suspicious segments",
                                style = MaterialTheme.typography.labelMedium,
                                color = ImaCheckPalette.forVerdict(CalibratedState.LIKELY_AI, darkTheme),
                            )
                            videoResult.suspiciousSegments.forEach { seg ->
                                val range = "${VideoTemporalAggregator.formatTimestampMs(seg.startMs)}–" +
                                    VideoTemporalAggregator.formatTimestampMs(seg.endMs)
                                Text(
                                    text = "• $range · peak ${(seg.peakAiProbability * 100).toInt()}%",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                        }
                    }

                    if (onContribute != null) {
                        Spacer(Modifier.height(2.dp))
                        OutlinedButton(
                            onClick = onContribute,
                            shape = CircleShape,
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Text("Report / Contribute (EXIF stripped)")
                        }
                    }

                    if (contributeStatus != null) {
                        Text(
                            text = contributeStatus,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun DetailRow(label: String, value: String) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.Top,
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.padding(end = 12.dp),
        )
        Text(
            text = value,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurface,
            fontWeight = FontWeight.Medium,
        )
    }
}
