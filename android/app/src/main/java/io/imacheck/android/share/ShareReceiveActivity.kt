package io.imacheck.android.share

import android.content.Intent
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import io.imacheck.android.ImaCheckApp
import io.imacheck.android.camera.VerdictSummaryCard
import io.imacheck.android.camera.VideoScanResultCard
import io.imacheck.android.model.VerdictResult
import io.imacheck.android.model.VideoScanResult
import io.imacheck.android.ui.theme.ImaCheckTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Android Share Sheet receiver (`ACTION_SEND` for images and videos) allowing users to verify
 * any image or video shared from Gallery, Instagram, WhatsApp, or X completely locally.
 */
class ShareReceiveActivity : ComponentActivity() {

    @OptIn(ExperimentalMaterial3Api::class)
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val sharedUri: Uri? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent?.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent?.getParcelableExtra(Intent.EXTRA_STREAM)
        }
        val intentMime = intent?.type
        val app = applicationContext as ImaCheckApp

        setContent {
            ImaCheckTheme {
                val prefs by app.prefsRepo.state.collectAsState()
                val scope = rememberCoroutineScope()
                var verdict by remember { mutableStateOf<VerdictResult?>(null) }
                var videoResult by remember { mutableStateOf<VideoScanResult?>(null) }
                var isVideo by remember { mutableStateOf(false) }
                var strippedStatus by remember { mutableStateOf<String?>(null) }
                var errorMessage by remember { mutableStateOf<String?>(null) }

                LaunchedEffect(sharedUri) {
                    if (sharedUri == null) {
                        errorMessage = "No image or video attachment found in share intent."
                        return@LaunchedEffect
                    }
                    val resolvedMime = intentMime ?: contentResolver.getType(sharedUri)
                    val videoShare = resolvedMime?.startsWith("video/") == true
                    isVideo = videoShare

                    if (videoShare) {
                        val scanRes = app.videoFrameScanner.scanVideoUri(sharedUri, prefs)
                        scanRes.fold(
                            onSuccess = { videoResult = it },
                            onFailure = { err ->
                                errorMessage = err.message ?: "Unable to scan shared video."
                            },
                        )
                    } else {
                        withContext(Dispatchers.IO) {
                            val bytes = contentResolver.openInputStream(sharedUri)?.use { it.readBytes() }
                            if (bytes == null) {
                                errorMessage = "Unable to read shared image."
                                return@withContext
                            }
                            val provenance = app.provenanceReader.inspectBytes(bytes)
                            val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                            if (bitmap == null) {
                                errorMessage = "Unsupported or corrupted image format."
                                return@withContext
                            }
                            try {
                                verdict = app.detectorEngine.analyzeBitmap(bitmap, provenance, prefs)
                            } finally {
                                bitmap.recycle()
                            }
                        }
                    }
                }

                Scaffold(
                    containerColor = MaterialTheme.colorScheme.background,
                    topBar = {
                        TopAppBar(
                            title = {
                                Text(
                                    text = if (isVideo) "ImaCheck · Video Verification" else "ImaCheck · Share Verification",
                                    style = MaterialTheme.typography.titleMedium,
                                )
                            },
                            colors = TopAppBarDefaults.topAppBarColors(
                                containerColor = MaterialTheme.colorScheme.surface,
                                titleContentColor = MaterialTheme.colorScheme.onSurface,
                            ),
                        )
                    },
                ) { padding ->
                    Column(
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(padding)
                            .padding(16.dp)
                            .verticalScroll(rememberScrollState()),
                        verticalArrangement = Arrangement.spacedBy(12.dp),
                    ) {
                        errorMessage?.let { err ->
                            Text(text = err, color = MaterialTheme.colorScheme.error)
                        }

                        val currentVideo = videoResult
                        val currentImage = verdict

                        if (currentVideo != null) {
                            VideoScanResultCard(result = currentVideo)
                        } else if (currentImage != null) {
                            VerdictSummaryCard(verdict = currentImage)

                            Card(
                                modifier = Modifier.fillMaxWidth(),
                                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline),
                            ) {
                                Column(
                                    modifier = Modifier.padding(14.dp),
                                    verticalArrangement = Arrangement.spacedBy(6.dp),
                                ) {
                                    Text(
                                        text = "Metadata Findings (${currentImage.provenance.findings.size})",
                                        style = MaterialTheme.typography.titleSmall,
                                    )
                                    if (currentImage.provenance.findings.isEmpty()) {
                                        Text(
                                            text = "No C2PA, ComfyUI/SD PNG chunks, or XMP DigitalSourceType found.",
                                            style = MaterialTheme.typography.bodySmall,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        )
                                    } else {
                                        currentImage.provenance.findings.forEach { f ->
                                            Text(
                                                text = "• ${f.title}: ${f.detail}",
                                                style = MaterialTheme.typography.bodySmall,
                                            )
                                        }
                                    }
                                    if (currentImage.provenance.hasGpsExif) {
                                        Text(
                                            text = "Privacy note: GPS location EXIF detected in original file — will be stripped before any contribution.",
                                            style = MaterialTheme.typography.bodySmall,
                                            color = MaterialTheme.colorScheme.tertiary,
                                        )
                                    }
                                }
                            }

                            Button(
                                modifier = Modifier.fillMaxWidth(),
                                onClick = {
                                    val uri = sharedUri ?: return@Button
                                    scope.launch {
                                        val stripped = withContext(Dispatchers.IO) {
                                            val raw = contentResolver.openInputStream(uri)?.use { it.readBytes() }
                                            raw?.let { app.provenanceReader.stripMetadataForContribution(it) }
                                        }
                                        strippedStatus = if (stripped != null) {
                                            "EXIF/GPS stripped (${stripped.size / 1024} KB clean payload ready for optional contribution)."
                                        } else {
                                            "Failed to strip image metadata."
                                        }
                                    }
                                },
                            ) {
                                Text("Strip EXIF/GPS & Prepare Contribution")
                            }

                            strippedStatus?.let { msg ->
                                Text(text = msg, style = MaterialTheme.typography.bodySmall)
                            }
                        } else if (errorMessage == null) {
                            Text(
                                text = if (isVideo) {
                                    "Extracting up to 8 evenly spaced keyframes & running on-device detection…"
                                } else {
                                    "Inspecting provenance & running on-device detection…"
                                },
                                style = MaterialTheme.typography.bodyMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }

                        Spacer(Modifier.height(8.dp))
                        OutlinedButton(
                            modifier = Modifier.fillMaxWidth(),
                            onClick = { finish() },
                        ) {
                            Text("Done")
                        }
                    }
                }
            }
        }
    }
}
