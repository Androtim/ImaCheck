package io.imacheck.android.share

import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import io.imacheck.android.ImaCheckApp
import io.imacheck.android.model.VerdictResult
import io.imacheck.android.model.VideoScanResult
import io.imacheck.android.ui.components.MinimalVerdictView
import io.imacheck.android.ui.theme.ImaCheckTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Android Share Sheet receiver (`ACTION_SEND` for images and videos) allowing users to verify
 * any shared image or video completely locally with minimal friction.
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
                var previewBitmap by remember { mutableStateOf<Bitmap?>(null) }
                var isVideo by remember { mutableStateOf(false) }
                var strippedStatus by remember { mutableStateOf<String?>(null) }
                var errorMessage by remember { mutableStateOf<String?>(null) }

                DisposableEffect(Unit) {
                    onDispose {
                        previewBitmap?.let { if (!it.isRecycled) it.recycle() }
                    }
                }

                LaunchedEffect(sharedUri) {
                    if (sharedUri == null) {
                        errorMessage = "No image or video found."
                        return@LaunchedEffect
                    }
                    val resolvedMime = intentMime ?: contentResolver.getType(sharedUri)
                    val videoShare = resolvedMime?.startsWith("video/") == true
                    isVideo = videoShare

                    if (videoShare) {
                        previewBitmap = app.videoFrameScanner.extractThumbnail(sharedUri)
                        val scanRes = app.videoFrameScanner.scanVideoUri(sharedUri, prefs)
                        scanRes.fold(
                            onSuccess = {
                                videoResult = it
                                verdict = it.verdict
                            },
                            onFailure = { err ->
                                errorMessage = err.message ?: "Unable to check shared video."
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
                                errorMessage = "Unsupported image format."
                                return@withContext
                            }
                            val res = app.detectorEngine.analyzeBitmap(bitmap, provenance, prefs)
                            previewBitmap = bitmap
                            verdict = res
                        }
                    }
                }

                Scaffold(
                    containerColor = MaterialTheme.colorScheme.background,
                    topBar = {
                        TopAppBar(
                            title = {
                                Text(
                                    text = "ImaCheck",
                                    style = MaterialTheme.typography.titleMedium,
                                )
                            },
                            colors = TopAppBarDefaults.topAppBarColors(
                                containerColor = MaterialTheme.colorScheme.background,
                                titleContentColor = MaterialTheme.colorScheme.onBackground,
                            ),
                        )
                    },
                ) { padding ->
                    val currentVerdict = verdict
                    Column(
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(padding)
                            .padding(horizontal = 20.dp, vertical = 12.dp)
                            .verticalScroll(rememberScrollState()),
                        verticalArrangement = Arrangement.spacedBy(16.dp),
                    ) {
                        if (errorMessage != null) {
                            Text(
                                text = errorMessage!!,
                                color = MaterialTheme.colorScheme.error,
                                style = MaterialTheme.typography.bodyMedium,
                            )
                            OutlinedButton(
                                modifier = Modifier.fillMaxWidth(),
                                shape = CircleShape,
                                onClick = { finish() },
                            ) {
                                Text("Done")
                            }
                        } else if (currentVerdict != null) {
                            MinimalVerdictView(
                                verdict = currentVerdict,
                                previewBitmap = previewBitmap,
                                videoResult = videoResult,
                                primaryActionLabel = "Done",
                                onPrimaryAction = { finish() },
                                onContribute = if (!isVideo && sharedUri != null) {
                                    {
                                        scope.launch {
                                            val stripped = withContext(Dispatchers.IO) {
                                                val raw = contentResolver.openInputStream(sharedUri)?.use { it.readBytes() }
                                                raw?.let { app.provenanceReader.stripMetadataForContribution(it) }
                                            }
                                            strippedStatus = if (stripped != null) {
                                                "EXIF/GPS stripped (${stripped.size / 1024} KB clean payload ready)."
                                            } else {
                                                "Unable to strip metadata."
                                            }
                                        }
                                    }
                                } else {
                                    null
                                },
                                contributeStatus = strippedStatus,
                            )
                        } else {
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(vertical = 64.dp),
                                contentAlignment = Alignment.Center,
                            ) {
                                Column(
                                    horizontalAlignment = Alignment.CenterHorizontally,
                                    verticalArrangement = Arrangement.spacedBy(14.dp),
                                ) {
                                    CircularProgressIndicator(strokeWidth = 2.5.dp)
                                    Text(
                                        text = if (isVideo) "Checking video keyframes…" else "Checking on-device…",
                                        style = MaterialTheme.typography.bodyMedium,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
