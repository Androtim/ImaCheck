package io.imacheck.android.share

import android.content.Intent
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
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
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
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
import io.imacheck.android.model.VerdictResult
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Android Share Sheet receiver (`ACTION_SEND`, `image/*`) allowing users to verify any
 * image shared from Gallery, Instagram, WhatsApp, or X completely locally.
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

        val app = applicationContext as ImaCheckApp

        setContent {
            MaterialTheme {
                val prefs by app.prefsRepo.state.collectAsState()
                val scope = rememberCoroutineScope()
                var verdict by remember { mutableStateOf<VerdictResult?>(null) }
                var strippedStatus by remember { mutableStateOf<String?>(null) }
                var errorMessage by remember { mutableStateOf<String?>(null) }

                LaunchedEffect(sharedUri) {
                    if (sharedUri == null) {
                        errorMessage = "No image attachment found in share intent."
                        return@LaunchedEffect
                    }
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

                Scaffold(
                    topBar = {
                        TopAppBar(title = { Text("ImaCheck Share Verification") })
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

                        val current = verdict
                        if (current != null) {
                            VerdictSummaryCard(verdict = current)

                            Card(modifier = Modifier.fillMaxWidth()) {
                                Column(
                                    modifier = Modifier.padding(12.dp),
                                    verticalArrangement = Arrangement.spacedBy(6.dp),
                                ) {
                                    Text(
                                        text = "Metadata Findings (${current.provenance.findings.size})",
                                        style = MaterialTheme.typography.titleSmall,
                                    )
                                    if (current.provenance.findings.isEmpty()) {
                                        Text(
                                            text = "No C2PA, ComfyUI/SD PNG chunks, or XMP DigitalSourceType found.",
                                            style = MaterialTheme.typography.bodySmall,
                                        )
                                    } else {
                                        current.provenance.findings.forEach { f ->
                                            Text(
                                                text = "• ${f.title}: ${f.detail}",
                                                style = MaterialTheme.typography.bodySmall,
                                            )
                                        }
                                    }
                                    if (current.provenance.hasGpsExif) {
                                        Text(
                                            text = "Privacy note: GPS location EXIF detected in original file — will be stripped before any contribution.",
                                            style = MaterialTheme.typography.bodySmall,
                                            color = MaterialTheme.colorScheme.primary,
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
                                            "EXIF/GPS stripped (${stripped.size / 1024} KB clean JPEG ready for optional contribution)."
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
                            Text("Inspecting provenance & running on-device detection…")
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
