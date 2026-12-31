package io.imacheck.android

import android.Manifest
import android.app.Activity
import android.app.AppOpsManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Process
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.CameraAlt
import androidx.compose.material.icons.outlined.Layers
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.VolunteerActivism
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import io.imacheck.android.camera.CameraScanScreen
import io.imacheck.android.camera.VerdictSummaryCard
import io.imacheck.android.camera.VideoScanResultCard
import io.imacheck.android.model.AppPreferences
import io.imacheck.android.model.ModelManifestInfo
import io.imacheck.android.model.ModelTier
import io.imacheck.android.model.ScanMode
import io.imacheck.android.model.VerdictResult
import io.imacheck.android.model.VideoScanResult
import io.imacheck.android.overlay.FloatingOverlayService
import io.imacheck.android.ui.theme.ImaCheckTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

sealed class Dest(val route: String, val label: String, val icon: ImageVector) {
    data object Scan : Dest("scan", "Scan", Icons.Outlined.CameraAlt)
    data object Overlay : Dest("overlay", "Overlay", Icons.Outlined.Layers)
    data object Models : Dest("models", "Models", Icons.Outlined.Memory)
    data object SettingsTab : Dest("settings", "Privacy", Icons.Outlined.Settings)
    data object Contribute : Dest("contribute", "Contribute", Icons.Outlined.VolunteerActivism)
}

class MainActivity : ComponentActivity() {

    @OptIn(ExperimentalMaterial3Api::class)
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val app = applicationContext as ImaCheckApp

        setContent {
            ImaCheckTheme {
                val navController = rememberNavController()
                val prefs by app.prefsRepo.state.collectAsState()
                val overlayRunning by FloatingOverlayService.isRunning.collectAsState()
                val backStack by navController.currentBackStackEntryAsState()
                val currentRoute = backStack?.destination?.route ?: Dest.Scan.route

                val destinations = listOf(
                    Dest.Scan,
                    Dest.Overlay,
                    Dest.Models,
                    Dest.SettingsTab,
                    Dest.Contribute,
                )

                Scaffold(
                    containerColor = MaterialTheme.colorScheme.background,
                    topBar = {
                        TopAppBar(
                            title = {
                                Text(
                                    text = "ImaCheck · On-Device Verifier",
                                    style = MaterialTheme.typography.titleMedium,
                                )
                            },
                            colors = TopAppBarDefaults.topAppBarColors(
                                containerColor = MaterialTheme.colorScheme.surface,
                                titleContentColor = MaterialTheme.colorScheme.onSurface,
                            ),
                        )
                    },
                    bottomBar = {
                        NavigationBar(
                            containerColor = MaterialTheme.colorScheme.surface,
                        ) {
                            destinations.forEach { dest ->
                                NavigationBarItem(
                                    selected = currentRoute == dest.route,
                                    onClick = {
                                        navController.navigate(dest.route) {
                                            popUpTo(navController.graph.startDestinationId) {
                                                saveState = true
                                            }
                                            launchSingleTop = true
                                            restoreState = true
                                        }
                                    },
                                    icon = { Icon(dest.icon, contentDescription = dest.label) },
                                    label = { Text(dest.label) },
                                )
                            }
                        }
                    },
                ) { padding ->
                    NavHost(
                        navController = navController,
                        startDestination = Dest.Scan.route,
                        modifier = Modifier.padding(padding),
                    ) {
                        composable(Dest.Scan.route) {
                            CameraScanScreen(prefs = prefs)
                        }
                        composable(Dest.Overlay.route) {
                            OverlayControlScreen(
                                prefs = prefs,
                                overlayRunning = overlayRunning,
                                onUpdatePrefs = { app.prefsRepo.update(it) },
                            )
                        }
                        composable(Dest.Models.route) {
                            ModelManagerScreen(
                                app = app,
                                prefs = prefs,
                                onUpdatePrefs = { app.prefsRepo.update(it) },
                            )
                        }
                        composable(Dest.SettingsTab.route) {
                            SettingsPrivacyScreen(
                                prefs = prefs,
                                onUpdatePrefs = { app.prefsRepo.update(it) },
                            )
                        }
                        composable(Dest.Contribute.route) {
                            ContributeScreen(app = app, prefs = prefs)
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun OverlayControlScreen(
    prefs: AppPreferences,
    overlayRunning: Boolean,
    onUpdatePrefs: ((AppPreferences) -> AppPreferences) -> Unit,
) {
    val context = LocalContext.current
    var showDisclosureDialog by remember { mutableStateOf(false) }

    val notificationLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) {}

    val projectionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) { result ->
        if (result.resultCode == Activity.RESULT_OK && result.data != null) {
            val svcIntent = Intent(context, FloatingOverlayService::class.java).apply {
                putExtra(FloatingOverlayService.EXTRA_RESULT_CODE, result.resultCode)
                putExtra(FloatingOverlayService.EXTRA_PROJECTION_DATA, result.data)
            }
            ContextCompat.startForegroundService(context, svcIntent)
        }
    }

    val canOverlay = Settings.canDrawOverlays(context)
    val hasUsageAccess = hasUsageStatsPermission(context)

    if (showDisclosureDialog) {
        AlertDialog(
            onDismissRequest = { showDisclosureDialog = false },
            title = { Text("Screen Capture & Overlay Disclosure") },
            text = {
                Text(
                    "ImaCheck uses Android MediaProjection screen capture and a floating pill overlay " +
                        "strictly to verify images visible in your allowlisted apps on-device. " +
                        "Usage Access is used only to check which app is in the foreground so scanning pauses " +
                        "outside your allowlist. ImaCheck NEVER uses AccessibilityService and NEVER uploads " +
                        "screen frames unless you explicitly tap Deep Check.",
                )
            },
            confirmButton = {
                Button(onClick = {
                    showDisclosureDialog = false
                    onUpdatePrefs { it.copy(disclosureAccepted = true) }
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                        ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) !=
                        PackageManager.PERMISSION_GRANTED
                    ) {
                        notificationLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
                    }
                    val mpm = context.getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
                    projectionLauncher.launch(mpm.createScreenCaptureIntent())
                }) {
                    Text("I Understand & Continue")
                }
            },
            dismissButton = {
                TextButton(onClick = { showDisclosureDialog = false }) {
                    Text("Cancel")
                }
            },
        )
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Floating Verification Pill", style = MaterialTheme.typography.titleMedium)
                Text(
                    "Play Store compliant: uses MediaProjection + System Overlay + UsageStats allowlist (zero AccessibilityService).",
                    style = MaterialTheme.typography.bodySmall,
                )

                if (!canOverlay) {
                    OutlinedButton(
                        modifier = Modifier.fillMaxWidth(),
                        onClick = {
                            context.startActivity(
                                Intent(
                                    Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                                    Uri.parse("package:${context.packageName}"),
                                ),
                            )
                        },
                    ) {
                        Text("1. Grant Display Over Other Apps")
                    }
                }

                if (!hasUsageAccess) {
                    OutlinedButton(
                        modifier = Modifier.fillMaxWidth(),
                        onClick = {
                            context.startActivity(Intent(Settings.ACTION_USAGE_ACCESS_SETTINGS))
                        },
                    ) {
                        Text("2. Grant Usage Access (App Allowlist)")
                    }
                }

                if (!overlayRunning) {
                    Button(
                        modifier = Modifier.fillMaxWidth(),
                        enabled = canOverlay,
                        onClick = {
                            if (!prefs.disclosureAccepted) {
                                showDisclosureDialog = true
                            } else {
                                val mpm = context.getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
                                projectionLauncher.launch(mpm.createScreenCaptureIntent())
                            }
                        },
                    ) {
                        Text("Start Floating Pill (Prominent Disclosure)")
                    }
                } else {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(
                            modifier = Modifier.weight(1f),
                            onClick = {
                                context.startService(
                                    Intent(context, FloatingOverlayService::class.java).apply {
                                        action = FloatingOverlayService.ACTION_INSTANT_SCAN
                                    },
                                )
                            },
                        ) {
                            Text("One-Tap Instant Scan")
                        }
                        OutlinedButton(
                            modifier = Modifier.weight(1f),
                            onClick = {
                                context.startService(
                                    Intent(context, FloatingOverlayService::class.java).apply {
                                        action = FloatingOverlayService.ACTION_STOP
                                    },
                                )
                            },
                        ) {
                            Text("Stop Overlay")
                        }
                    }
                }
            }
        }

        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Stage-1 Homescreen Gatekeeper & Allowlist", style = MaterialTheme.typography.titleSmall)
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text("Skip Homescreen / Launcher UI", modifier = Modifier.weight(1f))
                    Switch(
                        checked = prefs.skipHomescreenGatekeeper,
                        onCheckedChange = { checked ->
                            onUpdatePrefs { it.copy(skipHomescreenGatekeeper = checked) }
                        },
                    )
                }
                Text(
                    "Allowlisted packages (${prefs.allowedPackages.size}): " +
                        prefs.allowedPackages.sorted().joinToString(", "),
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }
    }
}

@Composable
private fun ModelManagerScreen(
    app: ImaCheckApp,
    prefs: AppPreferences,
    onUpdatePrefs: ((AppPreferences) -> AppPreferences) -> Unit,
) {
    val scope = rememberCoroutineScope()
    var manifest by remember { mutableStateOf<ModelManifestInfo?>(null) }
    var statusMsg by remember { mutableStateOf("Bundled ONNX Lite v1.0.0 + C2PA/PNG checker ready offline.") }
    var busy by remember { mutableStateOf(false) }

    val showBanner = app.detectorEngine.shouldShowSmartUpdateBanner(prefs, manifest)

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        if (showBanner && manifest != null) {
            Card(
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.primaryContainer),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("Model Update Available (v${manifest!!.latestVersion})", fontWeight = FontWeight.Bold)
                    Text("${manifest!!.updatesBehind} updates behind · ${manifest!!.releaseNotes}")
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(onClick = {
                            scope.launch {
                                busy = true
                                val res = app.detectorEngine.downloadAndVerifyModel(prefs.modelTier, manifest!!)
                                statusMsg = res.fold(
                                    onSuccess = {
                                        onUpdatePrefs { p ->
                                            p.copy(
                                                installedModelVersion = manifest!!.latestVersion,
                                                lastUpdatePromptAtMs = System.currentTimeMillis(),
                                                dismissedUpdateVersion = manifest!!.latestVersion,
                                            )
                                        }
                                        "Installed ${prefs.modelTier.displayName} v${manifest!!.latestVersion}"
                                    },
                                    onFailure = { err -> err.message ?: "Download failed." },
                                )
                                busy = false
                            }
                        }) { Text("Update Now") }
                        OutlinedButton(onClick = {
                            onUpdatePrefs {
                                it.copy(
                                    lastUpdatePromptAtMs = System.currentTimeMillis(),
                                    dismissedUpdateVersion = manifest!!.latestVersion,
                                )
                            }
                        }) { Text("Dismiss") }
                    }
                }
            }
        }

        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("ONNX Model Tier", style = MaterialTheme.typography.titleMedium)
                ModelTier.entries.forEach { tier ->
                    val onDisk = app.detectorEngine.hasLocalOnnxModel(tier)
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        RadioButton(
                            selected = prefs.modelTier == tier,
                            onClick = { onUpdatePrefs { it.copy(modelTier = tier) } },
                        )
                        Column(modifier = Modifier.weight(1f)) {
                            Text(tier.displayName, fontWeight = FontWeight.SemiBold)
                            Text(
                                if (onDisk) "Model file present (${tier.fileName})"
                                else "Place ${tier.fileName} in assets/models/ or download OTA",
                                style = MaterialTheme.typography.bodySmall,
                            )
                        }
                    }
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("NNAPI / NPU Acceleration", fontWeight = FontWeight.SemiBold)
                        Text("Recommended for Galaxy S25 (Snapdragon 8 Elite)", style = MaterialTheme.typography.bodySmall)
                    }
                    Switch(
                        checked = prefs.useHardwareAcceleration,
                        onCheckedChange = { checked ->
                            onUpdatePrefs { it.copy(useHardwareAcceleration = checked) }
                        },
                    )
                }

                Button(
                    modifier = Modifier.fillMaxWidth(),
                    enabled = !busy,
                    onClick = {
                        scope.launch {
                            busy = true
                            statusMsg = "Checking OTA manifest…"
                            val res = app.detectorEngine.fetchModelManifest(prefs.modelManifestUrl)
                            res.fold(
                                onSuccess = { m ->
                                    manifest = m
                                    onUpdatePrefs { it.copy(lastModelCheckAtMs = System.currentTimeMillis()) }
                                    statusMsg = "Latest manifest: v${m.latestVersion} (${m.updatesBehind} behind)"
                                },
                                onFailure = {
                                    statusMsg = "Manifest unreachable offline — built-in scorer remains active."
                                },
                            )
                            busy = false
                        }
                    },
                ) {
                    Text(if (busy) "Checking…" else "Check / Download Latest Model")
                }
                Text(statusMsg, style = MaterialTheme.typography.bodySmall)
            }
        }
    }
}

@Composable
private fun SettingsPrivacyScreen(
    prefs: AppPreferences,
    onUpdatePrefs: ((AppPreferences) -> AppPreferences) -> Unit,
) {
    var serverUrl by remember(prefs.deepCheckServerUrl) { mutableStateOf(prefs.deepCheckServerUrl) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Default Verification Mode", style = MaterialTheme.typography.titleMedium)
                ScanMode.entries.forEach { mode ->
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        RadioButton(
                            selected = prefs.scanMode == mode,
                            onClick = { onUpdatePrefs { it.copy(scanMode = mode) } },
                        )
                        Text(mode.label)
                    }
                }
            }
        }

        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Self-Hosted Deep Check Server", style = MaterialTheme.typography.titleMedium)
                OutlinedTextField(
                    value = serverUrl,
                    onValueChange = { serverUrl = it },
                    label = { Text("Deep Check Endpoint URL") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth(),
                )
                Button(onClick = {
                    onUpdatePrefs { it.copy(deepCheckServerUrl = serverUrl.trim()) }
                }) {
                    Text("Save Server URL")
                }
            }
        }

        Card(
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.secondaryContainer),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("GDPR & Privacy Guarantee", fontWeight = FontWeight.Bold)
                Text(
                    "On-device mode never sends screen captures or gallery images to any server. " +
                        "All C2PA/PNG/XMP checks and ONNX inference execute locally on your phone.",
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }
    }
}

@Composable
private fun ContributeScreen(app: ImaCheckApp, prefs: AppPreferences) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var verdict by remember { mutableStateOf<VerdictResult?>(null) }
    var videoScanResult by remember { mutableStateOf<VideoScanResult?>(null) }
    var strippedMessage by remember { mutableStateOf<String?>(null) }
    var scanStatus by remember { mutableStateOf<String?>(null) }
    var busy by remember { mutableStateOf(false) }

    val imagePicker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            busy = true
            videoScanResult = null
            scanStatus = "Inspecting provenance & image pixels…"
            withContext(Dispatchers.IO) {
                val bytes = context.contentResolver.openInputStream(uri)?.use { it.readBytes() }
                    ?: return@withContext
                val prov = app.provenanceReader.inspectBytes(bytes)
                val bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: return@withContext
                try {
                    val v = app.detectorEngine.analyzeBitmap(bmp, prov, prefs)
                    val cleanBytes = app.provenanceReader.stripMetadataForContribution(bytes)
                    verdict = v
                    strippedMessage = cleanBytes?.let {
                        "EXIF, GPS, and XMP stripped cleanly (${it.size / 1024} KB safe payload ready)."
                    }
                    scanStatus = null
                } finally {
                    bmp.recycle()
                }
            }
            busy = false
        }
    }

    val videoPicker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            busy = true
            verdict = null
            strippedMessage = null
            scanStatus = "Extracting up to 8 evenly spaced keyframes…"
            val res = app.videoFrameScanner.scanVideoUri(uri, prefs)
            res.fold(
                onSuccess = {
                    videoScanResult = it
                    scanStatus = null
                },
                onFailure = { err ->
                    scanStatus = err.message ?: "Unable to scan selected video."
                },
            )
            busy = false
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Card(
            modifier = Modifier.fillMaxWidth(),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline),
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Verify Media or Contribute Safely", style = MaterialTheme.typography.titleMedium)
                Text(
                    "Pick any image to inspect local provenance (C2PA / PNG / EXIF) with automatic EXIF/GPS stripping, " +
                        "or pick a video to run 8-keyframe temporal analysis completely on-device.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Button(
                        modifier = Modifier.weight(1f),
                        enabled = !busy,
                        onClick = { imagePicker.launch("image/*") },
                    ) {
                        Text("Pick Image")
                    }
                    OutlinedButton(
                        modifier = Modifier.weight(1f),
                        enabled = !busy,
                        onClick = { videoPicker.launch("video/*") },
                    ) {
                        Text("Scan Video")
                    }
                }
                scanStatus?.let { status ->
                    Text(
                        text = status,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

        videoScanResult?.let { v -> VideoScanResultCard(result = v) }
        verdict?.let { v -> VerdictSummaryCard(verdict = v) }
        strippedMessage?.let { msg ->
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline),
            ) {
                Text(msg, modifier = Modifier.padding(14.dp), style = MaterialTheme.typography.bodySmall)
            }
        }
    }
}

private fun hasUsageStatsPermission(context: Context): Boolean {
    val appOps = context.getSystemService(Context.APP_OPS_SERVICE) as AppOpsManager
    val mode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
        appOps.unsafeCheckOpNoThrow(
            AppOpsManager.OPSTR_GET_USAGE_STATS,
            Process.myUid(),
            context.packageName,
        )
    } else {
        @Suppress("DEPRECATION")
        appOps.checkOpNoThrow(
            AppOpsManager.OPSTR_GET_USAGE_STATS,
            Process.myUid(),
            context.packageName,
        )
    }
    return mode == AppOpsManager.MODE_ALLOWED
}
