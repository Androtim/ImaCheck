package io.imacheck.android

import android.Manifest
import android.app.Activity
import android.app.AppOpsManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.graphics.Bitmap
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
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.AdminPanelSettings
import androidx.compose.material.icons.outlined.Layers
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationRail
import androidx.compose.material3.NavigationRailItem
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.ScaffoldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.VerticalDivider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.lifecycleScope
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import io.imacheck.android.camera.BitmapOrientationHelper
import io.imacheck.android.camera.CameraScanScreen
import io.imacheck.android.ml.DeepCheckClient
import io.imacheck.android.model.AppPreferences
import io.imacheck.android.model.CalibratedState
import io.imacheck.android.model.ModelManifestInfo
import io.imacheck.android.model.ModelTier
import io.imacheck.android.model.ScanMode
import io.imacheck.android.model.UpdateChannel
import io.imacheck.android.model.VerdictResult
import io.imacheck.android.model.VideoScanResult
import io.imacheck.android.network.AccountAdminClient
import io.imacheck.android.overlay.FloatingOverlayService
import io.imacheck.android.overlay.SilentScreenCaptureProvider
import io.imacheck.android.ui.AdminScreen
import io.imacheck.android.ui.components.MinimalVerdictView
import io.imacheck.android.ui.theme.ImaCheckPalette
import io.imacheck.android.ui.theme.ImaCheckTheme
import io.imacheck.android.ui.theme.imaCheckFilterChipBorder
import io.imacheck.android.ui.theme.imaCheckFilterChipColors
import io.imacheck.android.ui.theme.imaCheckSwitchColors
import io.imacheck.android.updater.AppUpdater
import io.imacheck.android.updater.GitHubReleaseCandidate
import io.imacheck.android.updater.UpdateCheckOutcome
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

private sealed class Dest(val route: String, val label: String, val icon: ImageVector) {
    data object Check : Dest("check", "Check", Icons.Outlined.Search)
    data object Overlay : Dest("overlay", "Overlay", Icons.Outlined.Layers)
    data object SettingsTab : Dest("settings", "Settings", Icons.Outlined.Settings)
    data object Admin : Dest("admin", "Admin", Icons.Outlined.AdminPanelSettings)
}

private data class AllowlistApp(val label: String, val packageName: String)

private val CURATED_ALLOWLIST_APPS = listOf(
    AllowlistApp("Instagram", "com.instagram.android"),
    AllowlistApp("TikTok", "com.zhiliaoapp.musically"),
    AllowlistApp("X", "com.twitter.android"),
    AllowlistApp("YouTube", "com.google.android.youtube"),
    AllowlistApp("Reddit", "com.reddit.frontpage"),
    AllowlistApp("Chrome", "com.android.chrome"),
    AllowlistApp("WhatsApp", "com.whatsapp"),
)

class MainActivity : ComponentActivity() {

    private fun handleConnectDeepLink(intent: Intent?) {
        val uriString = intent?.dataString ?: return
        val token = AccountAdminClient.parseConnectDeepLinkToken(uriString) ?: return
        val app = applicationContext as ImaCheckApp
        app.prefsRepo.update { it.copy(deviceToken = token) }
        lifecycleScope.launch {
            val serverUrl = app.prefsRepo.state.value.deepCheckServerUrl
            app.accountAdminClient.fetchProfile(serverUrl, token).onSuccess { profile ->
                app.prefsRepo.update {
                    it.copy(
                        deviceToken = token,
                        accountEmail = profile.email,
                        accountRole = profile.role,
                    )
                }
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleConnectDeepLink(intent)
    }

    @OptIn(ExperimentalMaterial3Api::class)
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val app = applicationContext as ImaCheckApp
        handleConnectDeepLink(intent)

        setContent {
            ImaCheckTheme {
                val navController = rememberNavController()
                val prefs by app.prefsRepo.state.collectAsState()
                val overlayRunning by FloatingOverlayService.isRunning.collectAsState()
                val overlayAutoScan by FloatingOverlayService.isAutoScan.collectAsState()
                val backStack by navController.currentBackStackEntryAsState()
                val currentRoute = backStack?.destination?.route ?: Dest.Check.route

                val config = LocalConfiguration.current
                val isLandscape = config.orientation == Configuration.ORIENTATION_LANDSCAPE ||
                    (config.screenWidthDp >= 600 && config.screenWidthDp > config.screenHeightDp)

                var showCamera by rememberSaveable { mutableStateOf(false) }
                val isFullScreenCamera = showCamera && currentRoute == Dest.Check.route

                val showAdminTab = AccountAdminClient.shouldShowAdminTab(prefs.accountRole)
                val destinations = buildList {
                    add(Dest.Check)
                    add(Dest.Overlay)
                    add(Dest.SettingsTab)
                    if (showAdminTab) add(Dest.Admin)
                }

                fun navigateTo(route: String) {
                    if (route != Dest.Check.route) showCamera = false
                    navController.navigate(route) {
                        popUpTo(navController.graph.startDestinationId) {
                            saveState = true
                        }
                        launchSingleTop = true
                        restoreState = true
                    }
                }

                // Single slot-stable adaptive shell: NavHost stays in the EXACT same composition slot
                // across Portrait <-> Landscape <-> Full-Screen Camera so loaded photos, verdicts,
                // CameraX PreviewView, and Admin Lightbox NEVER reset!
                Scaffold(
                    containerColor = if (isFullScreenCamera) Color.Black else MaterialTheme.colorScheme.background,
                    contentWindowInsets = if (isFullScreenCamera) {
                        WindowInsets(0, 0, 0, 0)
                    } else {
                        ScaffoldDefaults.contentWindowInsets
                    },
                    topBar = {
                        if (!isFullScreenCamera && !isLandscape) {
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
                        }
                    },
                    bottomBar = {
                        if (!isFullScreenCamera && !isLandscape) {
                            NavigationBar(
                                containerColor = MaterialTheme.colorScheme.surface,
                            ) {
                                destinations.forEach { dest ->
                                    NavigationBarItem(
                                        selected = currentRoute == dest.route,
                                        onClick = { navigateTo(dest.route) },
                                        icon = { Icon(dest.icon, contentDescription = dest.label) },
                                        label = { Text(dest.label) },
                                    )
                                }
                            }
                        }
                    },
                ) { padding ->
                    Row(
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(padding),
                    ) {
                        if (!isFullScreenCamera && isLandscape) {
                            NavigationRail(
                                containerColor = MaterialTheme.colorScheme.surface,
                                header = {
                                    Box(
                                        modifier = Modifier
                                            .padding(top = 12.dp, bottom = 6.dp)
                                            .size(32.dp)
                                            .clip(CircleShape)
                                            .background(MaterialTheme.colorScheme.primary),
                                        contentAlignment = Alignment.Center,
                                    ) {
                                        Text(
                                            text = "I",
                                            style = MaterialTheme.typography.titleSmall,
                                            fontWeight = FontWeight.Bold,
                                            color = MaterialTheme.colorScheme.onPrimary,
                                        )
                                    }
                                },
                            ) {
                                destinations.forEach { dest ->
                                    NavigationRailItem(
                                        selected = currentRoute == dest.route,
                                        onClick = { navigateTo(dest.route) },
                                        icon = { Icon(dest.icon, contentDescription = dest.label) },
                                        label = { Text(dest.label) },
                                    )
                                }
                            }
                            VerticalDivider(color = MaterialTheme.colorScheme.outline)
                        }

                        NavHost(
                            navController = navController,
                            startDestination = Dest.Check.route,
                            modifier = Modifier
                                .weight(1f)
                                .fillMaxHeight(),
                        ) {
                            composable(Dest.Check.route) {
                                CheckScreen(
                                    app = app,
                                    prefs = prefs,
                                    showCamera = showCamera,
                                    onOpenCamera = { showCamera = true },
                                    onCloseCamera = { showCamera = false },
                                )
                            }
                            composable(Dest.Overlay.route) {
                                OverlayControlScreen(
                                    prefs = prefs,
                                    overlayRunning = overlayRunning,
                                    overlayAutoScan = overlayAutoScan,
                                    onUpdatePrefs = { app.prefsRepo.update(it) },
                                )
                            }
                            composable(Dest.SettingsTab.route) {
                                SettingsScreen(
                                    app = app,
                                    prefs = prefs,
                                    onUpdatePrefs = { app.prefsRepo.update(it) },
                                )
                            }
                            composable(Dest.Admin.route) {
                                AdminScreen(app = app, prefs = prefs)
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun CheckScreen(
    app: ImaCheckApp,
    prefs: AppPreferences,
    showCamera: Boolean,
    onOpenCamera: () -> Unit,
    onCloseCamera: () -> Unit,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val isLandscape = LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE

    var isAnalyzing by remember { mutableStateOf(false) }
    var analyzingLabel by remember { mutableStateOf("Checking on-device…") }
    var verdict by remember { mutableStateOf<VerdictResult?>(null) }
    var videoResult by remember { mutableStateOf<VideoScanResult?>(null) }
    var previewBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var lastImageBytes by remember { mutableStateOf<ByteArray?>(null) }
    var lastSourceMode by remember { mutableStateOf("upload") }
    var isCloudChecking by remember { mutableStateOf(false) }
    var cloudStatusNote by remember { mutableStateOf<String?>(null) }
    var quickContributeBusy by remember { mutableStateOf(false) }
    var quickContributeFeedback by remember { mutableStateOf<String?>(null) }
    var contributeStatus by remember { mutableStateOf<String?>(null) }
    var errorMsg by remember { mutableStateOf<String?>(null) }

    fun resetResult() {
        previewBitmap?.let { if (!it.isRecycled) it.recycle() }
        previewBitmap = null
        verdict = null
        videoResult = null
        lastImageBytes = null
        lastSourceMode = "upload"
        isCloudChecking = false
        cloudStatusNote = null
        quickContributeBusy = false
        quickContributeFeedback = null
        contributeStatus = null
        errorMsg = null
    }

    fun triggerCloudUpgrade(
        localVerdict: VerdictResult,
        bytes: ByteArray?,
        bmp: Bitmap?,
    ) {
        scope.launch {
            isCloudChecking = true
            cloudStatusNote = null
            val stripped = withContext(Dispatchers.IO) {
                bytes?.let { app.provenanceReader.stripMetadataForContribution(it) } ?: bytes
            }
            app.deepCheckClient.runDeepCheckForBitmap(
                bitmap = bmp,
                originalBytesOrNull = stripped,
                provenance = localVerdict.provenance,
                localVerdict = localVerdict,
                prefs = prefs,
            ).fold(
                onSuccess = { cloudVerdict ->
                    verdict = cloudVerdict
                    cloudStatusNote = null
                },
                onFailure = {
                    cloudStatusNote = "Cloud unavailable — showing local"
                },
            )
            isCloudChecking = false
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            previewBitmap?.let { if (!it.isRecycled) it.recycle() }
        }
    }

    val mediaPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            resetResult()
            isAnalyzing = true
            val mime = context.contentResolver.getType(uri).orEmpty()
            val isVideo = mime.startsWith("video/")
            analyzingLabel = if (isVideo) "Scanning video keyframes…" else "Checking on-device…"

            if (isVideo) {
                val thumb = app.videoFrameScanner.extractThumbnail(uri)
                val scanRes = app.videoFrameScanner.scanVideoUri(uri, prefs)
                scanRes.fold(
                    onSuccess = { result ->
                        previewBitmap = thumb
                        videoResult = result
                        verdict = result.verdict
                    },
                    onFailure = { err ->
                        thumb?.recycle()
                        errorMsg = err.message ?: "Unable to check selected video."
                    },
                )
            } else {
                val localTuple = withContext(Dispatchers.IO) {
                    val bytes = context.contentResolver.openInputStream(uri)?.use { it.readBytes() }
                        ?: return@withContext null
                    val provenance = app.provenanceReader.inspectBytes(bytes)
                    val decoded = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                        ?: return@withContext null
                    val bmp = BitmapOrientationHelper.applyExifOrientation(bytes, decoded)
                    val localRes = app.detectorEngine.analyzeBitmap(bmp, provenance, prefs)
                    Triple(bytes, bmp, localRes)
                }
                if (localTuple == null) {
                    errorMsg = "Unable to read selected image."
                } else {
                    val (bytes, bmp, localRes) = localTuple
                    lastImageBytes = bytes
                    previewBitmap = bmp
                    verdict = localRes
                    isAnalyzing = false
                    if (DeepCheckClient.shouldAutoDeepCheck(prefs, localRes.provenance, localRes)) {
                        triggerCloudUpgrade(localRes, bytes, bmp)
                    }
                    return@launch
                }
            }
            isAnalyzing = false
        }
    }

    if (showCamera) {
        CameraScanScreen(
            prefs = prefs,
            onResult = { capturedBitmap, capturedVerdict ->
                resetResult()
                previewBitmap = capturedBitmap
                verdict = capturedVerdict
                lastSourceMode = "camera"
                onCloseCamera()
                if (DeepCheckClient.shouldAutoDeepCheck(prefs, capturedVerdict.provenance, capturedVerdict)) {
                    triggerCloudUpgrade(capturedVerdict, null, capturedBitmap)
                }
            },
            onClose = onCloseCamera,
        )
        return
    }

    val currentVerdict = verdict
    if (currentVerdict != null) {
        val canQuickContribute = AccountAdminClient.canContribute(prefs.deviceToken, prefs.accountRole) &&
            (lastImageBytes != null || (previewBitmap != null && !previewBitmap!!.isRecycled)) &&
            videoResult == null

        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 20.dp, vertical = 12.dp),
        ) {
            MinimalVerdictView(
                verdict = currentVerdict,
                previewBitmap = previewBitmap,
                videoResult = videoResult,
                primaryActionLabel = "Check another",
                onPrimaryAction = { resetResult() },
                isCloudChecking = isCloudChecking,
                cloudStatusNote = cloudStatusNote,
                onManualDeepCheck = if (videoResult == null && (lastImageBytes != null || previewBitmap != null)) {
                    { triggerCloudUpgrade(currentVerdict, lastImageBytes, previewBitmap) }
                } else {
                    null
                },
                onQuickContribute = if (canQuickContribute) {
                    { chosenLabel ->
                        val token = prefs.deviceToken ?: return@MinimalVerdictView
                        scope.launch {
                            quickContributeBusy = true
                            quickContributeFeedback = "Submitting…"
                            val cleanBytes = withContext(Dispatchers.IO) {
                                lastImageBytes?.let { app.provenanceReader.stripMetadataForContribution(it) }
                                    ?: previewBitmap?.takeIf { !it.isRecycled }
                                        ?.let { app.provenanceReader.stripBitmapForContribution(it) }
                            }
                            if (cleanBytes == null) {
                                quickContributeFeedback = "Unable to prepare stripped image."
                                quickContributeBusy = false
                                return@launch
                            }
                            app.accountAdminClient.submitContribution(
                                serverUrl = prefs.deepCheckServerUrl,
                                token = token,
                                imageBytes = cleanBytes,
                                label = chosenLabel,
                                mediaType = currentVerdict.mlScore.mediaType,
                                sourceMode = lastSourceMode,
                                sourceApp = "android_app",
                                localScore = currentVerdict.mlScore.aiProbability,
                                embedding = currentVerdict.mlScore.embedding,
                                thumbnailBitmap = previewBitmap,
                            ).fold(
                                onSuccess = { receipt ->
                                    quickContributeFeedback = if (receipt.appliedToOnlineModel) {
                                        "✓ Applied live to model"
                                    } else {
                                        "✓ Sent for review"
                                    }
                                },
                                onFailure = { err ->
                                    quickContributeFeedback = err.message ?: "Contribution failed."
                                },
                            )
                            quickContributeBusy = false
                        }
                    }
                } else {
                    null
                },
                quickContributeBusy = quickContributeBusy,
                quickContributeFeedback = quickContributeFeedback,
                onContribute = if (lastImageBytes != null || previewBitmap != null) {
                    {
                        scope.launch {
                            val stripped = withContext(Dispatchers.IO) {
                                lastImageBytes?.let { app.provenanceReader.stripMetadataForContribution(it) }
                                    ?: previewBitmap?.takeIf { !it.isRecycled }
                                        ?.let { app.provenanceReader.stripBitmapForContribution(it) }
                            }
                            contributeStatus = if (stripped != null) {
                                "EXIF & GPS stripped (${stripped.size / 1024} KB clean payload ready)."
                            } else {
                                "Unable to prepare stripped payload."
                            }
                        }
                    }
                } else {
                    null
                },
                contributeStatus = contributeStatus,
                modifier = Modifier.fillMaxSize(),
            )
        }
        return
    }

    // Calm centered idle / loading state: 2-pane Row in landscape, centered Column in portrait
    BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .heightIn(min = maxHeight)
                .padding(horizontal = 28.dp, vertical = 16.dp),
            contentAlignment = Alignment.Center,
        ) {
            if (isAnalyzing) {
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(16.dp),
                ) {
                    CircularProgressIndicator(strokeWidth = 2.5.dp)
                    Text(
                        text = analyzingLabel,
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            } else if (isLandscape) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(28.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(
                        modifier = Modifier.weight(1f),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text(
                            text = "Real or AI?",
                            style = MaterialTheme.typography.headlineMedium,
                            color = MaterialTheme.colorScheme.onBackground,
                        )
                        Text(
                            text = "Private on-device verification with C2PA provenance and ONNX neural detection.",
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        errorMsg?.let { err ->
                            Text(
                                text = err,
                                color = MaterialTheme.colorScheme.error,
                                style = MaterialTheme.typography.bodySmall,
                            )
                        }
                    }

                    Box(
                        modifier = Modifier.weight(1f),
                        contentAlignment = Alignment.Center,
                    ) {
                        Surface(
                            modifier = Modifier
                                .fillMaxWidth()
                                .widthIn(max = 340.dp),
                            shape = RoundedCornerShape(20.dp),
                            color = MaterialTheme.colorScheme.surfaceVariant,
                        ) {
                            Column(
                                modifier = Modifier.padding(20.dp),
                                verticalArrangement = Arrangement.spacedBy(12.dp),
                            ) {
                                Button(
                                    onClick = { mediaPicker.launch(arrayOf("image/*", "video/*")) },
                                    shape = CircleShape,
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .height(50.dp),
                                ) {
                                    Text(
                                        text = "Choose photo / video",
                                        style = MaterialTheme.typography.labelLarge,
                                    )
                                }
                                FilledTonalButton(
                                    onClick = onOpenCamera,
                                    shape = CircleShape,
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .height(50.dp),
                                ) {
                                    Text(
                                        text = "Camera",
                                        style = MaterialTheme.typography.labelLarge,
                                    )
                                }
                            }
                        }
                    }
                }
            } else {
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(24.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text(
                        text = "Real or AI?",
                        style = MaterialTheme.typography.headlineMedium,
                        textAlign = TextAlign.Center,
                        color = MaterialTheme.colorScheme.onBackground,
                    )

                    Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(20.dp),
                        color = MaterialTheme.colorScheme.surfaceVariant,
                    ) {
                        Column(
                            modifier = Modifier.padding(20.dp),
                            verticalArrangement = Arrangement.spacedBy(12.dp),
                        ) {
                            Button(
                                onClick = { mediaPicker.launch(arrayOf("image/*", "video/*")) },
                                shape = CircleShape,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(52.dp),
                            ) {
                                Text(
                                    text = "Choose photo / video",
                                    style = MaterialTheme.typography.labelLarge,
                                )
                            }

                            FilledTonalButton(
                                onClick = onOpenCamera,
                                shape = CircleShape,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(52.dp),
                            ) {
                                Text(
                                    text = "Camera",
                                    style = MaterialTheme.typography.labelLarge,
                                )
                            }
                        }
                    }

                    errorMsg?.let { err ->
                        Text(
                            text = err,
                            color = MaterialTheme.colorScheme.error,
                            style = MaterialTheme.typography.bodySmall,
                            textAlign = TextAlign.Center,
                        )
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun OverlayControlScreen(
    prefs: AppPreferences,
    overlayRunning: Boolean,
    overlayAutoScan: Boolean,
    onUpdatePrefs: ((AppPreferences) -> AppPreferences) -> Unit,
) {
    val context = LocalContext.current
    val silentBridge = SilentScreenCaptureProvider.bridge
    val silentConnected by silentBridge.isServiceConnected.collectAsState()
    val silentOverlayActive by silentBridge.isOverlayActive.collectAsState()
    val silentAutoScan by silentBridge.isAutoScan.collectAsState()

    val anyOverlayActive = silentOverlayActive || overlayRunning
    val effectiveAutoScan = if (silentOverlayActive) silentAutoScan else overlayAutoScan

    var showDisclosureDialog by rememberSaveable { mutableStateOf(false) }
    var preferredAutoScan by rememberSaveable(effectiveAutoScan) { mutableStateOf(effectiveAutoScan) }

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
                putExtra(FloatingOverlayService.EXTRA_AUTO_SCAN, preferredAutoScan)
            }
            ContextCompat.startForegroundService(context, svcIntent)
        }
    }

    val lifecycleOwner = LocalLifecycleOwner.current
    var canOverlay by remember { mutableStateOf(Settings.canDrawOverlays(context)) }
    var hasUsageAccess by remember { mutableStateOf(hasUsageStatsPermission(context)) }
    var silentEnabled by remember { mutableStateOf(silentBridge.isAccessibilityEnabled(context)) }

    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                canOverlay = Settings.canDrawOverlays(context)
                hasUsageAccess = hasUsageStatsPermission(context)
                silentEnabled = silentBridge.isAccessibilityEnabled(context)
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    val silentReady = BuildConfig.SUPPORTS_ACCESSIBILITY_CAPTURE && (silentConnected || silentEnabled)

    fun launchProjectionFlow() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            notificationLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
        val mpm = context.getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        projectionLauncher.launch(mpm.createScreenCaptureIntent())
    }

    if (showDisclosureDialog) {
        AlertDialog(
            onDismissRequest = { showDisclosureDialog = false },
            shape = RoundedCornerShape(20.dp),
            title = { Text("Screen Badge Permission") },
            text = {
                Text(
                    "ImaCheck uses Android screen capture (MediaProjection) to check visible images " +
                        "on-device inside your selected apps. Everything stays on your phone with zero automatic uploads.",
                    style = MaterialTheme.typography.bodyMedium,
                )
            },
            confirmButton = {
                Button(
                    shape = CircleShape,
                    onClick = {
                        showDisclosureDialog = false
                        onUpdatePrefs { it.copy(disclosureAccepted = true) }
                        launchProjectionFlow()
                    },
                ) {
                    Text("Continue")
                }
            },
            dismissButton = {
                TextButton(onClick = { showDisclosureDialog = false }) {
                    Text("Cancel")
                }
            },
        )
    }

    val isLandscape = LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE

    val leftOverlayColumn: @Composable ColumnScope.() -> Unit = {
        // Single clean toggle card for Floating Corner Badge
        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(20.dp),
            color = MaterialTheme.colorScheme.surfaceVariant,
        ) {
            Column(
                modifier = Modifier.padding(18.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "Floating Corner Badge",
                            style = MaterialTheme.typography.titleMedium,
                        )
                        Text(
                            text = when {
                                silentOverlayActive -> "Active · Silent mode (No cast pill)"
                                overlayRunning -> "Active on screen"
                                else -> "Off · On-device only"
                            },
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Switch(
                        checked = anyOverlayActive,
                        colors = imaCheckSwitchColors(),
                        onCheckedChange = { turnOn ->
                            if (turnOn) {
                                // Direct flavor silent path: zero dialog, zero cast pill
                                if (silentConnected &&
                                    silentBridge.setContinuousOverlayActive(true, preferredAutoScan)
                                ) {
                                    return@Switch
                                }
                                if (!canOverlay) {
                                    context.startActivity(
                                        Intent(
                                            Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                                            Uri.parse("package:${context.packageName}"),
                                        ),
                                    )
                                } else if (!prefs.disclosureAccepted) {
                                    showDisclosureDialog = true
                                } else {
                                    launchProjectionFlow()
                                }
                            } else {
                                if (silentOverlayActive) {
                                    silentBridge.setContinuousOverlayActive(false, preferredAutoScan)
                                }
                                if (overlayRunning) {
                                    context.startService(
                                        Intent(context, FloatingOverlayService::class.java).apply {
                                            action = FloatingOverlayService.ACTION_STOP
                                        },
                                    )
                                }
                            }
                        },
                    )
                }

                HorizontalDivider(color = MaterialTheme.colorScheme.outline)

                // Direct flavor: 1-time Silent Capture setup pill (eliminates popups & sharing pill)
                if (BuildConfig.SUPPORTS_ACCESSIBILITY_CAPTURE) {
                    PermissionStatusPill(
                        label = if (silentReady) "Silent Capture · Ready (No popups)" else "Silent Capture",
                        granted = silentReady,
                        customGrantedLabel = "Silent Capture · Ready (No popups)",
                        modifier = Modifier.fillMaxWidth(),
                        onClick = { silentBridge.openAccessibilitySettings(context) },
                    )
                    if (!silentReady) {
                        Text(
                            text = "Restricted Settings? Open App Info",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            textAlign = TextAlign.Center,
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(CircleShape)
                                .clickable { silentBridge.openAppInfoSettings(context) }
                                .padding(vertical = 4.dp),
                        )
                    }
                }

                // Fallback permission pills (always shown on Play Store flavor, or on Direct until Silent Capture is ready)
                if (!silentReady) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        PermissionStatusPill(
                            label = "Overlay",
                            granted = canOverlay,
                            modifier = Modifier.weight(1f),
                            onClick = {
                                context.startActivity(
                                    Intent(
                                        Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                                        Uri.parse("package:${context.packageName}"),
                                    ),
                                )
                            },
                        )
                        PermissionStatusPill(
                            label = "App Filter",
                            granted = hasUsageAccess,
                            modifier = Modifier.weight(1f),
                            onClick = {
                                context.startActivity(Intent(Settings.ACTION_USAGE_ACCESS_SETTINGS))
                            },
                        )
                    }
                }

                if (anyOverlayActive) {
                    Button(
                        modifier = Modifier.fillMaxWidth(),
                        shape = CircleShape,
                        onClick = {
                            if (silentOverlayActive) {
                                silentBridge.triggerInstantScan(showTemporarySeconds = null)
                            } else {
                                context.startService(
                                    Intent(context, FloatingOverlayService::class.java).apply {
                                        action = FloatingOverlayService.ACTION_INSTANT_SCAN
                                    },
                                )
                            }
                        },
                    ) {
                        Text("Scan Screen Now")
                    }
                }
            }
        }

        // Ultra-minimal 1-line battery & Quick Settings hint pill
        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = CircleShape,
            color = MaterialTheme.colorScheme.surfaceVariant,
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline),
        ) {
            Text(
                text = "Quick Settings “Scan Screen” & lock auto-stop · 0% idle drain",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                textAlign = TextAlign.Center,
                maxLines = 1,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 14.dp, vertical = 10.dp),
            )
        }
    }

    val rightOverlayColumn: @Composable ColumnScope.() -> Unit = {
        // Clean 2-option segmented selector: Continuous vs One-Tap Scan
        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(20.dp),
            color = MaterialTheme.colorScheme.surfaceVariant,
        ) {
            Column(
                modifier = Modifier.padding(18.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Text(
                    text = "Trigger Mode",
                    style = MaterialTheme.typography.titleSmall,
                )
                PillSegmentedRow(
                    options = listOf("Continuous", "One-Tap Scan"),
                    selectedIndex = if (preferredAutoScan) 0 else 1,
                    onSelect = { idx ->
                        val enableAuto = idx == 0
                        preferredAutoScan = enableAuto
                        if (silentOverlayActive) {
                            silentBridge.setAutoScanMode(enableAuto)
                        }
                        if (overlayRunning) {
                            context.startService(
                                Intent(context, FloatingOverlayService::class.java).apply {
                                    action = FloatingOverlayService.ACTION_SET_AUTO_MODE
                                    putExtra(FloatingOverlayService.EXTRA_AUTO_SCAN, enableAuto)
                                },
                            )
                        }
                    },
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "Skip Homescreen UI",
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Switch(
                        checked = prefs.skipHomescreenGatekeeper,
                        colors = imaCheckSwitchColors(),
                        onCheckedChange = { checked ->
                            onUpdatePrefs { it.copy(skipHomescreenGatekeeper = checked) }
                        },
                    )
                }
            }
        }

        // Compact selectable app chips with crisp selected fill + checkmark vs unselected border
        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(20.dp),
            color = MaterialTheme.colorScheme.surfaceVariant,
        ) {
            Column(
                modifier = Modifier.padding(18.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Text(
                    text = "Active Apps",
                    style = MaterialTheme.typography.titleSmall,
                )
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    CURATED_ALLOWLIST_APPS.forEach { entry ->
                        val selected = entry.packageName in prefs.allowedPackages
                        FilterChip(
                            selected = selected,
                            onClick = {
                                onUpdatePrefs { current ->
                                    val updated = if (selected) {
                                        current.allowedPackages - entry.packageName
                                    } else {
                                        current.allowedPackages + entry.packageName
                                    }
                                    current.copy(allowedPackages = updated)
                                }
                            },
                            label = {
                                Text(
                                    text = entry.label,
                                    fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
                                )
                            },
                            leadingIcon = if (selected) {
                                {
                                    Icon(
                                        imageVector = Icons.Rounded.Check,
                                        contentDescription = null,
                                        modifier = Modifier.size(16.dp),
                                    )
                                }
                            } else {
                                null
                            },
                            colors = imaCheckFilterChipColors(),
                            border = imaCheckFilterChipBorder(selected = selected),
                            shape = CircleShape,
                        )
                    }
                }
            }
        }
    }

    if (isLandscape) {
        Row(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp, vertical = 14.dp),
            horizontalArrangement = Arrangement.spacedBy(16.dp),
            verticalAlignment = Alignment.Top,
        ) {
            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(14.dp),
                content = leftOverlayColumn,
            )
            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(14.dp),
                content = rightOverlayColumn,
            )
        }
    } else {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            leftOverlayColumn()
            rightOverlayColumn()
            Spacer(Modifier.height(8.dp))
        }
    }
}

@Composable
private fun SettingsScreen(
    app: ImaCheckApp,
    prefs: AppPreferences,
    onUpdatePrefs: ((AppPreferences) -> AppPreferences) -> Unit,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var serverUrl by remember(prefs.deepCheckServerUrl) { mutableStateOf(prefs.deepCheckServerUrl) }
    var serverSavedMsg by remember { mutableStateOf<String?>(null) }

    var manifest by remember { mutableStateOf<ModelManifestInfo?>(null) }
    var modelStatus by remember { mutableStateOf<String?>(null) }
    var checkingModel by remember { mutableStateOf(false) }

    var checkingAppUpdate by remember { mutableStateOf(false) }
    var downloadingApk by remember { mutableStateOf(false) }
    var downloadProgress by remember { mutableStateOf(0f) }
    var availableRelease by remember { mutableStateOf<GitHubReleaseCandidate?>(null) }
    var stagedApkFile by remember { mutableStateOf<File?>(null) }
    var appUpdateStatus by remember { mutableStateOf<String?>(null) }

    var contributeStatus by remember { mutableStateOf<String?>(null) }
    var showPrivacyModal by rememberSaveable { mutableStateOf(false) }
    var refreshingAccount by remember { mutableStateOf(false) }
    var accountStatusMsg by remember { mutableStateOf<String?>(null) }

    val showUpdateBanner = app.detectorEngine.shouldShowSmartUpdateBanner(prefs, manifest)

    val contributePicker = rememberLauncherForActivityResult(
        ActivityResultContracts.GetContent(),
    ) { uri: Uri? ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            val stripped = withContext(Dispatchers.IO) {
                val raw = context.contentResolver.openInputStream(uri)?.use { it.readBytes() }
                raw?.let { app.provenanceReader.stripMetadataForContribution(it) }
            }
            contributeStatus = if (stripped != null) {
                "EXIF & GPS stripped cleanly (${stripped.size / 1024} KB ready)."
            } else {
                "Unable to strip selected file."
            }
        }
    }

    if (showPrivacyModal) {
        AlertDialog(
            onDismissRequest = { showPrivacyModal = false },
            shape = RoundedCornerShape(20.dp),
            title = { Text("Privacy & Legal") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text(
                        text = "GDPR & Local-First Processing: All C2PA/PNG/EXIF checks and ONNX inference " +
                            "run offline on your device. No screen captures or gallery items leave your phone " +
                            "unless you explicitly opt into Deep Check.",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Text(
                        text = "EU AI Act Transparency: Probabilistic scores are assistive indicators, not legal proof. " +
                            "Cryptographic provenance (C2PA) is reported separately from neural scores.",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Text(
                        text = "OpenFake Attribution: Bundled Lite v${AppPreferences.BUNDLED_MODEL_VERSION} checkpoint trained with ComplexDataLab/OpenFake " +
                            "(CC-BY-NC-4.0) plus ImaCheck domain augmentations.",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Text(
                        text = if (BuildConfig.SUPPORTS_ACCESSIBILITY_CAPTURE) {
                            "Direct APK Privacy: Optional Silent Capture uses canTakeScreenshot=true with " +
                                "canRetrieveWindowContent=false (RAM-only pixel analysis; never reads text fields, passwords, or keystrokes)."
                        } else {
                            "Google Play Compliance: Uses MediaProjection + Usage Access allowlist and NEVER uses AccessibilityService."
                        },
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
            },
            confirmButton = {
                Button(
                    shape = CircleShape,
                    onClick = { showPrivacyModal = false },
                ) {
                    Text("Close")
                }
            },
        )
    }

    val isLandscape = LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE

    val leftSettingsColumn: @Composable ColumnScope.() -> Unit = {
        // 0. Account (1-Tap Google Sign-In via imacheck://connect)
        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(20.dp),
            color = MaterialTheme.colorScheme.surfaceVariant,
        ) {
            Column(
                modifier = Modifier.padding(18.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Text("Account", style = MaterialTheme.typography.titleMedium)

                if (prefs.deviceToken.isNullOrBlank()) {
                    Button(
                        modifier = Modifier.fillMaxWidth(),
                        shape = CircleShape,
                        onClick = {
                            val signInUrl = AccountAdminClient.buildGoogleSignInUrl(prefs.deepCheckServerUrl)
                            context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(signInUrl)))
                        },
                    ) {
                        Text("Sign in with Google")
                    }
                } else {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = prefs.accountEmail?.takeIf { it.isNotBlank() } ?: "Connected device",
                                style = MaterialTheme.typography.bodyMedium,
                                fontWeight = FontWeight.Medium,
                            )
                        }
                        Surface(
                            shape = CircleShape,
                            color = MaterialTheme.colorScheme.surfaceContainerHighest,
                        ) {
                            Text(
                                text = AccountAdminClient.formatRoleLabel(prefs.accountRole),
                                style = MaterialTheme.typography.labelSmall,
                                fontWeight = FontWeight.SemiBold,
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                            )
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        FilledTonalButton(
                            modifier = Modifier.weight(1f),
                            shape = CircleShape,
                            enabled = !refreshingAccount,
                            onClick = {
                                val tok = prefs.deviceToken ?: return@FilledTonalButton
                                scope.launch {
                                    refreshingAccount = true
                                    accountStatusMsg = null
                                    app.accountAdminClient.fetchProfile(prefs.deepCheckServerUrl, tok).fold(
                                        onSuccess = { profile ->
                                            onUpdatePrefs {
                                                it.copy(
                                                    accountEmail = profile.email,
                                                    accountRole = profile.role,
                                                )
                                            }
                                            accountStatusMsg = "Synced · ${AccountAdminClient.formatRoleLabel(profile.role)}"
                                        },
                                        onFailure = { err ->
                                            accountStatusMsg = err.message ?: "Unable to refresh profile."
                                        },
                                    )
                                    refreshingAccount = false
                                }
                            },
                        ) {
                            Text(if (refreshingAccount) "Syncing…" else "Refresh")
                        }

                        OutlinedButton(
                            modifier = Modifier.weight(1f),
                            shape = CircleShape,
                            onClick = {
                                onUpdatePrefs {
                                    it.copy(
                                        deviceToken = null,
                                        accountEmail = null,
                                        accountRole = null,
                                    )
                                }
                                accountStatusMsg = null
                            },
                        ) {
                            Text("Sign out")
                        }
                    }

                    accountStatusMsg?.let { msg ->
                        Text(
                            text = msg,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }
        }

        // 1. Scan Mode
        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(20.dp),
            color = MaterialTheme.colorScheme.surfaceVariant,
        ) {
            Column(
                modifier = Modifier.padding(18.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Text("Scan Mode", style = MaterialTheme.typography.titleMedium)
                PillSegmentedRow(
                    options = listOf("Local", "Uncertain", "Always"),
                    selectedIndex = when (prefs.scanMode) {
                        ScanMode.LOCAL_FIRST -> 0
                        ScanMode.AUTO_UNCERTAIN -> 1
                        ScanMode.AUTO_ALWAYS -> 2
                    },
                    onSelect = { idx ->
                        val nextMode = when (idx) {
                            0 -> ScanMode.LOCAL_FIRST
                            1 -> ScanMode.AUTO_UNCERTAIN
                            else -> ScanMode.AUTO_ALWAYS
                        }
                        onUpdatePrefs { it.copy(scanMode = nextMode) }
                    },
                )
                Text(
                    text = when (prefs.scanMode) {
                        ScanMode.LOCAL_FIRST ->
                            "On-device only · 100% private & works offline."
                        ScanMode.AUTO_UNCERTAIN ->
                            "Runs local first, then checks the big cloud model only if unsure. Falls back to local offline."
                        ScanMode.AUTO_ALWAYS ->
                            "Instant local preview, then upgrades with the big cloud model when online."
                    },
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }

        // 2. Local Model
        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(20.dp),
            color = MaterialTheme.colorScheme.surfaceVariant,
        ) {
            Column(
                modifier = Modifier.padding(18.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("Local Model", style = MaterialTheme.typography.titleMedium)
                        Text(
                            text = "v${prefs.installedModelVersion ?: AppPreferences.BUNDLED_MODEL_VERSION} · Bundled offline",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }

                val liteSizeLabel = manifest?.liteSizeBytes?.takeIf { it > 0L }?.let {
                    "%.1f MB".format(it.toDouble() / (1024.0 * 1024.0))
                } ?: "~13 MB"
                val standardSizeLabel = manifest?.standardSizeBytes?.takeIf { it > 0L }?.let {
                    "%.1f MB".format(it.toDouble() / (1024.0 * 1024.0))
                } ?: "~33 MB"

                PillSegmentedRow(
                    options = listOf("Lite ($liteSizeLabel)", "Standard"),
                    selectedIndex = if (prefs.modelTier == ModelTier.LITE) 0 else 1,
                    onSelect = { idx ->
                        val nextTier = if (idx == 0) ModelTier.LITE else ModelTier.STANDARD
                        onUpdatePrefs { it.copy(modelTier = nextTier) }
                    },
                )
                Text(
                    text = when (prefs.modelTier) {
                        ModelTier.LITE -> "$liteSizeLabel · Fastest on all phones, works offline."
                        ModelTier.STANDARD -> "$standardSizeLabel · Higher offline accuracy (ConvNeXt-Tiny)."
                    },
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("Hardware NPU / NNAPI", style = MaterialTheme.typography.bodyMedium)
                        Text(
                            text = "Snapdragon NPU acceleration",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Switch(
                        checked = prefs.useHardwareAcceleration,
                        colors = imaCheckSwitchColors(),
                        onCheckedChange = { checked ->
                            onUpdatePrefs { it.copy(useHardwareAcceleration = checked) }
                        },
                    )
                }

                if (showUpdateBanner && manifest != null) {
                    HorizontalDivider(color = MaterialTheme.colorScheme.outline)
                    Text(
                        text = "Update v${manifest!!.latestVersion} available",
                        style = MaterialTheme.typography.titleSmall,
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(
                            shape = CircleShape,
                            enabled = !checkingModel,
                            onClick = {
                                scope.launch {
                                    checkingModel = true
                                    val res = app.detectorEngine.downloadAndVerifyModel(prefs.modelTier, manifest!!)
                                    modelStatus = res.fold(
                                        onSuccess = {
                                            onUpdatePrefs { p ->
                                                p.copy(
                                                    installedModelVersion = manifest!!.latestVersion,
                                                    lastUpdatePromptAtMs = System.currentTimeMillis(),
                                                    dismissedUpdateVersion = manifest!!.latestVersion,
                                                )
                                            }
                                            "Updated to v${manifest!!.latestVersion}"
                                        },
                                        onFailure = { err -> err.message ?: "Update failed." },
                                    )
                                    checkingModel = false
                                }
                            },
                        ) {
                            Text("Install")
                        }
                        TextButton(onClick = {
                            onUpdatePrefs {
                                it.copy(
                                    lastUpdatePromptAtMs = System.currentTimeMillis(),
                                    dismissedUpdateVersion = manifest!!.latestVersion,
                                )
                            }
                        }) {
                            Text("Later")
                        }
                    }
                }

                FilledTonalButton(
                    modifier = Modifier.fillMaxWidth(),
                    shape = CircleShape,
                    enabled = !checkingModel,
                    onClick = {
                        scope.launch {
                            checkingModel = true
                            modelStatus = "Checking for updates…"
                            val res = app.detectorEngine.fetchModelManifest(prefs.modelManifestUrl)
                            res.fold(
                                onSuccess = { m ->
                                    manifest = m
                                    onUpdatePrefs { it.copy(lastModelCheckAtMs = System.currentTimeMillis()) }
                                    modelStatus = if (m.latestVersion == prefs.installedModelVersion) {
                                        "Up to date (v${m.latestVersion})"
                                    } else {
                                        "Latest available: v${m.latestVersion}"
                                    }
                                },
                                onFailure = {
                                    modelStatus = "Offline — bundled Lite v${AppPreferences.BUNDLED_MODEL_VERSION} active."
                                },
                            )
                            checkingModel = false
                        }
                    },
                ) {
                    Text(if (checkingModel) "Checking…" else "Check Update")
                }

                modelStatus?.let { msg ->
                    Text(
                        text = msg,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }
    }

    val rightSettingsColumn: @Composable ColumnScope.() -> Unit = {
        // 3. App Update (GitHub Releases Self-Updater with Stable / Beta Channel)
        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(20.dp),
            color = MaterialTheme.colorScheme.surfaceVariant,
        ) {
            Column(
                modifier = Modifier.padding(18.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Column {
                    Text("App Update", style = MaterialTheme.typography.titleMedium)
                    Text(
                        text = "Current: v${BuildConfig.VERSION_NAME}",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }

                PillSegmentedRow(
                    options = listOf("Stable", "Beta"),
                    selectedIndex = if (prefs.updateChannel == UpdateChannel.STABLE) 0 else 1,
                    onSelect = { idx ->
                        val nextChannel = if (idx == 0) UpdateChannel.STABLE else UpdateChannel.BETA
                        if (nextChannel != prefs.updateChannel) {
                            onUpdatePrefs { it.copy(updateChannel = nextChannel) }
                            availableRelease = null
                            stagedApkFile = null
                            appUpdateStatus = null
                        }
                    },
                )

                if (downloadingApk) {
                    LinearProgressIndicator(
                        progress = { downloadProgress },
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(6.dp)
                            .clip(CircleShape),
                        strokeCap = StrokeCap.Round,
                    )
                }

                val pendingRelease = availableRelease
                if (pendingRelease != null) {
                    Button(
                        modifier = Modifier.fillMaxWidth(),
                        shape = CircleShape,
                        enabled = !downloadingApk,
                        onClick = {
                            val cachedFile = stagedApkFile?.takeIf { it.exists() }
                            if (cachedFile != null) {
                                val launched = AppUpdater.launchApkInstaller(context, cachedFile)
                                if (!launched) {
                                    appUpdateStatus = "Allow installs from ImaCheck, then tap again."
                                }
                                return@Button
                            }
                            scope.launch {
                                downloadingApk = true
                                downloadProgress = 0f
                                appUpdateStatus = "Downloading ${pendingRelease.tagName}…"
                                val result = AppUpdater.downloadApk(context, pendingRelease) { p ->
                                    downloadProgress = p
                                }
                                downloadingApk = false
                                result.fold(
                                    onSuccess = { apkFile ->
                                        stagedApkFile = apkFile
                                        val launched = AppUpdater.launchApkInstaller(context, apkFile)
                                        appUpdateStatus = if (launched) {
                                            "Installer opened for ${pendingRelease.tagName}."
                                        } else {
                                            "Allow installs from ImaCheck, then tap Install again."
                                        }
                                    },
                                    onFailure = { err ->
                                        appUpdateStatus = err.message ?: "APK download failed."
                                    },
                                )
                            }
                        },
                    ) {
                        val verLabel = pendingRelease.tagName.removePrefix("v")
                        Text(
                            if (downloadingApk) {
                                "Downloading ${(downloadProgress * 100).toInt()}%…"
                            } else if (stagedApkFile?.exists() == true) {
                                "Install v$verLabel"
                            } else {
                                "Download & Install v$verLabel (${pendingRelease.sizeMbLabel})"
                            },
                        )
                    }
                } else {
                    FilledTonalButton(
                        modifier = Modifier.fillMaxWidth(),
                        shape = CircleShape,
                        enabled = !checkingAppUpdate,
                        onClick = {
                            scope.launch {
                                checkingAppUpdate = true
                                appUpdateStatus = "Checking GitHub Releases…"
                                when (val outcome = AppUpdater.checkForUpdate(prefs.updateChannel)) {
                                    is UpdateCheckOutcome.Available -> {
                                        availableRelease = outcome.release
                                        stagedApkFile = null
                                        appUpdateStatus = "Update v${outcome.version} ready (${outcome.release.sizeMbLabel})."
                                    }
                                    is UpdateCheckOutcome.UpToDate -> {
                                        availableRelease = null
                                        appUpdateStatus = "Up to date (v${outcome.currentVersion})"
                                    }
                                    UpdateCheckOutcome.NoStableReleaseYet -> {
                                        availableRelease = null
                                        appUpdateStatus = "No stable release yet — switch to Beta"
                                    }
                                    is UpdateCheckOutcome.Error -> {
                                        availableRelease = null
                                        appUpdateStatus = outcome.message
                                    }
                                }
                                checkingAppUpdate = false
                            }
                        },
                    ) {
                        Text(if (checkingAppUpdate) "Checking…" else "Check for Update")
                    }
                }

                appUpdateStatus?.let { msg ->
                    Text(
                        text = msg,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

        // 4. Custom Server URL
        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(20.dp),
            color = MaterialTheme.colorScheme.surfaceVariant,
        ) {
            Column(
                modifier = Modifier.padding(18.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Text("Custom Server URL", style = MaterialTheme.typography.titleMedium)
                OutlinedTextField(
                    value = serverUrl,
                    onValueChange = {
                        serverUrl = it
                        serverSavedMsg = null
                    },
                    singleLine = true,
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier.fillMaxWidth(),
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = serverSavedMsg.orEmpty(),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Button(
                        shape = CircleShape,
                        onClick = {
                            onUpdatePrefs { it.copy(deepCheckServerUrl = serverUrl.trim()) }
                            serverSavedMsg = "Saved"
                        },
                    ) {
                        Text("Save")
                    }
                }
            }
        }

        // 4. Contribute & Privacy/Legal grouped card
        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(20.dp),
            color = MaterialTheme.colorScheme.surfaceVariant,
        ) {
            Column(modifier = Modifier.fillMaxWidth()) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { contributePicker.launch("image/*") }
                        .padding(horizontal = 18.dp, vertical = 16.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("Contribute", style = MaterialTheme.typography.titleSmall)
                        Text(
                            text = contributeStatus ?: "Strip EXIF/GPS & prepare sample",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Text("›", style = MaterialTheme.typography.titleMedium)
                }

                HorizontalDivider(
                    modifier = Modifier.padding(horizontal = 18.dp),
                    color = MaterialTheme.colorScheme.outline,
                )

                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { showPrivacyModal = true }
                        .padding(horizontal = 18.dp, vertical = 16.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("Privacy & Legal", style = MaterialTheme.typography.titleSmall)
                        Text(
                            text = "GDPR · EU AI Act · OpenFake CC-BY-NC-4.0",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Text("›", style = MaterialTheme.typography.titleMedium)
                }
            }
        }
    }

    if (isLandscape) {
        Row(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp, vertical = 14.dp),
            horizontalArrangement = Arrangement.spacedBy(16.dp),
            verticalAlignment = Alignment.Top,
        ) {
            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(14.dp),
                content = leftSettingsColumn,
            )
            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(14.dp),
                content = rightSettingsColumn,
            )
        }
    } else {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            leftSettingsColumn()
            rightSettingsColumn()
            Spacer(Modifier.height(8.dp))
        }
    }
}

@Composable
private fun PermissionStatusPill(
    label: String,
    granted: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    customGrantedLabel: String? = null,
) {
    val darkTheme = isSystemInDarkTheme()
    val greenAccent = if (darkTheme) ImaCheckPalette.VerdictRealDark else ImaCheckPalette.VerdictRealLight
    val containerColor = if (granted) {
        ImaCheckPalette.SwitchActiveGreen.copy(alpha = if (darkTheme) 0.16f else 0.12f)
    } else {
        Color.Transparent
    }
    val borderColor = if (granted) {
        ImaCheckPalette.SwitchActiveGreen.copy(alpha = 0.55f)
    } else {
        if (darkTheme) ImaCheckPalette.DarkSwitchOffBorder else ImaCheckPalette.LightSwitchOffBorder
    }

    Surface(
        modifier = modifier
            .clip(CircleShape)
            .clickable(onClick = onClick),
        shape = CircleShape,
        color = containerColor,
        border = BorderStroke(1.dp, borderColor),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 9.dp),
            horizontalArrangement = Arrangement.Center,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            if (granted) {
                Icon(
                    imageVector = Icons.Rounded.Check,
                    contentDescription = null,
                    tint = greenAccent,
                    modifier = Modifier
                        .padding(end = 4.dp)
                        .size(15.dp),
                )
            }
            Text(
                text = if (granted) (customGrantedLabel ?: "$label · Granted") else "Enable $label",
                style = MaterialTheme.typography.labelMedium,
                fontWeight = FontWeight.SemiBold,
                color = if (granted) greenAccent else MaterialTheme.colorScheme.onSurface,
                maxLines = 1,
            )
        }
    }
}

@Composable
private fun PillSegmentedRow(
    options: List<String>,
    selectedIndex: Int,
    onSelect: (Int) -> Unit,
) {
    val darkTheme = isSystemInDarkTheme()
    val trackColor = if (darkTheme) ImaCheckPalette.DarkSurfaceHigh else ImaCheckPalette.LightSurfaceHigh
    val activeBg = if (darkTheme) ImaCheckPalette.DarkPillSelectedBg else ImaCheckPalette.LightPillSelectedBg
    val activeInk = if (darkTheme) ImaCheckPalette.DarkPillSelectedInk else ImaCheckPalette.LightPillSelectedInk
    val inactiveInk = if (darkTheme) ImaCheckPalette.DarkInkMuted else ImaCheckPalette.LightInkMuted

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(CircleShape)
            .background(trackColor)
            .padding(4.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        options.forEachIndexed { idx, label ->
            val selected = idx == selectedIndex
            Box(
                modifier = Modifier
                    .weight(1f)
                    .clip(CircleShape)
                    .background(if (selected) activeBg else Color.Transparent)
                    .clickable { onSelect(idx) }
                    .padding(vertical = 10.dp, horizontal = 8.dp),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = label,
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
                    color = if (selected) activeInk else inactiveInk,
                    maxLines = 1,
                )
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
