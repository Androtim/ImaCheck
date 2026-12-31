package io.imacheck.android.ui

import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Base64
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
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
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import io.imacheck.android.ImaCheckApp
import io.imacheck.android.model.AppPreferences
import io.imacheck.android.network.AccountAdminClient
import io.imacheck.android.network.AdminApplicationItem
import io.imacheck.android.network.AdminContributorItem
import io.imacheck.android.network.AdminOverviewData
import io.imacheck.android.network.AdminSubmissionItem
import io.imacheck.android.network.ConsolidationStatus
import io.imacheck.android.ui.theme.ImaCheckPalette
import io.imacheck.android.ui.theme.imaCheckSwitchColors
import kotlinx.coroutines.launch

@Composable
fun AdminScreen(
    app: ImaCheckApp,
    prefs: AppPreferences,
) {
    val scope = rememberCoroutineScope()
    val darkTheme = isSystemInDarkTheme()
    val isLandscape = LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE
    val token = prefs.deviceToken

    var overview by remember { mutableStateOf<AdminOverviewData?>(null) }
    var consolidationStatus by remember { mutableStateOf<ConsolidationStatus?>(null) }
    var consolidationBusy by remember { mutableStateOf(false) }
    var loading by remember { mutableStateOf(false) }
    var errorMsg by remember { mutableStateOf<String?>(null) }
    var actionNotice by remember { mutableStateOf<String?>(null) }
    var selectedTab by rememberSaveable { mutableIntStateOf(0) } // 0 = Queue, 1 = Users
    var busyItemId by remember { mutableStateOf<String?>(null) }
    var inspectingSubmissionId by rememberSaveable { mutableStateOf<String?>(null) }

    fun loadOverview() {
        if (token.isNullOrBlank()) {
            errorMsg = "Sign in as Admin in Settings first."
            return
        }
        scope.launch {
            loading = true
            errorMsg = null
            app.accountAdminClient.fetchAdminOverview(prefs.deepCheckServerUrl, token).fold(
                onSuccess = { data ->
                    overview = data
                },
                onFailure = { err ->
                    errorMsg = err.message ?: "Unable to load admin overview."
                },
            )
            app.accountAdminClient.fetchConsolidationStatus(prefs.deepCheckServerUrl, token)
                .onSuccess { status -> consolidationStatus = status }
            loading = false
        }
    }

    fun decideSubmission(item: AdminSubmissionItem, decision: String) {
        if (token.isNullOrBlank()) return
        scope.launch {
            busyItemId = item.id
            app.accountAdminClient.reviewSubmission(
                serverUrl = prefs.deepCheckServerUrl,
                token = token,
                submissionId = item.id,
                decision = decision,
            ).fold(
                onSuccess = { receipt ->
                    overview = overview?.let { cur ->
                        val updatedList = cur.submissions.map { s ->
                            if (s.id == item.id) {
                                s.copy(
                                    status = receipt.newStatus,
                                    appliedToOnlineModel = decision == "approve",
                                    unlearned = receipt.unlearned,
                                )
                            } else s
                        }
                        cur.copy(
                            onlineHeadSamples = receipt.onlineHeadSamples ?: cur.onlineHeadSamples,
                            pendingCount = updatedList.count { it.status == "pending" },
                            submissions = updatedList,
                        )
                    }
                    actionNotice = when {
                        decision == "approve" -> "Approved ${item.id.take(10)} · Applied to model"
                        receipt.unlearned -> "Denied & Unlearned ✓"
                        else -> "Denied ${item.id.take(10)}"
                    }
                },
                onFailure = { err ->
                    errorMsg = err.message ?: "Action failed."
                },
            )
            busyItemId = null
        }
    }

    LaunchedEffect(token, prefs.deepCheckServerUrl) {
        if (!token.isNullOrBlank()) {
            loadOverview()
        }
    }

    // Full-screen pinch-to-zoom lightbox when inspecting a submission
    val inspectingItem = inspectingSubmissionId?.let { id ->
        overview?.submissions?.firstOrNull { it.id == id }
    }
    if (inspectingItem != null && !token.isNullOrBlank()) {
        SubmissionZoomLightboxDialog(
            app = app,
            serverUrl = prefs.deepCheckServerUrl,
            token = token,
            item = inspectingItem,
            busy = busyItemId == inspectingItem.id,
            onApprove = { decideSubmission(inspectingItem, "approve") },
            onDeny = { decideSubmission(inspectingItem, "deny") },
            onDismiss = { inspectingSubmissionId = null },
        )
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        // Header + Refresh
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column {
                Text("Admin", style = MaterialTheme.typography.titleLarge)
                Text(
                    text = prefs.accountEmail ?: "Signed in as Admin",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            FilledTonalButton(
                onClick = { loadOverview() },
                enabled = !loading,
                shape = CircleShape,
            ) {
                Text(if (loading) "Loading…" else "Refresh")
            }
        }

        errorMsg?.let { err ->
            Surface(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(14.dp),
                color = ImaCheckPalette.VerdictAiLight.copy(alpha = 0.12f),
            ) {
                Text(
                    text = err,
                    color = if (darkTheme) ImaCheckPalette.VerdictAiDark else ImaCheckPalette.VerdictAiLight,
                    style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.padding(12.dp),
                )
            }
        }

        actionNotice?.let { note ->
            Surface(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(14.dp),
                color = ImaCheckPalette.SwitchActiveGreen.copy(alpha = 0.14f),
            ) {
                Text(
                    text = note,
                    color = if (darkTheme) ImaCheckPalette.VerdictRealDark else ImaCheckPalette.VerdictRealLight,
                    style = MaterialTheme.typography.bodySmall,
                    fontWeight = FontWeight.Medium,
                    modifier = Modifier.padding(12.dp),
                )
            }
        }

        val data = overview
        if (loading && data == null) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 48.dp),
                contentAlignment = Alignment.Center,
            ) {
                CircularProgressIndicator(strokeWidth = 2.5.dp)
            }
        } else if (data != null) {
            val pendingApps = data.applications.filter { it.status.equals("pending", ignoreCase = true) }

            // KPI Strip: 4-across in landscape, 2x2 in portrait
            if (isLandscape) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    AdminKpiTile("Online Head", "${data.onlineHeadSamples}", Modifier.weight(1f))
                    AdminKpiTile("Pending Queue", "${data.pendingCount}", Modifier.weight(1f))
                    AdminKpiTile("Total Samples", "${data.totalSubmissions}", Modifier.weight(1f))
                    AdminKpiTile("Contributors", "${data.activeContributors}", Modifier.weight(1f))
                }
            } else {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    AdminKpiTile("Online Head", "${data.onlineHeadSamples}", Modifier.weight(1f))
                    AdminKpiTile("Pending Queue", "${data.pendingCount}", Modifier.weight(1f))
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    AdminKpiTile("Total Samples", "${data.totalSubmissions}", Modifier.weight(1f))
                    AdminKpiTile("Contributors", "${data.activeContributors}", Modifier.weight(1f))
                }
            }

            // Compact Model Consolidation & Auto-Scaling card (works cleanly in Portrait & Landscape)
            consolidationStatus?.let { cStatus ->
                ConsolidationAutoScalingCard(
                    status = cStatus,
                    isLandscape = isLandscape,
                    busy = consolidationBusy,
                    onUpdateConfig = { nextThreshold, nextAuto ->
                        if (token.isNullOrBlank()) return@ConsolidationAutoScalingCard
                        scope.launch {
                            consolidationBusy = true
                            app.accountAdminClient.updateConsolidationConfig(
                                serverUrl = prefs.deepCheckServerUrl,
                                token = token,
                                threshold = nextThreshold,
                                autoTriggerEnabled = nextAuto,
                                cooldownHours = cStatus.cooldownHours,
                            ).fold(
                                onSuccess = { updated ->
                                    consolidationStatus = updated
                                    actionNotice = "Consolidation config saved (${updated.threshold} samples · Auto ${if (updated.autoTriggerEnabled) "ON" else "OFF"})"
                                },
                                onFailure = { err ->
                                    errorMsg = err.message ?: "Unable to update consolidation config."
                                },
                            )
                            consolidationBusy = false
                        }
                    },
                    onConsolidateNow = {
                        if (token.isNullOrBlank()) return@ConsolidationAutoScalingCard
                        scope.launch {
                            consolidationBusy = true
                            app.accountAdminClient.triggerConsolidation(
                                serverUrl = prefs.deepCheckServerUrl,
                                token = token,
                                force = true,
                            ).fold(
                                onSuccess = { receipt ->
                                    if (receipt.status != null) {
                                        consolidationStatus = receipt.status
                                    } else {
                                        app.accountAdminClient.fetchConsolidationStatus(prefs.deepCheckServerUrl, token)
                                            .onSuccess { consolidationStatus = it }
                                    }
                                    actionNotice = if (receipt.triggered) {
                                        "Consolidation started (${receipt.mode})"
                                    } else {
                                        "Consolidation already in progress."
                                    }
                                },
                                onFailure = { err ->
                                    errorMsg = err.message ?: "Unable to trigger consolidation."
                                },
                            )
                            consolidationBusy = false
                        }
                    },
                )
            }

            // Sub-tabs: Queue | Users
            val usersLabel = if (pendingApps.isNotEmpty()) {
                "Users (${data.contributors.size} · ${pendingApps.size} req)"
            } else {
                "Users (${data.contributors.size})"
            }
            AdminSegmentedToggle(
                options = listOf("Queue (${data.submissions.size})", usersLabel),
                selectedIndex = selectedTab,
                onSelect = { selectedTab = it },
            )

            if (selectedTab == 0) {
                if (data.submissions.isEmpty()) {
                    Text(
                        text = "No submissions in queue yet.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(vertical = 12.dp),
                    )
                } else if (isLandscape) {
                    data.submissions.chunked(2).forEach { pair ->
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(12.dp),
                            verticalAlignment = Alignment.Top,
                        ) {
                            pair.forEach { item ->
                                Box(modifier = Modifier.weight(1f)) {
                                    SubmissionQueueCard(
                                        item = item,
                                        busy = busyItemId == item.id,
                                        onInspect = { inspectingSubmissionId = item.id },
                                        onApprove = { decideSubmission(item, "approve") },
                                        onDeny = { decideSubmission(item, "deny") },
                                    )
                                }
                            }
                            if (pair.size == 1) Spacer(Modifier.weight(1f))
                        }
                    }
                } else {
                    data.submissions.forEach { item ->
                        SubmissionQueueCard(
                            item = item,
                            busy = busyItemId == item.id,
                            onInspect = { inspectingSubmissionId = item.id },
                            onApprove = { decideSubmission(item, "approve") },
                            onDeny = { decideSubmission(item, "deny") },
                        )
                    }
                }
            } else {
                // Pending contributor applications at the top of Users tab when non-empty
                if (pendingApps.isNotEmpty()) {
                    Text(
                        text = "Pending Applications (${pendingApps.size})",
                        style = MaterialTheme.typography.titleSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    val renderApp: @Composable (AdminApplicationItem) -> Unit = { application ->
                        PendingApplicationCard(
                            application = application,
                            busy = busyItemId == application.id,
                            onDecide = { decision ->
                                if (token.isNullOrBlank()) return@PendingApplicationCard
                                scope.launch {
                                    busyItemId = application.id
                                    app.accountAdminClient.reviewContributorApplication(
                                        serverUrl = prefs.deepCheckServerUrl,
                                        token = token,
                                        appId = application.id,
                                        decision = decision,
                                    ).fold(
                                        onSuccess = {
                                            val label = when (decision) {
                                                "approve_core_trusted" -> "Auto-Approve"
                                                "approve_contributor" -> "Needs Review"
                                                else -> "Rejected"
                                            }
                                            actionNotice = "${application.email.ifBlank { application.ownerId.take(10) }} → $label"
                                            loadOverview()
                                        },
                                        onFailure = { err ->
                                            errorMsg = err.message ?: "Application decision failed."
                                        },
                                    )
                                    busyItemId = null
                                }
                            },
                        )
                    }
                    if (isLandscape) {
                        pendingApps.chunked(2).forEach { pair ->
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(12.dp),
                                verticalAlignment = Alignment.Top,
                            ) {
                                pair.forEach { application ->
                                    Box(modifier = Modifier.weight(1f)) { renderApp(application) }
                                }
                                if (pair.size == 1) Spacer(Modifier.weight(1f))
                            }
                        }
                    } else {
                        pendingApps.forEach { renderApp(it) }
                    }
                }

                if (data.contributors.isEmpty()) {
                    Text(
                        text = "No contributors yet.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(vertical = 12.dp),
                    )
                } else {
                    val renderUser: @Composable (AdminContributorItem) -> Unit = { user ->
                        ContributorUserCard(
                            user = user,
                            busy = busyItemId == user.uid,
                            onChangeRole = { newRole ->
                                if (token.isNullOrBlank() || newRole == user.role) return@ContributorUserCard
                                scope.launch {
                                    busyItemId = user.uid
                                    app.accountAdminClient.updateUserModeration(
                                        serverUrl = prefs.deepCheckServerUrl,
                                        token = token,
                                        uid = user.uid,
                                        role = newRole,
                                    ).fold(
                                        onSuccess = { updated ->
                                            overview = overview?.let { cur ->
                                                cur.copy(
                                                    contributors = cur.contributors.map { c ->
                                                        if (c.uid == user.uid) c.copy(role = updated.role) else c
                                                    },
                                                )
                                            }
                                            actionNotice = "${user.email.ifBlank { user.uid.take(10) }} → ${AccountAdminClient.formatRoleLabel(updated.role)}"
                                        },
                                        onFailure = { err ->
                                            errorMsg = err.message ?: "Role update failed."
                                        },
                                    )
                                    busyItemId = null
                                }
                            },
                            onToggleBan = {
                                if (token.isNullOrBlank()) return@ContributorUserCard
                                val nextBan = !user.banned
                                scope.launch {
                                    busyItemId = user.uid
                                    app.accountAdminClient.updateUserModeration(
                                        serverUrl = prefs.deepCheckServerUrl,
                                        token = token,
                                        uid = user.uid,
                                        banned = nextBan,
                                    ).fold(
                                        onSuccess = { updated ->
                                            overview = overview?.let { cur ->
                                                cur.copy(
                                                    contributors = cur.contributors.map { c ->
                                                        if (c.uid == user.uid) c.copy(banned = updated.banned) else c
                                                    },
                                                )
                                            }
                                            actionNotice = if (updated.banned) {
                                                "Banned ${user.email.ifBlank { user.uid }}"
                                            } else {
                                                "Unbanned ${user.email.ifBlank { user.uid }}"
                                            }
                                        },
                                        onFailure = { err ->
                                            errorMsg = err.message ?: "Moderation failed."
                                        },
                                    )
                                    busyItemId = null
                                }
                            },
                        )
                    }
                    if (isLandscape) {
                        data.contributors.chunked(2).forEach { pair ->
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(12.dp),
                                verticalAlignment = Alignment.Top,
                            ) {
                                pair.forEach { user ->
                                    Box(modifier = Modifier.weight(1f)) { renderUser(user) }
                                }
                                if (pair.size == 1) Spacer(Modifier.weight(1f))
                            }
                        }
                    } else {
                        data.contributors.forEach { renderUser(it) }
                    }
                }
            }
        }

        Spacer(Modifier.height(12.dp))
    }
}

@Composable
private fun SubmissionZoomLightboxDialog(
    app: ImaCheckApp,
    serverUrl: String,
    token: String,
    item: AdminSubmissionItem,
    busy: Boolean,
    onApprove: () -> Unit,
    onDeny: () -> Unit,
    onDismiss: () -> Unit,
) {
    val isAi = item.label.equals("ai", ignoreCase = true)
    val labelColor = if (isAi) ImaCheckPalette.VerdictAiDark else ImaCheckPalette.VerdictRealDark

    val fallbackThumb = remember(item.thumbnailDataUrl) { decodeDataUrlBitmap(item.thumbnailDataUrl) }
    var fullBitmap by remember(item.id) { mutableStateOf<Bitmap?>(null) }
    var resolutionLabel by remember(item.id) { mutableStateOf("Thumbnail") }
    var loadingFull by remember(item.id) { mutableStateOf(true) }

    var scale by remember(item.id) { mutableFloatStateOf(1f) }
    var offset by remember(item.id) { mutableStateOf(Offset.Zero) }

    DisposableEffect(item.id) {
        onDispose {
            fullBitmap?.let { if (!it.isRecycled) it.recycle() }
        }
    }

    LaunchedEffect(item.id, serverUrl, token) {
        loadingFull = true
        app.accountAdminClient.fetchSubmissionFullImage(serverUrl, token, item.id).fold(
            onSuccess = { (bmp, res) ->
                fullBitmap?.let { if (!it.isRecycled) it.recycle() }
                fullBitmap = bmp
                resolutionLabel = if (res == "full") "Full-Res" else "Thumbnail"
            },
            onFailure = {
                resolutionLabel = "Thumbnail"
            },
        )
        loadingFull = false
    }

    val isLandscape = LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE
    val isAlreadyApproved = item.status == "approved" || item.status == "auto_approved"
    val approveLabel = when (item.status) {
        "auto_approved" -> "Auto-approved ✓"
        "approved" -> "Approved ✓"
        else -> "Approve"
    }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false),
    ) {
        val displayImage: ImageBitmap? = fullBitmap?.takeIf { !it.isRecycled }?.asImageBitmap() ?: fallbackThumb

        val zoomCanvas: @Composable (Modifier) -> Unit = { canvasMod ->
            Box(
                modifier = canvasMod
                    .background(Color(0xFF09090B))
                    .pointerInput(item.id) {
                        detectTapGestures(
                            onDoubleTap = {
                                if (scale > 1.25f) {
                                    scale = 1f
                                    offset = Offset.Zero
                                } else {
                                    scale = 2.5f
                                }
                            },
                        )
                    }
                    .pointerInput(item.id) {
                        detectTransformGestures { _, pan, zoom, _ ->
                            val nextScale = (scale * zoom).coerceIn(1f, 5f)
                            scale = nextScale
                            offset = if (nextScale <= 1.02f) {
                                Offset.Zero
                            } else {
                                Offset(offset.x + pan.x, offset.y + pan.y)
                            }
                        }
                    },
                contentAlignment = Alignment.Center,
            ) {
                if (displayImage != null) {
                    Image(
                        bitmap = displayImage,
                        contentDescription = "Full-resolution submission preview",
                        contentScale = ContentScale.Fit,
                        modifier = Modifier
                            .fillMaxSize()
                            .graphicsLayer(
                                scaleX = scale,
                                scaleY = scale,
                                translationX = offset.x,
                                translationY = offset.y,
                            ),
                    )
                } else if (!loadingFull) {
                    Text(
                        text = "No image preview available",
                        color = Color(0xFFA1A1AA),
                        style = MaterialTheme.typography.bodyMedium,
                    )
                }

                if (loadingFull) {
                    Surface(
                        shape = CircleShape,
                        color = Color(0xCC18181B),
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            CircularProgressIndicator(
                                strokeWidth = 2.dp,
                                color = Color.White,
                                modifier = Modifier.size(16.dp),
                            )
                            Text(
                                text = "Loading full-res…",
                                color = Color.White,
                                style = MaterialTheme.typography.labelMedium,
                            )
                        }
                    }
                }
            }
        }

        if (isLandscape) {
            // Landscape: 65% full-height pinch-to-zoom image viewer + 35% dark moderation side panel
            Row(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color(0xFF09090B)),
            ) {
                zoomCanvas(Modifier.weight(0.65f).fillMaxHeight())

                Column(
                    modifier = Modifier
                        .weight(0.35f)
                        .fillMaxHeight()
                        .background(Color(0xFF111113))
                        .padding(16.dp),
                    verticalArrangement = Arrangement.SpaceBetween,
                ) {
                    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Row(
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Surface(
                                    shape = CircleShape,
                                    color = labelColor.copy(alpha = 0.22f),
                                ) {
                                    Text(
                                        text = if (isAi) "AI" else "Real",
                                        color = labelColor,
                                        style = MaterialTheme.typography.labelMedium,
                                        fontWeight = FontWeight.Bold,
                                        modifier = Modifier.padding(horizontal = 9.dp, vertical = 3.dp),
                                    )
                                }
                                Surface(
                                    shape = CircleShape,
                                    color = if (resolutionLabel == "Full-Res") {
                                        ImaCheckPalette.SwitchActiveGreen.copy(alpha = 0.22f)
                                    } else {
                                        Color(0xFF27272A)
                                    },
                                ) {
                                    Text(
                                        text = resolutionLabel,
                                        color = if (resolutionLabel == "Full-Res") {
                                            ImaCheckPalette.VerdictRealDark
                                        } else {
                                            Color(0xFFD4D4D8)
                                        },
                                        style = MaterialTheme.typography.labelSmall,
                                        fontWeight = FontWeight.SemiBold,
                                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                                    )
                                }
                            }

                            Surface(
                                modifier = Modifier
                                    .clip(CircleShape)
                                    .clickable(onClick = onDismiss),
                                shape = CircleShape,
                                color = Color(0xFF27272A),
                            ) {
                                Text(
                                    text = "✕",
                                    color = Color.White,
                                    style = MaterialTheme.typography.titleSmall,
                                    fontWeight = FontWeight.Bold,
                                    modifier = Modifier.padding(horizontal = 11.dp, vertical = 5.dp),
                                )
                            }
                        }

                        Text(
                            text = item.contributorEmail.ifBlank { item.ownerId.take(12) },
                            color = Color(0xFFF4F4F5),
                            style = MaterialTheme.typography.bodyMedium,
                            fontWeight = FontWeight.Medium,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            text = "${if (item.unlearned) "Unlearned ✓" else item.status} · ${item.mediaType}",
                            color = Color(0xFFA1A1AA),
                            style = MaterialTheme.typography.bodySmall,
                        )
                        Text(
                            text = "Pinch or double-tap image to zoom",
                            color = Color(0xFF71717A),
                            style = MaterialTheme.typography.labelSmall,
                        )
                    }

                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(
                            modifier = Modifier.fillMaxWidth(),
                            shape = CircleShape,
                            enabled = !busy && !isAlreadyApproved,
                            colors = ButtonDefaults.buttonColors(
                                containerColor = Color(0xFFF4F4F5),
                                contentColor = Color(0xFF0D0D0F),
                            ),
                            onClick = onApprove,
                        ) {
                            Text(approveLabel, fontWeight = FontWeight.SemiBold, maxLines = 1)
                        }
                        OutlinedButton(
                            modifier = Modifier.fillMaxWidth(),
                            shape = CircleShape,
                            enabled = !busy && item.status != "denied",
                            border = BorderStroke(1.dp, ImaCheckPalette.VerdictAiDark.copy(alpha = 0.75f)),
                            colors = ButtonDefaults.outlinedButtonColors(
                                contentColor = ImaCheckPalette.VerdictAiDark,
                            ),
                            onClick = onDeny,
                        ) {
                            Text(
                                text = if (item.appliedToOnlineModel) "Deny & Unlearn" else "Deny",
                                fontWeight = FontWeight.SemiBold,
                            )
                        }
                    }
                }
            }
        } else {
            // Portrait: full-bleed dark canvas with top & bottom overlay bars
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color(0xFF09090B)),
            ) {
                zoomCanvas(Modifier.fillMaxSize())

                Row(
                    modifier = Modifier
                        .align(Alignment.TopCenter)
                        .fillMaxWidth()
                        .background(Color(0xCC09090B))
                        .padding(horizontal = 16.dp, vertical = 14.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Row(
                        modifier = Modifier.weight(1f),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Surface(
                            shape = CircleShape,
                            color = labelColor.copy(alpha = 0.22f),
                        ) {
                            Text(
                                text = if (isAi) "AI" else "Real",
                                color = labelColor,
                                style = MaterialTheme.typography.labelMedium,
                                fontWeight = FontWeight.Bold,
                                modifier = Modifier.padding(horizontal = 9.dp, vertical = 3.dp),
                            )
                        }
                        Surface(
                            shape = CircleShape,
                            color = if (resolutionLabel == "Full-Res") {
                                ImaCheckPalette.SwitchActiveGreen.copy(alpha = 0.22f)
                            } else {
                                Color(0xFF27272A)
                            },
                        ) {
                            Text(
                                text = resolutionLabel,
                                color = if (resolutionLabel == "Full-Res") {
                                    ImaCheckPalette.VerdictRealDark
                                } else {
                                    Color(0xFFD4D4D8)
                                },
                                style = MaterialTheme.typography.labelSmall,
                                fontWeight = FontWeight.SemiBold,
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                            )
                        }
                        Text(
                            text = item.contributorEmail.ifBlank { item.ownerId.take(10) },
                            color = Color(0xFFE4E4E7),
                            style = MaterialTheme.typography.bodySmall,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }

                    Surface(
                        modifier = Modifier
                            .clip(CircleShape)
                            .clickable(onClick = onDismiss),
                        shape = CircleShape,
                        color = Color(0xFF27272A),
                    ) {
                        Text(
                            text = "✕",
                            color = Color.White,
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.Bold,
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                        )
                    }
                }

                Column(
                    modifier = Modifier
                        .align(Alignment.BottomCenter)
                        .fillMaxWidth()
                        .background(Color(0xDD09090B))
                        .padding(horizontal = 16.dp, vertical = 14.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Text(
                        text = "${if (item.unlearned) "Unlearned ✓" else item.status} · ${item.mediaType} · Pinch or double-tap to zoom",
                        color = Color(0xFFA1A1AA),
                        style = MaterialTheme.typography.labelSmall,
                    )
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Button(
                            modifier = Modifier.weight(1f),
                            shape = CircleShape,
                            enabled = !busy && !isAlreadyApproved,
                            colors = ButtonDefaults.buttonColors(
                                containerColor = Color(0xFFF4F4F5),
                                contentColor = Color(0xFF0D0D0F),
                            ),
                            onClick = onApprove,
                        ) {
                            Text(approveLabel, fontWeight = FontWeight.SemiBold, maxLines = 1)
                        }
                        OutlinedButton(
                            modifier = Modifier.weight(1f),
                            shape = CircleShape,
                            enabled = !busy && item.status != "denied",
                            border = BorderStroke(1.dp, ImaCheckPalette.VerdictAiDark.copy(alpha = 0.75f)),
                            colors = ButtonDefaults.outlinedButtonColors(
                                contentColor = ImaCheckPalette.VerdictAiDark,
                            ),
                            onClick = onDeny,
                        ) {
                            Text(
                                text = if (item.appliedToOnlineModel) "Deny & Unlearn" else "Deny",
                                fontWeight = FontWeight.SemiBold,
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun PendingApplicationCard(
    application: AdminApplicationItem,
    busy: Boolean,
    onDecide: (String) -> Unit,
) {
    val darkTheme = isSystemInDarkTheme()
    val dangerColor = if (darkTheme) ImaCheckPalette.VerdictAiDark else ImaCheckPalette.VerdictAiLight

    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(18.dp),
        color = MaterialTheme.colorScheme.surfaceVariant,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline),
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(
                text = application.email.ifBlank { application.displayName.ifBlank { application.ownerId.take(12) } },
                style = MaterialTheme.typography.titleSmall,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
            if (application.reason.isNotBlank()) {
                Text(
                    text = application.reason,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 3,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                FilledTonalButton(
                    modifier = Modifier.weight(1f),
                    shape = CircleShape,
                    enabled = !busy,
                    onClick = { onDecide("approve_contributor") },
                ) {
                    Text("Review", maxLines = 1)
                }
                Button(
                    modifier = Modifier.weight(1f),
                    shape = CircleShape,
                    enabled = !busy,
                    onClick = { onDecide("approve_core_trusted") },
                ) {
                    Text("Auto", maxLines = 1)
                }
                OutlinedButton(
                    modifier = Modifier.weight(1f),
                    shape = CircleShape,
                    enabled = !busy,
                    border = BorderStroke(1.dp, dangerColor.copy(alpha = 0.6f)),
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = dangerColor),
                    onClick = { onDecide("reject") },
                ) {
                    Text("Reject", maxLines = 1)
                }
            }
        }
    }
}

@Composable
private fun AdminKpiTile(label: String, value: String, modifier: Modifier = Modifier) {
    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(16.dp),
        color = MaterialTheme.colorScheme.surfaceVariant,
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp),
        ) {
            Text(
                text = value,
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Bold,
            )
            Text(
                text = label,
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

@Composable
private fun SubmissionQueueCard(
    item: AdminSubmissionItem,
    busy: Boolean,
    onInspect: () -> Unit,
    onApprove: () -> Unit,
    onDeny: () -> Unit,
) {
    val darkTheme = isSystemInDarkTheme()
    val isAi = item.label.equals("ai", ignoreCase = true)
    val labelColor = if (isAi) {
        if (darkTheme) ImaCheckPalette.VerdictAiDark else ImaCheckPalette.VerdictAiLight
    } else {
        if (darkTheme) ImaCheckPalette.VerdictRealDark else ImaCheckPalette.VerdictRealLight
    }
    val thumbBitmap: ImageBitmap? = remember(item.thumbnailDataUrl) {
        decodeDataUrlBitmap(item.thumbnailDataUrl)
    }

    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(18.dp))
            .clickable(onClick = onInspect),
        shape = RoundedCornerShape(18.dp),
        color = MaterialTheme.colorScheme.surfaceVariant,
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(
                    modifier = Modifier
                        .size(64.dp)
                        .clip(RoundedCornerShape(12.dp))
                        .background(MaterialTheme.colorScheme.surfaceContainerHighest)
                        .clickable(onClick = onInspect),
                    contentAlignment = Alignment.Center,
                ) {
                    if (thumbBitmap != null) {
                        Image(
                            bitmap = thumbBitmap,
                            contentDescription = "Tap to inspect full-resolution submission",
                            contentScale = ContentScale.Crop,
                            modifier = Modifier.fillMaxSize(),
                        )
                    } else {
                        Text(
                            text = "View",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    // Subtle expand/zoom badge in corner
                    Box(
                        modifier = Modifier
                            .align(Alignment.BottomEnd)
                            .padding(3.dp)
                            .background(Color(0xBB09090B), CircleShape)
                            .padding(horizontal = 5.dp, vertical = 1.dp),
                    ) {
                        Text(
                            text = "⤢",
                            color = Color.White,
                            style = MaterialTheme.typography.labelSmall,
                        )
                    }
                }

                Column(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    Row(
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Surface(
                            shape = CircleShape,
                            color = labelColor.copy(alpha = 0.16f),
                        ) {
                            Text(
                                text = if (isAi) "AI" else "Real",
                                color = labelColor,
                                style = MaterialTheme.typography.labelMedium,
                                fontWeight = FontWeight.Bold,
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                            )
                        }
                        Surface(
                            shape = CircleShape,
                            color = MaterialTheme.colorScheme.surfaceContainerHighest,
                        ) {
                            Text(
                                text = if (item.unlearned) "Unlearned ✓" else item.status,
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                            )
                        }
                    }

                    Text(
                        text = item.contributorEmail.ifBlank { item.ownerId.take(12) },
                        style = MaterialTheme.typography.bodySmall,
                        fontWeight = FontWeight.Medium,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    Text(
                        text = "${item.mediaType} · ${item.platformTag.ifBlank { item.sourceMode }} · Tap to zoom",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            val isAlreadyApproved = item.status == "approved" || item.status == "auto_approved"
            val approveLabel = when (item.status) {
                "auto_approved" -> "Auto-approved ✓"
                "approved" -> "Approved ✓"
                else -> "Approve"
            }
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Button(
                    modifier = Modifier.weight(1f),
                    shape = CircleShape,
                    enabled = !busy && !isAlreadyApproved,
                    onClick = onApprove,
                ) {
                    Text(approveLabel, maxLines = 1)
                }
                OutlinedButton(
                    modifier = Modifier.weight(1f),
                    shape = CircleShape,
                    enabled = !busy && item.status != "denied",
                    border = BorderStroke(
                        1.dp,
                        (if (darkTheme) ImaCheckPalette.VerdictAiDark else ImaCheckPalette.VerdictAiLight)
                            .copy(alpha = 0.65f),
                    ),
                    colors = ButtonDefaults.outlinedButtonColors(
                        contentColor = if (darkTheme) ImaCheckPalette.VerdictAiDark else ImaCheckPalette.VerdictAiLight,
                    ),
                    onClick = onDeny,
                ) {
                    Text(if (item.appliedToOnlineModel) "Deny & Unlearn" else "Deny")
                }
            }
        }
    }
}

@Composable
private fun ContributorUserCard(
    user: AdminContributorItem,
    busy: Boolean,
    onChangeRole: (String) -> Unit,
    onToggleBan: () -> Unit,
) {
    val darkTheme = isSystemInDarkTheme()
    val isAdmin = user.role.equals("admin", ignoreCase = true)
    val dangerColor = if (darkTheme) ImaCheckPalette.VerdictAiDark else ImaCheckPalette.VerdictAiLight

    val roleIndex = when (user.role.lowercase()) {
        "contributor" -> 1
        "core_trusted" -> 2
        else -> 0
    }

    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(18.dp),
        color = MaterialTheme.colorScheme.surfaceVariant,
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = user.email.ifBlank { user.displayName.ifBlank { user.uid.take(12) } },
                        style = MaterialTheme.typography.titleSmall,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    Text(
                        text = "Today: ${user.dailyCount} · Total: ${user.total} · Approved: ${user.approvedCount}",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }

                Surface(
                    shape = CircleShape,
                    color = if (user.banned) {
                        dangerColor.copy(alpha = 0.16f)
                    } else {
                        MaterialTheme.colorScheme.surfaceContainerHighest
                    },
                ) {
                    Text(
                        text = if (user.banned) "Banned" else AccountAdminClient.formatRoleLabel(user.role),
                        style = MaterialTheme.typography.labelSmall,
                        fontWeight = FontWeight.SemiBold,
                        color = if (user.banned) dangerColor else MaterialTheme.colorScheme.onSurface,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                    )
                }
            }

            if (!isAdmin) {
                AdminSegmentedToggle(
                    options = listOf("User", "Needs Review", "Auto-Approve"),
                    selectedIndex = roleIndex,
                    enabled = !busy,
                    onSelect = { idx ->
                        val nextRole = when (idx) {
                            1 -> "contributor"
                            2 -> "core_trusted"
                            else -> "user"
                        }
                        onChangeRole(nextRole)
                    },
                )

                OutlinedButton(
                    modifier = Modifier.fillMaxWidth(),
                    shape = CircleShape,
                    enabled = !busy,
                    border = BorderStroke(1.dp, dangerColor.copy(alpha = 0.6f)),
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = dangerColor),
                    onClick = onToggleBan,
                ) {
                    Text(if (user.banned) "Unban" else "Ban")
                }
            }
        }
    }
}

@Composable
private fun AdminSegmentedToggle(
    options: List<String>,
    selectedIndex: Int,
    onSelect: (Int) -> Unit,
    enabled: Boolean = true,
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
                    .clickable(enabled = enabled) { onSelect(idx) }
                    .padding(vertical = 10.dp, horizontal = 6.dp),
                contentAlignment = Alignment.Center,
            ) {
                Text(
                    text = label,
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
                    color = if (selected) activeInk else inactiveInk,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }
}

@Composable
private fun ConsolidationAutoScalingCard(
    status: ConsolidationStatus,
    isLandscape: Boolean,
    busy: Boolean,
    onUpdateConfig: (threshold: Int, autoTriggerEnabled: Boolean) -> Unit,
    onConsolidateNow: () -> Unit,
) {
    val darkTheme = isSystemInDarkTheme()
    var expanded by rememberSaveable { mutableStateOf(true) }
    val isRunning = status.activeJob?.state.equals("running", ignoreCase = true)
    val progress = (status.newApprovedSinceLastRun.toFloat() / status.threshold.coerceAtLeast(1).toFloat())
        .coerceIn(0f, 1f)
    val thresholds = listOf(100, 250, 500)
    val selectedThresholdIdx = thresholds.indexOf(status.threshold).takeIf { it >= 0 } ?: 1

    val planLabel = AccountAdminClient.formatConsolidationAction(status.nextPlan)
    val currentLabel = "${AccountAdminClient.formatBackboneName(status.currentArchitecture.teacherBackbone)} " +
        "(${"%.1f".format(status.currentArchitecture.teacherParamsM)}M)"

    val statusPillText = when {
        isRunning -> "Running…"
        status.activeJob?.state.equals("succeeded", ignoreCase = true) ||
            status.activeJob?.state.equals("done", ignoreCase = true) -> "Done ✓"
        !status.lastPromotedVersion.isNullOrBlank() -> "v${status.lastPromotedVersion.removePrefix("v")}"
        else -> "Ready"
    }
    val statusPillAccent = when {
        isRunning -> if (darkTheme) ImaCheckPalette.VerdictUncertainDark else ImaCheckPalette.VerdictUncertainLight
        else -> if (darkTheme) ImaCheckPalette.VerdictRealDark else ImaCheckPalette.VerdictRealLight
    }

    val leftSummary: @Composable () -> Unit = {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "${status.newApprovedSinceLastRun} / ${status.threshold} approved samples",
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.SemiBold,
                    color = MaterialTheme.colorScheme.onSurface,
                )
                Text(
                    text = "${(progress * 100).toInt()}%",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }

            LinearProgressIndicator(
                progress = { progress },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(6.dp)
                    .clip(CircleShape),
                color = if (isRunning) statusPillAccent else MaterialTheme.colorScheme.primary,
                trackColor = MaterialTheme.colorScheme.outline,
                strokeCap = StrokeCap.Round,
            )

            Row(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Surface(
                    shape = CircleShape,
                    color = MaterialTheme.colorScheme.surfaceContainerHighest,
                ) {
                    Text(
                        text = currentLabel,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                        maxLines = 1,
                    )
                }
                Text(
                    text = "→",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Surface(
                    shape = CircleShape,
                    color = ImaCheckPalette.SwitchActiveGreen.copy(alpha = if (darkTheme) 0.18f else 0.13f),
                ) {
                    Text(
                        text = planLabel,
                        style = MaterialTheme.typography.labelSmall,
                        fontWeight = FontWeight.SemiBold,
                        color = if (darkTheme) ImaCheckPalette.VerdictRealDark else ImaCheckPalette.VerdictRealLight,
                        modifier = Modifier.padding(horizontal = 9.dp, vertical = 3.dp),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }

            if (status.nextPlan.reason.isNotBlank()) {
                Text(
                    text = status.nextPlan.reason,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
    }

    val rightControls: @Composable () -> Unit = {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "Auto-train",
                        style = MaterialTheme.typography.bodyMedium,
                        fontWeight = FontWeight.Medium,
                    )
                    Text(
                        text = "Cooldown ${status.cooldownHours}h",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Switch(
                    checked = status.autoTriggerEnabled,
                    enabled = !busy,
                    colors = imaCheckSwitchColors(),
                    onCheckedChange = { enabled ->
                        onUpdateConfig(status.threshold, enabled)
                    },
                )
            }

            AdminSegmentedToggle(
                options = listOf("100", "250", "500"),
                selectedIndex = selectedThresholdIdx,
                enabled = !busy,
                onSelect = { idx ->
                    val nextThreshold = thresholds[idx]
                    if (nextThreshold != status.threshold) {
                        onUpdateConfig(nextThreshold, status.autoTriggerEnabled)
                    }
                },
            )

            Button(
                modifier = Modifier.fillMaxWidth(),
                shape = CircleShape,
                enabled = !busy && !isRunning,
                onClick = onConsolidateNow,
            ) {
                Text(
                    text = when {
                        isRunning -> "Consolidating…"
                        busy -> "Updating…"
                        else -> "Consolidate Now"
                    },
                    fontWeight = FontWeight.SemiBold,
                )
            }
        }
    }

    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(18.dp),
        color = MaterialTheme.colorScheme.surfaceVariant,
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable { expanded = !expanded },
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "Model Consolidation & Auto-Scaling",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier.weight(1f),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Surface(
                        shape = CircleShape,
                        color = statusPillAccent.copy(alpha = 0.16f),
                    ) {
                        Text(
                            text = statusPillText,
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.SemiBold,
                            color = statusPillAccent,
                            modifier = Modifier.padding(horizontal = 9.dp, vertical = 3.dp),
                        )
                    }
                    Text(
                        text = if (expanded) "▴" else "▾",
                        style = MaterialTheme.typography.titleSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            AnimatedVisibility(visible = expanded) {
                if (isLandscape) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(16.dp),
                        verticalAlignment = Alignment.Top,
                    ) {
                        Box(modifier = Modifier.weight(1f)) { leftSummary() }
                        Box(modifier = Modifier.weight(1f)) { rightControls() }
                    }
                } else {
                    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        leftSummary()
                        rightControls()
                    }
                }
            }
        }
    }
}

private fun decodeDataUrlBitmap(dataUrl: String?): ImageBitmap? {
    if (dataUrl.isNullOrBlank()) return null
    return runCatching {
        val commaIdx = dataUrl.indexOf(',')
        val b64 = if (commaIdx >= 0) dataUrl.substring(commaIdx + 1) else dataUrl
        val bytes = Base64.decode(b64, Base64.DEFAULT)
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size)?.asImageBitmap()
    }.getOrNull()
}
