package io.imacheck.android.ui

import android.graphics.BitmapFactory
import android.util.Base64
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
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import io.imacheck.android.ImaCheckApp
import io.imacheck.android.model.AppPreferences
import io.imacheck.android.network.AccountAdminClient
import io.imacheck.android.network.AdminContributorItem
import io.imacheck.android.network.AdminOverviewData
import io.imacheck.android.network.AdminSubmissionItem
import io.imacheck.android.ui.theme.ImaCheckPalette
import kotlinx.coroutines.launch

@Composable
fun AdminScreen(
    app: ImaCheckApp,
    prefs: AppPreferences,
) {
    val scope = rememberCoroutineScope()
    val darkTheme = isSystemInDarkTheme()
    val token = prefs.deviceToken

    var overview by remember { mutableStateOf<AdminOverviewData?>(null) }
    var loading by remember { mutableStateOf(false) }
    var errorMsg by remember { mutableStateOf<String?>(null) }
    var actionNotice by remember { mutableStateOf<String?>(null) }
    var selectedTab by remember { mutableIntStateOf(0) } // 0 = Queue, 1 = Users
    var busyItemId by remember { mutableStateOf<String?>(null) }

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
            loading = false
        }
    }

    LaunchedEffect(token, prefs.deepCheckServerUrl) {
        if (!token.isNullOrBlank()) {
            loadOverview()
        }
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
            // 2x2 KPI Strip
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

            // Sub-tabs: Queue | Users
            AdminSegmentedToggle(
                options = listOf("Queue (${data.submissions.size})", "Users (${data.contributors.size})"),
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
                } else {
                    data.submissions.forEach { item ->
                        SubmissionQueueCard(
                            item = item,
                            busy = busyItemId == item.id,
                            onApprove = {
                                if (token.isNullOrBlank()) return@SubmissionQueueCard
                                scope.launch {
                                    busyItemId = item.id
                                    app.accountAdminClient.reviewSubmission(
                                        serverUrl = prefs.deepCheckServerUrl,
                                        token = token,
                                        submissionId = item.id,
                                        decision = "approve",
                                    ).fold(
                                        onSuccess = { receipt ->
                                            overview = overview?.let { cur ->
                                                val updatedList = cur.submissions.map { s ->
                                                    if (s.id == item.id) {
                                                        s.copy(
                                                            status = receipt.newStatus,
                                                            appliedToOnlineModel = true,
                                                            unlearned = false,
                                                        )
                                                    } else s
                                                }
                                                cur.copy(
                                                    onlineHeadSamples = receipt.onlineHeadSamples ?: cur.onlineHeadSamples,
                                                    pendingCount = updatedList.count { it.status == "pending" },
                                                    submissions = updatedList,
                                                )
                                            }
                                            actionNotice = "Approved ${item.id.take(10)} · Applied to model"
                                        },
                                        onFailure = { err ->
                                            errorMsg = err.message ?: "Approve failed."
                                        },
                                    )
                                    busyItemId = null
                                }
                            },
                            onDeny = {
                                if (token.isNullOrBlank()) return@SubmissionQueueCard
                                scope.launch {
                                    busyItemId = item.id
                                    app.accountAdminClient.reviewSubmission(
                                        serverUrl = prefs.deepCheckServerUrl,
                                        token = token,
                                        submissionId = item.id,
                                        decision = "deny",
                                    ).fold(
                                        onSuccess = { receipt ->
                                            overview = overview?.let { cur ->
                                                val updatedList = cur.submissions.map { s ->
                                                    if (s.id == item.id) {
                                                        s.copy(
                                                            status = receipt.newStatus,
                                                            appliedToOnlineModel = false,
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
                                            actionNotice = if (receipt.unlearned) {
                                                "Denied & Unlearned ✓"
                                            } else {
                                                "Denied ${item.id.take(10)}"
                                            }
                                        },
                                        onFailure = { err ->
                                            errorMsg = err.message ?: "Deny failed."
                                        },
                                    )
                                    busyItemId = null
                                }
                            },
                        )
                    }
                }
            } else {
                if (data.contributors.isEmpty()) {
                    Text(
                        text = "No contributors yet.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(vertical = 12.dp),
                    )
                } else {
                    data.contributors.forEach { user ->
                        ContributorUserCard(
                            user = user,
                            busy = busyItemId == user.uid,
                            onPromoteCore = {
                                if (token.isNullOrBlank()) return@ContributorUserCard
                                scope.launch {
                                    busyItemId = user.uid
                                    app.accountAdminClient.updateUserModeration(
                                        serverUrl = prefs.deepCheckServerUrl,
                                        token = token,
                                        uid = user.uid,
                                        role = "core_trusted",
                                    ).fold(
                                        onSuccess = { updated ->
                                            overview = overview?.let { cur ->
                                                cur.copy(
                                                    contributors = cur.contributors.map { c ->
                                                        if (c.uid == user.uid) c.copy(role = updated.role) else c
                                                    },
                                                )
                                            }
                                            actionNotice = "Promoted ${user.email.ifBlank { user.uid }} to Core Trusted"
                                        },
                                        onFailure = { err ->
                                            errorMsg = err.message ?: "Promotion failed."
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
                }
            }
        }

        Spacer(Modifier.height(12.dp))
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
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                if (thumbBitmap != null) {
                    Image(
                        bitmap = thumbBitmap,
                        contentDescription = "Submission thumbnail",
                        contentScale = ContentScale.Crop,
                        modifier = Modifier
                            .size(56.dp)
                            .clip(RoundedCornerShape(12.dp)),
                    )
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
                        text = "${item.mediaType} · ${item.platformTag.ifBlank { item.sourceMode }}",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Button(
                    modifier = Modifier.weight(1f),
                    shape = CircleShape,
                    enabled = !busy && item.status != "approved",
                    onClick = onApprove,
                ) {
                    Text("Approve")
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
    onPromoteCore: () -> Unit,
    onToggleBan: () -> Unit,
) {
    val darkTheme = isSystemInDarkTheme()
    val isAdmin = user.role.equals("admin", ignoreCase = true)
    val isCore = user.role.equals("core_trusted", ignoreCase = true)
    val dangerColor = if (darkTheme) ImaCheckPalette.VerdictAiDark else ImaCheckPalette.VerdictAiLight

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
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    if (!isCore) {
                        FilledTonalButton(
                            modifier = Modifier.weight(1f),
                            shape = CircleShape,
                            enabled = !busy,
                            onClick = onPromoteCore,
                        ) {
                            Text("Promote Core")
                        }
                    }
                    OutlinedButton(
                        modifier = Modifier.weight(1f),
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
}

@Composable
private fun AdminSegmentedToggle(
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

private fun decodeDataUrlBitmap(dataUrl: String?): ImageBitmap? {
    if (dataUrl.isNullOrBlank()) return null
    return runCatching {
        val commaIdx = dataUrl.indexOf(',')
        val b64 = if (commaIdx >= 0) dataUrl.substring(commaIdx + 1) else dataUrl
        val bytes = Base64.decode(b64, Base64.DEFAULT)
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size)?.asImageBitmap()
    }.getOrNull()
}
