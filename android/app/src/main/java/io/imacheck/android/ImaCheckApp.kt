package io.imacheck.android

import android.app.Application
import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.os.Build
import io.imacheck.android.ml.DeepCheckClient
import io.imacheck.android.ml.OnnxDetectorEngine
import io.imacheck.android.ml.VideoFrameScanner
import io.imacheck.android.model.AppPreferences
import io.imacheck.android.model.ModelTier
import io.imacheck.android.model.ScanMode
import io.imacheck.android.model.UpdateChannel
import io.imacheck.android.network.AccountAdminClient
import io.imacheck.android.provenance.LocalProvenanceReader
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

class ImaCheckApp : Application() {

    lateinit var detectorEngine: OnnxDetectorEngine
        private set
    lateinit var deepCheckClient: DeepCheckClient
        private set
    lateinit var accountAdminClient: AccountAdminClient
        private set
    lateinit var videoFrameScanner: VideoFrameScanner
        private set
    lateinit var provenanceReader: LocalProvenanceReader
        private set
    lateinit var prefsRepo: PreferencesRepository
        private set

    override fun onCreate() {
        super.onCreate()
        detectorEngine = OnnxDetectorEngine(this)
        deepCheckClient = DeepCheckClient()
        accountAdminClient = AccountAdminClient()
        videoFrameScanner = VideoFrameScanner(this, detectorEngine)
        provenanceReader = LocalProvenanceReader()
        prefsRepo = PreferencesRepository(this)
        ensureNotificationChannel()
    }

    private fun ensureNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                OVERLAY_CHANNEL_ID,
                getString(R.string.overlay_channel_name),
                NotificationManager.IMPORTANCE_LOW,
            ).apply {
                description = getString(R.string.overlay_channel_desc)
            }
            val nm = getSystemService(NotificationManager::class.java)
            nm?.createNotificationChannel(channel)
        }
    }

    companion object {
        const val OVERLAY_CHANNEL_ID = "imacheck_overlay_channel"
    }
}

class PreferencesRepository(context: Context) {
    private val sp = context.getSharedPreferences("imacheck_prefs", Context.MODE_PRIVATE)
    private val _state = MutableStateFlow(load())
    val state: StateFlow<AppPreferences> = _state.asStateFlow()

    private fun load(): AppPreferences {
        val mode = runCatching {
            ScanMode.valueOf(sp.getString("scanMode", ScanMode.LOCAL_FIRST.name)!!)
        }.getOrDefault(ScanMode.LOCAL_FIRST)
        val tier = runCatching {
            ModelTier.valueOf(sp.getString("modelTier", ModelTier.LITE.name)!!)
        }.getOrDefault(ModelTier.LITE)
        val defaultChannel = AppPreferences.defaultUpdateChannel()
        val channel = runCatching {
            UpdateChannel.valueOf(sp.getString("updateChannel", defaultChannel.name)!!)
        }.getOrDefault(defaultChannel)

        return AppPreferences(
            scanMode = mode,
            modelTier = tier,
            useHardwareAcceleration = sp.getBoolean("useHardwareAcceleration", true),
            skipHomescreenGatekeeper = sp.getBoolean("skipHomescreenGatekeeper", true),
            deepCheckServerUrl = sp.getString("deepCheckServerUrl", AppPreferences.DEFAULT_DEEP_CHECK_URL)
                ?: AppPreferences.DEFAULT_DEEP_CHECK_URL,
            deepCheckConsentGranted = sp.getBoolean("deepCheckConsentGranted", false),
            modelManifestUrl = sp.getString("modelManifestUrl", AppPreferences.DEFAULT_MODEL_MANIFEST_URL)
                ?: AppPreferences.DEFAULT_MODEL_MANIFEST_URL,
            installedModelVersion = sp.getString("installedModelVersion", AppPreferences.BUNDLED_MODEL_VERSION),
            lastModelCheckAtMs = sp.getLong("lastModelCheckAtMs", 0L),
            lastUpdatePromptAtMs = sp.getLong("lastUpdatePromptAtMs", 0L),
            dismissedUpdateVersion = sp.getString("dismissedUpdateVersion", null),
            disclosureAccepted = sp.getBoolean("disclosureAccepted", false),
            updateChannel = channel,
            deviceToken = sp.getString("deviceToken", null),
            accountEmail = sp.getString("accountEmail", null),
            accountRole = sp.getString("accountRole", null),
            allowedPackages = sp.getStringSet("allowedPackages", AppPreferences.DEFAULT_ALLOWED_PACKAGES)
                ?: AppPreferences.DEFAULT_ALLOWED_PACKAGES,
        )
    }

    fun update(transform: (AppPreferences) -> AppPreferences) {
        val next = transform(_state.value)
        _state.value = next
        sp.edit()
            .putString("scanMode", next.scanMode.name)
            .putString("modelTier", next.modelTier.name)
            .putBoolean("useHardwareAcceleration", next.useHardwareAcceleration)
            .putBoolean("skipHomescreenGatekeeper", next.skipHomescreenGatekeeper)
            .putString("deepCheckServerUrl", next.deepCheckServerUrl)
            .putBoolean("deepCheckConsentGranted", next.deepCheckConsentGranted)
            .putString("modelManifestUrl", next.modelManifestUrl)
            .putString("installedModelVersion", next.installedModelVersion)
            .putLong("lastModelCheckAtMs", next.lastModelCheckAtMs)
            .putLong("lastUpdatePromptAtMs", next.lastUpdatePromptAtMs)
            .putString("dismissedUpdateVersion", next.dismissedUpdateVersion)
            .putBoolean("disclosureAccepted", next.disclosureAccepted)
            .putString("updateChannel", next.updateChannel.name)
            .putString("deviceToken", next.deviceToken)
            .putString("accountEmail", next.accountEmail)
            .putString("accountRole", next.accountRole)
            .putStringSet("allowedPackages", next.allowedPackages)
            .apply()
    }
}
