package com.pixeldrive.agent

import android.Manifest
import android.app.AlertDialog
import android.app.StatusBarManager
import android.content.ComponentName
import android.content.ContentResolver
import android.content.Intent
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.drawable.Icon
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.Settings
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.WindowInsets
import android.view.animation.DecelerateInterpolator
import android.widget.FrameLayout
import android.widget.PopupMenu
import android.widget.ScrollView
import android.widget.Toast
import android.window.OnBackInvokedCallback
import android.window.OnBackInvokedDispatcher
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import com.pixeldrive.agent.art.HomeView
import com.pixeldrive.agent.art.SetupView
import com.pixeldrive.agent.art.WelcomeView
import com.pixeldrive.agent.system.PixelDriveForeground
import com.pixeldrive.agent.system.PixelDriveWindows
import kotlinx.coroutines.flow.MutableStateFlow

class MainActivity : ComponentActivity() {
    private enum class Page { WELCOME, ACCESS, HOME }
    private val setup by lazy { getSharedPreferences("setup", MODE_PRIVATE) }
    private val live get() = PixelDriveForeground.active != null
    private val connected get() = PixelDriveWindows.instance != null
    private val controls by lazy { ComponentName(this, PixelDriveWindows::class.java) }
    private val controlsEnabled get() = connected || isServiceEnabled(contentResolver, controls)
    private val controlsWait = ControlsWait()
    private val main = Handler(Looper.getMainLooper())
    private val reconnectTimeout = Runnable { refresh() }
    private val back = OnBackInvokedCallback { goBack() }
    private val requestVoicePermissionsLauncher =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { results ->
            val names = results.keys.toTypedArray()
            val grants = IntArray(names.size) { i ->
                if (results[names[i]] == true) PackageManager.PERMISSION_GRANTED
                else PackageManager.PERMISSION_DENIED
            }
            val result = VoicePermissionPolicy.permissionResult(
                requestCodeMatches = true,
                pendingStart = pendingStart,
                recordsAudioGranted = checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED,
                names = names,
                grants = grants,
            )
            if (!result.handle) return@registerForActivityResult
            if (result.startSession) {
                startSession()
            } else {
                pendingStart = false
                message = "Allow microphone access to start a voice session."
                refresh()
            }
        }
    private lateinit var container: ScrollView
    private lateinit var pages: FrameLayout
    private val current get() = pages.getChildAt(pages.childCount - 1)
    private lateinit var page: Page
    private var unwrapped = false
    private enum class AccessStep { INTRO, GUIDE, RETRY }
    private var accessStep = AccessStep.INTRO
    private var widgetStart = false
    private var offerWidget = false
    private var pendingStart = false
    private var popup: PopupMenu? = null
    private var dialog: AlertDialog? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        container = ScrollView(this).apply {
            isFillViewport = true
            isVerticalScrollBarEnabled = false
            setOnApplyWindowInsetsListener { v, insets ->
                val safe = insets.getInsets(WindowInsets.Type.systemBars() or
                    WindowInsets.Type.displayCutout() or WindowInsets.Type.ime())
                val pad = ((windowManager.currentWindowMetrics.bounds.width() - safe.left - safe.right - dp(520)) / 2).coerceAtLeast(0)
                v.setPadding(safe.left + pad, safe.top, safe.right + pad, safe.bottom)
                insets
            }
        }
        pages = FrameLayout(this)
        container.addView(pages, MATCH_PARENT, MATCH_PARENT)
        setContentView(container)
        unwrapped = savedInstanceState?.getBoolean("unwrapped") == true
        accessStep = savedInstanceState?.getString("accessStep")?.let(AccessStep::valueOf) ?: AccessStep.INTRO
        pendingStart = savedInstanceState?.getBoolean("pendingStart") == true
        controlsWait.deadline = savedInstanceState?.getLong("controlsDeadline") ?: 0L
        widgetStart = savedInstanceState?.getBoolean("widgetStart") ?: isWidgetStart(intent)
        val saved = savedInstanceState?.getString("page")?.let(Page::valueOf)
        show(when {
            live -> Page.HOME
            saved != null -> saved
            !setup.getBoolean("welcomed", false) -> Page.WELCOME
            !setup.getBoolean("finished", false) -> Page.ACCESS
            else -> Page.HOME
        })
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString("page", page.name)
        outState.putBoolean("unwrapped", (current as? WelcomeView)?.unwrapped ?: unwrapped)
        outState.putString("accessStep", accessStep.name)
        outState.putBoolean("widgetStart", widgetStart)
        outState.putBoolean("pendingStart", pendingStart)
        outState.putLong("controlsDeadline", controlsWait.deadline)
    }

    private fun show(next: Page, rebuild: Boolean = false) {
        if (::page.isInitialized && page == next && !rebuild) return
        offerWidget = false
        page = next
        val intro = (current as? WelcomeView)?.takeIf {
            next != Page.WELCOME && it.width > 0 && android.animation.ValueAnimator.areAnimatorsEnabled()
        }
        if (intro == null) pages.removeAllViews()
        val screen = when (next) {
            Page.WELCOME -> WelcomeView(this, unwrapped) {
                unwrapped = true
                setup.edit().putBoolean("welcomed", true).apply()
                show(if (setup.getBoolean("finished", false)) Page.HOME else Page.ACCESS)
            }
            Page.ACCESS -> SetupView(this, true, ::goBack, ::enableAccess, ::skip)
            Page.HOME -> HomeView(this, {
                if (live) PixelDriveForeground.active?.end("Stopped") else startVoice()
            }, ::options)
        }
        pages.addView(screen, MATCH_PARENT, MATCH_PARENT)
        if (intro != null) {
            intro.importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS
            screen.setBackgroundColor(Color.BLACK)
            screen.translationX = intro.width.toFloat()
            screen.animate().translationX(0f).setDuration(300).setInterpolator(DecelerateInterpolator())
                .withEndAction { pages.removeView(intro) }.start()
        }
        container.scrollTo(0, 0)
        onBackInvokedDispatcher.unregisterOnBackInvokedCallback(back)
        if (next == Page.ACCESS)
            onBackInvokedDispatcher.registerOnBackInvokedCallback(OnBackInvokedDispatcher.PRIORITY_DEFAULT, back)
        refresh()
    }

    private fun goBack() {
        when (page) {
            Page.ACCESS -> {
                if (accessStep != AccessStep.INTRO && controlsEnabled) return finishSetup()
                when (accessStep) {
                    AccessStep.RETRY -> showAccessGuide()
                    AccessStep.GUIDE -> {
                        accessStep = AccessStep.INTRO
                        show(Page.ACCESS, rebuild = true)
                    }
                    AccessStep.INTRO -> if (pendingStart) skip() else show(Page.WELCOME)
                }
            }
            else -> Unit
        }
    }

    private fun refresh() {
        if (page == Page.ACCESS && (accessStep != AccessStep.INTRO || pendingStart) && controlsEnabled) return finishSetup()
        when (val view = current) {
            is SetupView -> {
                val title = "I can use any app you ask me to"
                val controlsName = getString(R.string.controls_name)
                if (controlsEnabled) view.show(title, "You can turn off $controlsName in Accessibility at any time.", "Continue")
                else if (accessStep != AccessStep.INTRO)
                    view.showAccessHelp(accessStep == AccessStep.RETRY, ::openAppInfo, ::showAccessGuide)
                else view.show(title, getString(R.string.enable_controls, controlsName),
                    "Enable app access", canSkip = true)
            }
            is HomeView -> {
                if (controlsWait.deadline != 0L && visible.value === this) {
                    main.removeCallbacks(reconnectTimeout)
                    when (controlsWait.advance(SystemClock.uptimeMillis(), connected, controlsEnabled)) {
                        ControlsWait.Result.ENABLE -> return show(Page.ACCESS)
                        ControlsWait.Result.WAIT -> main.postAtTime(reconnectTimeout, controlsWait.deadline)
                        ControlsWait.Result.READY -> requestVoicePermissions()
                        ControlsWait.Result.TIMEOUT -> {
                            pendingStart = false
                            message = getString(R.string.controls_timeout)
                        }
                        ControlsWait.Result.IDLE -> Unit
                    }
                }
                if (!widgetStart && !live && !pendingStart && message.isEmpty() && visible.value === this) {
                    offerWidget = offerWidget || StartWidget.takeOffer(this, setup)
                }
                val status = if (controlsWait.deadline != 0L) getString(R.string.controls_wait) else message
                view.show(live, pendingStart, status, if (offerWidget) ::addWidget else null)
            }
        }
    }

    private fun showAccessGuide() {
        accessStep = AccessStep.GUIDE
        refresh()
    }

    private fun openAppInfo() {
        try {
            startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", packageName, null)))
            accessStep = AccessStep.RETRY
        } catch (_: android.content.ActivityNotFoundException) {
            Toast.makeText(this, "Touch and hold PixelDrive, then tap App info.", Toast.LENGTH_LONG).show()
        }
    }

    private fun enableAccess() {
        if (controlsEnabled) return finishSetup()
        try {
            startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)
                .putExtra(":settings:fragment_args_key", controls.flattenToString()))
            accessStep = AccessStep.GUIDE
            Toast.makeText(this, getString(R.string.controls_hint, getString(R.string.controls_name)), Toast.LENGTH_LONG).show()
        } catch (_: android.content.ActivityNotFoundException) {
            Toast.makeText(this, "Open Accessibility in Android Settings.", Toast.LENGTH_LONG).show()
        }
    }

    private fun skip() {
        pendingStart = false
        finishSetup()
    }

    private fun finishSetup() {
        accessStep = AccessStep.INTRO
        setup.edit().putBoolean("finished", true).apply()
        val resumeStart = pendingStart
        pendingStart = false
        show(Page.HOME)
        if (resumeStart) startVoice()
    }

    private fun addWidget() {
        offerWidget = false
        refresh()
        if (!StartWidget.requestPin(this, setup)) {
            dialog = AlertDialog.Builder(this).setTitle(R.string.add_widget).setMessage(R.string.manual_widget)
                .setPositiveButton(android.R.string.ok, null).show()
        }
    }

    private fun addTile() {
        val manager = getSystemService(StatusBarManager::class.java)
        if (manager == null) {
            Toast.makeText(this, R.string.manual_tile, Toast.LENGTH_LONG).show()
            return
        }
        manager.requestAddTileService(
            ComponentName(this, StartTile::class.java),
            getString(R.string.app_name),
            Icon.createWithResource(this, R.drawable.notification_cursor),
            mainExecutor
        ) { result ->
            when (result) {
                StatusBarManager.TILE_ADD_REQUEST_RESULT_TILE_ADDED,
                StatusBarManager.TILE_ADD_REQUEST_RESULT_TILE_NOT_ADDED -> Unit
                StatusBarManager.TILE_ADD_REQUEST_RESULT_TILE_ALREADY_ADDED ->
                    Toast.makeText(this, R.string.tile_already_added, Toast.LENGTH_SHORT).show()
                else -> Toast.makeText(this, R.string.manual_tile, Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun options(anchor: View) {
        if (live || pendingStart || popup != null) return
        val options = PopupMenu(this, anchor, Gravity.END, 0, R.style.InstantPopupMenu)
        options.menu.add(R.string.add_widget).setOnMenuItemClickListener {
            addWidget(); true
        }
        options.menu.add(R.string.add_tile).setOnMenuItemClickListener {
            addTile(); true
        }
        val auto = AgentSettings.autoConfirmSeconds(this) > 0
        options.menu.add("${getString(R.string.auto_confirm)}: ${if (auto) "On" else "Off"}")
            .setOnMenuItemClickListener {
                AgentSettings.setAutoConfirmSeconds(this, if (auto) 0 else 3)
                Toast.makeText(this, "Auto-confirm: ${if (auto) "Off (manual confirm)" else "On (3 s countdown)"}", Toast.LENGTH_SHORT).show()
                true
            }
        options.menu.add("Speech language: ${AgentSettings.sttLocaleLabel(this)} (tap to change)").setOnMenuItemClickListener {
            AgentSettings.cycleSttLocale(this)
            Toast.makeText(this, "Speech language: ${AgentSettings.sttLocaleLabel(this)}", Toast.LENGTH_SHORT).show()
            true
        }
        options.menu.add("Quiet auto-dismiss: ${AgentSettings.quietTimeoutSeconds(this)} s (tap to change)")
            .setOnMenuItemClickListener {
                val currentSeconds = AgentSettings.quietTimeoutSeconds(this)
                val next = listOf(10, 12, 15, 30).firstOrNull { it > currentSeconds } ?: 10
                AgentSettings.setQuietTimeoutSeconds(this, next)
                Toast.makeText(this, "Quiet auto-dismiss: $next s", Toast.LENGTH_SHORT).show()
                true
            }
        val handsFree = AgentSettings.handsFreeKwsEnabled(this)
        options.menu.add("Hands-free keywords: ${if (handsFree) "On" else "Off"} (TikTok/Reels/Shorts)")
            .setOnMenuItemClickListener {
                val next = !AgentSettings.handsFreeKwsEnabled(this)
                AgentSettings.setHandsFreeKwsEnabled(this, next)
                Toast.makeText(this, "Hands-free keywords: ${if (next) "On" else "Off"}", Toast.LENGTH_SHORT).show()
                true
            }
        if (applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0) {
            options.menu.add(R.string.replay_setup).setOnMenuItemClickListener {
                unwrapped = false
                show(Page.WELCOME)
                true
            }
        }
        options.menu.add(R.string.sign_out).setOnMenuItemClickListener {
            setup.edit().remove("finished").apply()
            message = ""
            show(Page.ACCESS)
            true
        }
        options.setOnDismissListener { popup = null }
        popup = options
        options.show()
    }

    private fun startVoice() {
        if (page != Page.HOME || live || pendingStart) return
        offerWidget = false
        message = ""
        pendingStart = true
        controlsWait.begin(SystemClock.uptimeMillis())
        refresh()
    }

    private fun requestVoicePermissions() {
        val plan = VoicePermissionPolicy.planStart(
            recordsAudioGranted = checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED,
            contactsGranted = checkSelfPermission(Manifest.permission.READ_CONTACTS) == PackageManager.PERMISSION_GRANTED,
            contactsPrompted = setup.getBoolean(CONTACTS_PROMPTED, false),
        )
        if (plan.persistContactsPrompted) {
            setup.edit().putBoolean(CONTACTS_PROMPTED, true).apply()
        }
        if (plan.permissionsToRequest.isNotEmpty()) {
            requestVoicePermissionsLauncher.launch(plan.permissionsToRequest.toTypedArray())
        } else startSession()
    }

    private fun startSession() {
        if (!pendingStart || live) return
        pendingStart = false
        if (!connected) {
            message = getString(R.string.controls_timeout)
            refresh()
            return
        }
        message = ""
        startForegroundService(Intent(this, PixelDriveForeground::class.java))
        refresh()
    }

    // Only the private widget alias may request Start. Recents and ordinary launches just open the UI.
    private fun isWidgetStart(source: Intent) = source.component?.className == "$packageName.WidgetStart" &&
        source.flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY == 0

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        widgetStart = isWidgetStart(intent)
    }

    override fun onResume() {
        super.onResume()
        visible.value = this
        refresh()
        if (widgetStart) {
            widgetStart = false
            if (page == Page.HOME && !live && !pendingStart) {
                dialog?.dismiss()
                startVoice()
            }
        }
    }

    override fun onPause() {
        main.removeCallbacks(reconnectTimeout)
        popup?.dismiss()
        offerWidget = false
        visible.compareAndSet(this, null)
        super.onPause()
    }

    override fun onDestroy() {
        dialog?.dismiss()
        super.onDestroy()
    }

    private fun dp(v: Int) = (v * resources.displayMetrics.density + .5f).toInt()

    companion object {
        internal fun isServiceEnabled(resolver: ContentResolver, service: ComponentName): Boolean {
            val enabled = Settings.Secure.getString(resolver, Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES)
            return enabled?.split(':')?.any { ComponentName.unflattenFromString(it) == service } == true
        }

        private const val CONTACTS_PROMPTED = "contactsPrompted"
        private val visible = MutableStateFlow<MainActivity?>(null)
        private var message = ""

        fun update(text: String? = null) {
            if (text != null) message = text
            visible.value?.refresh()
        }
    }
}

/** Voice-start permission transitions used directly by MainActivity. */
internal object VoicePermissionPolicy {
    data class StartPlan(
        val permissionsToRequest: List<String>,
        val persistContactsPrompted: Boolean,
        val startSession: Boolean,
    )

    data class PermissionResultPlan(
        val handle: Boolean,
        val startSession: Boolean,
    )

    fun planStart(
        recordsAudioGranted: Boolean,
        contactsGranted: Boolean,
        contactsPrompted: Boolean,
    ): StartPlan {
        val needed = buildList {
            if (!recordsAudioGranted) add(Manifest.permission.RECORD_AUDIO)
            if (!contactsGranted && !contactsPrompted) add(Manifest.permission.READ_CONTACTS)
        }
        val persist = !contactsPrompted && (contactsGranted || Manifest.permission.READ_CONTACTS in needed)
        return StartPlan(
            permissionsToRequest = needed,
            persistContactsPrompted = persist,
            startSession = needed.isEmpty(),
        )
    }

    fun permissionResult(
        requestCodeMatches: Boolean,
        pendingStart: Boolean,
        recordsAudioGranted: Boolean,
        names: Array<String>,
        grants: IntArray,
    ): PermissionResultPlan {
        if (!requestCodeMatches || !pendingStart) return PermissionResultPlan(handle = false, startSession = false)
        return PermissionResultPlan(
            handle = true,
            startSession = recordsAudioGrantedFromResult(recordsAudioGranted, names, grants),
        )
    }

    private fun recordsAudioGrantedFromResult(
        alreadyGranted: Boolean,
        names: Array<String>,
        grants: IntArray,
    ): Boolean {
        if (alreadyGranted) return true
        val micIndex = names.indexOf(Manifest.permission.RECORD_AUDIO)
        return micIndex >= 0 && grants.getOrNull(micIndex) == PackageManager.PERMISSION_GRANTED
    }
}
