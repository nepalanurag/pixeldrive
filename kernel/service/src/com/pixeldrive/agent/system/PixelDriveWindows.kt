package com.pixeldrive.agent.system

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.accessibilityservice.InputMethod
import android.app.KeyguardManager
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Path
import android.graphics.Rect
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.view.Display
import android.text.InputType
import android.view.KeyEvent
import android.view.View
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import android.view.accessibility.AccessibilityWindowInfo
import android.view.inputmethod.EditorInfo
import com.pixeldrive.agent.MainActivity
import com.pixeldrive.agent.QuickTapActivity
import com.pixeldrive.agent.StartWidget
import com.pixeldrive.agent.agent.AccessibilityLabels
import com.pixeldrive.agent.agent.AccessibilityMatchPolicy
import com.pixeldrive.agent.agent.ActTreeCachePolicy
import com.pixeldrive.agent.agent.AgentRuntime
import com.pixeldrive.agent.agent.ChromeFingerprint
import com.pixeldrive.agent.agent.ScreenGeometry
import com.pixeldrive.agent.agent.TriggerGuard
import com.pixeldrive.agent.agent.TriggerConditions
import com.pixeldrive.agent.agent.UiNode
import com.pixeldrive.agent.agent.UiSnapshot
import com.pixeldrive.agent.agent.CustomAccessibilityActionPolicy
import com.pixeldrive.agent.agent.FocusInputRanker
import com.pixeldrive.agent.agent.ListNavigation
import com.pixeldrive.agent.agent.TweetClickPolicy
import com.pixeldrive.agent.agent.NormalizedRect
import com.pixeldrive.agent.agent.NodeClickPolicy
import com.pixeldrive.agent.agent.NodeVisibilityPolicy
import com.pixeldrive.agent.agent.PickNode
import com.pixeldrive.agent.agent.ScreenTextExtractor
import com.pixeldrive.agent.agent.ScreenTextItem
import com.pixeldrive.agent.agent.OtpAndSecretMask
import com.pixeldrive.agent.agent.ScreenshotCapturePolicy
import com.pixeldrive.agent.agent.SecurityGuardrails
import com.pixeldrive.agent.agent.VolumeChordDetector
import com.pixeldrive.agent.agent.VolumeDownKillSwitch
import java.security.MessageDigest

class PixelDriveWindows : AccessibilityService() {
    companion object {
        var instance: PixelDriveWindows? = null
            private set

        private val WHITESPACE_REGEX = Regex("\\s+")
        private val DASH_REGEX = Regex("[\\u2010-\\u2015\\u2212]")
        private val COUNT_REGEX = Regex("^\\d+(?:[.,]\\d+)?[kKmM]?$")
        private val TIME_REGEX = Regex("^[·\\s]*\\d+\\s*[smhd]$", RegexOption.IGNORE_CASE)
        private val GENERIC_ACTIONS = setOf(
            "like", "unlike", "reply", "repost", "retweet", "share", "bookmark", "save", "more",
            "menu", "options", "follow", "following", "comment", "send", "open", "close",
            "post", "video", "unmute", "mute", "impressions", "views", "image", "photo", "quote",
            "ok", "okay", "cancel", "yes", "no", "dismiss", "accept", "allow", "continue", "got it",
        )
        private val SCROLL_CONTAINERS = arrayOf(
            "RecyclerView", "ListView", "ScrollView", "NestedScrollView", "ViewPager", "WebView", "GridView",
        )
        private const val FLAG_NODES = 1
        private const val FLAG_CHROME = 2
        private const val FLAG_TEXT = 4
        private const val FLAG_TITLE = 8

        private fun isScrollContainerClass(cls: String): Boolean {
            for (i in SCROLL_CONTAINERS.indices) {
                if (cls.contains(SCROLL_CONTAINERS[i])) return true
            }
            return false
        }

        private fun firstNonBlank(a: String?, b: String?, c: String? = null): String? = when {
            !a.isNullOrBlank() -> a.trim()
            !b.isNullOrBlank() -> b.trim()
            !c.isNullOrBlank() -> c.trim()
            else -> null
        }
    }

    /** Combined single-pass accessibility snapshot for one agent step. */
    data class StepSnapshot(
        val foregroundPackage: String?,
        val foregroundDenied: Boolean,
        val keyboardVisible: Boolean,
        val focusedElement: String?,
        val screenTitle: String?,
        val visibleText: String,
        val chromeHash: String,
        val nodes: List<PickNode>,
    )

    private class ContextScratch {
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        val seen = HashSet<String>()
        var bestLabels = ArrayList<String>()
        var levelLabels = ArrayList<String>()
        val rect = Rect()
        val parentRect = Rect()
    }

    private class ClickableDescResult(
        val hasEditable: Boolean,
        val checkable: AccessibilityNodeInfo?,
        val checkableRect: Rect?,
        val hasNamed: Boolean,
        val label: String,
    )

    private data class SnapshotHeader(
        val window: AccessibilityWindowInfo?,
        val root: AccessibilityNodeInfo?,
        val rootPackage: String?,
        val foregroundPackage: String?,
        val foregroundDenied: Boolean,
        val keyboardVisible: Boolean,
        val focusedField: AccessibilityNodeInfo?,
    )

    private val main = Handler(Looper.getMainLooper())
    private val volumeChord = VolumeChordDetector()
    private val capturePolicy = ScreenshotCapturePolicy()
    @Volatile private var screenshotExecutor: java.util.concurrent.ExecutorService? = null

    private fun ensureScreenshotExecutor(): java.util.concurrent.ExecutorService =
        screenshotExecutor ?: synchronized(this) {
            screenshotExecutor ?: java.util.concurrent.Executors.newSingleThreadExecutor { r ->
                Thread(r, "pixeldrive-screenshot").apply { isDaemon = true }
            }.also { screenshotExecutor = it }
        }

    /**
     * Android 16/17 A11y metadata reader: checks getLabeledByList(), getSupplementalDescription(),
     * tri-state getChecked(), and RANGE_TYPE_INDETERMINATE before falling back to vision OCR.
     */
    fun richMetadataHint(node: AccessibilityNodeInfo): String {
        val parts = mutableListOf<String>()
        if (Build.VERSION.SDK_INT >= 36) {
            runCatching {
                val method = node.javaClass.getMethod("getLabeledByList")
                @Suppress("UNCHECKED_CAST")
                val labels = method.invoke(node) as? List<AccessibilityNodeInfo>
                labels?.forEach { lbl ->
                    val t = lbl.text?.toString()?.trim().orEmpty()
                    if (t.isNotEmpty()) parts.add(t)
                }
            }
            runCatching {
                val method = node.javaClass.getMethod("getSupplementalDescription")
                val desc = method.invoke(node) as? CharSequence
                val t = desc?.toString()?.trim().orEmpty()
                if (t.isNotEmpty()) parts.add(t)
            }
        }
        val range = node.rangeInfo
        if (range != null && range.type == AccessibilityNodeInfo.RangeInfo.RANGE_TYPE_INDETERMINATE) {
            parts.add("loading")
        }
        return parts.distinct().joinToString(" ").take(120)
    }

    /**
     * Zero-copy HardwareBuffer screenshot helper enforcing 1,050 ms cooldown,
     * FLAG_SECURE 60 s package blacklist, and strict `finally { hwBuf.close() }`.
     * Refuses to capture while the anti-occlusion Target Highlight HUD is visible.
     */
    fun captureHardwareBuffer(
        onResult: (android.hardware.HardwareBuffer?) -> Unit,
        isHudHidden: () -> Boolean = { true },
    ) {
        if (!isHudHidden()) {
            onResult(null)
            return
        }
        val pkg = foregroundPackage()
        val now = android.os.SystemClock.elapsedRealtime()
        if (!capturePolicy.canCapture(pkg, now)) {
            onResult(null)
            return
        }
        takeScreenshot(
            Display.DEFAULT_DISPLAY,
            mainExecutor,
            object : TakeScreenshotCallback {
                override fun onSuccess(screenshot: ScreenshotResult) {
                    capturePolicy.recordSuccess(android.os.SystemClock.elapsedRealtime())
                    val hwBuf = screenshot.hardwareBuffer
                    try {
                        onResult(hwBuf)
                    } finally {
                        runCatching { hwBuf.close() }
                    }
                }

                override fun onFailure(errorCode: Int) {
                    capturePolicy.recordError(pkg, errorCode, android.os.SystemClock.elapsedRealtime())
                    onResult(null)
                }
            },
        )
    }

    override fun onServiceConnected() {
        instance = this
        // Restore overlay state if Android killed the previous process before the session could end.
        StartWidget.refresh(this)
        MainActivity.update()
    }

    override fun onUnbind(intent: Intent): Boolean {
        dismissEndAlert()
        binding = null
        instance = null
        AgentRuntime.active?.let { it.endSession("Controls disconnected") }
        PixelDriveForeground.active?.end()
        MainActivity.update()
        return super.onUnbind(intent)
    }

    override fun onDestroy() {
        synchronized(this) {
            screenshotExecutor?.shutdownNow()
            screenshotExecutor = null
        }
        super.onDestroy()
    }

    override fun onInterrupt() { PixelDriveForeground.active?.end() }

    override fun onAccessibilityEvent(event: AccessibilityEvent) {
        if (event.eventType == AccessibilityEvent.TYPE_TOUCH_INTERACTION_START) {
            // Human takeover: any user touch cancels decoding and pauses execution immediately.
            AgentRuntime.active?.onUserTouch()
        }
        AgentRuntime.active?.onAccessibilityEvent(event)
        val active = PixelDriveForeground.active ?: return
        if (event.eventType == AccessibilityEvent.TYPE_TOUCH_INTERACTION_START) active.interruptInput()
        active.observe()
    }

    override fun onKeyEvent(event: KeyEvent): Boolean {
        val runtime = AgentRuntime.active
        val busy = runtime?.isBusy() == true
        // When idle, return false immediately so media volume and shortcuts work natively.
        if (!busy) return false
        val decision = VolumeDownKillSwitch.evaluate(isBusy = true, keyCode = event.keyCode, action = event.action)
        if (decision.consume) {
            if (decision.triggerAbort) runtime.emergencyAbort()
            return true
        }
        return false
    }

    private fun startQuickTap() {
        val intent = Intent(this, QuickTapActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_NO_ANIMATION)
        runCatching { startActivity(intent) }
    }

    private fun canTriggerQuickTap(): Boolean {
        val km = getSystemService(KeyguardManager::class.java)!!
        val pm = getSystemService(PowerManager::class.java)!!
        // The proximity check uses QuickTapActivity's sensor callback; key guard and power here.
        return TriggerGuard.allowQuickTap(TriggerConditions(pm.isInteractive, km.isKeyguardLocked, false))
    }

    // The non-interactive pill outlives the foreground session.
    private var endAlert: View? = null

    internal fun dismissEndAlert() {
        val banner = endAlert ?: return
        endAlert = null
        if (banner.parent != null) getSystemService(WindowManager::class.java)?.removeViewImmediate(banner)
    }

    internal fun keepEndPill(pill: View, durationMs: Long) {
        dismissEndAlert()
        endAlert = pill
        pill.postDelayed({ if (endAlert === pill) dismissEndAlert() }, durationMs)
    }

    // Some editors offer an Android input connection without exposing a view tree.
    // A new input session retires old pictures, even for two fields in the same window.
    class Binding(val window: Int, val app: String) {
        fun matches(id: Int, pkg: String?, type: Int) =
            window == id && app.isNotBlank() && app == pkg &&
                type and InputType.TYPE_MASK_CLASS == InputType.TYPE_CLASS_TEXT && !PixelDriveEditor.sensitive(type)
    }
    private var binding: Binding? = null

    internal fun clearBinding() { binding = null }

    override fun onCreateInputMethod() = object : InputMethod(this) {
        override fun onStartInput(attribute: EditorInfo, restarting: Boolean) {
            super.onStartInput(attribute, restarting)
            val active = PixelDriveForeground.active ?: return
            val window = windows.firstOrNull { it.isFocused }
            binding = if (window != null && window.isActive && attribute.packageName != null)
                Binding(window.id, attribute.packageName) else null
            active.observe()
        }
        override fun onFinishInput() {
            super.onFinishInput()
            binding = null
            PixelDriveForeground.active?.observe()
        }
    }

    data class Target(val id: Int, val app: String, val keyboard: Int?, val editor: AccessibilityNodeInfo?,
                      val input: Binding? = null)

    /**
     * Our focusable overlay input pill can briefly hold window focus while the user types.
     * In that case resolve the active application window beneath it, never a system window.
     * If our own MainActivity is focused, keep it (and let callers reject our own package).
     */
    private fun focusedWindowForAgent(all: List<AccessibilityWindowInfo> = windows): AccessibilityWindowInfo? {
        val focused = all.firstOrNull { it.isFocused } ?: return null
        if (focused.type == AccessibilityWindowInfo.TYPE_APPLICATION) return focused
        // While our overlay or the IME is focused, the underlying app is no longer `isActive`,
        // so pick the topmost application window that belongs to another package.
        return all.filter { w ->
            w.id != focused.id && w.type == AccessibilityWindowInfo.TYPE_APPLICATION &&
                w.root?.packageName?.toString()?.let { it != packageName } == true
        }.maxByOrNull { it.layer } ?: focused
    }

    private fun resolveSnapshotHeader(): SnapshotHeader {
        if (instance !== this) {
            return SnapshotHeader(null, null, null, null, false, false, null)
        }
        val km = getSystemService(KeyguardManager::class.java)
        val pm = getSystemService(PowerManager::class.java)
        if (km == null || pm == null || km.isKeyguardLocked || !pm.isInteractive) {
            return SnapshotHeader(null, null, null, null, false, false, null)
        }
        val all = windows
        val kbVisible = all.any { it.type == AccessibilityWindowInfo.TYPE_INPUT_METHOD }
        val focused = focusedWindowForAgent(all)
            ?: return SnapshotHeader(null, null, null, null, false, kbVisible, null)
        val rawRoot = focused.root
        val rawPkg = rawRoot?.packageName?.toString()
        val denied = rawPkg != null && SecurityGuardrails.isDeniedPackage(rawPkg)
        if (focused.displayId != 0) {
            return SnapshotHeader(focused, null, null, null, denied, kbVisible, null)
        }
        if (binding?.window != focused.id) binding = null
        // A system window must identify itself through its tree, never a stale editor binding.
        val input = if (rawRoot == null && focused.type == AccessibilityWindowInfo.TYPE_APPLICATION) {
            val bound = binding
            val ime = inputMethod
            val info = ime?.currentInputEditorInfo
            if (bound != null && ime != null && info != null &&
                focused.isActive && ime.currentInputStarted && ime.currentInputConnection != null &&
                bound.matches(focused.id, info.packageName, info.inputType)
            ) bound else null
        } else null
        val pkg = rawPkg ?: input?.app
        val allowedPkg = pkg != null && pkg != packageName && !denied && navigationAllowed(focused.type, pkg, rawRoot)
        if (!allowedPkg) {
            return SnapshotHeader(focused, null, null, null, denied, kbVisible, null)
        }
        val field = rawRoot?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
        val fieldSensitive = field != null && (field.isPassword || PixelDriveEditor.sensitive(field.inputType))
        val fgPkg = if (fieldSensitive) null else pkg
        val safeRoot = if (rawRoot != null) rawRoot else null
        val safeRootPkg = if (rawRoot != null) pkg else null
        return SnapshotHeader(
            window = focused,
            root = safeRoot,
            rootPackage = safeRootPkg,
            foregroundPackage = fgPkg,
            foregroundDenied = denied,
            keyboardVisible = kbVisible,
            focusedField = if (fieldSensitive) null else field,
        )
    }

    private fun formatFocusedLabel(focused: AccessibilityNodeInfo?): String? {
        if (focused == null) return null
        if (focused.isPassword || PixelDriveEditor.sensitive(focused.inputType)) return null
        val explicit = firstNonBlank(
            focused.text?.toString(),
            focused.contentDescription?.toString(),
            focused.hintText?.toString(),
        )
        val label = explicit
            ?: AccessibilityLabels.humanizeViewId(focused.viewIdResourceName)
            ?: focused.className?.toString()?.substringAfterLast('.')?.takeIf { it.isNotBlank() && it != "View" }
        return label?.replace(WHITESPACE_REGEX, " ")?.trim()?.take(80)?.takeIf { it.isNotEmpty() }
    }

    fun target(): Target? {
        if (instance !== this || getSystemService(KeyguardManager::class.java)!!.isKeyguardLocked ||
            !getSystemService(PowerManager::class.java)!!.isInteractive) return null
        val all = windows
        val focused = focusedWindowForAgent(all) ?: return null
        if (focused.displayId != 0) return null
        if (binding?.window != focused.id) binding = null
        val root = focused.root
        // A system window must identify itself through its tree, never a stale editor binding.
        if (focused.type != AccessibilityWindowInfo.TYPE_APPLICATION && root == null) return null
        val input = if (root == null) {
            val bound = binding ?: return null
            val ime = inputMethod ?: return null
            val info = ime.currentInputEditorInfo ?: return null
            if (!focused.isActive || !ime.currentInputStarted || ime.currentInputConnection == null ||
                !bound.matches(focused.id, info.packageName, info.inputType)) return null
            bound
        } else null
        val pkg = root?.packageName?.toString() ?: input?.app ?: return null
        if (pkg == packageName || !navigationAllowed(focused.type, pkg, root)) return null
        if (SecurityGuardrails.isDeniedPackage(pkg)) return null
        val field = root?.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)
        if (field != null && (field.isPassword || PixelDriveEditor.sensitive(field.inputType))) return null
        return Target(focused.id, pkg, all.firstOrNull { it.type == AccessibilityWindowInfo.TYPE_INPUT_METHOD }?.id,
            field?.takeIf { it.isEditable }, input)
    }

    fun foregroundPackage(): String? = runCatching { target()?.app }.getOrNull()

    /** True when an IME window is currently visible. */
    fun keyboardVisible(): Boolean = runCatching {
        windows.any { it.type == AccessibilityWindowInfo.TYPE_INPUT_METHOD }
    }.getOrDefault(false)

    /** Label of the focused input element, without exposing password text. */
    fun focusedElementLabel(): String? = runCatching {
        val (_, root, _) = focusedRootInfo() ?: return@runCatching null
        formatFocusedLabel(root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT))
    }.getOrNull()

    /**
     * Best-effort visible page/screen title (for example "Wireless debugging" or
     * "Display & touch") so the NPU agent knows which sub-page it is currently on
     * even when the header is a non-clickable TextView dropped by interactiveNodes().
     */
    fun screenTitle(): String? = runCatching {
        val (window, root, _) = focusedRootInfo() ?: return@runCatching null
        val geometry = currentGeometry()
        val topCutoff = geometry.top + (geometry.height * 0.36f).toInt()
        var bestHeading: String? = null
        var bestHeadingY = Int.MAX_VALUE
        var bestToolbar: String? = null
        var bestToolbarY = Int.MAX_VALUE
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var visited = 0
        while (queue.isNotEmpty() && visited < 120) {
            val node = queue.removeFirst()
            visited++
            val rect = rectOf(node)
            val cls = node.className?.toString().orEmpty()
            val text = if (node.isPassword || PixelDriveEditor.sensitive(node.inputType)) null
            else node.text?.toString()?.replace(WHITESPACE_REGEX, " ")?.trim()
            if (!text.isNullOrEmpty() && text.length in 2..60 && !node.isEditable &&
                !isSwitchWidget(node) && !rect.isEmpty && rect.top >= geometry.top && rect.top <= topCutoff &&
                text.any { it.isLetter() }
            ) {
                val id = node.viewIdResourceName.orEmpty().lowercase()
                val isToolbarTitle = id.contains("title") || id.contains("header") || id.contains("toolbar")
                val isHeading = node.isHeading || (cls.endsWith("TextView") && !node.isClickable && isToolbarTitle)
                if (isHeading && rect.top < bestHeadingY) {
                    bestHeading = text
                    bestHeadingY = rect.top
                } else if (isToolbarTitle && rect.top < bestToolbarY) {
                    bestToolbar = text
                    bestToolbarY = rect.top
                }
            }
            for (i in 0 until minOf(node.childCount, 24)) node.getChild(i)?.let { queue.add(it) }
        }
        bestHeading ?: bestToolbar ?: window.title?.toString()?.replace(WHITESPACE_REGEX, " ")?.trim()
            ?.takeIf { it.length in 2..60 && it.any(Char::isLetter) }
    }.getOrNull()

    /**
     * Deterministic 64-bit FNV-1a stable-chrome fingerprint over static top/bottom chrome nodes,
     * excluding scrollable containers and transient system windows (IME, accessibility overlays).
     */
    fun computeChromeHash(): String = runCatching {
        val (window, root, pkg) = focusedRootInfo() ?: return@runCatching ""
        if (window.type == AccessibilityWindowInfo.TYPE_INPUT_METHOD ||
            window.type == AccessibilityWindowInfo.TYPE_ACCESSIBILITY_OVERLAY
        ) {
            return@runCatching ""
        }
        val geometry = currentGeometry()
        val chromeNodes = mutableListOf<ChromeFingerprint.ChromeNode>()
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var visited = 0
        while (queue.isNotEmpty() && visited < 260 && chromeNodes.size < 120) {
            val node = queue.removeFirst()
            visited++
            val cls = node.className?.toString().orEmpty()
            val scrollable = node.isScrollable
            if (ChromeFingerprint.isExcludedScrollable(cls, "", scrollable)) continue
            val r = rectOf(node)
            val nr = normalizeRect(r, geometry)
            val onScreen = !r.isEmpty && r.right > geometry.left && r.left < geometry.right &&
                r.bottom > geometry.top && r.top < geometry.bottom
            if (onScreen && node.isVisibleToUser && (nr.top <= 180 || nr.bottom >= 850)) {
                val label = listOfNotNull(node.contentDescription?.toString(), node.text?.toString())
                    .firstOrNull { it.isNotBlank() }.orEmpty()
                if (label.isNotBlank() || !node.viewIdResourceName.isNullOrBlank()) {
                    val role = cls.substringAfterLast('.')
                    chromeNodes.add(
                        ChromeFingerprint.ChromeNode(
                            role = role,
                            viewId = node.viewIdResourceName,
                            label = label,
                            bounds = nr,
                            isScrollable = scrollable,
                            isSelected = node.isSelected,
                            className = cls,
                            isTransientWindow = false,
                        )
                    )
                }
            }
            for (i in 0 until minOf(node.childCount, 30)) node.getChild(i)?.let { queue.add(it) }
        }
        ChromeFingerprint.hash(pkg, chromeNodes)
    }.getOrDefault("")

    /** Resolves an ActTree cached target within <= 48 dp center drift, requiring parent viewId match if ambiguous. */
    fun findActTreeTarget(cached: ActTreeCachePolicy.CachedTarget): Pair<AccessibilityNodeInfo, Rect>? = runCatching {
        val (_, root, _) = focusedRootInfo() ?: return@runCatching null
        val density = resources.displayMetrics.density
        val candidates = mutableListOf<ActTreeCachePolicy.TargetCandidate>()
        val byId = mutableMapOf<Int, Pair<AccessibilityNodeInfo, Rect>>()
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var visited = 0
        while (queue.isNotEmpty() && visited < 400 && candidates.size < 200) {
            val n = queue.removeFirst()
            visited++
            for (i in 0 until minOf(n.childCount, 35)) n.getChild(i)?.let { queue.add(it) }
            if (!n.isEnabled || !n.isVisibleToUser || n.isPassword) continue
            val r = rectOf(n)
            if (r.isEmpty) continue
            val label = interactiveLabel(n).ifBlank { n.text?.toString().orEmpty() }
            if (label.isBlank() && n.viewIdResourceName.isNullOrBlank()) continue
            val id = candidates.size + 1
            candidates.add(
                ActTreeCachePolicy.TargetCandidate(
                    id = id,
                    label = label,
                    viewId = n.viewIdResourceName,
                    className = n.className?.toString().orEmpty(),
                    parentViewId = n.parent?.viewIdResourceName,
                    isClickable = n.isClickable,
                    isEditable = n.isEditable,
                    centerXPx = r.centerX(),
                    centerYPx = r.centerY(),
                )
            )
            byId[id] = n to r
        }
        val winner = ActTreeCachePolicy.matchTarget(cached, candidates, density) ?: return@runCatching null
        byId[winner.id]
    }.getOrNull()

    /**
     * Fast (<10 ms) read-only extractor of deduplicated, non-sensitive, non-clickable
     * visible screen text (headings, subtitles, percentages, statuses, ratings, distances,
     * post/message snippets) so the NPU agent can read screens without a screenshot.
     */
    fun visibleScreenText(maxChars: Int = ScreenTextExtractor.DEFAULT_MAX_CHARS): String = runCatching {
        val (_, root, _) = focusedRootInfo() ?: return@runCatching ""
        val geometry = currentGeometry()
        val items = mutableListOf<ScreenTextItem>()
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var visited = 0
        while (queue.isNotEmpty() && visited < 260 && items.size < 80) {
            val node = queue.removeFirst()
            visited++
            val sensitive = node.isPassword ||
                (node.isEditable && PixelDriveEditor.sensitive(node.inputType)) ||
                SecurityGuardrails.sensitiveField(false, node.inputType, null)
            // Always skip password/sensitive subtrees entirely.
            if (sensitive) continue
            val rect = rectOf(node)
            val onScreen = !rect.isEmpty && rect.right > geometry.left && rect.left < geometry.right &&
                rect.bottom > geometry.top && rect.top < geometry.bottom
            if (onScreen && !node.isEditable && !node.isClickable && !isSwitchWidget(node)) {
                val rawText = node.text?.toString()?.trim()
                if (!rawText.isNullOrEmpty()) {
                    items.add(
                        ScreenTextItem(
                            text = rawText,
                            isClickable = false,
                            isEditable = false,
                            isPassword = false,
                            isSensitive = false,
                        )
                    )
                }
            }
            for (i in 0 until minOf(node.childCount, 30)) {
                node.getChild(i)?.let { queue.add(it) }
            }
        }
        OtpAndSecretMask.maskSecretsInText(ScreenTextExtractor.extract(items, maxChars))
    }.getOrDefault("")

    /** True when the focused root package (or the app under our typing overlay) is on the denylist. */
    fun isForegroundDenied(): Boolean = runCatching {
        val focused = focusedWindowForAgent() ?: return@runCatching false
        val pkg = focused.root?.packageName?.toString() ?: return@runCatching false
        SecurityGuardrails.isDeniedPackage(pkg)
    }.getOrDefault(false)

    fun currentGeometry(): ScreenGeometry {
        val wm = getSystemService(WindowManager::class.java)!!
        val bounds = wm.currentWindowMetrics.bounds
        val insets = wm.currentWindowMetrics.windowInsets
        val cutout = insets.getInsetsIgnoringVisibility(android.view.WindowInsets.Type.displayCutout())
        val ime = insets.getInsets(android.view.WindowInsets.Type.ime())
        val rotation = getSystemService(android.hardware.display.DisplayManager::class.java)
            ?.getDisplay(android.view.Display.DEFAULT_DISPLAY)?.rotation ?: 0
        return ScreenGeometry(
            left = bounds.left, top = bounds.top, right = bounds.right, bottom = bounds.bottom,
            rotation = rotation, imeHeight = ime.bottom, cutoutTop = cutout.top, cutoutBottom = cutout.bottom,
        )
    }

    fun performGlobal(action: Int): Boolean = runCatching { performGlobalAction(action) }.getOrDefault(false)

    fun focusedRootInfo(): Triple<AccessibilityWindowInfo, AccessibilityNodeInfo, String>? {
        if (instance !== this) return null
        val km = getSystemService(KeyguardManager::class.java) ?: return null
        val pm = getSystemService(PowerManager::class.java) ?: return null
        if (km.isKeyguardLocked || !pm.isInteractive) return null
        val focused = focusedWindowForAgent() ?: return null
        if (focused.displayId != 0) return null
        val root = focused.root ?: return null
        val pkg = root.packageName?.toString() ?: return null
        if (pkg == packageName) return null
        if (SecurityGuardrails.isDeniedPackage(pkg)) return null
        if (!navigationAllowed(focused.type, pkg, root)) return null
        return Triple(focused, root, pkg)
    }

    /** Accessibility-only snapshot. No screenshot is taken. */
    fun snapshot(): UiSnapshot? {
        val (_, root, pkg) = focusedRootInfo() ?: return null
        val geometry = currentGeometry()
        val versionCode = runCatching {
            @Suppress("DEPRECATION")
            packageManager.getPackageInfo(pkg, 0).longVersionCode
        }.getOrDefault(0L)
        val nodes = mutableListOf<UiNode>()
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var visited = 0
        val hash = MessageDigest.getInstance("SHA-256")
        hash.update(pkg.toByteArray())
        while (queue.isNotEmpty() && visited < 500 && nodes.size < 180) {
            val node = queue.removeFirst()
            visited++
            val rect = Rect()
            node.getBoundsInScreen(rect)
            if (!rect.isEmpty) {
                val normalized = normalizeRect(rect, geometry)
                val text = if (node.isPassword || SecurityGuardrails.sensitiveField(false, node.inputType, null)) null
                    else node.text?.toString()?.take(160)?.let { OtpAndSecretMask.maskSecretsInText(it) }
                val desc = node.contentDescription?.toString()?.take(160)?.let { OtpAndSecretMask.maskSecretsInText(it) }
                val viewId = node.viewIdResourceName?.take(160)
                if ((text != null && text.isNotBlank()) || (desc != null && desc.isNotBlank()) ||
                    viewId != null || node.isClickable || node.isEditable
                ) {
                    val contextLabel = (text ?: desc)?.takeIf { it.isNotBlank() }
                    nodes.add(
                        UiNode(
                            viewId = viewId,
                            contentDescription = desc,
                            className = node.className?.toString()?.take(120),
                            text = text,
                            bounds = normalized,
                            clickable = node.isClickable,
                            editable = node.isEditable,
                            isPassword = node.isPassword,
                            inputType = node.inputType,
                            selected = if (node.isClickable || node.isCheckable) {
                                if (node.isCheckable) node.isSelected || node.isChecked else node.isSelected
                            } else null,
                            checked = if (node.isCheckable) node.isChecked else null,
                            context = if (node.isClickable && !node.isEditable && contextLabel != null) {
                                containerContext(node, contextLabel, geometry)
                            } else null,
                        )
                    )
                    hash.update((viewId ?: "").toByteArray())
                    hash.update((text ?: "").toByteArray())
                    hash.update(("${normalized.left},${normalized.top},${normalized.right},${normalized.bottom}").toByteArray())
                }
            }
            for (i in 0 until minOf(node.childCount, 40)) {
                node.getChild(i)?.let { queue.add(it) }
            }
        }
        // Cross-node OTP redaction: if any sibling node has an OTP cue, redact numeric codes across all nodes.
        val otpCue = nodes.firstOrNull { OtpAndSecretMask.hasOtpCue(it.text) || OtpAndSecretMask.hasOtpCue(it.contentDescription) }
            ?.let { it.text ?: it.contentDescription }
        val maskedNodes = if (otpCue != null) {
            nodes.map { n ->
                n.copy(
                    text = n.text?.let { OtpAndSecretMask.maskSecretsInText(it, otpCue) },
                    contentDescription = n.contentDescription?.let { OtpAndSecretMask.maskSecretsInText(it, otpCue) },
                    context = n.context?.let { OtpAndSecretMask.maskSecretsInText(it, otpCue) },
                )
            }
        } else nodes
        val hashHex = hash.digest().take(8).joinToString("") { "%02x".format(it) }
        val focusedText = runCatching {
            root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT)?.text?.toString()
                ?.let { OtpAndSecretMask.maskSecretsInText(it, otpCue) }
        }.getOrNull()
        return UiSnapshot(pkg, versionCode, hashHex, maskedNodes, focusedText)
    }

    private fun normalizeRect(rect: Rect, geometry: ScreenGeometry): NormalizedRect {
        val w = geometry.width.coerceAtLeast(1)
        val h = geometry.height.coerceAtLeast(1)
        fun nx(x: Int) = (((x - geometry.left).toDouble() / w) * 1000).toInt().coerceIn(0, 1000)
        fun ny(y: Int) = (((y - geometry.top).toDouble() / h) * 1000).toInt().coerceIn(0, 1000)
        return NormalizedRect(nx(rect.left), ny(rect.top), nx(rect.right), ny(rect.bottom))
    }

    fun findNodeMatching(target: UiNode): AccessibilityNodeInfo? {
        val (_, root, _) = focusedRootInfo() ?: return null
        val geometry = currentGeometry()
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var visited = 0
        while (queue.isNotEmpty() && visited < 600) {
            val node = queue.removeFirst()
            visited++
            val rect = Rect()
            node.getBoundsInScreen(rect)
            if (!rect.isEmpty) {
                val nr = normalizeRect(rect, geometry)
                val sameBounds = kotlin.math.abs(nr.centerX - target.bounds.centerX) <= 12 &&
                    kotlin.math.abs(nr.centerY - target.bounds.centerY) <= 12
                val textMatches = target.text == null || node.text?.toString() == target.text ||
                    node.contentDescription?.toString() == target.contentDescription
                val idMatches = target.viewId == null || node.viewIdResourceName == target.viewId
                if (sameBounds && (textMatches || idMatches)) return node
            }
            for (i in 0 until minOf(node.childCount, 40)) node.getChild(i)?.let { queue.add(it) }
        }
        return null
    }

    /** Find a visible node for Guide Mode ("Where is NFC?") without tapping. */
    fun findNodeByText(query: String): Rect? {
        val (_, root, _) = focusedRootInfo() ?: return null
        val q = query.trim()
        if (q.isEmpty()) return null
        val geometry = currentGeometry()
        var best: Rect? = null
        var bestScore = Int.MAX_VALUE
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var visited = 0
        while (queue.isNotEmpty() && visited < 600) {
            val node = queue.removeFirst()
            visited++
            for (i in 0 until minOf(node.childCount, 40)) node.getChild(i)?.let { queue.add(it) }
            if (node.isPassword) continue
            val rect = Rect()
            node.getBoundsInScreen(rect)
            if (!rect.isEmpty && rect.width() < geometry.width && rect.height() < geometry.height) {
                val labels = listOfNotNull(node.text?.toString(), node.contentDescription?.toString())
                for (label in labels) {
                    val score = labelScore(label, q) ?: continue
                    if (score < bestScore) {
                        bestScore = score
                        best = Rect(rect)
                    }
                }
            }
        }
        return best
    }

    data class NodeMatch(val rect: Rect, val label: String, val checked: Boolean?, val checkable: Boolean, val clickable: Boolean)

    data class ClickResult(
        val ok: Boolean,
        val method: String,
        val verified: Boolean,
        val liveRect: Rect? = null,
        val reason: String? = null,
    )

    private fun labelMatchesPrecheck(liveLabel: String?, expectedLabel: String): Boolean =
        NodeClickPolicy.labelMatches(liveLabel, expectedLabel)

    /**
     * Re-verifies the live AccessibilityNodeInfo right before clicking (pre-execution check),
     * tries native ACTION_CLICK on the clickable node/row first, and returns live bounds
     * for coordinate fallback when ACTION_CLICK returns false or the node is non-clickable.
     */
    fun clickNodeVerified(target: PickNode): ClickResult = runCatching {
        val (_, root, _) = focusedRootInfo()
            ?: return@runCatching ClickResult(false, "none", false, null, "screen unavailable")
        val geometry = currentGeometry()
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var visited = 0
        var bestNode: AccessibilityNodeInfo? = null
        var bestRect: Rect? = null
        var bestScore = Int.MIN_VALUE
        var nearestLabelDelta: String? = null
        var nearestLabelDist = Int.MAX_VALUE
        while (queue.isNotEmpty() && visited < 650) {
            val node = queue.removeFirst()
            visited++
            for (i in 0 until minOf(node.childCount, 40)) node.getChild(i)?.let { queue.add(it) }
            if (node.isPassword || (node.isEditable && PixelDriveEditor.sensitive(node.inputType))) continue
            val rect = rectOf(node)
            if (rect.isEmpty) continue
            val isSwitch = isSwitchWidget(node)
            val checkDesc = if (target.kind == "switch" && node.isClickable && !isSwitch) {
                findCheckableDescendant(node, geometry)
            } else null
            val checkRect = checkDesc?.let { rectOf(it) }?.takeIf { !it.isEmpty }
            val effRect = checkRect ?: rect
            val nr = normalizeRect(effRect, geometry)
            val dx = kotlin.math.abs(nr.centerX - target.bounds.centerX)
            val dy = kotlin.math.abs(nr.centerY - target.bounds.centerY)
            if (!NodeClickPolicy.withinBoundsTolerance(nr, target.bounds)) {
                val candLabel = interactiveLabel(node)
                if (NodeClickPolicy.labelMatches(candLabel, target.label) && dx + dy < nearestLabelDist) {
                    nearestLabelDist = dx + dy
                    nearestLabelDelta = "kind=${target.kind} target=(${target.bounds.centerX},${target.bounds.centerY}) live=(${nr.centerX},${nr.centerY}) dx=$dx dy=$dy label='$candLabel' switch=$isSwitch checkDesc=${checkDesc != null}"
                }
                continue
            }
            val idMatch = !target.viewId.isNullOrBlank() && (
                node.viewIdResourceName == target.viewId ||
                    (checkDesc != null && checkDesc.viewIdResourceName == target.viewId)
                )
            val liveLabel = interactiveLabel(node)
            val ancestorLabels = if (isSwitch && !NodeClickPolicy.labelMatches(liveLabel, target.label)) {
                buildList {
                    var ancestor = node.parent
                    var level = 0
                    while (ancestor != null && level < 3) {
                        val ar = rectOf(ancestor)
                        if (!ar.isEmpty && ar.height() <= geometry.height * 0.35) {
                            add(interactiveLabel(ancestor))
                        }
                        ancestor = ancestor.parent
                        level++
                    }
                }
            } else emptyList()
            val labelMatch = if (target.kind == "switch") {
                NodeClickPolicy.matchesSwitchRow(target, nr, liveLabel, ancestorLabels)
            } else {
                labelMatchesPrecheck(liveLabel, target.label)
            }
            if (!idMatch && !labelMatch) continue
            var score = 0
            if (idMatch) score += 100
            if (labelMatch) score += 60
            if (node.isClickable || isSwitch || checkDesc != null) score += 30
            if (node.isEnabled && (checkDesc?.isEnabled != false)) score += 15
            score -= (dx + dy) / 4
            if (score > bestScore) {
                bestScore = score
                bestNode = if (checkDesc != null) {
                    if (checkDesc.isClickable) checkDesc else (clickableRowTarget(node, geometry) ?: node)
                } else node
                bestRect = effRect
            }
        }
        val matched = bestNode
            ?: return@runCatching ClickResult(
                false,
                "none",
                false,
                null,
                nearestLabelDelta?.let { "target shifted ($it)" } ?: "target disappeared or shifted",
            )
        if (!matched.isEnabled) {
            return@runCatching ClickResult(false, "none", false, bestRect, "target disabled")
        }
        val clickTarget = clickableRowTarget(matched, geometry) ?: matched
        val liveRect = rectOf(clickTarget).takeIf { !it.isEmpty } ?: bestRect
        if (clickTarget.isClickable) {
            val clicked = runCatching { clickTarget.performAction(AccessibilityNodeInfo.ACTION_CLICK) }.getOrDefault(false)
            if (clicked) {
                return@runCatching ClickResult(true, "action_click", true, liveRect, null)
            }
        }
        val customCandidates = buildList {
            clickTarget.actionList.forEach { a ->
                add(CustomAccessibilityActionPolicy.ActionCandidate(a.id, a.label?.toString()))
            }
            if (matched !== clickTarget) {
                matched.actionList.forEach { a ->
                    if (none { it.id == a.id }) {
                        add(CustomAccessibilityActionPolicy.ActionCandidate(a.id, a.label?.toString()))
                    }
                }
            }
        }
        val customId = CustomAccessibilityActionPolicy.pickActionId(
            customCandidates,
            target.label,
            actionClickId = AccessibilityNodeInfo.ACTION_CLICK,
            actionSelectId = AccessibilityNodeInfo.ACTION_SELECT,
        )
        if (customId != null) {
            val owner = if (clickTarget.actionList.any { it.id == customId }) clickTarget else matched
            val customOk = runCatching { owner.performAction(customId) }.getOrDefault(false)
            if (customOk) {
                return@runCatching ClickResult(true, "custom_action", true, liveRect, null)
            }
        }
        ClickResult(false, "coord_fallback", true, liveRect, "ACTION_CLICK returned false or non-clickable")
    }.getOrElse { e ->
        ClickResult(false, "coord_fallback", true, null, e.javaClass.simpleName)
    }

    /**
     * For Android Settings-style two-target rows (left preference/title opens a sub-page,
     * right Switch flips state), clicks the left non-switch clickable child or returns a
     * safe left-35% tap rect inside the row bounds so "open Dark theme" navigates instead
     * of flipping the switch.
     */
    fun openSwitchRowSubpage(target: PickNode): ClickResult = runCatching {
        val (_, root, _) = focusedRootInfo()
            ?: return@runCatching ClickResult(false, "none", false, null, "screen unavailable")
        val geometry = currentGeometry()
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var visited = 0
        var matchedRow: AccessibilityNodeInfo? = null
        var matchedSwitch: AccessibilityNodeInfo? = null
        var matchedSwitchRect: Rect? = null
        while (queue.isNotEmpty() && visited < 650) {
            val node = queue.removeFirst()
            visited++
            for (i in 0 until minOf(node.childCount, 40)) node.getChild(i)?.let { queue.add(it) }
            if (node.isPassword || !isSwitchWidget(node)) continue
            val sr = rectOf(node)
            if (sr.isEmpty) continue
            val snr = normalizeRect(sr, geometry)
            if (!NodeClickPolicy.withinBoundsTolerance(snr, target.bounds)) continue
            val ownLabel = interactiveLabel(node)
            val ancestorLabels = mutableListOf<String>()
            var rowCandidate: AccessibilityNodeInfo? = null
            var ancestor = node.parent
            var level = 0
            while (ancestor != null && level < 4) {
                val ar = rectOf(ancestor)
                if (!ar.isEmpty && ar.height() <= geometry.height * 0.25) {
                    val al = interactiveLabel(ancestor)
                    ancestorLabels.add(al)
                    if (rowCandidate == null && ar.width() >= sr.width() * 2 && ar.left < sr.left - 80) {
                        rowCandidate = ancestor
                    }
                }
                ancestor = ancestor.parent
                level++
            }
            if (NodeClickPolicy.matchesSwitchRow(target, snr, ownLabel, ancestorLabels)) {
                matchedSwitch = node
                matchedSwitchRect = sr
                matchedRow = rowCandidate
                break
            }
        }
        val sw = matchedSwitch ?: return@runCatching ClickResult(false, "none", false, null, "switch row not found")
        val swRect = matchedSwitchRect ?: return@runCatching ClickResult(false, "none", false, null, "switch rect empty")
        val row = matchedRow ?: return@runCatching ClickResult(false, "none", false, null, "not a two-target row")
        val rowRect = rectOf(row)
        if (rowRect.isEmpty || rowRect.width() < swRect.width() * 2) {
            return@runCatching ClickResult(false, "none", false, null, "not a two-target row")
        }
        // Look for a distinct clickable left-side preference container inside the row.
        val childQueue = ArrayDeque<AccessibilityNodeInfo>()
        for (i in 0 until minOf(row.childCount, 20)) row.getChild(i)?.let { childQueue.add(it) }
        var leftVisited = 0
        var leftClickable: AccessibilityNodeInfo? = null
        var leftRect: Rect? = null
        while (childQueue.isNotEmpty() && leftVisited < 60) {
            val c = childQueue.removeFirst()
            leftVisited++
            if (c === sw || isSwitchWidget(c) || c.isCheckable) continue
            val cr = rectOf(c)
            if (!cr.isEmpty && cr.right <= swRect.left + 24 && cr.width() >= rowRect.width() / 3 && c.isClickable && c.isEnabled) {
                leftClickable = c
                leftRect = cr
                break
            }
            for (i in 0 until minOf(c.childCount, 20)) c.getChild(i)?.let { childQueue.add(it) }
        }
        if (leftClickable != null && leftRect != null) {
            val clicked = runCatching { leftClickable.performAction(AccessibilityNodeInfo.ACTION_CLICK) }.getOrDefault(false)
            if (clicked) {
                return@runCatching ClickResult(true, "row_open_click", true, leftRect, null)
            }
            return@runCatching ClickResult(false, "row_left_tap", true, leftRect, "left ACTION_CLICK returned false")
        }
        // Fall back to tapping the left ~35% of the row (guaranteed left of the Switch widget).
        val tapX = (rowRect.left + (rowRect.width() * 0.35f).toInt())
            .coerceIn(rowRect.left + 16, (swRect.left - 36).coerceAtLeast(rowRect.left + 16))
        val tapY = rowRect.centerY()
        val tapRect = Rect(tapX - 8, tapY - 8, tapX + 8, tapY + 8)
        ClickResult(false, "row_left_tap", true, tapRect, "no distinct left clickable child")
    }.getOrElse { e ->
        ClickResult(false, "none", false, null, e.javaClass.simpleName)
    }

    /**
     * For tall feed/tweet cards with embedded media, finds a tweet body text child below
     * the author header row so opening a tweet opens its thread, never the author's profile
     * or a media lightbox.
     */
    fun clickTweetTextChild(target: PickNode): ClickResult? = runCatching {
        val (_, root, _) = focusedRootInfo() ?: return@runCatching null
        val geometry = currentGeometry()
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var visited = 0
        val candidates = mutableListOf<TweetClickPolicy.TextCandidate>()
        val nodesById = mutableMapOf<Int, Pair<AccessibilityNodeInfo, Rect>>()
        val maxY = target.bounds.top + ((target.bounds.bottom - target.bounds.top) * 0.65).toInt()
        while (queue.isNotEmpty() && visited < 650) {
            val n = queue.removeFirst()
            visited++
            for (i in 0 until minOf(n.childCount, 40)) n.getChild(i)?.let { queue.add(it) }
            if (!n.isEnabled || n.isPassword) continue
            val r = rectOf(n)
            if (r.isEmpty) continue
            val nr = normalizeRect(r, geometry)
            if (nr.top < target.bounds.top - 10 || nr.bottom > maxY + 30) continue
            if (nr.left < target.bounds.left - 10 || nr.right > target.bounds.right + 10) continue
            if ((nr.bottom - nr.top) >= (target.bounds.bottom - target.bounds.top) - 20) continue
            val txt = listOfNotNull(n.text?.toString(), n.contentDescription?.toString())
                .joinToString(" ").trim()
            if (txt.length < 3) continue
            val id = candidates.size + 1
            candidates.add(
                TweetClickPolicy.TextCandidate(
                    id = id,
                    text = txt,
                    viewId = n.viewIdResourceName,
                    bounds = nr,
                    clickable = n.isClickable,
                )
            )
            nodesById[id] = n to r
        }
        val winner = TweetClickPolicy.pickBestTweetBodyChild(
            cardBounds = target.bounds,
            candidates = candidates,
            knownAuthor = target.context ?: target.label,
        ) ?: return@runCatching null
        val (child, rect) = nodesById[winner.id] ?: return@runCatching null
        if (winner.clickable) {
            val ok = runCatching { child.performAction(AccessibilityNodeInfo.ACTION_CLICK) }.getOrDefault(false)
            return@runCatching ClickResult(ok, if (ok) "text_child_click" else "text_band_tap", true, rect, null)
        }
        // Return the safe non-clickable body text rect so caller dispatches text_band_tap on it.
        ClickResult(false, "text_band_tap", true, rect, null)
    }.getOrNull()

    /** Re-verifies a [NodeMatch] bounds target and tries native ACTION_CLICK first. */
    fun clickMatchVerified(match: NodeMatch): ClickResult {
        val geometry = currentGeometry()
        val nr = normalizeRect(match.rect, geometry)
        val kind = if (match.checkable) "switch" else "tap"
        return clickNodeVerified(PickNode(index = 1, label = match.label, kind = kind, checked = match.checked, bounds = nr))
    }

    private fun normalizeLabel(raw: String): String = raw.lowercase()
        .replace(DASH_REGEX, "-")
        .replace(WHITESPACE_REGEX, " ").trim()

    private fun compactLabel(raw: String): String = normalizeLabel(raw).replace("-", "").replace(" ", "")

    private fun labelScore(label: String, query: String): Int? =
        AccessibilityMatchPolicy.labelScore(label, query)

    private fun nodeLabel(node: AccessibilityNodeInfo, includeViewId: Boolean = false): String? {
        val text = if (node.isPassword || SecurityGuardrails.sensitiveField(false, node.inputType, null)) null
            else node.text?.toString()?.trim()
        val desc = node.contentDescription?.toString()?.trim()
        val direct = firstNonBlank(text, desc)
        if (direct != null) return direct
        return if (includeViewId) AccessibilityLabels.humanizeViewId(node.viewIdResourceName) else null
    }

    private fun rectOf(node: AccessibilityNodeInfo): Rect = Rect().also { node.getBoundsInScreen(it) }

    private fun rectOf(node: AccessibilityNodeInfo, out: Rect): Rect {
        out.setEmpty()
        node.getBoundsInScreen(out)
        return out
    }

    private fun isSwitchWidget(node: AccessibilityNodeInfo): Boolean {
        val cls = node.className?.toString().orEmpty()
        // Settings rows can expose a radio row as checkable too; only accept real switches/checkboxes.
        if (cls.endsWith("RadioButton") || cls.endsWith("SeekBar")) return false
        if (cls.endsWith("Switch") || cls.endsWith("SwitchCompat") || cls.endsWith("CheckBox") ||
            cls.endsWith("ToggleButton") || cls.endsWith("MaterialSwitch")) return true
        if (!node.isCheckable) return false
        val id = node.viewIdResourceName.orEmpty()
        return id.contains("switch", ignoreCase = true) || cls == "android.view.View"
    }

    private fun findSwitchDescendant(parent: AccessibilityNodeInfo, geometry: ScreenGeometry): AccessibilityNodeInfo? {
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        for (i in 0 until minOf(parent.childCount, 40)) parent.getChild(i)?.let { queue.add(it) }
        var visited = 0
        while (queue.isNotEmpty() && visited < 120) {
            val n = queue.removeFirst()
            visited++
            val r = rectOf(n)
            if (!r.isEmpty && r.width() <= geometry.width && r.height() <= geometry.height) {
                if (isSwitchWidget(n)) return n
                if (visited < 80) for (i in 0 until minOf(n.childCount, 20)) n.getChild(i)?.let { queue.add(it) }
            }
        }
        return null
    }

    private data class LabelCandidate(val node: AccessibilityNodeInfo, val label: String, val score: Int, val order: Int)

    private fun findSwitchFor(labelNode: AccessibilityNodeInfo, geometry: ScreenGeometry): AccessibilityNodeInfo? {
        if (isSwitchWidget(labelNode)) return labelNode
        var parent = labelNode.parent
        var level = 0
        while (parent != null && level < 4) {
            val pr = rectOf(parent)
            // Only search row-sized containers; never walk the whole page and hit a radio row.
            if (!pr.isEmpty && pr.height() <= geometry.height * 0.35 && pr.width() <= geometry.width) {
                findSwitchDescendant(parent, geometry)?.let { return it }
            }
            parent = parent.parent
            level++
        }
        return null
    }

    /** Finds the best labeled accessibility node and resolves sibling switch/checkbox widgets. */
    fun findNodeForAction(query: String, preferSwitch: Boolean = false): NodeMatch? {
        val (_, root, _) = focusedRootInfo() ?: return null
        val q = query.trim()
        if (q.isEmpty()) return null
        val geometry = currentGeometry()
        val candidates = mutableListOf<LabelCandidate>()
        var order = 0
        fun addCandidate(node: AccessibilityNodeInfo) {
            val rect = rectOf(node)
            if (rect.isEmpty) return
            val label = nodeLabel(node, includeViewId = true)
            if (label.isNullOrBlank() || label.length > 160) return
            val score = labelScore(label, q) ?: return
            val tie = if (node.isClickable || isSwitchWidget(node)) -50 else 0
            if (candidates.none { it.node == node && it.label == label }) {
                candidates.add(LabelCandidate(node, label, score * 1000 + tie, order++))
            }
        }
        // Native text search is much faster than walking the tree over Binder for every node.
        val nativeMatches = runCatching { root.findAccessibilityNodeInfosByText(q) }.getOrDefault(emptyList())
        nativeMatches.forEach { addCandidate(it) }
        if (candidates.isEmpty()) {
            val queue = ArrayDeque<AccessibilityNodeInfo>()
            queue.add(root)
            var visited = 0
            while (queue.isNotEmpty() && visited < 500) {
                val node = queue.removeFirst()
                visited++
                addCandidate(node)
                for (i in 0 until minOf(node.childCount, 40)) node.getChild(i)?.let { queue.add(it) }
            }
        }
        candidates.sortWith(compareBy<LabelCandidate> { it.score }.thenBy { it.order })
        if (candidates.isEmpty()) return null
        if (preferSwitch) {
            // Try candidates in score order until one actually has a Switch/CheckBox in its row.
            for (candidate in candidates.take(12)) {
                val sw = findSwitchFor(candidate.node, geometry) ?: continue
                val sr = rectOf(sw)
                if (!sr.isEmpty) return NodeMatch(sr, candidate.label, sw.isChecked, true, true)
            }
            val labelNode = candidates.first().node
            val target = clickableRowTarget(labelNode, geometry) ?: labelNode
            val tr = rectOf(target)
            if (tr.isEmpty) return null
            val checkable = isSwitchWidget(target)
            return NodeMatch(tr, candidates.first().label, if (checkable) target.isChecked else null, checkable, target.isClickable)
        }
        val picked = candidates.first()
        val target = clickableRowTarget(picked.node, geometry) ?: picked.node
        val tr = rectOf(target)
        if (tr.isEmpty) return null
        val checkable = isSwitchWidget(target)
        return NodeMatch(tr, picked.label, if (checkable) target.isChecked else null, checkable, target.isClickable)
    }

    /**
     * Finds a visible node by any of the given labels or resource-id fragments.
     * Used by deterministic camera shutter/switch fast paths.
     */
    fun findNodeByLabelsOrIds(labels: List<String>, ids: List<String> = emptyList()): NodeMatch? {
        val (_, root, _) = focusedRootInfo() ?: return null
        val geometry = currentGeometry()
        val wantedLabels = labels.map { normalizeLabel(it) }.filter { it.isNotEmpty() }
        val wantedIds = ids.map { it.lowercase() }.filter { it.isNotEmpty() }
        if (wantedLabels.isEmpty() && wantedIds.isEmpty()) return null
        data class Hit(val node: AccessibilityNodeInfo, val label: String, val score: Int, val order: Int)
        val hits = mutableListOf<Hit>()
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var visited = 0
        var order = 0
        while (queue.isNotEmpty() && visited < 500) {
            val n = queue.removeFirst()
            visited++
            for (i in 0 until minOf(n.childCount, 40)) n.getChild(i)?.let { queue.add(it) }
            val rect = rectOf(n)
            if (rect.isEmpty || rect.width() > geometry.width || rect.height() > geometry.height) continue
            val label = nodeLabel(n, includeViewId = true)?.replace(WHITESPACE_REGEX, " ")?.trim().orEmpty()
            val id = n.viewIdResourceName.orEmpty().lowercase()
            var score = Int.MAX_VALUE
            if (label.isNotEmpty()) {
                val norm = normalizeLabel(label)
                wantedLabels.forEachIndexed { li, w ->
                    val s = when {
                        norm == w -> li
                        norm.contains(w) || (norm.length >= 3 && w.contains(norm)) -> 100 + li
                        else -> null
                    }
                    if (s != null && s < score) score = s
                }
            }
            if (id.isNotEmpty()) {
                wantedIds.forEachIndexed { ii, w ->
                    if (id == w || id.endsWith("/$w") || id.contains(w)) {
                        // Resource-id matches outrank fuzzy label containment but not exact labels.
                        val s = 20 + ii
                        if (s < score) score = s
                    }
                }
            }
            if (score != Int.MAX_VALUE) {
                val tie = if (n.isClickable || isSwitchWidget(n)) -20 else 0
                hits.add(Hit(n, label.ifEmpty { id.substringAfterLast('/').replace('_', ' ') }, score * 1000 + tie, order++))
            }
        }
        val picked = hits.minWithOrNull(compareBy<Hit> { it.score }.thenBy { it.order }) ?: return null
        val target = clickableRowTarget(picked.node, geometry) ?: picked.node
        val tr = rectOf(target).takeIf { !it.isEmpty } ?: rectOf(picked.node)
        if (tr.isEmpty) return null
        return NodeMatch(tr, picked.label, if (picked.node.isCheckable) picked.node.isChecked else null, picked.node.isCheckable, picked.node.isClickable)
    }

    private fun clickableRowTarget(node: AccessibilityNodeInfo, geometry: ScreenGeometry): AccessibilityNodeInfo? {
        if (node.isClickable) return node
        var parent = node.parent
        var level = 0
        while (parent != null && level < 5) {
            val r = rectOf(parent)
            if (parent.isClickable && !r.isEmpty && r.height() <= geometry.height * 0.35 && r.width() <= geometry.width) {
                return parent
            }
            parent = parent.parent
            level++
        }
        return null
    }

    private fun findEditableNode(lastTapX: Int? = null, lastTapY: Int? = null): AccessibilityNodeInfo? {
        val (_, root, _) = focusedRootInfo() ?: return null
        val geometry = currentGeometry()
        fun usable(n: AccessibilityNodeInfo): Boolean {
            if (!n.isEditable || n.isPassword || PixelDriveEditor.sensitive(n.inputType) || !n.isEnabled) return false
            val r = rectOf(n)
            return !r.isEmpty && r.width() <= geometry.width && r.height() <= geometry.height
        }
        val focused = runCatching { root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT) }.getOrNull()
        val found = mutableListOf<AccessibilityNodeInfo>()
        val candidates = mutableListOf<FocusInputRanker.EditableCandidate>()
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var visited = 0
        while (queue.isNotEmpty() && visited < 500) {
            val n = queue.removeFirst()
            visited++
            if (usable(n)) {
                val r = rectOf(n)
                val idx = found.size
                found.add(n)
                candidates.add(
                    FocusInputRanker.EditableCandidate(
                        index = idx,
                        isFocused = n.isFocused || (focused != null && n == focused),
                        centerX = r.centerX(),
                        centerY = r.centerY(),
                        top = r.top,
                        left = r.left,
                    )
                )
            }
            for (i in 0 until minOf(n.childCount, 40)) n.getChild(i)?.let { queue.add(it) }
        }
        if (found.isEmpty()) {
            return if (focused != null && usable(focused)) focused else null
        }
        val best = FocusInputRanker.pickBest(candidates, lastTapX, lastTapY) ?: return found.first()
        return found[best.index]
    }

    fun findEditableRect(lastTapX: Int? = null, lastTapY: Int? = null): Rect? =
        findEditableNode(lastTapX, lastTapY)?.let { rectOf(it).takeIf { r -> !r.isEmpty } }

    /** Reads the current non-sensitive text inside the highest-ranked editable field. */
    fun editableText(lastTapX: Int? = null, lastTapY: Int? = null): String? {
        val node = findEditableNode(lastTapX, lastTapY) ?: return null
        return node.text?.toString()
    }

    /** Clears text directly on the focused/first editable field via ACTION_SET_TEXT. */
    fun accessibilityClearText(): Boolean {
        val node = findEditableNode() ?: return false
        runCatching { node.performAction(AccessibilityNodeInfo.ACTION_FOCUS) }
        return runCatching {
            node.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, Bundle().apply {
                putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, "")
            })
        }.getOrDefault(false)
    }

    /** Sets text directly on the focus-ranked editable field (focused -> nearest last tap -> reading order). */
    fun accessibilityType(text: String, lastTapX: Int? = null, lastTapY: Int? = null): Boolean {
        if (text.isEmpty() || text.length > 4096) return false
        val node = findEditableNode(lastTapX, lastTapY) ?: return false
        runCatching { node.performAction(AccessibilityNodeInfo.ACTION_FOCUS) }
        return runCatching {
            node.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, Bundle().apply {
                putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text)
            })
        }.getOrDefault(false)
    }

    /**
     * Finds the bottom-left gallery preview thumbnail inside Camera apps (e.g. Google Camera),
     * explicitly excluding selected mode tabs such as "Photo" / "Video" / "Portrait".
     */
    fun findCameraThumbnail(): NodeMatch? {
        val (_, root, _) = focusedRootInfo() ?: return null
        val geometry = currentGeometry()
        val modeTabLabels = setOf(
            "photo", "video", "portrait", "night sight", "panorama", "photo sphere",
            "long exposure", "action pan", "time lapse", "slow motion", "cinematic", "pro",
        )
        data class Candidate(val node: AccessibilityNodeInfo, val rect: Rect, val label: String, val score: Int)
        val candidates = mutableListOf<Candidate>()
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var visited = 0
        while (queue.isNotEmpty() && visited < 500) {
            val n = queue.removeFirst()
            visited++
            for (i in 0 until minOf(n.childCount, 40)) n.getChild(i)?.let { queue.add(it) }
            val rect = rectOf(n)
            if (rect.isEmpty || rect.width() > geometry.width * 0.45f || rect.height() > geometry.height * 0.25f) continue
            val label = nodeLabel(n, includeViewId = true)?.replace(WHITESPACE_REGEX, " ")?.trim().orEmpty()
            val norm = normalizeLabel(label)
            if (n.isSelected || norm in modeTabLabels) continue
            val id = n.viewIdResourceName.orEmpty().lowercase()
            val nr = normalizeRect(rect, geometry)
            val bottomLeft = nr.centerX < 360 && nr.centerY > 700
            val idHit = id.contains("thumbnail") || id.contains("gallery") || id.contains("media_preview") || id.contains("photo_gallery")
            val labelHit = norm.contains("thumbnail") || norm.contains("gallery") || norm.contains("most recent") || norm.contains("last photo")
            if (!idHit && !labelHit && !(n.isClickable && bottomLeft && nr.centerY in 760..940 && nr.centerX in 50..290)) continue
            var score = 0
            if (idHit) score += 100
            if (labelHit) score += 80
            if (n.isClickable) score += 40
            if (bottomLeft) score += 30
            candidates.add(Candidate(n, rect, label.ifEmpty { "Photo gallery" }, score))
        }
        val best = candidates.maxByOrNull { it.score } ?: return null
        val target = clickableRowTarget(best.node, geometry) ?: best.node
        val tr = rectOf(target).takeIf { !it.isEmpty } ?: best.rect
        return NodeMatch(tr, best.label, null, false, target.isClickable)
    }

    private fun findSearchControlNode(): AccessibilityNodeInfo? {
        val (_, root, _) = focusedRootInfo() ?: return null
        val geometry = currentGeometry()
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var visited = 0
        var best: AccessibilityNodeInfo? = null
        var bestRank = Int.MAX_VALUE
        while (queue.isNotEmpty() && visited < 500) {
            val n = queue.removeFirst()
            visited++
            val r = rectOf(n)
            if (!r.isEmpty && !n.isEditable && r.height() <= geometry.height * 0.35 && r.width() <= geometry.width) {
                val cls = n.className?.toString().orEmpty()
                val text = listOfNotNull(n.text?.toString(), n.contentDescription?.toString(), n.viewIdResourceName)
                    .joinToString(" ").lowercase()
                if (text.contains("voice search") || text.contains("voice_search") || text.contains("audio search") ||
                    text.contains("record audio") || text.contains("microphone") || text.contains("mic") ||
                    text.contains("google lens") || text.contains("lens")
                ) continue
                if (text.contains("search") && (n.isClickable || cls.contains("Button") || cls.contains("ImageView"))) {
                    val rank = (if (n.isClickable) 0 else 100) + (if (cls.contains("Button") || cls.contains("ImageView")) 0 else 20)
                    if (rank < bestRank) {
                        bestRank = rank
                        best = n
                    }
                }
            }
            for (i in 0 until minOf(n.childCount, 40)) n.getChild(i)?.let { queue.add(it) }
        }
        return best
    }

    fun findSearchControlRect(): Rect? = findSearchControlNode()?.let { rectOf(it).takeIf { r -> !r.isEmpty } }

    fun clickSearchControl(): Boolean = runCatching {
        findSearchControlNode()?.performAction(AccessibilityNodeInfo.ACTION_CLICK) ?: false
    }.getOrDefault(false)

    /** Triggers IME Search/Enter directly on the focus-ranked editable field without hunting keyboard buttons. */
    fun accessibilityImeEnter(lastTapX: Int? = null, lastTapY: Int? = null): Boolean {
        val node = findEditableNode(lastTapX, lastTapY) ?: return false
        return runCatching {
            node.performAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.id)
        }.getOrDefault(false)
    }

    /** Submit a search: prefer explicit ACTION_IME_ENTER on the ranked EditText, else tap Search button. */
    fun accessibilitySubmitSearch(lastTapX: Int? = null, lastTapY: Int? = null): Boolean {
        if (accessibilityImeEnter(lastTapX, lastTapY)) return true
        return clickSearchControl()
    }

    private fun findCheckableDescendant(node: AccessibilityNodeInfo, geometry: ScreenGeometry): AccessibilityNodeInfo? {
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        for (i in 0 until minOf(node.childCount, 30)) node.getChild(i)?.let { queue.add(it) }
        var visited = 0
        while (queue.isNotEmpty() && visited < 60) {
            val n = queue.removeFirst()
            visited++
            val r = rectOf(n)
            if (!r.isEmpty && r.width() <= geometry.width && r.height() <= geometry.height && isSwitchWidget(n)) return n
            if (visited < 40) for (i in 0 until minOf(n.childCount, 20)) n.getChild(i)?.let { queue.add(it) }
        }
        return null
    }

    private fun hasExplicitName(node: AccessibilityNodeInfo): Boolean =
        !node.text.isNullOrBlank() || !node.contentDescription.isNullOrBlank() || !node.hintText.isNullOrBlank() ||
            AccessibilityLabels.humanizeViewId(node.viewIdResourceName) != null

    private fun hasNamedDescendant(node: AccessibilityNodeInfo): Boolean {
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        for (i in 0 until minOf(node.childCount, 30)) node.getChild(i)?.let { queue.add(it) }
        var visited = 0
        while (queue.isNotEmpty() && visited < 40) {
            val n = queue.removeFirst()
            visited++
            if (hasExplicitName(n)) return true
            for (i in 0 until minOf(n.childCount, 20)) n.getChild(i)?.let { queue.add(it) }
        }
        return false
    }

    private fun interactiveLabel(node: AccessibilityNodeInfo): String {
        val own = nodeLabel(node)
        val ownIsSwitch = isSwitchWidget(node)
        if (!own.isNullOrBlank() && !ownIsSwitch) return own.take(60)
        val hint = if (own.isNullOrBlank()) {
            runCatching { node.hintText?.toString()?.trim() }.getOrNull()?.takeIf { it.isNotEmpty() }
        } else null
        if (!hint.isNullOrBlank()) return hint.take(60)
        var firstLabel: String? = null
        var firstNonMediaLabel: String? = null
        var switchLabel: String? = null
        var descendantIdLabel: String? = null
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        for (i in 0 until minOf(node.childCount, 30)) node.getChild(i)?.let { queue.add(it) }
        var visited = 0
        while (queue.isNotEmpty() && visited < 60) {
            val n = queue.removeFirst()
            visited++
            val l = nodeLabel(n)
            if (!l.isNullOrBlank()) {
                if (isSwitchWidget(n)) { if (switchLabel == null) switchLabel = l }
                else {
                    if (firstLabel == null) firstLabel = l
                    if (firstNonMediaLabel == null && !ListNavigation.isMediaOnlyNode(l, n.viewIdResourceName)) {
                        firstNonMediaLabel = l
                    }
                }
            } else if (descendantIdLabel == null) {
                descendantIdLabel = AccessibilityLabels.humanizeViewId(n.viewIdResourceName)
            }
            if (visited < 50) for (i in 0 until minOf(n.childCount, 20)) n.getChild(i)?.let { queue.add(it) }
        }
        val ownIdLabel = AccessibilityLabels.humanizeViewId(node.viewIdResourceName)
        val label = firstNonMediaLabel ?: firstLabel ?: own ?: switchLabel ?: ownIdLabel ?: descendantIdLabel
        if (!label.isNullOrBlank()) return label.replace(WHITESPACE_REGEX, " ").trim().take(60)
        return node.className?.toString()?.substringAfterLast('.')?.take(24) ?: "item"
    }

    private fun inspectClickableDescendants(
        node: AccessibilityNodeInfo,
        geometry: ScreenGeometry,
        ownLabel: String?,
        ownIsSwitch: Boolean,
        ownHint: String?,
        ownHasExplicitName: Boolean,
        queue: ArrayDeque<AccessibilityNodeInfo>,
        tmpRect: Rect,
    ): ClickableDescResult {
        val needDescLabel = (ownLabel.isNullOrBlank() || ownIsSwitch) && ownHint.isNullOrBlank()
        queue.clear()
        val rootChildren = minOf(node.childCount, 30)
        for (i in 0 until rootChildren) node.getChild(i)?.let { queue.add(it) }
        var visited = 0
        var checkableEnd = Int.MAX_VALUE
        var checkDesc: AccessibilityNodeInfo? = null
        var checkRect: Rect? = null
        var hasNamed = ownHasExplicitName
        var firstLabel: String? = null
        var firstNonMediaLabel: String? = null
        var switchLabel: String? = null
        var descendantIdLabel: String? = null
        while (queue.isNotEmpty() && visited < 60) {
            val n = queue.removeFirst()
            visited++
            val inEditableWindow = visited <= 40
            val inCheckableWindow = visited <= checkableEnd
            if (inEditableWindow && n.isEditable) {
                return ClickableDescResult(
                    hasEditable = true, checkable = null, checkableRect = null, hasNamed = hasNamed, label = "",
                )
            }
            if (checkDesc == null && inCheckableWindow && isSwitchWidget(n)) {
                rectOf(n, tmpRect)
                if (!tmpRect.isEmpty && tmpRect.width() <= geometry.width && tmpRect.height() <= geometry.height) {
                    checkDesc = n
                    checkRect = Rect(tmpRect)
                    if (visited >= 40 && !needDescLabel) break
                }
            }
            if (!hasNamed && inEditableWindow && hasExplicitName(n)) {
                hasNamed = true
            }
            if (needDescLabel) {
                val l = nodeLabel(n)
                if (!l.isNullOrBlank()) {
                    if (isSwitchWidget(n)) {
                        if (switchLabel == null) switchLabel = l
                    } else {
                        if (firstLabel == null) firstLabel = l
                        if (firstNonMediaLabel == null && !ListNavigation.isMediaOnlyNode(l, n.viewIdResourceName)) {
                            firstNonMediaLabel = l
                        }
                    }
                } else if (descendantIdLabel == null) {
                    descendantIdLabel = AccessibilityLabels.humanizeViewId(n.viewIdResourceName)
                }
            }
            if (visited == 40) {
                checkableEnd = 40 + queue.size
                if (!needDescLabel && checkDesc != null) break
            }
            if (visited < 40 || (needDescLabel && visited < 50)) {
                val childCap = minOf(n.childCount, 20)
                for (i in 0 until childCap) n.getChild(i)?.let { queue.add(it) }
            }
        }
        val label = if (needDescLabel) {
            val ownIdLabel = AccessibilityLabels.humanizeViewId(node.viewIdResourceName)
            val chosen = firstNonMediaLabel ?: firstLabel ?: ownLabel ?: switchLabel ?: ownIdLabel ?: descendantIdLabel
            if (!chosen.isNullOrBlank()) chosen.replace(WHITESPACE_REGEX, " ").trim().take(60)
            else node.className?.toString()?.substringAfterLast('.')?.take(24) ?: "item"
        } else {
            if (!ownLabel.isNullOrBlank() && !ownIsSwitch) ownLabel.take(60) else ownHint.orEmpty().take(60)
        }
        return ClickableDescResult(
            hasEditable = false,
            checkable = checkDesc,
            checkableRect = checkRect,
            hasNamed = hasNamed,
            label = label,
        )
    }

    private fun collectInteractiveNode(
        node: AccessibilityNodeInfo,
        rect: Rect,
        cls: String,
        editable: Boolean,
        isClick: Boolean,
        isSw: Boolean,
        viewId: String?,
        geometry: ScreenGeometry,
        out: MutableList<PickNode>,
        seen: MutableSet<String>,
        descQueue: ArrayDeque<AccessibilityNodeInfo>,
        contextScratch: ContextScratch,
    ) {
        val checkableLike = node.isCheckable || isSw || cls.contains("Switch") ||
            cls.contains("CheckBox") || cls.contains("RadioButton") || cls.contains("ToggleButton")
        val clickable = isClick && rect.width() <= geometry.width && rect.height() <= geometry.height
        if (!(clickable || checkableLike || editable)) return
        if (clickable && !editable && rect.width() >= geometry.width && rect.height() >= geometry.height) return
        val ownLabel = nodeLabel(node)
        val ownHasExplicitName = !ownLabel.isNullOrBlank() || !node.hintText.isNullOrBlank() ||
            AccessibilityLabels.humanizeViewId(viewId) != null
        var boundsRect = rect
        var kind = if (editable) "edit" else "tap"
        var checked: Boolean? = null
        var selectedSource = node
        val label: String
        val usedDescInspect: Boolean
        val descHasNamed: Boolean
        if (clickable && !editable && !checkableLike) {
            val ownHint = if (ownLabel.isNullOrBlank()) {
                runCatching { node.hintText?.toString()?.trim() }.getOrNull()?.takeIf { it.isNotEmpty() }
            } else null
            // Use contextScratch.parentRect so caller's `rect` (referenced by boundsRect) is never overwritten.
            val desc = inspectClickableDescendants(
                node, geometry, ownLabel, isSw, ownHint, ownHasExplicitName, descQueue, contextScratch.parentRect,
            )
            if (desc.hasEditable) return
            usedDescInspect = true
            descHasNamed = desc.hasNamed
            if (desc.checkable != null) {
                kind = "switch"
                checked = desc.checkable.isChecked
                selectedSource = desc.checkable
                val cr = desc.checkableRect
                if (cr != null && !cr.isEmpty) boundsRect = cr
            }
            label = desc.label
        } else {
            usedDescInspect = false
            descHasNamed = false
            if (!editable && checkableLike) {
                kind = "switch"
                checked = node.isChecked
                selectedSource = node
            }
            label = interactiveLabel(node)
        }
        if (label.isBlank()) return
        val visibleRect = contextScratch.rect
        visibleRect.set(boundsRect)
        if (!visibleRect.intersect(geometry.left, geometry.top, geometry.right, geometry.bottom)) return
        val tiny = NodeVisibilityPolicy.isTiny(
            visibleRect.width(), visibleRect.height(), geometry.width, geometry.height,
        )
        val namedControl = ownHasExplicitName ||
            (tiny && (if (usedDescInspect) descHasNamed else hasNamedDescendant(node)))
        if (!NodeVisibilityPolicy.shouldKeepNode(
                kind, namedControl, visibleRect.width(), visibleRect.height(),
                geometry.width, geometry.height,
            )
        ) return
        val bounds = normalizeRect(boundsRect, geometry)
        val key = label.lowercase() + "|" + kind + "|" + boundsRect.centerX() + "," + boundsRect.centerY()
        if (!seen.add(key)) return
        val selected = when {
            editable -> null
            kind == "switch" || checkableLike ->
                node.isSelected || selectedSource.isSelected || selectedSource.isChecked
            clickable -> node.isSelected || selectedSource.isSelected
            else -> null
        }
        val context = if (editable) null else containerContext(node, label, geometry, contextScratch)
        out.add(PickNode(
            index = out.size + 1,
            label = label,
            kind = kind,
            checked = checked,
            selected = selected,
            context = context,
            bounds = bounds,
            viewId = viewId,
        ))
    }

    private fun finalizePickNodes(out: List<PickNode>, max: Int): List<PickNode> {
        if (max <= 0 || out.isEmpty()) return emptyList()
        // Deprioritize headerless feed action bars clipped at the top edge (scrolled-off posts).
        val ordered = out.sortedBy { n ->
            val clippedHeaderless = n.bounds.top < 190 && n.context.isNullOrBlank() &&
                ListNavigation.isFeedActionLabel(n.label, n.viewId)
            if (clippedHeaderless) 1 else 0
        }.take(max)
        val pickOtpCue = ordered.firstOrNull { OtpAndSecretMask.hasOtpCue(it.label) || OtpAndSecretMask.hasOtpCue(it.context) }
            ?.let { if (OtpAndSecretMask.hasOtpCue(it.label)) it.label else it.context }
        return ordered.mapIndexed { idx, n ->
            n.copy(
                index = idx + 1,
                label = OtpAndSecretMask.maskSecretsInText(n.label, pickOtpCue),
                context = n.context?.let { OtpAndSecretMask.maskSecretsInText(it, pickOtpCue) },
            )
        }
    }

    private fun interactiveNodesFromRoot(
        root: AccessibilityNodeInfo,
        geometry: ScreenGeometry,
        max: Int,
    ): List<PickNode> {
        val out = mutableListOf<PickNode>()
        val candidateLimit = max * 2
        val seen = HashSet<String>()
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        val descQueue = ArrayDeque<AccessibilityNodeInfo>()
        val contextScratch = ContextScratch()
        val tmpRect = Rect()
        queue.add(root)
        var visited = 0
        while (queue.isNotEmpty() && visited < 700 && out.size < candidateLimit) {
            val node = queue.removeFirst()
            visited++
            val childCap = minOf(node.childCount, 40)
            for (i in 0 until childCap) node.getChild(i)?.let { queue.add(it) }
            val rect = rectOf(node, tmpRect)
            if (rect.isEmpty) continue
            val isEd = node.isEditable
            if (node.isPassword || (isEd && PixelDriveEditor.sensitive(node.inputType))) continue
            val cls = node.className?.toString().orEmpty()
            val editable = isEd || cls.contains("EditText") || cls.contains("SearchBar")
            collectInteractiveNode(
                node, rect, cls, editable, node.isClickable, isSwitchWidget(node),
                node.viewIdResourceName, geometry, out, seen, descQueue, contextScratch,
            )
        }
        return finalizePickNodes(out, max)
    }

    /** Single header resolution plus interactive nodes, avoiding duplicate window IPCs during settle polls. */
    fun foregroundAndInteractiveNodes(max: Int = 40): Pair<String?, List<PickNode>> {
        val header = resolveSnapshotHeader()
        val root = header.root ?: return header.foregroundPackage to emptyList()
        return header.foregroundPackage to interactiveNodesFromRoot(root, currentGeometry(), max)
    }

    /**
     * Single-pass accessibility snapshot collecting foreground/denial/IME/focus metadata,
     * chrome fingerprint, screen title, visible non-clickable text, and interactive nodes
     * in one BFS walk over the focused window root.
     */
    fun captureStepSnapshot(
        maxNodes: Int = 40,
        includeNodes: Boolean = true,
        includeText: Boolean = true,
        maxTextChars: Int = ScreenTextExtractor.DEFAULT_MAX_CHARS,
    ): StepSnapshot {
        val header = resolveSnapshotHeader()
        val root = header.root
            ?: return StepSnapshot(
                foregroundPackage = header.foregroundPackage,
                foregroundDenied = header.foregroundDenied,
                keyboardVisible = header.keyboardVisible,
                focusedElement = null,
                screenTitle = null,
                visibleText = "",
                chromeHash = "",
                nodes = emptyList(),
            )
        val window = header.window
        val pkg = header.rootPackage ?: ""
        val geometry = currentGeometry()
        val focusedLabel = formatFocusedLabel(header.focusedField)
        val chromeEnabled = window != null &&
            window.type != AccessibilityWindowInfo.TYPE_INPUT_METHOD &&
            window.type != AccessibilityWindowInfo.TYPE_ACCESSIBILITY_OVERLAY
        val wantNodes = includeNodes && maxNodes > 0
        val candidateLimit = if (wantNodes) maxNodes * 2 else 0
        val topCutoff = geometry.top + (geometry.height * 0.36f).toInt()

        val out = ArrayList<PickNode>(if (wantNodes) minOf(candidateLimit, 80) else 0)
        val seen = HashSet<String>()
        val chromeNodes = ArrayList<ChromeFingerprint.ChromeNode>(if (chromeEnabled) 32 else 0)
        val textItems = ArrayList<ScreenTextItem>(if (includeText) 48 else 0)
        val descQueue = ArrayDeque<AccessibilityNodeInfo>()
        val contextScratch = ContextScratch()
        val tmpRect = Rect()

        var bestHeading: String? = null
        var bestHeadingY = Int.MAX_VALUE
        var bestToolbar: String? = null
        var bestToolbarY = Int.MAX_VALUE

        val qNodes = ArrayList<AccessibilityNodeInfo>(128)
        var qFlags = IntArray(256)
        var head = 0
        val initialFlags =
            (if (wantNodes) FLAG_NODES else 0) or
            (if (chromeEnabled) FLAG_CHROME else 0) or
            (if (includeText) FLAG_TEXT else 0) or
            FLAG_TITLE
        qNodes.add(root)
        qFlags[0] = initialFlags

        var nodesVisited = 0
        var chromeVisited = 0
        var textVisited = 0
        var titleVisited = 0

        while (head < qNodes.size) {
            val needNodes = wantNodes && nodesVisited < 700 && out.size < candidateLimit
            val needChrome = chromeEnabled && chromeVisited < 260 && chromeNodes.size < 120
            val needText = includeText && textVisited < 260 && textItems.size < 80
            val needTitle = titleVisited < 120
            if (!needNodes && !needChrome && !needText && !needTitle) break

            val node = qNodes[head]
            val flags = qFlags[head]
            head++
            val doNodes = needNodes && (flags and FLAG_NODES) != 0
            val doChrome = needChrome && (flags and FLAG_CHROME) != 0
            val doText = needText && (flags and FLAG_TEXT) != 0
            val doTitle = needTitle && (flags and FLAG_TITLE) != 0
            if (!doNodes && !doChrome && !doText && !doTitle) continue

            if (doNodes) nodesVisited++
            if (doChrome) chromeVisited++
            if (doText) textVisited++
            if (doTitle) titleVisited++

            val isPwd = node.isPassword
            val inputType = node.inputType
            val isEd = node.isEditable
            val isPwdOrEdSensitive = isPwd || (isEd && PixelDriveEditor.sensitive(inputType))
            val isSensitiveText = if (doText) {
                isPwdOrEdSensitive || SecurityGuardrails.sensitiveField(false, inputType, null)
            } else isPwdOrEdSensitive
            val cls = node.className?.toString().orEmpty()
            val scrollable = if (doChrome) node.isScrollable else false
            val chromeKeepChildren = doChrome && !ChromeFingerprint.isExcludedScrollable(cls, "", scrollable)
            val textKeepChildren = doText && !isSensitiveText
            val nodesKeepChildren = doNodes && nodesVisited < 700 && out.size < candidateLimit
            val titleKeepChildren = doTitle && titleVisited < 120

            val baseChildFlags =
                (if (nodesKeepChildren) FLAG_NODES else 0) or
                (if (chromeKeepChildren && chromeVisited < 260 && chromeNodes.size < 120) FLAG_CHROME else 0) or
                (if (textKeepChildren && textVisited < 260 && textItems.size < 80) FLAG_TEXT else 0) or
                (if (titleKeepChildren) FLAG_TITLE else 0)

            if (baseChildFlags != 0) {
                val maxCap = when {
                    (baseChildFlags and FLAG_NODES) != 0 -> 40
                    (baseChildFlags and (FLAG_CHROME or FLAG_TEXT)) != 0 -> 30
                    else -> 24
                }
                val count = minOf(node.childCount, maxCap)
                for (i in 0 until count) {
                    val child = node.getChild(i) ?: continue
                    var cf = baseChildFlags
                    if (i >= 30) cf = cf and (FLAG_CHROME or FLAG_TEXT).inv()
                    if (i >= 24) cf = cf and FLAG_TITLE.inv()
                    if (cf != 0) {
                        val idx = qNodes.size
                        if (idx >= qFlags.size) qFlags = qFlags.copyOf(qFlags.size * 2)
                        qNodes.add(child)
                        qFlags[idx] = cf
                    }
                }
            }

            val rect = rectOf(node, tmpRect)
            if (rect.isEmpty) continue
            val onScreen = rect.right > geometry.left && rect.left < geometry.right &&
                rect.bottom > geometry.top && rect.top < geometry.bottom

            val isClick = if (doTitle || doText || doNodes) node.isClickable else false
            val isSw = if (doTitle || doText || doNodes) isSwitchWidget(node) else false
            val rawText = if (!isPwdOrEdSensitive && (doChrome || doTitle || doText)) node.text?.toString() else null
            val rawDesc = if (!isPwdOrEdSensitive && doChrome) node.contentDescription?.toString() else null
            val viewId = if (doChrome || doTitle || doNodes) node.viewIdResourceName else null

            if (chromeKeepChildren && onScreen && node.isVisibleToUser) {
                val nr = normalizeRect(rect, geometry)
                if (nr.top <= 180 || nr.bottom >= 850) {
                    val label = firstNonBlank(rawDesc, rawText).orEmpty()
                    if (label.isNotBlank() || !viewId.isNullOrBlank()) {
                        chromeNodes.add(
                            ChromeFingerprint.ChromeNode(
                                role = cls.substringAfterLast('.'),
                                viewId = viewId,
                                label = label,
                                bounds = nr,
                                isScrollable = scrollable,
                                isSelected = node.isSelected,
                                className = cls,
                                isTransientWindow = false,
                            )
                        )
                    }
                }
            }

            if (doTitle && !isPwdOrEdSensitive && !isEd && !isSw && rect.top >= geometry.top && rect.top <= topCutoff) {
                val cleanTitle = rawText?.replace(WHITESPACE_REGEX, " ")?.trim()
                if (!cleanTitle.isNullOrEmpty() && cleanTitle.length in 2..60 && cleanTitle.any { it.isLetter() }) {
                    val idLower = viewId.orEmpty().lowercase()
                    val isToolbarTitle = idLower.contains("title") || idLower.contains("header") || idLower.contains("toolbar")
                    val isHeading = node.isHeading || (cls.endsWith("TextView") && !isClick && isToolbarTitle)
                    if (isHeading && rect.top < bestHeadingY) {
                        bestHeading = cleanTitle
                        bestHeadingY = rect.top
                    } else if (isToolbarTitle && rect.top < bestToolbarY) {
                        bestToolbar = cleanTitle
                        bestToolbarY = rect.top
                    }
                }
            }

            if (textKeepChildren && onScreen && !isEd && !isClick && !isSw) {
                val trimmed = rawText?.trim()
                if (!trimmed.isNullOrEmpty()) {
                    textItems.add(
                        ScreenTextItem(
                            text = trimmed,
                            isClickable = false,
                            isEditable = false,
                            isPassword = false,
                            isSensitive = false,
                        )
                    )
                }
            }

            if (doNodes && !isPwdOrEdSensitive) {
                val editable = isEd || cls.contains("EditText") || cls.contains("SearchBar")
                collectInteractiveNode(
                    node, rect, cls, editable, isClick, isSw, viewId,
                    geometry, out, seen, descQueue, contextScratch,
                )
            }
        }

        val screenTitle = bestHeading ?: bestToolbar ?: window?.title?.toString()?.replace(WHITESPACE_REGEX, " ")?.trim()
            ?.takeIf { it.length in 2..60 && it.any(Char::isLetter) }
        val chromeHash = if (chromeEnabled) ChromeFingerprint.hash(pkg, chromeNodes) else ""
        val visibleText = if (includeText && textItems.isNotEmpty()) {
            OtpAndSecretMask.maskSecretsInText(ScreenTextExtractor.extract(textItems, maxTextChars))
        } else ""
        val nodes = finalizePickNodes(out, maxNodes)
        return StepSnapshot(
            foregroundPackage = header.foregroundPackage,
            foregroundDenied = header.foregroundDenied,
            keyboardVisible = header.keyboardVisible,
            focusedElement = focusedLabel,
            screenTitle = screenTitle,
            visibleText = visibleText,
            chromeHash = chromeHash,
            nodes = nodes,
        )
    }

    /** Compact visible clickable/checkable/editable nodes for the NPU screen agent. */
    fun interactiveNodes(max: Int = 40): List<PickNode> {
        val (_, root, _) = focusedRootInfo() ?: return emptyList()
        return interactiveNodesFromRoot(root, currentGeometry(), max)
    }

    /** Short parent card/row/dialog context (up to 96 chars) without bleeding across sibling cards. */
    private fun containerContext(
        node: AccessibilityNodeInfo,
        ownLabel: String,
        geometry: ScreenGeometry,
        scratch: ContextScratch? = null,
    ): String? {
        val own = normalizeLabel(ownLabel)
        val sc = scratch ?: ContextScratch()
        var bestLabels = sc.bestLabels.also { it.clear() }
        var levelLabels = sc.levelLabels.also { it.clear() }
        val seen = sc.seen
        val queue = sc.queue
        val parentRect = sc.parentRect
        var bestTitle: String? = null
        var parent = node.parent
        var level = 0
        while (parent != null && level < 5) {
            val pr = rectOf(parent, parentRect)
            val pCls = parent.className?.toString().orEmpty()
            val isScrollContainer = isScrollContainerClass(pCls)
            val heightRatio = if (geometry.height > 0) pr.height().toDouble() / geometry.height else 1.0
            if (isScrollContainer || heightRatio > 0.65) {
                // Never cross a list/feed scroll boundary or pull context from sibling cards.
                if (bestLabels.isNotEmpty() || bestTitle != null) break
                if (isScrollContainer) break
                parent = parent.parent
                level++
                continue
            }
            if (!pr.isEmpty && pr.width() <= geometry.width && heightRatio <= 0.60) {
                levelLabels.clear()
                seen.clear()
                queue.clear()
                var levelTitle: String? = null
                queue.add(parent)
                var visited = 0
                while (queue.isNotEmpty() && visited < 100 && levelLabels.size < 16) {
                    val n = queue.removeFirst()
                    visited++
                    val nCls = n.className?.toString().orEmpty()
                    if (n !== parent && isScrollContainerClass(nCls)) continue
                    val childCap = minOf(n.childCount, 40)
                    for (i in 0 until childCap) n.getChild(i)?.let { queue.add(it) }
                    if (n.isPassword || SecurityGuardrails.sensitiveField(false, n.inputType, null)) continue
                    val text = n.text?.toString()?.trim()
                    val desc = if (text.isNullOrEmpty()) n.contentDescription?.toString()?.trim() else null
                    val raw = (text ?: desc)?.replace(WHITESPACE_REGEX, " ")?.trim().orEmpty()
                    if (raw.length < 2 || raw.length > 300) continue
                    if (COUNT_REGEX.matches(raw) || TIME_REGEX.matches(raw)) continue
                    val norm = normalizeLabel(raw)
                    if (norm.isEmpty() || norm == own || norm in GENERIC_ACTIONS) continue
                    if (raw.contains("with grok", ignoreCase = true) || norm == "post options") continue
                    if (!seen.add(norm)) continue
                    val id = n.viewIdResourceName.orEmpty().lowercase()
                    if (levelTitle == null && (id.contains("alerttitle") || id.contains("dialog_title") || id.endsWith("/title") || id.contains("header_title"))) {
                        levelTitle = raw
                    }
                    levelLabels.add(raw)
                }
                if (levelTitle != null || levelLabels.isNotEmpty()) {
                    val hasAuthor = levelLabels.any { it.startsWith("@") && it.length <= 31 } ||
                        levelLabels.any { it.length in 2..28 && !it.startsWith("@") && !it.endsWith(".") }
                    val tmp = bestLabels
                    bestLabels = levelLabels
                    levelLabels = tmp
                    bestTitle = levelTitle ?: bestTitle
                    if (levelTitle != null || hasAuthor || heightRatio >= 0.42) break
                }
            }
            parent = parent.parent
            level++
        }
        if (bestTitle != null || bestLabels.isNotEmpty()) {
            val handle = bestLabels.firstOrNull { it.startsWith("@") && it.length <= 31 }
            val name = bestTitle ?: bestLabels.firstOrNull { it.length in 2..28 && !it.startsWith("@") && !it.endsWith(".") }
            val snippet = bestLabels.firstOrNull { it.length > 28 && it != name } ?: bestLabels.firstOrNull { it != handle && it != name }
            val parts = buildList {
                if (handle != null) add(handle)
                if (name != null && name != handle) add(name)
                if (snippet != null && snippet != handle && snippet != name) add(snippet)
            }
            return parts.joinToString(" ").replace(WHITESPACE_REGEX, " ").trim().take(96).ifEmpty { null }
        }
        return null
    }

    /** Visible text and content descriptions, used to bias on-device speech recognition. */
    fun visibleLabels(max: Int = 60): List<String> {
        val (_, root, _) = focusedRootInfo() ?: return emptyList()
        val out = mutableListOf<String>()
        val seen = mutableSetOf<String>()
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        queue.add(root)
        var visited = 0
        while (queue.isNotEmpty() && visited < 600 && out.size < max) {
            val node = queue.removeFirst()
            visited++
            for (i in 0 until minOf(node.childCount, 40)) node.getChild(i)?.let { queue.add(it) }
            if (node.isPassword) continue
            val rect = rectOf(node)
            if (rect.isEmpty) continue
            for (part in listOfNotNull(node.text?.toString(), node.contentDescription?.toString())) {
                val clean = part.replace(WHITESPACE_REGEX, " ").trim()
                if (clean.length in 2..48 && seen.add(clean.lowercase())) {
                    out.add(clean)
                    if (out.size >= max) break
                }
            }
        }
        return out
    }

    /**
     * On-demand screenshot from the accessibility service. It needs no screen-sharing
     * consent dialog and uses no CPU or battery between visual commands.
     */
    fun takeScreenshotBitmap(onResult: (Bitmap?) -> Unit) {
        if (Build.VERSION.SDK_INT < 30) {
            onResult(null)
            return
        }
        main.post {
            val accepted = runCatching {
                takeScreenshot(
                    Display.DEFAULT_DISPLAY,
                    ensureScreenshotExecutor(),
                    object : TakeScreenshotCallback {
                        override fun onSuccess(result: ScreenshotResult) {
                            val copy = runCatching {
                                val buffer = result.hardwareBuffer
                                try {
                                    val wrapped = Bitmap.wrapHardwareBuffer(buffer, result.colorSpace)
                                    wrapped?.copy(Bitmap.Config.ARGB_8888, false)
                                } finally {
                                    runCatching { buffer.close() }
                                }
                            }.getOrNull()
                            onResult(copy)
                        }

                        override fun onFailure(errorCode: Int) {
                            android.util.Log.w("PixelDrive", "Accessibility screenshot failed: $errorCode")
                            onResult(null)
                        }
                    },
                )
            }.isSuccess
            if (!accepted) onResult(null)
        }
    }

    fun dispatchTap(x: Float, y: Float, durationMs: Long = 45, onDone: (Boolean) -> Unit = {}): Boolean =
        dispatchStrokes(listOf(GestureDescription.StrokeDescription(Path().apply { moveTo(x, y) }, 0, durationMs)), onDone)

    fun dispatchDoubleTap(x: Float, y: Float, onDone: (Boolean) -> Unit = {}): Boolean {
        val p = Path().apply { moveTo(x, y) }
        return dispatchStrokes(
            listOf(
                GestureDescription.StrokeDescription(p, 0, 40),
                GestureDescription.StrokeDescription(p, 120, 40),
            ),
            onDone,
        )
    }

    fun dispatchSwipe(x1: Float, y1: Float, x2: Float, y2: Float, durationMs: Long = 220, onDone: (Boolean) -> Unit = {}): Boolean {
        val path = Path().apply { moveTo(x1, y1); lineTo(x2, y2) }
        return dispatchStrokes(listOf(GestureDescription.StrokeDescription(path, 0, durationMs.coerceAtLeast(40))), onDone)
    }

    private fun dispatchStrokes(strokes: List<GestureDescription.StrokeDescription>, onDone: (Boolean) -> Unit): Boolean {
        val builder = GestureDescription.Builder()
        for (s in strokes) builder.addStroke(s)
        val gesture = builder.build()
        val callback = object : GestureResultCallback() {
            override fun onCompleted(description: GestureDescription) { onDone(true) }
            override fun onCancelled(description: GestureDescription) {
                android.util.Log.w("PixelDrive", "Gesture cancelled (${strokes.size} stroke)")
                onDone(false)
            }
        }
        val ok = runCatching { dispatchGesture(gesture, callback, main) }.onFailure {
            android.util.Log.w("PixelDrive", "dispatchGesture threw: ${it.javaClass.simpleName}: ${it.message}")
        }.getOrDefault(false)
        if (!ok) {
            android.util.Log.w("PixelDrive", "dispatchGesture rejected")
            onDone(false)
        }
        return ok
    }
}

// Match specific panel contents because System UI also owns confirmation dialogs.
private val systemPanelIds = listOf(
    "notification_stack_scroller", "qs_panel", "quick_settings_panel",
    "volume_panel_expand_view_contents"
)

private fun AccessibilityNodeInfo.isNavigationPanel(): Boolean {
    if (systemPanelIds.any { findAccessibilityNodeInfosByViewId("com.android.systemui:id/$it").isNotEmpty() })
        return true

    // Compose exposes VolumePanel on a virtual node that Android's ID search can miss.
    // Look only near the root so unrelated dialogs never require a full tree walk.
    val pending = ArrayDeque<AccessibilityNodeInfo>()
    pending.add(this)
    var remaining = 24
    while (pending.isNotEmpty()) {
        val node = pending.removeFirst()
        if (node.viewIdResourceName == "com.android.systemui:id/VolumePanel") return true
        for (i in 0 until minOf(node.childCount, remaining)) {
            remaining--
            node.getChild(i)?.let(pending::addLast)
        }
    }
    return false
}

internal fun navigationAllowed(type: Int, pkg: String, root: AccessibilityNodeInfo?): Boolean {
    if (type != AccessibilityWindowInfo.TYPE_APPLICATION && type != AccessibilityWindowInfo.TYPE_SYSTEM) return false
    return when (pkg) {
        "com.android.systemui" -> root?.isNavigationPanel() == true
        "com.android.permissioncontroller", "com.google.android.permissioncontroller",
        "com.android.packageinstaller", "com.google.android.packageinstaller" -> false
        else -> type == AccessibilityWindowInfo.TYPE_APPLICATION
    }
}
