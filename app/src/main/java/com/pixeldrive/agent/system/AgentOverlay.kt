package com.pixeldrive.agent.system

import android.content.Context
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Handler
import android.os.Looper
import android.text.InputType
import android.text.TextUtils
import android.view.Gravity
import android.view.KeyEvent
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import kotlin.math.roundToInt

/**
 * Top Dynamic Island-style pill + silent answer card + confirm gate + inline
 * text box with mic toggle. It uses the accessibility overlay window, so it
 * works without leaving the current app and intercepts touches only on itself.
 */
class AgentOverlay(private val ax: Context, private val attachToWindow: Boolean = true) : AutoCloseable {
    interface Listener {
        fun onOverlayText(text: String)
        fun onMicTap()
        fun onConfirmTap()
        fun onCancelTap()
        fun onStopTap()
        fun onTypingChanged(typing: Boolean)
        fun onOverlayInteract() {}
    }

    companion object {
        const val ERROR_AUTO_CLEAR_MS = 2_000L
        const val TARGET_HIGHLIGHT_MS = 250L
        const val VSYNC_SETTLE_MS = 16L
    }

    enum class HudState { HIDDEN, VISIBLE }

    @Volatile var hudState: HudState = HudState.HIDDEN
        private set

    private var targetHudView: View? = null

    enum class State(val color: Int, val status: String) {
        LISTENING(0xFF459DFF.toInt(), "Listening"),
        THINKING(0xFFFFC14D.toInt(), "Thinking"),
        ACTING(0xFF34C759.toInt(), "Acting"),
        CONFIRM(0xFFFF8A00.toInt(), "Confirm"),
        DONE(0xFF9A9AA1.toInt(), "Ready"),
        ERROR(0xFFFF453A.toInt(), "Error"),
    }

    private val wm = ax.getSystemService(WindowManager::class.java)!!
    private val main = Handler(Looper.getMainLooper())
    private fun dp(v: Int) = (v * ax.resources.displayMetrics.density).roundToInt()
    private var listener: Listener? = null
    private var typing = false
    private var passthrough = false
    private var confirmVisible = false
    private var errorClearRunnable: Runnable? = null
    private var currentState: State = State.LISTENING

    private val topInset = wm.currentWindowMetrics.windowInsets.getInsetsIgnoringVisibility(
        WindowInsets.Type.statusBars() or WindowInsets.Type.displayCutout()).top

    val feedback = FeedbackView(ax)

    private val dot = View(ax).apply {
        background = GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(State.LISTENING.color)
            setSize(dp(10), dp(10))
        }
        layoutParams = LinearLayout.LayoutParams(dp(10), dp(10)).apply { marginEnd = dp(8) }
        importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
    }
    private val maxPillWidth = (ax.resources.displayMetrics.widthPixels - dp(24)).coerceAtLeast(dp(240))
    private val status = textView("Listening", 12f, 0xFFB8B8C0.toInt(), medium = true).apply {
        maxLines = 1
        setSingleLine(true)
    }
    private val transcript = textView("", 14f, Color.WHITE, medium = false).apply {
        maxLines = 2
        ellipsize = TextUtils.TruncateAt.END
        maxWidth = dp(200)
        setPadding(dp(8), 0, 0, 0)
    }
    private val badge = textView("", 11f, 0xFF8FE3FF.toInt(), medium = true).apply {
        setPadding(dp(8), 0, 0, 0)
        maxLines = 1
        setSingleLine(true)
    }
    private val stopButton = textView("Stop", 12f, Color.WHITE, medium = true).apply {
        background = pillBackground(0xFF3A3A3E.toInt(), dp(12))
        setPadding(dp(12), dp(4), dp(12), dp(4))
        minWidth = dp(56)
        maxLines = 1
        setSingleLine(true)
        ellipsize = null
        gravity = Gravity.CENTER
        setOnClickListener { listener?.onStopTap() }
        contentDescription = "Stop PixelDrive"
        isClickable = true
        isFocusable = true
        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(28)).apply { marginStart = dp(8) }
    }
    private val pill = object : LinearLayout(ax) {
        override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
            val mode = View.MeasureSpec.getMode(widthMeasureSpec)
            val size = View.MeasureSpec.getSize(widthMeasureSpec)
            val bounded = if (mode == View.MeasureSpec.UNSPECIFIED || size > maxPillWidth) {
                View.MeasureSpec.makeMeasureSpec(maxPillWidth, View.MeasureSpec.AT_MOST)
            } else widthMeasureSpec
            super.onMeasure(bounded, heightMeasureSpec)
        }
    }.apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        background = pillBackground(0xF2111116.toInt(), dp(26))
        setPadding(dp(14), dp(7), dp(8), dp(7))
        elevation = dp(8).toFloat()
        addView(dot, LinearLayout.LayoutParams(dp(10), dp(10)).apply { marginEnd = dp(8) })
        addView(status, LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT))
        addView(transcript, LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        addView(badge, LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT))
        addView(stopButton)
    }

    private val input = EditText(ax).apply {
        hint = "Type a command…"
        setHintTextColor(0xFF8E8E93.toInt())
        setTextColor(Color.WHITE)
        textSize = 14f
        maxLines = 1
        inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
        imeOptions = EditorInfo.IME_ACTION_SEND
        background = pillBackground(0xFF1C1C21.toInt(), dp(18))
        setPadding(dp(14), dp(8), dp(14), dp(8))
        importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_YES
        setOnEditorActionListener { _, actionId, event ->
            val enter = actionId == EditorInfo.IME_ACTION_SEND ||
                (event != null && event.keyCode == KeyEvent.KEYCODE_ENTER && event.action == KeyEvent.ACTION_DOWN)
            if (enter) {
                submitInput()
                true
            } else false
        }
    }
    private val sendButton = actionButton("Send") { submitInput() }.apply {
        setOnTouchListener { _, event ->
            if (event.actionMasked == android.view.MotionEvent.ACTION_DOWN) {
                listener?.onOverlayInteract()
            }
            false
        }
    }
    private val micButton = actionButton("Mic") {
        listener?.onOverlayInteract()
        collapseTypingForMic()
        listener?.onMicTap()
    }.apply {
        isClickable = true
        setOnTouchListener { _, event ->
            if (event.actionMasked == android.view.MotionEvent.ACTION_DOWN) {
                listener?.onOverlayInteract()
            }
            false
        }
    }
    private val inputRow = LinearLayout(ax).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        visibility = View.GONE
        isClickable = true
        isFocusable = true
        setPadding(0, dp(6), 0, 0)
        addView(input, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        addView(sendButton, LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(36)).apply { marginStart = dp(6) })
        addView(micButton, LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(36)).apply { marginStart = dp(6) })
    }

    private val confirmPrompt = textView("", 14f, Color.WHITE, medium = true).apply {
        maxLines = 3
        ellipsize = TextUtils.TruncateAt.END
    }
    private val confirmYes = actionButton("Yes") { listener?.onConfirmTap() }
    private val confirmNo = actionButton("Stop") { listener?.onCancelTap() }
    private val confirmRow = LinearLayout(ax).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        background = pillBackground(0xFF2A1A06.toInt(), dp(18))
        setPadding(dp(14), dp(8), dp(8), dp(8))
        visibility = View.GONE
        // Fixed row width + weighted prompt keeps both Yes and Stop fully on screen.
        addView(confirmPrompt, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        addView(confirmYes, LinearLayout.LayoutParams(dp(66), dp(34)).apply { marginStart = dp(8) })
        addView(confirmNo, LinearLayout.LayoutParams(dp(66), dp(34)).apply { marginStart = dp(4) })
    }

    private val answerText = textView("", 15f, Color.WHITE, medium = false).apply {
        setLineSpacing(0f, 1.15f)
        setTextIsSelectable(false)
        setPadding(dp(16), dp(4), dp(16), dp(12))
    }
    private val answerDismiss = textView("×", 16f, 0xFFB8B8C0.toInt(), medium = true).apply {
        contentDescription = "Dismiss answer"
        gravity = Gravity.CENTER
        setPadding(dp(10), dp(2), dp(10), dp(2))
        isClickable = true
        isFocusable = true
        setOnClickListener { clearAnswer() }
    }
    private val answerHeader = LinearLayout(ax).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.END
        addView(answerDismiss, LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT))
    }
    private val answerContent = LinearLayout(ax).apply {
        orientation = LinearLayout.VERTICAL
        addView(answerHeader, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
        addView(answerText, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
    }
    private val answerScroll = ScrollView(ax).apply {
        background = pillBackground(0xF014141A.toInt(), dp(20))
        visibility = View.GONE
        isFillViewport = false
        addView(answerContent)
    }

    private val column = LinearLayout(ax).apply {
        orientation = LinearLayout.VERTICAL
        gravity = Gravity.CENTER_HORIZONTAL
        // The pill wraps its content; extra rows share the same centered width.
        addView(pill, LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
            gravity = Gravity.CENTER_HORIZONTAL
        })
        addView(inputRow, LinearLayout.LayoutParams(minOf(dp(340), maxPillWidth), ViewGroup.LayoutParams.WRAP_CONTENT).apply {
            gravity = Gravity.CENTER_HORIZONTAL
        })
        addView(confirmRow, LinearLayout.LayoutParams(dp(340), ViewGroup.LayoutParams.WRAP_CONTENT).apply {
            gravity = Gravity.CENTER_HORIZONTAL
            topMargin = dp(6)
        })
        addView(answerScroll, LinearLayout.LayoutParams(dp(320), ViewGroup.LayoutParams.WRAP_CONTENT).apply {
            gravity = Gravity.CENTER_HORIZONTAL
            topMargin = dp(6)
        })
        importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS
    }

    private val pillParams = overlayParams(
        ViewGroup.LayoutParams.WRAP_CONTENT,
        ViewGroup.LayoutParams.WRAP_CONTENT,
        "PixelDrive pill",
    ).apply {
        flags = WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN
        fitInsetsTypes = 0
    }

    private val feedbackParams = overlayParams(
        ViewGroup.LayoutParams.MATCH_PARENT,
        ViewGroup.LayoutParams.MATCH_PARENT,
        "PixelDrive feedback",
    ).apply {
        flags = WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
            WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
            WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
            WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON
        fitInsetsTypes = 0
    }

    init {
        if (attachToWindow) {
            wm.addView(feedback, feedbackParams)
            wm.addView(column, pillParams)
        }
        pill.setOnClickListener { if (!typing) setTyping(true) }
    }

    fun setListener(l: Listener?) {
        listener = l
    }

    private fun overlayParams(w: Int, h: Int, title: String): WindowManager.LayoutParams =
        WindowManager.LayoutParams(w, h, WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT).apply {
            gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
            y = topInset + dp(8)
            // Keep resize flag on accessibility overlay windows to preserve existing IME behavior.
            @Suppress("DEPRECATION")
            softInputMode = WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE
            layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
            this.title = title
        }

    private fun textView(value: String, size: Float, color: Int, medium: Boolean): TextView = TextView(ax).apply {
        text = value
        textSize = size
        setTextColor(color)
        includeFontPadding = false
        typeface = Typeface.create(if (medium) "sans-serif-medium" else "sans-serif", Typeface.NORMAL)
    }

    private fun pillBackground(color: Int, radius: Int) = GradientDrawable().apply {
        setColor(color)
        cornerRadius = radius.toFloat()
        setStroke(maxOf(1, dp(1) / 2), 0x33FFFFFF)
    }

    private fun actionButton(label: String, tap: () -> Unit): Button = object : Button(ax) {
        override fun setPressed(pressed: Boolean) {
            super.setPressed(pressed)
            alpha = if (pressed) .75f else 1f
        }
    }.apply {
        text = label
        isAllCaps = false
        textSize = 13f
        includeFontPadding = false
        gravity = Gravity.CENTER
        minimumWidth = 0
        minimumHeight = 0
        minWidth = 0
        minHeight = 0
        maxLines = 1
        setSingleLine(true)
        ellipsize = null
        setPadding(dp(14), 0, dp(14), 0)
        stateListAnimator = null
        setTextColor(Color.WHITE)
        background = pillBackground(0xFF3A3A3E.toInt(), dp(14))
        filterTouchesWhenObscured = true
        setOnClickListener { tap() }
    }

    fun setState(state: State, transcriptText: String? = null, badgeText: String? = null, clearAnswer: Boolean = true) {
        main.post {
            errorClearRunnable?.let { main.removeCallbacks(it) }
            errorClearRunnable = null
            currentState = state
            (dot.background?.mutate() as? GradientDrawable)?.setColor(state.color)
            status.text = state.status
            if (transcriptText != null) {
                transcript.text = transcriptText
                transcript.visibility = if (transcriptText.isBlank()) View.GONE else View.VISIBLE
            }
            val nextBadge = if (state == State.LISTENING) "" else (badgeText ?: "")
            badge.text = nextBadge
            badge.visibility = if (nextBadge.isBlank()) View.GONE else View.VISIBLE
            if (state == State.LISTENING && clearAnswer) clearAnswerInternal()
            val orange = state == State.CONFIRM
            pill.background = pillBackground(if (orange) 0xFFFF8A00.toInt() else 0xF2111116.toInt(), dp(26))
            status.setTextColor(if (orange) Color.BLACK else 0xFFB8B8C0.toInt())
            if (orange) transcript.setTextColor(Color.BLACK) else transcript.setTextColor(Color.WHITE)
            if (state != State.CONFIRM && confirmVisible) hideConfirmInternal()
            if (state == State.ERROR) {
                val clear = Runnable {
                    errorClearRunnable = null
                    if (currentState == State.ERROR) {
                        currentState = State.DONE
                        (dot.background?.mutate() as? GradientDrawable)?.setColor(State.DONE.color)
                        status.text = State.DONE.status
                        status.setTextColor(0xFFB8B8C0.toInt())
                    }
                }
                errorClearRunnable = clear
                main.postDelayed(clear, ERROR_AUTO_CLEAR_MS)
            }
        }
    }

    /** Clears stale error/badge/answer UI immediately when live speech or a new listen starts. */
    fun onNewSpeechStarted(partialText: String? = null) {
        main.post {
            errorClearRunnable?.let { main.removeCallbacks(it) }
            errorClearRunnable = null
            currentState = State.LISTENING
            (dot.background?.mutate() as? GradientDrawable)?.setColor(State.LISTENING.color)
            status.text = State.LISTENING.status
            status.setTextColor(0xFFB8B8C0.toInt())
            transcript.setTextColor(Color.WHITE)
            badge.text = ""
            badge.visibility = View.GONE
            clearAnswerInternal()
            if (partialText != null) {
                transcript.text = partialText
                transcript.visibility = if (partialText.isBlank()) View.GONE else View.VISIBLE
            }
        }
    }

    fun showTranscript(text: String) {
        main.post {
            transcript.text = text
            transcript.visibility = if (text.isBlank()) View.GONE else View.VISIBLE
        }
    }

    fun showAnswer(text: String, append: Boolean = false) {
        main.post {
            val next = if (append) answerText.text.toString() + text else text
            answerText.text = next
            val visible = next.isNotBlank()
            answerScroll.visibility = if (visible) View.VISIBLE else View.GONE
            if (!visible) return@post
            val lp = answerScroll.layoutParams
            if (lp.height != ViewGroup.LayoutParams.WRAP_CONTENT) {
                lp.height = ViewGroup.LayoutParams.WRAP_CONTENT
                answerScroll.layoutParams = lp
            }
            answerScroll.post {
                val maxHeight = dp(240)
                if (answerScroll.height > maxHeight) {
                    val params = answerScroll.layoutParams
                    params.height = maxHeight
                    answerScroll.layoutParams = params
                }
                // New answers start at the top so the user reads from the beginning.
                answerScroll.fullScroll(if (append) View.FOCUS_DOWN else View.FOCUS_UP)
            }
        }
    }

    fun clearAnswer() {
        main.post { clearAnswerInternal() }
    }

    private fun clearAnswerInternal() {
        answerText.text = ""
        answerScroll.visibility = View.GONE
        val lp = answerScroll.layoutParams
        if (lp.height != ViewGroup.LayoutParams.WRAP_CONTENT) {
            lp.height = ViewGroup.LayoutParams.WRAP_CONTENT
            answerScroll.layoutParams = lp
        }
    }

    fun showConfirm(prompt: String, countdownSeconds: Int? = null) {
        main.post {
            confirmVisible = true
            confirmPrompt.text = if (countdownSeconds != null) "$prompt (${countdownSeconds}s)" else prompt
            confirmRow.visibility = View.VISIBLE
            setState(State.CONFIRM, "Waiting for approval", "")
            confirmPrompt.setTextColor(Color.WHITE)
        }
    }

    fun updateConfirmCountdown(prompt: String, seconds: Int?) {
        main.post {
            if (!confirmVisible) return@post
            confirmPrompt.text = if (seconds != null) "$prompt (${seconds}s)" else prompt
        }
    }

    fun hideConfirm() {
        main.post { hideConfirmInternal() }
    }

    private fun hideConfirmInternal() {
        confirmVisible = false
        confirmRow.visibility = View.GONE
    }

    private fun collapseTypingForMic() {
        typing = false
        val hide = {
            inputRow.visibility = View.GONE
            applyPillFlags()
            runCatching {
                val imm = ax.getSystemService(InputMethodManager::class.java)
                imm?.hideSoftInputFromWindow(column.windowToken, 0)
            }
            input.clearFocus()
        }
        if (Looper.myLooper() == Looper.getMainLooper()) hide() else main.post(hide)
    }

    private fun submitInput() {
        val text = input.text?.toString()?.trim().orEmpty()
        input.setText("")
        listener?.onOverlayInteract()
        val hasText = text.isNotEmpty()
        setTyping(false, notifyListener = !hasText)
        if (hasText) listener?.onOverlayText(text)
    }

    fun toggleTyping() = setTyping(!typing)

    /** Make the pill pass touches through to the app while the agent dispatches gestures. */
    fun setPassthrough(value: Boolean) {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            passthrough = value
            applyPillFlags()
        } else {
            main.post {
                passthrough = value
                applyPillFlags()
            }
        }
    }

    private fun applyPillFlags() {
        val baseFlags = WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN
        pillParams.flags = when {
            passthrough -> baseFlags or WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                (if (typing) 0 else WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE)
            typing -> baseFlags or WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL
            else -> baseFlags or WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
        }
        runCatching { wm.updateViewLayout(column, pillParams) }
    }

    fun setTyping(value: Boolean, notifyListener: Boolean = true) {
        main.post {
            if (value == typing) return@post
            if (value && !confirmVisible) {
                // Nothing blocks typing; the keyboard is optional for confirm taps.
            }
            typing = value
            inputRow.visibility = if (value) View.VISIBLE else View.GONE
            applyPillFlags()
            if (notifyListener) listener?.onTypingChanged(value)
            if (value) {
                input.requestFocus()
                input.postDelayed({
                    val imm = ax.getSystemService(InputMethodManager::class.java)
                    // Preserve implicit-show semantics for the inline overlay editor.
                    @Suppress("DEPRECATION")
                    imm?.showSoftInput(input, InputMethodManager.SHOW_IMPLICIT)
                }, 60)
            } else {
                runCatching {
                    val imm = ax.getSystemService(InputMethodManager::class.java)
                    imm?.hideSoftInputFromWindow(column.windowToken, 0)
                }
                input.clearFocus()
            }
        }
    }

    fun showTapRing(x: Float, y: Float) = feedback.showTapRing(x, y)
    fun flashNode(rect: RectF) = feedback.flashNode(rect)
    fun showGuide(rect: RectF, label: String) = feedback.showGuide(rect, label)
    fun clearFeedback() {
        hideTargetHighlight()
        feedback.clear()
    }

    /** True only when the anti-occlusion Target Highlight HUD is completely hidden/removed. */
    fun isCaptureSafe(): Boolean = hudState == HudState.HIDDEN

    /**
     * Renders a hollow 3 dp stroke TYPE_APPLICATION_OVERLAY rect sized to [rect] with
     * FLAG_NOT_FOCUSABLE | FLAG_NOT_TOUCHABLE | FLAG_LAYOUT_IN_SCREEN | FLAG_LAYOUT_NO_LIMITS.
     * Falls back cleanly to FeedbackView when window attachment is unavailable (tests / missing overlay perm).
     */
    fun showTargetHighlight(rect: RectF) {
        val show = Runnable {
            hideTargetHighlightImmediate()
            val strokePx = dp(3).coerceAtLeast(1)
            val view = object : View(ax) {
                private val paint = android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG).apply {
                    style = android.graphics.Paint.Style.STROKE
                    strokeWidth = strokePx.toFloat()
                    color = 0xFF34C759.toInt()
                }
                override fun onDraw(canvas: android.graphics.Canvas) {
                    val half = strokePx / 2f
                    canvas.drawRoundRect(
                        half, half, width - half, height - half,
                        dp(6).toFloat(), dp(6).toFloat(), paint,
                    )
                }
            }
            if (attachToWindow) {
                val params = WindowManager.LayoutParams(
                    rect.width().roundToInt().coerceAtLeast(dp(12)),
                    rect.height().roundToInt().coerceAtLeast(dp(12)),
                    WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
                    WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                        WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                        WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                        WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
                    PixelFormat.TRANSLUCENT,
                ).apply {
                    gravity = Gravity.TOP or Gravity.START
                    x = rect.left.roundToInt()
                    y = rect.top.roundToInt()
                }
                val added = runCatching { wm.addView(view, params); true }.getOrDefault(false)
                if (added) {
                    targetHudView = view
                    hudState = HudState.VISIBLE
                    return@Runnable
                }
            }
            feedback.flashNode(rect)
            hudState = HudState.VISIBLE
        }
        if (Looper.myLooper() == Looper.getMainLooper()) show.run() else main.post(show)
    }

    fun hideTargetHighlight() {
        if (Looper.myLooper() == Looper.getMainLooper()) hideTargetHighlightImmediate()
        else main.post { hideTargetHighlightImmediate() }
    }

    private fun hideTargetHighlightImmediate() {
        val existing = targetHudView
        targetHudView = null
        if (existing != null) {
            runCatching { wm.removeViewImmediate(existing) }
        }
        hudState = HudState.HIDDEN
    }

    /**
     * Mandatory anti-occlusion sequence:
     * show 3 dp hollow rect (250 ms) -> remove/hide (`hudState == HIDDEN`) -> wait 1 VSYNC (16 ms) -> tap.
     */
    suspend fun showTargetHighlightAndWaitClear(rect: RectF, durationMs: Long = TARGET_HIGHLIGHT_MS) {
        showTargetHighlight(rect)
        kotlinx.coroutines.delay(durationMs)
        hideTargetHighlight()
        kotlinx.coroutines.delay(VSYNC_SETTLE_MS)
    }

    fun isTyping(): Boolean = typing

    /** Hide the floating pill briefly so screen captures contain only the target app. */
    fun setHiddenForCapture(hidden: Boolean) {
        main.post {
            if (hidden) hideTargetHighlightImmediate()
            column.visibility = if (hidden) View.INVISIBLE else View.VISIBLE
        }
    }

    override fun close() {
        listener = null
        errorClearRunnable?.let { main.removeCallbacks(it) }
        errorClearRunnable = null
        main.removeCallbacksAndMessages(null)
        clearFeedback()
        if (attachToWindow) {
            runCatching { wm.removeViewImmediate(column) }
            runCatching { wm.removeViewImmediate(feedback) }
        }
    }
}
