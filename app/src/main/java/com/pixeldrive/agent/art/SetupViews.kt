// PixelDrive setup artwork.
// SPDX-License-Identifier: Apache-2.0
package com.pixeldrive.agent.art

import android.animation.ValueAnimator
import android.app.ActivityManager
import android.content.Context
import android.graphics.Color
import android.graphics.Canvas
import android.graphics.Outline
import android.graphics.Paint
import android.graphics.RadialGradient
import android.graphics.Shader
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.text.LineBreaker
import android.media.AudioManager
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.TextPaint
import android.text.method.LinkMovementMethod
import android.text.style.CharacterStyle
import android.view.Gravity
import android.view.accessibility.AccessibilityNodeInfo
import android.view.View
import android.view.ViewOutlineProvider
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.view.animation.OvershootInterpolator
import android.widget.*
import androidx.core.net.toUri
import com.pixeldrive.agent.R
import kotlin.math.roundToInt

internal fun Context.dp(value: Int) = (resources.displayMetrics.density * value).roundToInt()
private val ink = 0xffe6e6e6.toInt()
private val muted = 0xffa1a1a6.toInt()

// MainActivity already accounts for the system bars and display cutout.
private fun View.setPagePadding(top: Int = 0) {
    val side = context.dp(30)
    setPadding(side, top, side, context.dp(24))
}

private fun Context.label(words: CharSequence, size: Int = 15, color: Int = muted, weight: Int = 500) =
    TextView(this).apply {
        text = words
        textSize = size.toFloat()
        gravity = Gravity.CENTER
        includeFontPadding = false
        setTextColor(color)
        setLineSpacing(dp(2).toFloat(), 1f)
        typeface = Typeface.create(Typeface.DEFAULT, weight, false)
        breakStrategy = LineBreaker.BREAK_STRATEGY_BALANCED
    }

private fun Context.title(words: CharSequence) = label(words, 24, ink).apply {
    letterSpacing = -.008f
    isAccessibilityHeading = true
    minimumHeight = lineHeight
}

private fun Context.pill(words: String, primary: Boolean = true, tap: () -> Unit) =
    object : Button(this) {
        override fun setPressed(pressed: Boolean) {
            super.setPressed(pressed)
            val scale = if (pressed) .97f else 1f
            animate().scaleX(scale).scaleY(scale).alpha(if (pressed) .85f else 1f)
                .setInterpolator(if (pressed) null else OvershootInterpolator())
                .setDuration(if (pressed) 80 else 200).start()
        }
    }.apply {
        text = words
        isAllCaps = false
        textSize = 17f
        letterSpacing = 0f
        includeFontPadding = false
        gravity = Gravity.CENTER
        typeface = Typeface.create(Typeface.DEFAULT, 600, false)
        minimumHeight = dp(60)
        setPadding(dp(16), dp(12), dp(16), dp(12))
        filterTouchesWhenObscured = true
        stateListAnimator = null
        setTextColor(if (primary) Color.BLACK else ink)
        background = GradientDrawable().apply {
            cornerRadius = dp(100).toFloat()
            setColor(if (primary) Color.WHITE else 0xff262626.toInt())
        }
        setOnClickListener { tap() }
    }

private fun Context.supportsArt() =
    getSystemService(ActivityManager::class.java)!!.deviceConfigurationInfo.reqGlEsVersion >= 0x30000

private fun Context.still() = ImageView(this).apply {
    setImageResource(R.drawable.cursor)
    importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
}

/** Keep the pouch, floor and landing point fixed while the introduction fades in. */
internal class WelcomeView(context: Context, opened: Boolean, private val next: () -> Unit) :
    LinearLayout(context), DriveView.Listener {
    private fun introLine(text: CharSequence) = context.title(text).apply {
        visibility = INVISIBLE
        accessibilityLiveRegion = ACCESSIBILITY_LIVE_REGION_POLITE
    }

    // The nOS “Take me home.” highlight breathes from the tear dot's blue toward white.
    private val glow = object : CharacterStyle() {
        var light = 1f

        override fun updateDrawState(paint: TextPaint) {
            val blue = SetupTokens.COLOR_TEAR_DOT
            fun tint(channel: Int) = (channel + (255 - channel) * .38f * light).toInt()
            paint.color = Color.rgb(tint(Color.red(blue)), tint(Color.green(blue)), tint(Color.blue(blue)))
            val shadow = Color.argb((145 * light).toInt(), Color.red(blue), Color.green(blue), Color.blue(blue))
            paint.setShadowLayer(.16f * paint.textSize, 0f, 0f, shadow)
        }
    }
    private val greeting = introLine(context.getString(R.string.greeting))
    private val description = introLine(SpannableStringBuilder()
        .append("You can ask me to do anything on your phone and I can do it ")
        .append("really, really fast.", glow, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE))
    private val pulse = ValueAnimator.ofFloat(1f, 0f).apply {
        duration = 1600L
        repeatMode = ValueAnimator.REVERSE
        repeatCount = ValueAnimator.INFINITE
        addUpdateListener {
            glow.light = it.animatedValue as Float
            description.invalidate()
        }
    }
    private val copy = LinearLayout(context).apply {
        orientation = VERTICAL
        setPadding(context.dp(20), 0, context.dp(20), 0)
        addView(greeting, MATCH_PARENT, WRAP_CONTENT)
        addView(description, LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { topMargin = context.dp(24) })
    }
    private val words = ScrollView(context).apply {
        visibility = INVISIBLE
        addView(copy)
    }
    private val hint = context.label("Drag the blue dot to open the pouch").apply {
        minimumHeight = context.dp(48)
        gravity = Gravity.CENTER_HORIZONTAL or Gravity.BOTTOM
    }
    private val action = context.pill("Next", tap = next).apply { visibility = INVISIBLE }
    private val still = context.still()
    private var art: DriveView? = null
    private var ready = false
    var unwrapped = opened
        private set

    private val stage = object : FrameLayout(context) {
        override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
            super.onLayout(changed, l, t, r, b)
            val gap = minOf(height / 10, context.dp(37))
            val y = maxOf(height / 4 + gap, minOf((this@WelcomeView.height - greeting.lineHeight) / 2,
                height - copy.height - gap))
            words.layout(0, y, width, minOf(height - context.dp(10), y + copy.height))
            val size = minOf(context.dp(132), width / 2, y - gap)
            val bottom = y - gap
            art?.position(bottom - size * .5f, size.toFloat())
            val x = (width - size) / 2
            still.layout(x, bottom - size, x + size, bottom)
        }
    }

    init {
        orientation = VERTICAL
        addView(stage, LayoutParams(MATCH_PARENT, context.dp(180), 1f))
        val foot = FrameLayout(context)
        foot.setPagePadding()
        foot.addView(hint, FrameLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.BOTTOM))
        foot.addView(action, FrameLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.BOTTOM))
        addView(foot, MATCH_PARENT, WRAP_CONTENT)
        stage.addView(words, MATCH_PARENT, MATCH_PARENT)
        if (context.supportsArt()) {
            val surface = DriveView(context, DriveView.Scene.WELCOME, this)
            art = surface
            stage.addView(surface, 0, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
            hint.setOnClickListener { surface.performClick() }
            if (opened) surface.rest()
        } else failed()
        for (target in listOf(stage, copy)) {
            target.setOnClickListener { if (ready) next() else art?.advanceIntro() }
            target.importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
        }
    }

    override fun failed() {
        art?.let(stage::removeView)
        art = null
        stage.addView(still, 0, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
        unwrapped = true
        reveal(UnwrapMotion.READ)
    }

    override fun onVisibilityAggregated(isVisible: Boolean) {
        super.onVisibilityAggregated(isVisible)
        if (isVisible) startGlow() else pulse.cancel()
    }

    private fun startGlow() {
        if (description.isShown && !pulse.isStarted && ValueAnimator.areAnimatorsEnabled()) pulse.start()
    }

    override fun progress(motion: UnwrapMotion) {
        if (!unwrapped) {
            unwrapped = true
            hint.animate().alpha(0f).setDuration(210).start()
        }
        if (motion.introTime() >= 0) reveal(motion.introTime())
    }

    private fun reveal(ms: Float) {
        fun fade(v: View, cue: Float) {
            v.alpha = UnwrapMotion.ease(cue, cue + SetupTokens.REVEAL_MS, ms)
            if (v.alpha > 0) v.visibility = VISIBLE
        }
        hint.visibility = INVISIBLE
        words.visibility = VISIBLE
        fade(greeting, UnwrapMotion.HI)
        fade(description, UnwrapMotion.DESCRIPTION)
        startGlow()
        fade(action, UnwrapMotion.BUTTON)
        ready = ms >= UnwrapMotion.BUTTON
    }

    override fun onDetachedFromWindow() {
        pulse.cancel()
        super.onDetachedFromWindow()
    }
}

private fun Context.illustration(scene: DriveView.Scene) = FrameLayout(this).apply {
    fun fallback() {
        removeAllViews()
        if (scene == DriveView.Scene.HOME) setBackgroundResource(R.drawable.widget_button)
        val size = dp(if (scene == DriveView.Scene.HOME) 84 else 112)
        val gravity = if (scene == DriveView.Scene.HOME) Gravity.TOP or Gravity.CENTER_HORIZONTAL else Gravity.CENTER
        addView(still(), FrameLayout.LayoutParams(size, size, gravity).apply {
            if (scene == DriveView.Scene.HOME) topMargin = dp(32)
        })
    }
    if (supportsArt()) {
        addView(DriveView(context, scene, object : DriveView.Listener {
            override fun progress(motion: UnwrapMotion) {}
            override fun failed() = fallback()
        }), MATCH_PARENT, MATCH_PARENT)
    } else fallback()
}

/** The two account and access steps share nOS's title, interactive stage and footer. */
internal class SetupView(
    context: Context, access: Boolean, back: () -> Unit, private val primary: () -> Unit, skip: () -> Unit
) : LinearLayout(context) {
    private val heading = context.title("")
    private val detail = context.label("").apply { accessibilityLiveRegion = ACCESSIBILITY_LIVE_REGION_POLITE }
    private val action = context.pill("", tap = primary)
    private val later = context.pill("Skip for now", false, skip)
    private val center: FrameLayout

    init {
        orientation = VERTICAL
        setPagePadding(top = context.dp(4))
        addView(ImageButton(context).apply {
            setImageResource(R.drawable.back)
            contentDescription = "Back"
            background = null
            setOnClickListener { back() }
        }, LayoutParams(context.dp(48), context.dp(48)).apply { marginStart = -context.dp(18) })
        addView(heading, MATCH_PARENT, WRAP_CONTENT)
        val kind = if (access) DriveView.Scene.ACCESS else DriveView.Scene.SIGN_IN
        center = object : FrameLayout(context) {
            override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
                super.onMeasure(widthMeasureSpec, heightMeasureSpec)
                if (getChildAt(0) is VideoView) return
                val side = minOf(context.dp(if (access) 344 else 280), measuredWidth, measuredHeight)
                val exact = MeasureSpec.makeMeasureSpec(side, MeasureSpec.EXACTLY)
                getChildAt(0).measure(exact, exact)
            }
        }
        center.addView(context.illustration(kind), FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT, Gravity.CENTER))
        addView(center, LayoutParams(MATCH_PARENT, context.dp(180), 1f))
        addView(detail, LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = context.dp(20) })
        addView(action, MATCH_PARENT, WRAP_CONTENT)
        addView(later, LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { topMargin = context.dp(12) })
    }

    fun showAccessHelp(retrying: Boolean, appInfo: () -> Unit, guide: () -> Unit) {
        detail.setTextColor(ink)
        detail.textSize = 17f
        val playingGuide = center.getChildAt(0) is VideoView
        if (retrying) {
            if (playingGuide) {
                center.removeAllViews()
                center.addView(context.illustration(DriveView.Scene.ACCESS),
                    FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT, Gravity.CENTER))
            }
            show(context.getString(R.string.retry_title), context.getText(R.string.retry_help),
                context.getString(R.string.open_accessibility), canSkip = true)
            action.setOnClickListener { primary() }
            later.background = null
            later.setTextColor(muted)
            later.textSize = 15f
            later.setText(R.string.still_blocked)
            later.setOnClickListener { guide() }
        } else {
            if (!playingGuide) addGuideVideo()
            show(context.getString(R.string.access_help_title), context.getText(R.string.access_help),
                context.getString(R.string.open_app_info))
            action.setOnClickListener { appInfo() }
        }
    }

    private fun addGuideVideo() {
        center.removeAllViews()
        center.addView(object : VideoView(context) {
            override fun onVisibilityAggregated(isVisible: Boolean) {
                super.onVisibilityAggregated(isVisible)
                if (isVisible) start() else pause()
            }
        }.apply {
            importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
            outlineProvider = object : ViewOutlineProvider() {
                override fun getOutline(view: View, outline: Outline) {
                    outline.setRoundRect(0, 0, view.width, view.height, context.dp(20).toFloat())
                }
            }
            clipToOutline = true
            setAudioFocusRequest(AudioManager.AUDIOFOCUS_NONE)
            setOnPreparedListener { it.isLooping = true }
            setOnErrorListener { _, _, _ ->
                // Keep the written instructions and Settings shortcut usable.
                visibility = GONE
                true
            }
            setVideoURI("android.resource://${context.packageName}/${R.raw.allow_restricted_settings}".toUri())
        }, FrameLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT, Gravity.CENTER))
    }

    fun show(title: String, body: CharSequence, button: String, canSkip: Boolean = false, busy: Boolean = false) {
        heading.text = title
        detail.text = body
        action.text = button
        action.isEnabled = !busy
        action.alpha = if (busy) .6f else 1f
        later.visibility = if (canSkip) VISIBLE else GONE
    }
}

/** Reuse the setup artwork and controls, with a small lock attached to the mascot. */
private class PixelDriveAccessView(context: Context, switch: () -> Unit) :
    LinearLayout(context) {
    private val detail = context.label("").apply { accessibilityLiveRegion = ACCESSIBILITY_LIVE_REGION_POLITE }
    private val action = context.pill(context.getString(R.string.continue_action), tap = switch)

    init {
        orientation = VERTICAL
        gravity = Gravity.CENTER_HORIZONTAL
        setPadding(context.dp(30), 0, context.dp(30), 0)
        val side = context.dp(204)
        addView(AccessArt(context), side, side)
        addView(context.title(context.getString(R.string.pixeldrive_access_title)), MATCH_PARENT, WRAP_CONTENT)
        addView(detail, LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { topMargin = context.dp(10) })
        addView(action, LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply {
            topMargin = context.dp(24)
            action.setPadding(context.dp(28), context.dp(12), context.dp(28), context.dp(12))
        })
    }

    fun show(signing: Boolean, finishing: Boolean, canResume: Boolean, error: String?) {
        detail.text = if (signing && !finishing) "Finish sign-in in your browser, then return here." else error
        detail.visibility = if (detail.text.isEmpty()) GONE else VISIBLE
        action.text = when {
            finishing -> "Finishing sign-in…"
            !signing -> context.getString(R.string.continue_action)
            canResume -> "Continue sign-in"
            else -> "Opening sign-in…"
        }
        action.isEnabled = !signing || canResume
        action.alpha = if (action.isEnabled) 1f else .6f
    }
}

private class AccessArt(context: Context) : View(context) {
    private val joy = requireNotNull(context.getDrawable(R.drawable.cursor)).apply { setBounds(53, 61, 175, 183) }
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val glow = RadialGradient(120f, 120f, 120f, 0x663678ff, Color.TRANSPARENT, Shader.TileMode.CLAMP)

    override fun onDraw(canvas: Canvas) = with(canvas) {
        save()
        scale(this@AccessArt.width / 240f, this@AccessArt.height / 240f)
        paint.style = Paint.Style.FILL
        paint.shader = glow
        drawCircle(120f, 120f, 120f, paint)
        paint.shader = null
        save()
        rotate(-9f, 114f, 122f)
        joy.draw(this)
        restore()
        paint.color = 0xff408bff.toInt()
        drawCircle(159f, 153f, 25f, paint)
        paint.color = Color.WHITE
        drawRoundRect(149f, 150f, 169f, 165f, 4f, 4f, paint)
        paint.strokeWidth = 3.6f
        paint.style = Paint.Style.STROKE
        drawRoundRect(153f, 141f, 165f, 158f, 6f, 6f, paint)
        restore()
    }
}

internal class HomeView(context: Context, start: () -> Unit, options: (View) -> Unit) :
    FrameLayout(context) {
    private val art = context.illustration(DriveView.Scene.HOME)
    private val control = FrameLayout(context)
    private var access: PixelDriveAccessView? = null
    private val footer = LinearLayout(context)
    private val status = context.label("").apply { accessibilityLiveRegion = ACCESSIBILITY_LIVE_REGION_POLITE }
    private val menu = ImageButton(context).apply {
        setImageResource(R.drawable.more)
        setBackgroundResource(R.drawable.more_background)
        contentDescription = context.getString(R.string.more_options)
        filterTouchesWhenObscured = true
        setOnClickListener { options(it) }
    }
    private val button = object : Button(context) {
        override fun onInitializeAccessibilityNodeInfo(info: AccessibilityNodeInfo) {
            super.onInitializeAccessibilityNodeInfo(info)
            if (isLongClickable) info.addAction(AccessibilityNodeInfo.AccessibilityAction(
                AccessibilityNodeInfo.ACTION_LONG_CLICK, context.getString(R.string.more_options)))
        }

        override fun setPressed(pressed: Boolean) {
            super.setPressed(pressed)
            val scale = if (pressed) .94f else 1f
            (parent as? View)?.animate()?.scaleX(scale)?.scaleY(scale)
                ?.setInterpolator(if (pressed) null else OvershootInterpolator())
                ?.setDuration(if (pressed) 80 else 240)?.start()
        }
    }.apply {
        background = null
        isAllCaps = false
        letterSpacing = -.02f
        includeFontPadding = false
        stateListAnimator = null
        setTextColor(Color.WHITE)
        textSize = 19f
        typeface = Typeface.create(Typeface.DEFAULT, 600, false)
        gravity = Gravity.CENTER_HORIZONTAL or Gravity.BOTTOM
        setPadding(0, 0, 0, context.dp(18))
        filterTouchesWhenObscured = true
        setOnClickListener { start() }
        setOnLongClickListener { options(menu); true }
    }

    init {
        val size = context.dp(144)
        addView(menu, LayoutParams(context.dp(48), context.dp(48), Gravity.TOP or Gravity.END).apply {
            topMargin = context.dp(8)
            marginEnd = context.dp(14)
        })
        control.addView(art, MATCH_PARENT, MATCH_PARENT)
        control.addView(button, MATCH_PARENT, MATCH_PARENT)
        addView(control, LayoutParams(size, size, Gravity.CENTER))
        status.setPadding(context.dp(20), 0, context.dp(20), 0)
        addView(status, MATCH_PARENT, WRAP_CONTENT)
        footer.apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_HORIZONTAL
            setPagePadding()
            addView(context.label("100% on-device · No network", color = ink, weight = 600).apply {
                minimumHeight = context.dp(48)
                gravity = Gravity.CENTER
            }, WRAP_CONTENT, WRAP_CONTENT)
            addView(context.label(context.getText(R.string.home_credit), size = 14).apply {
                // Match the bottom baseline of the standard setup captions.
                setLastBaselineToBottomHeight(status.paint.fontMetricsInt.descent)
                setLinkTextColor(ink)
                movementMethod = LinkMovementMethod.getInstance()
            })
        }
        addView(footer, LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.BOTTOM))
    }

    // Keep the button centered unless the footer or a multi-line error would overlap it.
    override fun onMeasure(widthSpec: Int, heightSpec: Int) {
        super.onMeasure(widthSpec, heightSpec)
        val required = (access?.measuredHeight ?: control.measuredHeight) +
            (if (access == null) status.measuredHeight else 0) + footer.measuredHeight + context.dp(96)
        if (measuredHeight < required) super.onMeasure(widthSpec, MeasureSpec.makeMeasureSpec(required, MeasureSpec.EXACTLY))
    }

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        super.onLayout(changed, l, t, r, b)
        access?.let {
            // Center the visible artwork and controls between the menu and footer.
            // The top 52dp of the illustration is just the glow.
            val top = (menu.bottom + footer.top - it.height - context.dp(52)) / 2
            it.offsetTopAndBottom(top - it.top)
            return
        }
        val room = footer.top - status.measuredHeight - context.dp(32)
        control.offsetTopAndBottom(minOf(0, room - control.bottom))
        status.offsetTopAndBottom(control.bottom + context.dp(16) - status.top)
    }

    fun showAccessDenied(signing: Boolean, finishing: Boolean, canResume: Boolean, error: String?, switch: () -> Unit) {
        control.visibility = GONE
        status.visibility = GONE
        menu.visibility = if (signing) INVISIBLE else VISIBLE
        val panel = access ?: PixelDriveAccessView(context, switch).also {
            access = it
            addView(it, LayoutParams(MATCH_PARENT, WRAP_CONTENT, Gravity.CENTER))
        }
        panel.show(signing, finishing, canResume, error)
    }

    fun show(live: Boolean, pending: Boolean, message: String, addWidget: (() -> Unit)? = null) {
        access?.let {
            removeView(it)
            access = null
            control.visibility = VISIBLE
        }
        (art.getChildAt(0) as? DriveView)?.setLive(live)
        button.text = if (live) "Stop" else "Start"
        button.contentDescription = context.getString(if (live) R.string.stop_session else R.string.start_voice)
        button.isEnabled = live || !pending
        button.isLongClickable = !live && !pending
        menu.visibility = if (live || pending) INVISIBLE else VISIBLE
        if (addWidget != null && !live && !pending && message.isEmpty()) {
            status.setText(R.string.add_widget)
            status.setTextColor(0xff67b3ff.toInt())
            status.minimumHeight = context.dp(48)
            status.setOnClickListener { addWidget() }
            status.isFocusable = true
            status.visibility = VISIBLE
        } else {
            status.setOnClickListener(null)
            status.isClickable = false
            status.isFocusable = false
            status.minimumHeight = 0
            status.setTextColor(muted)
            status.text = message
            status.visibility = if (message.isEmpty()) GONE else VISIBLE
        }
    }
}
