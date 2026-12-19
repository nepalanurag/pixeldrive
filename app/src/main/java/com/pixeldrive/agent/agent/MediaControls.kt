package com.pixeldrive.agent.agent

import android.media.AudioAttributes
import android.view.KeyEvent

/** Universal media-key mapping plus vertical-feed gesture fallbacks. */
object MediaControls {
    fun keyCode(action: MediaAction): Int = when (action) {
        MediaAction.PLAY -> KeyEvent.KEYCODE_MEDIA_PLAY
        MediaAction.PAUSE -> KeyEvent.KEYCODE_MEDIA_PAUSE
        MediaAction.PLAY_PAUSE -> KeyEvent.KEYCODE_MEDIA_PLAY_PAUSE
        MediaAction.NEXT -> KeyEvent.KEYCODE_MEDIA_NEXT
        MediaAction.PREVIOUS -> KeyEvent.KEYCODE_MEDIA_PREVIOUS
    }

    fun blindFallback(app: BlindApp?, action: MediaAction): BlindGesture? {
        if (app == null) return null
        val blindAction = when (action) {
            MediaAction.PLAY, MediaAction.PAUSE, MediaAction.PLAY_PAUSE -> BlindAction.PAUSE
            MediaAction.NEXT -> BlindAction.NEXT
            MediaAction.PREVIOUS -> BlindAction.PREVIOUS
        }
        return BlindAppPolicy.gestureFor(app, blindAction)
    }

    /**
     * Combine platform signals into "did a media session handle the key?".
     * `activeSessionPackages` is non-null only when the platform answered the session
     * query. Otherwise, music/speech/movie playback implies a media app session, while
     * a vertical feed's own video player uses CONTENT_TYPE_UNKNOWN. YouTube Shorts runs
     * inside YouTube, which has a media session, so it is never double-advanced.
     */
    fun sessionHandledFrom(
        activeSessionPackages: List<String>?,
        playbackContentTypes: List<Int>,
        foregroundApp: BlindApp?,
        musicActive: Boolean,
    ): Boolean? {
        if (activeSessionPackages != null) return activeSessionPackages.isNotEmpty()
        if (playbackContentTypes.isNotEmpty()) {
            val mediaLike = setOf(
                AudioAttributes.CONTENT_TYPE_MUSIC,
                AudioAttributes.CONTENT_TYPE_SPEECH,
                AudioAttributes.CONTENT_TYPE_MOVIE,
            )
            if (playbackContentTypes.any { it in mediaLike }) return true
            if (foregroundApp == BlindApp.YOUTUBE_SHORTS) return true
            return false
        }
        return if (musicActive) null else false
    }

    /**
     * After a media key is dispatched, decide whether a vertical-feed gesture is still
     * needed. The media key always runs first; a fallback only happens in blind video
     * feeds when no media session handled the key.
     */
    fun shouldFallback(
        action: MediaAction,
        app: BlindApp?,
        activeBefore: Boolean,
        activeAfter: Boolean,
        sessionHandled: Boolean?,
    ): Boolean {
        if (app == null) return false
        return when (action) {
            MediaAction.PLAY -> !activeBefore && !activeAfter
            MediaAction.PAUSE -> activeBefore && activeAfter
            MediaAction.PLAY_PAUSE -> activeBefore == activeAfter
            MediaAction.NEXT, MediaAction.PREVIOUS -> when {
                sessionHandled != null -> !sessionHandled
                activeBefore != activeAfter -> false
                !activeBefore && !activeAfter -> true
                // Audio is active and no session probe answered: do not risk a double advance.
                else -> false
            }
        }
    }
}

data class MediaOutcome(
    val dispatched: Boolean,
    val fallback: BlindGesture?,
    val sessionHandled: Boolean?,
)

/**
 * Runs one universal media command: dispatch the media key first, then optionally
 * fall back to a tap/swipe gesture in a vertical video feed.
 */
class MediaControlRunner(
    private val foregroundApp: () -> BlindApp?,
    private val isMusicActive: () -> Boolean,
    private val dispatchKeyEvent: (keyCode: Int, keyAction: Int) -> Boolean,
    private val sessionHandled: () -> Boolean? = { null },
    private val fallback: (BlindGesture) -> Unit,
    private val sleepMs: (Long) -> Unit = { Thread.sleep(it) },
) {
    fun execute(action: MediaAction): MediaOutcome {
        val app = foregroundApp()
        val activeBefore = if (app != null) isMusicActive() else false
        val keyCode = MediaControls.keyCode(action)
        val down = dispatchKeyEvent(keyCode, KeyEvent.ACTION_DOWN)
        val up = dispatchKeyEvent(keyCode, KeyEvent.ACTION_UP)
        val dispatched = down && up
        if (app == null || !dispatched) {
            return MediaOutcome(dispatched, null, null)
        }
        val isPlayPause = action == MediaAction.PLAY ||
            action == MediaAction.PAUSE ||
            action == MediaAction.PLAY_PAUSE
        val handled = if (isPlayPause) null else sessionHandled()
        var activeAfter = activeBefore
        if (isPlayPause) {
            activeAfter = isMusicActive()
            if (activeAfter == activeBefore) {
                // Give the media session a moment to react before falling back to a tap.
                sleepMs(30)
                activeAfter = isMusicActive()
            }
        } else if (handled == null) {
            // No session probe answered: sample playback state after a short beat.
            sleepMs(30)
            activeAfter = isMusicActive()
        }
        val gesture = if (MediaControls.shouldFallback(action, app, activeBefore, activeAfter, handled)) {
            MediaControls.blindFallback(app, action)
        } else null
        if (gesture != null) fallback(gesture)
        return MediaOutcome(dispatched, gesture, handled)
    }
}
