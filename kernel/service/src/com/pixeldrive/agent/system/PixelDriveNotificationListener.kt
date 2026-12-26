package com.pixeldrive.agent.system

import android.app.Notification
import android.app.PendingIntent
import android.app.RemoteInput
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.media.session.MediaController
import android.media.session.MediaSession
import android.media.session.MediaSessionManager
import android.media.session.PlaybackState
import android.os.Bundle
import android.provider.Settings
import android.service.notification.NotificationListenerService
import android.service.notification.StatusBarNotification
import android.util.Log
import com.pixeldrive.agent.agent.ActionKind
import com.pixeldrive.agent.agent.ConfirmationPolicy
import java.util.concurrent.ConcurrentHashMap

/** Read-only snapshot of an active messaging notification supporting inline RemoteInput reply. */
data class ReplyableMessage(
    val key: String,
    val packageName: String,
    val title: String,
    val text: String,
    val timestamp: Long,
    val actionTitle: String,
)

/**
 * Lightweight NotificationListenerService providing:
 *  1) Active MediaController lookup so VoiceEngine can pause playing media on barge-in
 *     and resume only sessions PixelDrive paused.
 *  2) Read-only cache of active messaging notifications exposing RemoteInput replies
 *     (checking both notification.actions and WearableExtender.actions), plus a
 *     ConfirmationPolicy-gated inline reply helper.
 *
 * Degrades gracefully with empty results when notification-listener access is not granted.
 */
class PixelDriveNotificationListener : NotificationListenerService() {

    override fun onListenerConnected() {
        super.onListenerConnected()
        instance = this
        Log.i(TAG, "NotificationListener connected")
        runCatching {
            activeNotifications?.forEach { cacheIfReplyable(it) }
        }
    }

    override fun onListenerDisconnected() {
        replyCache.clear()
        if (instance === this) instance = null
        Log.i(TAG, "NotificationListener disconnected")
        super.onListenerDisconnected()
    }

    override fun onNotificationPosted(sbn: StatusBarNotification?) {
        if (sbn != null) cacheIfReplyable(sbn)
    }

    override fun onNotificationRemoved(sbn: StatusBarNotification?) {
        if (sbn != null) replyCache.remove(sbn.key)
    }

    private fun cacheIfReplyable(sbn: StatusBarNotification) {
        val notification = sbn.notification ?: return
        val replyAction = findReplyAction(notification) ?: run {
            replyCache.remove(sbn.key)
            return
        }
        val extras = notification.extras
        val title = extras?.getCharSequence(Notification.EXTRA_CONVERSATION_TITLE)?.toString()
            ?.takeIf { it.isNotBlank() }
            ?: extras?.getCharSequence(Notification.EXTRA_TITLE)?.toString().orEmpty()
        val text = extras?.getCharSequence(Notification.EXTRA_BIG_TEXT)?.toString()
            ?.takeIf { it.isNotBlank() }
            ?: extras?.getCharSequence(Notification.EXTRA_TEXT)?.toString().orEmpty()
        val entry = CachedReply(
            meta = ReplyableMessage(
                key = sbn.key,
                packageName = sbn.packageName.orEmpty(),
                title = title.take(80),
                text = text.take(200),
                timestamp = sbn.postTime,
                actionTitle = replyAction.title?.toString().orEmpty().ifBlank { "Reply" },
            ),
            action = replyAction,
            remoteInputs = replyAction.remoteInputs ?: emptyArray(),
        )
        replyCache[sbn.key] = entry
    }

    companion object {
        private const val TAG = "PixelDriveNotif"

        private data class CachedReply(
            val meta: ReplyableMessage,
            val action: Notification.Action,
            val remoteInputs: Array<RemoteInput>,
        )

        @Volatile private var instance: PixelDriveNotificationListener? = null
        private val replyCache = ConcurrentHashMap<String, CachedReply>()

        fun isPermissionGranted(context: Context): Boolean = runCatching {
            val flat = Settings.Secure.getString(context.contentResolver, "enabled_notification_listeners").orEmpty()
            val expected = ComponentName(context, PixelDriveNotificationListener::class.java).flattenToString()
            flat.split(':').any { it.equals(expected, ignoreCase = true) }
        }.getOrDefault(false)

        fun findReplyAction(notification: Notification): Notification.Action? {
            notification.actions?.firstOrNull { !it.remoteInputs.isNullOrEmpty() && it.actionIntent != null }?.let { return it }
            val wear = Notification.WearableExtender(notification)
            return wear.actions.firstOrNull { !it.remoteInputs.isNullOrEmpty() && it.actionIntent != null }
        }

        fun activeMediaControllers(context: Context): List<MediaController> = runCatching {
            val msm = context.getSystemService(MediaSessionManager::class.java) ?: return emptyList()
            val component = ComponentName(context, PixelDriveNotificationListener::class.java)
            msm.getActiveSessions(component)
        }.getOrElse {
            emptyList()
        }

        /** Pauses all currently playing media sessions and returns their tokens for selective resume. */
        fun pauseActivePlayingMedia(context: Context): List<MediaSession.Token> {
            val paused = mutableListOf<MediaSession.Token>()
            for (controller in activeMediaControllers(context)) {
                val state = controller.playbackState?.state ?: continue
                val playing = state == PlaybackState.STATE_PLAYING || state == PlaybackState.STATE_BUFFERING
                if (!playing) continue
                val ok = runCatching {
                    controller.transportControls.pause()
                    true
                }.getOrDefault(false)
                if (ok) paused.add(controller.sessionToken)
            }
            if (paused.isNotEmpty()) {
                Log.i(TAG, "Paused ${paused.size} active MediaSession(s) for command barge-in")
            }
            return paused
        }

        /** Resumes only the specific MediaSession tokens previously paused by PixelDrive. */
        fun resumeMediaSessions(context: Context, tokens: Set<MediaSession.Token>) {
            if (tokens.isEmpty()) return
            var resumed = 0
            for (controller in activeMediaControllers(context)) {
                if (controller.sessionToken in tokens) {
                    val ok = runCatching {
                        controller.transportControls.play()
                        true
                    }.getOrDefault(false)
                    if (ok) resumed++
                }
            }
            if (resumed > 0) {
                Log.i(TAG, "Resumed $resumed MediaSession(s) after command")
            }
        }

        /** Read-only snapshot of active messaging notifications with inline reply actions. */
        fun activeReplyableMessages(): List<ReplyableMessage> =
            replyCache.values.map { it.meta }.sortedByDescending { it.timestamp }

        /**
         * Sends an inline RemoteInput reply for [key]. Strictly requires [confirmed] = true
         * (caller must obtain explicit user approval via [ConfirmationPolicy] / ConfirmationGate).
         */
        fun sendInlineReply(
            context: Context,
            key: String,
            text: String,
            confirmed: Boolean,
        ): Boolean {
            if (!confirmed || text.isBlank()) {
                Log.w(TAG, "Refused unconfirmed or blank inline reply for key=$key")
                return false
            }
            val entry = replyCache[key] ?: return false
            val policyCheck = ConfirmationPolicy.detectUi(entry.meta.actionTitle, null, entry.meta.packageName)
            if (policyCheck != null && policyCheck.kind != ActionKind.SEND_MESSAGE && policyCheck.kind != ActionKind.WHATSAPP_SEND) {
                Log.w(TAG, "Inline reply blocked by ConfirmationPolicy kind=${policyCheck.kind}")
                return false
            }
            return runCatching {
                val intent = Intent()
                val bundle = Bundle()
                for (input in entry.remoteInputs) {
                    bundle.putCharSequence(input.resultKey, text)
                }
                RemoteInput.addResultsToIntent(entry.remoteInputs, intent, bundle)
                val pi: PendingIntent = entry.action.actionIntent ?: return@runCatching false
                pi.send(context, 0, intent)
                Log.i(TAG, "Sent confirmed inline reply to pkg=${entry.meta.packageName}")
                true
            }.getOrElse { e ->
                Log.w(TAG, "Inline reply failed: ${e.javaClass.simpleName}: ${e.message}")
                false
            }
        }
    }
}
