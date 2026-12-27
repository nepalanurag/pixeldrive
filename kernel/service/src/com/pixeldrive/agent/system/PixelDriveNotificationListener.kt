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
import com.pixeldrive.agent.agent.Gemma4SharedEngine
import java.util.Locale

/** Read-only snapshot of an active messaging notification supporting inline RemoteInput reply. */
data class ReplyableMessage(
    val key: String,
    val packageName: String,
    val title: String,
    val conversationTitle: String,
    val senderName: String,
    val text: String,
    val timestamp: Long,
    val actionTitle: String,
)

/**
 * Pure-JVM policy for notification reply caching, Android 15-17 redaction guarding,
 * 32-entry / 15-min TTL LRU eviction, and dual-thread disambiguation.
 */
object NotificationReplyPolicy {
    const val MAX_CACHE_ENTRIES = 32
    const val TTL_MS = 15L * 60L * 1000L // 15 minutes

    private val redactedPlaceholders = listOf(
        "sensitive notification content hidden",
        "contents hidden",
        "content hidden",
    )

    sealed interface SenderMatch {
        data class Unique(val message: ReplyableMessage) : SenderMatch
        data class Ambiguous(val candidates: List<ReplyableMessage>) : SenderMatch
        data object None : SenderMatch
    }

    fun cacheKey(packageName: String, sbnKey: String): String =
        "${packageName.lowercase(Locale.ROOT)}|$sbnKey"

    fun isRedactedText(raw: String?): Boolean {
        val text = raw?.trim().orEmpty()
        if (text.isEmpty()) return true
        val lower = text.lowercase(Locale.ROOT)
        return redactedPlaceholders.any { lower.contains(it) }
    }

    fun shouldCacheNotification(
        flags: Int,
        isMessagingStyle: Boolean,
        extraMessagesCount: Int,
        extraText: String?,
        extraBigText: String?,
    ): Boolean {
        // Skip FLAG_GROUP_SUMMARY (0x200) notifications.
        if ((flags and Notification.FLAG_GROUP_SUMMARY) != 0) return false
        // Android 15-17 MessagingStyle redaction guard: require non-empty EXTRA_MESSAGES.
        if (isMessagingStyle && extraMessagesCount <= 0) return false
        val body = extraBigText?.takeIf { it.isNotBlank() } ?: extraText
        if (isRedactedText(body)) return false
        return true
    }

    fun pruneExpiredAndCap(
        entries: LinkedHashMap<String, ReplyableMessage>,
        nowMs: Long,
        maxEntries: Int = MAX_CACHE_ENTRIES,
        ttlMs: Long = TTL_MS,
    ) {
        val iter = entries.entries.iterator()
        while (iter.hasNext()) {
            val e = iter.next()
            if (nowMs - e.value.timestamp > ttlMs) iter.remove()
        }
        while (entries.size > maxEntries) {
            val eldest = entries.entries.iterator()
            if (!eldest.hasNext()) break
            eldest.next()
            eldest.remove()
        }
    }

    /**
     * Fails closed when >1 distinct conversation thread matches [senderQuery],
     * asking the user to disambiguate instead of risking sending to the wrong chat.
     */
    fun resolveSenderThread(senderQuery: String, messages: List<ReplyableMessage>): SenderMatch {
        val q = senderQuery.trim().lowercase(Locale.ROOT)
        if (q.isEmpty()) return SenderMatch.None
        val matched = messages.filter { m ->
            m.senderName.lowercase(Locale.ROOT).contains(q) ||
                m.conversationTitle.lowercase(Locale.ROOT).contains(q) ||
                m.title.lowercase(Locale.ROOT).contains(q)
        }
        val distinctThreads = matched.distinctBy {
            "${it.packageName.lowercase(Locale.ROOT)}|${it.conversationTitle.ifBlank { it.senderName.ifBlank { it.title } }.lowercase(Locale.ROOT)}"
        }
        return when {
            distinctThreads.isEmpty() -> SenderMatch.None
            distinctThreads.size == 1 -> SenderMatch.Unique(distinctThreads.first())
            else -> SenderMatch.Ambiguous(distinctThreads)
        }
    }
}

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
        synchronized(replyLock) { replyCache.clear() }
        if (instance === this) instance = null
        Log.i(TAG, "NotificationListener disconnected")
        super.onListenerDisconnected()
    }

    override fun onNotificationPosted(sbn: StatusBarNotification?) {
        if (sbn != null) cacheIfReplyable(sbn)
    }

    override fun onNotificationRemoved(sbn: StatusBarNotification?) {
        if (sbn != null) {
            val k = NotificationReplyPolicy.cacheKey(sbn.packageName.orEmpty(), sbn.key)
            synchronized(replyLock) { replyCache.remove(k) }
        }
    }

    private fun cacheIfReplyable(sbn: StatusBarNotification) {
        val notification = sbn.notification ?: return
        val pkg = sbn.packageName.orEmpty()
        val key = NotificationReplyPolicy.cacheKey(pkg, sbn.key)
        val replyAction = findReplyAction(notification) ?: run {
            synchronized(replyLock) { replyCache.remove(key) }
            return
        }
        val extras = notification.extras
        val template = extras?.getString(Notification.EXTRA_TEMPLATE).orEmpty()
        val isMessagingStyle = template.contains("MessagingStyle", ignoreCase = true)
        @Suppress("DEPRECATION")
        val extraMessagesCount = extras?.getParcelableArray(Notification.EXTRA_MESSAGES)?.size ?: 0
        val extraText = extras?.getCharSequence(Notification.EXTRA_TEXT)?.toString()
        val extraBigText = extras?.getCharSequence(Notification.EXTRA_BIG_TEXT)?.toString()
        if (!NotificationReplyPolicy.shouldCacheNotification(
                flags = notification.flags,
                isMessagingStyle = isMessagingStyle,
                extraMessagesCount = extraMessagesCount,
                extraText = extraText,
                extraBigText = extraBigText,
            )
        ) {
            synchronized(replyLock) { replyCache.remove(key) }
            return
        }
        val conversationTitle = extras?.getCharSequence(Notification.EXTRA_CONVERSATION_TITLE)?.toString()
            ?.takeIf { it.isNotBlank() }.orEmpty()
        val senderName = extras?.getCharSequence(Notification.EXTRA_TITLE)?.toString()
            ?.takeIf { it.isNotBlank() }.orEmpty()
        val title = conversationTitle.ifBlank { senderName }
        val body = extraBigText?.takeIf { it.isNotBlank() } ?: extraText.orEmpty()
        val now = System.currentTimeMillis()
        val entry = CachedReply(
            meta = ReplyableMessage(
                key = key,
                packageName = pkg,
                title = title.take(80),
                conversationTitle = conversationTitle.take(80),
                senderName = senderName.take(80),
                text = body.take(200),
                timestamp = if (sbn.postTime > 0L) sbn.postTime else now,
                actionTitle = replyAction.title?.toString().orEmpty().ifBlank { "Reply" },
            ),
            action = replyAction,
            remoteInputs = replyAction.remoteInputs ?: emptyArray(),
        )
        synchronized(replyLock) {
            replyCache[key] = entry
            pruneCacheLocked(now)
        }
    }

    companion object {
        private const val TAG = "PixelDriveNotif"

        private data class CachedReply(
            val meta: ReplyableMessage,
            val action: Notification.Action,
            val remoteInputs: Array<RemoteInput>,
        )

        @Volatile private var instance: PixelDriveNotificationListener? = null
        private val replyLock = Any()
        private val replyCache = object : LinkedHashMap<String, CachedReply>(
            NotificationReplyPolicy.MAX_CACHE_ENTRIES + 4, 0.75f, true,
        ) {
            override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, CachedReply>?): Boolean =
                size > NotificationReplyPolicy.MAX_CACHE_ENTRIES
        }

        private fun pruneCacheLocked(nowMs: Long) {
            val iter = replyCache.entries.iterator()
            while (iter.hasNext()) {
                val e = iter.next()
                if (nowMs - e.value.meta.timestamp > NotificationReplyPolicy.TTL_MS) iter.remove()
            }
        }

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
        fun activeReplyableMessages(): List<ReplyableMessage> = synchronized(replyLock) {
            pruneCacheLocked(System.currentTimeMillis())
            replyCache.values.map { it.meta }.sortedByDescending { it.timestamp }
        }

        /** Resolves a sender query against active replyable threads; fails closed on ambiguity. */
        fun resolveSender(senderQuery: String): NotificationReplyPolicy.SenderMatch =
            NotificationReplyPolicy.resolveSenderThread(senderQuery, activeReplyableMessages())

        /**
         * Sends an inline RemoteInput reply for [key]. Strictly requires [confirmed] = true
         * (caller must obtain explicit user approval via [ConfirmationPolicy] / ConfirmationGate)
         * and checks `!Gemma4SharedEngine.isAbortRequested()` immediately prior to calling `send()`.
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
            if (Gemma4SharedEngine.isAbortRequested()) {
                Log.w(TAG, "Inline reply cancelled: abortRequested=true")
                return false
            }
            val entry = synchronized(replyLock) {
                pruneCacheLocked(System.currentTimeMillis())
                replyCache[key]
            } ?: return false
            val policyCheck = ConfirmationPolicy.detectUi(entry.meta.actionTitle, null, entry.meta.packageName)
            if (policyCheck != null && policyCheck.kind != ActionKind.SEND_MESSAGE && policyCheck.kind != ActionKind.WHATSAPP_SEND) {
                Log.w(TAG, "Inline reply blocked by ConfirmationPolicy kind=${policyCheck.kind}")
                return false
            }
            return try {
                if (Gemma4SharedEngine.isAbortRequested()) return false
                val intent = Intent()
                val bundle = Bundle()
                for (input in entry.remoteInputs) {
                    bundle.putCharSequence(input.resultKey, text)
                }
                RemoteInput.addResultsToIntent(entry.remoteInputs, intent, bundle)
                val pi: PendingIntent = entry.action.actionIntent ?: return false
                pi.send(context, 0, intent)
                Log.i(TAG, "Sent confirmed inline reply to pkg=${entry.meta.packageName}")
                true
            } catch (e: PendingIntent.CanceledException) {
                Log.w(TAG, "Inline reply PendingIntent canceled; evicting and falling back to UI flow: ${e.message}")
                synchronized(replyLock) { replyCache.remove(key) }
                false
            } catch (e: Throwable) {
                Log.w(TAG, "Inline reply failed: ${e.javaClass.simpleName}: ${e.message}")
                false
            }
        }
    }
}
