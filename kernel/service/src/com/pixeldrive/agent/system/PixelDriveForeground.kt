package com.pixeldrive.agent.system

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ServiceInfo
import android.content.res.Configuration
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.util.Log
import com.pixeldrive.agent.MainActivity
import com.pixeldrive.agent.R
import com.pixeldrive.agent.StartWidget
import com.pixeldrive.agent.agent.AgentRuntime

/**
 * Foreground session host. Screen frames come on demand from the accessibility
 * service, with the on-device AgentRuntime and the accessibility overlay. There is no network
 * transport, no WebRTC, no remote screen sharing and no remote audio stream.
 */
class PixelDriveForeground : Service() {
    companion object {
        var active: PixelDriveForeground? = null
            private set
        const val EXTRA_AUTO_DISMISS = "auto_dismiss"
    }

    private val main = Handler(Looper.getMainLooper())
    private var runtime: AgentRuntime? = null
    private val start = android.os.SystemClock.elapsedRealtime()

    private val locked = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) = end("Screen locked")
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == "stop") {
            end("Stopped")
            stopSelf()
            return START_NOT_STICKY
        }
        if (active != null) return START_NOT_STICKY
        val access = PixelDriveWindows.instance ?: run { stopSelf(); return START_NOT_STICKY }
        val quick = intent?.action == "quick"
        val autoDismiss = quick || intent?.getBooleanExtra(EXTRA_AUTO_DISMISS, false) == true

        val manager = getSystemService(NotificationManager::class.java)!!
        manager.createNotificationChannel(
            NotificationChannel("session", getString(R.string.app_name), NotificationManager.IMPORTANCE_LOW)
        )
        val stop = PendingIntent.getService(
            this, 0, Intent(this, javaClass).setAction("stop"), PendingIntent.FLAG_IMMUTABLE
        )
        val note: Notification = Notification.Builder(this, "session")
            .setSmallIcon(R.drawable.notification_cursor)
            .setContentTitle(getString(R.string.session_active))
            .setContentText("On-device · Tap to stop")
            .setContentIntent(stop)
            .setOngoing(true)
            .build()

        try {
            startForeground(1, note, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
        } catch (_: Exception) {
            stopSelf()
            return START_NOT_STICKY
        }
        active = this
        registerReceiver(locked, IntentFilter(Intent.ACTION_SCREEN_OFF), RECEIVER_NOT_EXPORTED)
        try {
            ax = access
            access.dismissEndAlert()
            overlay = AgentOverlay(ax)
            val rt = AgentRuntime(ax, overlay!!, autoDismiss) { reason -> end(reason) }
            runtime = rt
            rt.start()
            StartWidget.refresh(this)
            MainActivity.update(getString(R.string.listening))
            Log.i("PixelDriveLocal", "Session started (${if (quick) "quick-tap" else "screen"} mode) in ${android.os.SystemClock.elapsedRealtime() - start} ms")
        } catch (e: Exception) {
            Log.w("PixelDriveLocal", "Could not start session: ${e.javaClass.simpleName}")
            end("Could not start session. Check compatibility.")
        }
        return START_NOT_STICKY
    }

    private lateinit var ax: PixelDriveWindows
    private var overlay: AgentOverlay? = null

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        if (::ax.isInitialized) {
            runtime?.onConfigurationChanged()
        }
    }

    fun observe() {
        if (active !== this) return
        runtime?.onConfigurationChanged()
    }

    fun interruptInput() {
        runtime?.onUserTouch()
    }

    fun end(reason: String? = null) {
        if (active !== this) return
        active = null
        main.removeCallbacksAndMessages(null)
        runCatching { unregisterReceiver(locked) }
        val rt = runtime
        runtime = null
        runCatching { rt?.endSession(reason) }
        StartWidget.refresh(this)
        MainActivity.update(reason.orEmpty())
        if (reason != null) {
            android.widget.Toast.makeText(applicationContext, reason, android.widget.Toast.LENGTH_SHORT).show()
        }
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        end()
        super.onDestroy()
    }
}
