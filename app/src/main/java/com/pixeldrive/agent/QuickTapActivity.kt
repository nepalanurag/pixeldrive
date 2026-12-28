package com.pixeldrive.agent

import android.app.KeyguardManager
import android.content.Context
import android.content.Intent
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import androidx.activity.ComponentActivity
import com.pixeldrive.agent.agent.TriggerConditions
import com.pixeldrive.agent.agent.TriggerGuard
import com.pixeldrive.agent.system.PixelDriveForeground
import com.pixeldrive.agent.system.PixelDriveWindows

/**
 * Translucent Pixel Quick Tap trigger. It drops immediately when the screen is
 * off, the keyguard is locked or the proximity sensor is covered. Otherwise it
 * starts a quick voice session that opens only the top pill and dismisses
 * silently after the configured quiet interval (default 12 seconds).
 */
class QuickTapActivity : ComponentActivity(), SensorEventListener {
    private val main = Handler(Looper.getMainLooper())
    private var sensorManager: SensorManager? = null
    private var proximity: Sensor? = null
    private var done = false

    private val timeout = Runnable { if (!done) launchQuickSession() }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val power = getSystemService(PowerManager::class.java)
        val keyguard = getSystemService(KeyguardManager::class.java)
        val conditions = TriggerConditions(
            screenInteractive = power?.isInteractive == true,
            keyguardLocked = keyguard?.isKeyguardLocked != false,
            proximityCovered = false,
        )
        if (!TriggerGuard.allowQuickTap(conditions)) {
            finishQuietly()
            return
        }
        if (PixelDriveWindows.instance == null) {
            finishQuietly()
            return
        }
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as? SensorManager
        proximity = sensorManager?.getDefaultSensor(Sensor.TYPE_PROXIMITY)
        if (proximity == null || sensorManager == null) {
            launchQuickSession()
            return
        }
        sensorManager?.registerListener(this, proximity, SensorManager.SENSOR_DELAY_FASTEST)
        main.postDelayed(timeout, 450)
    }

    override fun onSensorChanged(event: SensorEvent) {
        if (done) return
        val sensor = proximity ?: return
        val value = event.values.firstOrNull() ?: sensor.maximumRange
        val covered = value < sensor.maximumRange.coerceAtLeast(1f) - 0.001f
        val current = TriggerConditions(
            screenInteractive = getSystemService(PowerManager::class.java)?.isInteractive == true,
            keyguardLocked = getSystemService(KeyguardManager::class.java)?.isKeyguardLocked != false,
            proximityCovered = covered,
        )
        if (!TriggerGuard.allowQuickTap(current)) {
            finishQuietly()
        } else {
            launchQuickSession()
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    private fun launchQuickSession() {
        if (done) return
        done = true
        if (PixelDriveWindows.instance == null) {
            finishQuietly()
            return
        }
        val intent = Intent(this, PixelDriveForeground::class.java)
            .setAction("quick")
            .putExtra(PixelDriveForeground.EXTRA_AUTO_DISMISS, true)
        runCatching { startForegroundService(intent) }
        finishQuietly()
    }

    private fun finishQuietly() {
        done = true
        main.removeCallbacks(timeout)
        runCatching { sensorManager?.unregisterListener(this) }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            overrideActivityTransition(OVERRIDE_TRANSITION_CLOSE, 0, 0)
            finish()
        } else {
            finish()
            @Suppress("DEPRECATION")
            overridePendingTransition(0, 0)
        }
    }

    override fun onDestroy() {
        main.removeCallbacks(timeout)
        runCatching { sensorManager?.unregisterListener(this) }
        super.onDestroy()
    }
}
