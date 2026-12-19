package com.pixeldrive.agent.system

import android.accessibilityservice.AccessibilityServiceInfo
import android.app.KeyguardManager
import android.app.UiAutomation
import org.junit.Assume.assumeFalse
import android.os.SystemClock
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Test

/** Run on an unlocked test device using stock Android System UI. */
class NavigationWindowTest {
    @Test fun settingsShadeAndQuickSettingsAreTargets() {
        val driver = InstrumentationRegistry.getInstrumentation()
        assumeFalse(driver.targetContext.getSystemService(KeyguardManager::class.java)!!.isKeyguardLocked)
        val ui = driver.getUiAutomation(UiAutomation.FLAG_DONT_SUPPRESS_ACCESSIBILITY_SERVICES)
        ui.serviceInfo = ui.serviceInfo.apply {
            flags = flags or AccessibilityServiceInfo.FLAG_RETRIEVE_INTERACTIVE_WINDOWS or
                AccessibilityServiceInfo.FLAG_REPORT_VIEW_IDS
        }
        fun command(cmd: String) {
            android.os.ParcelFileDescriptor.AutoCloseInputStream(ui.executeShellCommand(cmd)).use { it.readBytes() }
        }
        fun expect(app: String) {
            var actual: String? = null
            repeat(50) {
                val window = ui.windows.firstOrNull { it.isFocused }
                val root = window?.root
                actual = root?.packageName?.toString()?.takeIf { navigationAllowed(window.type, it, root) }
                if (actual == app) return
                SystemClock.sleep(100)
            }
            assertEquals(app, actual)
        }
        try {
            command("cmd statusbar collapse")
            command("am start -W -a android.settings.SETTINGS")
            expect("com.android.settings")
            command("cmd statusbar expand-notifications")
            expect("com.android.systemui")
            command("cmd statusbar collapse")
            expect("com.android.settings")
            // Focus returns to Settings before the collapse animation finishes.
            ui.waitForIdle(600, 3000)
            command("cmd statusbar expand-settings")
            expect("com.android.systemui")
        } finally {
            command("cmd statusbar collapse")
            command("input keyevent HOME")
        }
    }
}
