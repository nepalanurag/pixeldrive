package com.pixeldrive.agent

import android.content.Context
import android.content.pm.PackageManager
import androidx.test.core.app.ActivityScenario
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SetupTest {
    private val context: Context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun appLaunchesWithoutAccountOrNetwork() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                assertTrue(activity.window.decorView.isShown)
            }
        }
        assertTrue(context.packageName.startsWith("com.pixeldrive.agent"))
        // No account, telemetry or network stack: the merged manifest requests no network permissions.
        val info = context.packageManager.getPackageInfo(
            context.packageName, PackageManager.GET_PERMISSIONS
        )
        val requested = info.requestedPermissions?.toSet() ?: emptySet()
        assertFalse("INTERNET must not be requested", "android.permission.INTERNET" in requested)
        assertFalse("ACCESS_NETWORK_STATE must not be requested", "android.permission.ACCESS_NETWORK_STATE" in requested)
    }
}
