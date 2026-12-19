package com.pixeldrive.agent.system

import android.view.accessibility.AccessibilityWindowInfo.*
import org.junit.Assert.*
import org.junit.Test

class NavigationPolicyTest {
    @Test fun settingsIsAnAppWindowOnly() {
        assertTrue(navigationAllowed(TYPE_APPLICATION, "com.android.settings", null))
        assertFalse(navigationAllowed(TYPE_SYSTEM, "com.android.settings", null))
        assertFalse(navigationAllowed(TYPE_INPUT_METHOD, "com.android.settings", null))
    }

    @Test fun systemUiNeedsEvidenceOfTheShade() {
        for (type in listOf(TYPE_APPLICATION, TYPE_SYSTEM)) {
            assertFalse(navigationAllowed(type, "com.android.systemui", null))
        }
        assertFalse(navigationAllowed(TYPE_SYSTEM, "example.app", null))
    }

    @Test fun permissionAndInstallPromptsRemainExcluded() {
        for (prefix in listOf("com.android", "com.google.android")) {
            assertFalse(navigationAllowed(TYPE_APPLICATION, "$prefix.permissioncontroller", null))
            assertFalse(navigationAllowed(TYPE_APPLICATION, "$prefix.packageinstaller", null))
        }
    }
}
