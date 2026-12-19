package com.pixeldrive.agent.system

import android.text.InputType.*
import android.view.inputmethod.EditorInfo.*
import org.junit.Assert.*
import org.junit.Test

class EditorBindingTest {
    private val binding = PixelDriveWindows.Binding(7, "example.mail")
    private val email = TYPE_CLASS_TEXT or TYPE_TEXT_VARIATION_EMAIL_ADDRESS or TYPE_TEXT_FLAG_NO_SUGGESTIONS

    @Test fun onlyTheBoundWindowAndAppCanUseTheConnection() {
        assertTrue(binding.matches(7, "example.mail", email))
        assertFalse(binding.matches(8, "example.mail", email))
        assertFalse(binding.matches(7, "other.app", email))
        assertFalse(binding.matches(7, null, email))
        assertFalse(PixelDriveWindows.Binding(7, "").matches(7, "", email))
    }

    @Test fun rejectPasswordsAndNonTextConnections() {
        for (variation in listOf(TYPE_TEXT_VARIATION_PASSWORD, TYPE_TEXT_VARIATION_VISIBLE_PASSWORD,
            TYPE_TEXT_VARIATION_WEB_PASSWORD)) {
            assertFalse(binding.matches(7, "example.mail", TYPE_CLASS_TEXT or variation or TYPE_TEXT_FLAG_NO_SUGGESTIONS))
        }
        for (type in listOf(TYPE_NULL, TYPE_CLASS_PHONE, TYPE_CLASS_NUMBER or TYPE_NUMBER_VARIATION_PASSWORD)) {
            assertFalse(binding.matches(7, "example.mail", type))
        }
    }

    @Test fun restartingInputRetiresTheOldTargetEvenInTheSameWindow() {
        val target = PixelDriveWindows.Target(7, "example.mail", null, null, binding)
        assertEquals(target, target.copy())
        assertNotEquals(target, target.copy(input = PixelDriveWindows.Binding(7, "example.mail")))
        assertNotEquals(target, target.copy(input = null))
    }

    @Test fun navigateOnlyWhenTheEditorOffersFieldNavigation() {
        assertEquals(IME_ACTION_NEXT, PixelDriveEditor.navigation("Tab", IME_ACTION_NEXT))
        assertEquals(IME_ACTION_NEXT, PixelDriveEditor.navigation("tab", IME_FLAG_NAVIGATE_NEXT or IME_ACTION_DONE))
        assertEquals(IME_ACTION_NEXT, PixelDriveEditor.navigation("Return", IME_ACTION_NEXT))
        assertEquals(IME_ACTION_PREVIOUS, PixelDriveEditor.navigation("Enter", IME_ACTION_PREVIOUS))
        assertNull(PixelDriveEditor.navigation("Enter", IME_ACTION_NEXT or IME_FLAG_NO_ENTER_ACTION))
        assertNull(PixelDriveEditor.navigation("ctrl+Tab", IME_ACTION_NEXT))
        for (action in listOf(IME_ACTION_SEND, IME_ACTION_GO, IME_ACTION_DONE, IME_ACTION_SEARCH, IME_ACTION_NONE)) {
            assertNull(PixelDriveEditor.navigation("Tab", action))
            assertNull(PixelDriveEditor.navigation("Enter", action))
        }
    }
}
