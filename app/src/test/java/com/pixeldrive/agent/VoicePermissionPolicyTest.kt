package com.pixeldrive.agent

import android.Manifest
import android.content.pm.PackageManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VoicePermissionPolicyTest {
    @Test fun recordsAudioGrantedUsesSelfPermissionWhenResultNamesOmitMic() {
        val result = VoicePermissionPolicy.permissionResult(
            requestCodeMatches = true,
            pendingStart = true,
            recordsAudioGranted = true,
            names = emptyArray(),
            grants = IntArray(0),
        )
        assertTrue(result.handle)
        assertTrue(result.startSession)

        val contactsOnly = VoicePermissionPolicy.permissionResult(
            requestCodeMatches = true,
            pendingStart = true,
            recordsAudioGranted = true,
            names = arrayOf(Manifest.permission.READ_CONTACTS),
            grants = intArrayOf(PackageManager.PERMISSION_DENIED),
        )
        assertTrue(contactsOnly.handle)
        assertTrue(contactsOnly.startSession)
    }

    @Test fun recordsAudioGrantedFallsBackToResultArrayWhenNotAlreadyGranted() {
        val granted = VoicePermissionPolicy.permissionResult(
            requestCodeMatches = true,
            pendingStart = true,
            recordsAudioGranted = false,
            names = arrayOf(Manifest.permission.RECORD_AUDIO),
            grants = intArrayOf(PackageManager.PERMISSION_GRANTED),
        )
        assertTrue(granted.handle)
        assertTrue(granted.startSession)

        val denied = VoicePermissionPolicy.permissionResult(
            requestCodeMatches = true,
            pendingStart = true,
            recordsAudioGranted = false,
            names = arrayOf(Manifest.permission.RECORD_AUDIO),
            grants = intArrayOf(PackageManager.PERMISSION_DENIED),
        )
        assertTrue(denied.handle)
        assertFalse(denied.startSession)

        val otherPermission = VoicePermissionPolicy.permissionResult(
            requestCodeMatches = true,
            pendingStart = true,
            recordsAudioGranted = false,
            names = arrayOf(Manifest.permission.READ_CONTACTS),
            grants = intArrayOf(PackageManager.PERMISSION_GRANTED),
        )
        assertTrue(otherPermission.handle)
        assertFalse(otherPermission.startSession)
    }

    @Test fun permissionResultIgnoresStaleCallbackOrStoppedPendingStart() {
        assertFalse(
            VoicePermissionPolicy.permissionResult(
                requestCodeMatches = false,
                pendingStart = true,
                recordsAudioGranted = true,
                names = emptyArray(),
                grants = IntArray(0),
            ).handle
        )
        assertFalse(
            VoicePermissionPolicy.permissionResult(
                requestCodeMatches = true,
                pendingStart = false,
                recordsAudioGranted = true,
                names = emptyArray(),
                grants = IntArray(0),
            ).handle
        )
    }

    @Test fun contactsDeclineNeverBlocksStartAndIsNotRePrompted() {
        var persistedContactsPrompted = false
        val firstStart = VoicePermissionPolicy.planStart(
            recordsAudioGranted = true,
            contactsGranted = false,
            contactsPrompted = persistedContactsPrompted,
        )
        assertEquals(listOf(Manifest.permission.READ_CONTACTS), firstStart.permissionsToRequest)
        assertTrue(firstStart.persistContactsPrompted)
        assertFalse(firstStart.startSession)
        if (firstStart.persistContactsPrompted) persistedContactsPrompted = true

        // User declines READ_CONTACTS; RECORD_AUDIO is already granted on the context.
        val declinedResult = VoicePermissionPolicy.permissionResult(
            requestCodeMatches = true,
            pendingStart = true,
            recordsAudioGranted = true,
            names = firstStart.permissionsToRequest.toTypedArray(),
            grants = intArrayOf(PackageManager.PERMISSION_DENIED),
        )
        assertTrue(declinedResult.handle)
        assertTrue(declinedResult.startSession)

        val nextStart = VoicePermissionPolicy.planStart(
            recordsAudioGranted = true,
            contactsGranted = false,
            contactsPrompted = persistedContactsPrompted,
        )
        assertTrue(nextStart.permissionsToRequest.isEmpty())
        assertFalse(nextStart.persistContactsPrompted)
        assertTrue(nextStart.startSession)
    }

    @Test fun contactsAlreadyGrantedMarksPromptedBeforeLaterRevocation() {
        var persistedContactsPrompted = false
        val firstStart = VoicePermissionPolicy.planStart(
            recordsAudioGranted = true,
            contactsGranted = true,
            contactsPrompted = persistedContactsPrompted,
        )
        assertTrue(firstStart.permissionsToRequest.isEmpty())
        assertTrue(firstStart.persistContactsPrompted)
        assertTrue(firstStart.startSession)
        if (firstStart.persistContactsPrompted) persistedContactsPrompted = true

        // Later READ_CONTACTS is revoked, but Start never prompts for it again.
        val afterRevoke = VoicePermissionPolicy.planStart(
            recordsAudioGranted = true,
            contactsGranted = false,
            contactsPrompted = persistedContactsPrompted,
        )
        assertTrue(afterRevoke.permissionsToRequest.isEmpty())
        assertFalse(afterRevoke.persistContactsPrompted)
        assertTrue(afterRevoke.startSession)
    }
}
