package com.pixeldrive.agent

import android.content.ContentProvider
import android.content.ContentValues
import android.database.Cursor
import android.database.MatrixCursor
import android.media.AudioManager
import android.net.Uri
import com.pixeldrive.agent.agent.AgentRuntime
import com.pixeldrive.agent.agent.audioModeName
import com.pixeldrive.agent.system.PixelDriveWindows

/**
 * Debug-only read-only state endpoint for adb:
 * content query --uri content://com.pixeldrive.agent.debug/state
 * It is registered only in the debug manifest and never ships in release builds.
 */
class DebugStateProvider : ContentProvider() {
    companion object {
        const val AUTHORITY = "com.pixeldrive.agent.debug"
        private val COLUMNS = arrayOf(
            "foregroundPackage",
            "keyboardVisible",
            "focusedElement",
            "topInteractiveNodes",
            "voiceMode",
            "usingAudioSourcePipe",
            "isMusicActive",
            "commAudioMode",
        )
    }

    override fun onCreate(): Boolean = true

    override fun query(
        uri: Uri,
        projection: Array<out String>?,
        selection: String?,
        selectionArgs: Array<out String>?,
        sortOrder: String?,
    ): Cursor? {
        if (uri.lastPathSegment != "state") return null
        val ax = PixelDriveWindows.instance
        val runtime = AgentRuntime.active
        val audio = context?.getSystemService(AudioManager::class.java)
        val nodes = runCatching { ax?.interactiveNodes(10) }.getOrNull().orEmpty()
        val nodeText = nodes.joinToString("; ") { node ->
            val label = node.label.replace(Regex("\\s+"), " ").trim().take(60)
            val baseState = when (node.kind) {
                "switch" -> when (node.checked) {
                    true -> "switch on"
                    false -> "switch off"
                    else -> "switch"
                }
                else -> node.kind
            }
            val state = if (node.selected != null) "$baseState, selected=${node.selected}" else baseState
            val context = node.context?.replace(Regex("\\s+"), " ")?.trim()?.take(60)
            val suffix = if (!context.isNullOrEmpty()) " (in: $context)" else ""
            "${node.index}: $label [$state]$suffix"
        }
        val values = mapOf(
            "foregroundPackage" to (runCatching { ax?.foregroundPackage() }.getOrNull() ?: ""),
            "keyboardVisible" to (runCatching { ax?.keyboardVisible() == true }.getOrDefault(false)).toString(),
            "focusedElement" to (runCatching { ax?.focusedElementLabel() }.getOrNull() ?: ""),
            "topInteractiveNodes" to nodeText,
            "voiceMode" to (runtime?.voiceModeName() ?: "NONE"),
            "usingAudioSourcePipe" to (runtime?.usingAudioSourcePipe() == true).toString(),
            "isMusicActive" to (runCatching { audio?.isMusicActive == true }.getOrDefault(false)).toString(),
            "commAudioMode" to audioModeName(
                runCatching { audio?.mode }.getOrNull() ?: AudioManager.MODE_NORMAL,
            ),
        )
        val columns = projection
            ?.filter { it in values.keys }
            ?.takeIf { it.isNotEmpty() }
            ?.toTypedArray()
            ?: COLUMNS
        val cursor = MatrixCursor(columns)
        cursor.addRow(columns.map { values[it].orEmpty() }.toTypedArray())
        return cursor
    }

    override fun getType(uri: Uri): String? =
        if (uri.lastPathSegment == "state") "vnd.android.cursor.dir/vnd.pixeldrive.state" else null

    override fun insert(uri: Uri, values: ContentValues?): Uri? = null

    override fun delete(uri: Uri, selection: String?, selectionArgs: Array<out String>?): Int = 0

    override fun update(
        uri: Uri,
        values: ContentValues?,
        selection: String?,
        selectionArgs: Array<out String>?,
    ): Int = 0
}
