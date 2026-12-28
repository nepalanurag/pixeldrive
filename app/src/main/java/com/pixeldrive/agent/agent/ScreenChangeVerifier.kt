package com.pixeldrive.agent.agent

import java.util.Locale

/**
 * Structured before/after accessibility-tree snapshot differ.
 *
 * Adapted from fullselfbrowsing/FSB `act/Verifier.kt` (MIT License):
 * https://github.com/fullselfbrowsing/FSB
 *
 * Compares pre-action and post-action [PickNode] snapshots so the on-device agent
 * receives exact deterministic post-action feedback (opened dialogs, added/removed
 * controls, toggled switches, mutated inputs matched across ref shifts) without
 * spending a screenshot or vision call.
 */
object ScreenChangeVerifier {
    data class InputChange(val label: String, val before: String, val after: String)

    data class ChangeReport(
        val packageChanged: Boolean,
        val titleChanged: Boolean,
        val dialogOpened: Boolean,
        val addedLabels: List<String>,
        val removedLabels: List<String>,
        val toggledControls: List<String>,
        val inputsChanged: List<InputChange>,
        val keyboardChanged: Boolean,
        val focusChanged: Boolean,
    ) {
        val hadEffect: Boolean
            get() = packageChanged || titleChanged || dialogOpened ||
                addedLabels.isNotEmpty() || removedLabels.isNotEmpty() ||
                toggledControls.isNotEmpty() || inputsChanged.isNotEmpty() ||
                keyboardChanged || focusChanged

        /** Concise model-facing transition summary capped to [maxChars]. */
        fun compactSummary(maxChars: Int = 110): String {
            if (!hadEffect) return "screen unchanged"
            val parts = mutableListOf<String>()
            if (dialogOpened) {
                val buttons = addedLabels.take(3).joinToString(", ")
                parts.add(if (buttons.isNotEmpty()) "dialog opened ($buttons)" else "dialog opened")
            }
            if (toggledControls.isNotEmpty()) {
                parts.add(toggledControls.take(2).joinToString(", "))
            }
            if (inputsChanged.isNotEmpty()) {
                val first = inputsChanged.first()
                parts.add("input updated (${first.label.take(24)})")
            }
            if (keyboardChanged) parts.add("keyboard toggled")
            if (focusChanged && inputsChanged.isEmpty()) parts.add("focus moved")
            if (!dialogOpened && addedLabels.isNotEmpty()) {
                parts.add("+${addedLabels.take(2).joinToString(", ")}")
            }
            if (!dialogOpened && removedLabels.isNotEmpty() && parts.size < 2) {
                parts.add("-${removedLabels.take(2).joinToString(", ")}")
            }
            if (parts.isEmpty()) {
                return when {
                    packageChanged -> "app changed"
                    titleChanged -> "screen changed"
                    else -> "screen changed"
                }
            }
            return parts.joinToString("; ").take(maxChars)
        }
    }

    private val dialogActionLabels = setOf(
        "ok", "okay", "cancel", "allow", "deny", "don't allow", "dont allow",
        "move to trash", "move to bin", "delete", "remove", "confirm", "continue",
        "dismiss", "got it", "not now", "yes", "no", "while using the app", "only this time",
    )

    private val whitespaceRegex = Regex("\\s+")

    private fun norm(raw: String?): String =
        raw.orEmpty().replace(whitespaceRegex, " ").trim().lowercase(Locale.ROOT)

    private fun cleanDisplay(raw: String): String =
        raw.replace(whitespaceRegex, " ").trim().take(28)

    private fun regionBucket(bounds: NormalizedRect): String {
        val row = (bounds.centerY / 150).coerceIn(0, 6)
        val col = (bounds.centerX / 334).coerceIn(0, 2)
        return "$row:$col"
    }

    fun diff(
        beforePackage: String?,
        afterPackage: String?,
        beforeTitle: String? = null,
        afterTitle: String? = null,
        beforeNodes: List<PickNode>,
        afterNodes: List<PickNode>,
        beforeKeyboardVisible: Boolean = false,
        afterKeyboardVisible: Boolean = false,
        beforeFocused: String? = null,
        afterFocused: String? = null,
    ): ChangeReport {
        val pkgChanged = !beforePackage.isNullOrBlank() && !afterPackage.isNullOrBlank() &&
            !beforePackage.equals(afterPackage, ignoreCase = true)
        val titleChanged = !beforeTitle.isNullOrBlank() && !afterTitle.isNullOrBlank() &&
            !beforeTitle.equals(afterTitle, ignoreCase = true)

        val beforeByNormLabel = beforeNodes.associateBy { "${it.kind}|${norm(it.label)}" }
        val afterByNormLabel = afterNodes.associateBy { "${it.kind}|${norm(it.label)}" }

        val added = afterNodes
            .filter { "${it.kind}|${norm(it.label)}" !in beforeByNormLabel && it.label.isNotBlank() }
            .map { cleanDisplay(it.label) }
            .distinct()
            .take(6)

        val removed = beforeNodes
            .filter { "${it.kind}|${norm(it.label)}" !in afterByNormLabel && it.label.isNotBlank() }
            .map { cleanDisplay(it.label) }
            .distinct()
            .take(6)

        val toggled = mutableListOf<String>()
        for ((key, post) in afterByNormLabel) {
            val pre = beforeByNormLabel[key] ?: continue
            if (pre.checked != null && post.checked != null && pre.checked != post.checked) {
                toggled.add("${cleanDisplay(post.label)} ${if (pre.checked) "on" else "off"}->${if (post.checked) "on" else "off"}")
            } else if (pre.selected != null && post.selected != null && pre.selected != post.selected) {
                toggled.add("${cleanDisplay(post.label)} ${if (post.selected) "selected" else "unselected"}")
            }
        }

        // Match editable fields by (viewId or region bucket) so ref/index shifts after typing still report input changes.
        val inputsChanged = mutableListOf<InputChange>()
        val beforeEdits = beforeNodes.filter { it.kind == "edit" }
        val afterEdits = afterNodes.filter { it.kind == "edit" }
        for (post in afterEdits) {
            val pre = beforeEdits.firstOrNull { !post.viewId.isNullOrBlank() && it.viewId == post.viewId }
                ?: beforeEdits.firstOrNull { regionBucket(it.bounds) == regionBucket(post.bounds) }
                ?: continue
            if (norm(pre.label) != norm(post.label)) {
                inputsChanged.add(InputChange(cleanDisplay(post.label.ifBlank { pre.label }), pre.label, post.label))
            }
        }

        val addedNorm = added.map { norm(it) }
        val dialogOpened = !pkgChanged &&
            afterNodes.size in 1..7 &&
            (beforeNodes.size >= afterNodes.size + 3 || addedNorm.count { it in dialogActionLabels } >= 2) &&
            addedNorm.any { it in dialogActionLabels }

        return ChangeReport(
            packageChanged = pkgChanged,
            titleChanged = titleChanged,
            dialogOpened = dialogOpened,
            addedLabels = added,
            removedLabels = removed,
            toggledControls = toggled,
            inputsChanged = inputsChanged,
            keyboardChanged = beforeKeyboardVisible != afterKeyboardVisible,
            focusChanged = norm(beforeFocused) != norm(afterFocused),
        )
    }
}
