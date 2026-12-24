package com.pixeldrive.agent.agent

enum class Tier(val label: String) {
    TIER0_BLIND("Tier 0 · blind"),
    TIER1A_INSTANT("Instant"),
    TIER1B_COMPILED("Compiled skill"),
    TIER1B_ROUTER("NPU agent"),
    TIER2_VLM("NPU vision"),
}

data class RouteDecision(
    val tier: Tier,
    val instant: InstantCommand? = null,
    val blindAction: BlindAction? = null,
    val blindApp: BlindApp? = null,
    val guide: Boolean = false,
    val guideTarget: String? = null,
    val needsScreenshot: Boolean = false,
    val screenQuestion: Boolean = false,
    val requiresConfirmation: Boolean = false,
    val confirmation: ConfirmationRequest? = null,
    val informational: Boolean = false,
)

/**
 * Zero-AI-first escalation ladder. Every command enters at the lowest tier that can
 * handle it and escalates only on a miss.
 */
object EscalationLadder {
    /**
     * Compiled skill replay is disabled on the live path so PixelDrive always
     * reasons directly over live screen state without running stale scripts.
     */
    @Suppress("UNUSED_PARAMETER")
    fun requiresSkillLookup(preliminary: RouteDecision): Boolean = false

    /** Tier after the NPU screen agent fails to produce an action. */
    fun routerMissTier(hasVlm: Boolean): Tier = if (hasVlm) Tier.TIER2_VLM else Tier.TIER1B_ROUTER

    fun decide(
        rawText: String,
        foregroundPackage: String?,
        hasCompiledSkill: Boolean = false,
        hasTpuRouter: Boolean = false,
        hasVlm: Boolean = true,
        storedIntents: List<StoredIntent> = emptyList(),
        contacts: ContactIndex = ContactIndex.EMPTY,
        nowMillis: Long = System.currentTimeMillis(),
    ): RouteDecision {
        val text = rawText.trim()
        val instant = CommandParser.parse(text, storedIntents, contacts, nowMillis)
        val informational = NpuAgentPrompt.isInformationalQuestion(text)
        // Draft-only intents (ACTION_DIAL / ACTION_SENDTO) open pre-filled UIs and never
        // dial/send by themselves, so they skip text confirmation friction.
        val draftOnly = instant is InstantCommand.CallContact ||
            instant is InstantCommand.SmsDraft ||
            instant is InstantCommand.EmailDraft
        var confirmation = if (draftOnly) null else ConfirmationPolicy.detect(text)

        // Tier 1A: instant deterministic system/app actions.
        if (instant != null) {
            if (instant is InstantCommand.StoredIntentMatch) {
                val stored = instant.intent
                if (confirmation == null) {
                    confirmation = ConfirmationPolicy.detectIntent(stored.action, stored.dataUri)
                }
                if (confirmation == null && stored.requiresConfirmation) {
                    confirmation = ConfirmationRequest(ActionKind.OTHER_EXTERNAL, "Run shortcut", text)
                }
            }
            return RouteDecision(
                tier = Tier.TIER1A_INSTANT,
                instant = instant,
                requiresConfirmation = confirmation != null,
                confirmation = confirmation,
            )
        }

        // Guide mode and screen-aware Q&A always take the cold visual path.
        if (ScreenQuestionClassifier.isGuideRequest(text)) {
            return RouteDecision(
                tier = Tier.TIER2_VLM,
                guide = true,
                guideTarget = ScreenQuestionClassifier.guideTarget(text),
                needsScreenshot = true,
                screenQuestion = true,
            )
        }

        // Tier 0: blind keyword control only inside opaque short-video apps.
        val blindApp = BlindApp.forPackage(foregroundPackage)
        val blindAction = BlindAppPolicy.parseKeyword(text)
        if (blindAction != null && blindApp != null) {
            return RouteDecision(
                tier = Tier.TIER0_BLIND,
                blindAction = blindAction,
                blindApp = blindApp,
                needsScreenshot = false,
            )
        }

        // Screen-aware Q&A with deictic/visual cues must carry the live screenshot
        // to the VLM; it cannot be answered by a text-only router or skill.
        if (ScreenQuestionClassifier.requiresScreenshot(text)) {
            return RouteDecision(
                tier = Tier.TIER2_VLM,
                needsScreenshot = true,
                screenQuestion = true,
            )
        }

        // Compiled skill replay is intentionally bypassed on the live path so PixelDrive
        // never replays stale saved multi-step scripts from skills.db.
        // Tier 1B: Gemma 4 E2B NPU screen-control agent on Tensor G6.
        if (hasTpuRouter) {
            return RouteDecision(
                tier = Tier.TIER1B_ROUTER,
                needsScreenshot = false,
                informational = informational,
            )
        }

        // Tier 2: cold visual agent, last resort.
        return RouteDecision(
            tier = Tier.TIER2_VLM,
            needsScreenshot = true,
            informational = informational,
        )
    }
}
