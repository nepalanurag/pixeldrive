package com.pixeldrive.agent.agent

import com.pixeldrive.agent.agent.skill.TrajectoryStep
import com.pixeldrive.agent.agent.skill.UiNode
import com.pixeldrive.agent.agent.skill.UiSnapshot
import org.json.JSONObject

/** Maps a verified NPU vision action into a compact distiller trajectory step. */
object TrajectoryMapper {
    fun targetNodeAt(action: AgentAction, snapshot: UiSnapshot?): UiNode? {
        val snap = snapshot ?: return null
        val (x, y) = when (action) {
            is AgentAction.Tap -> action.x to action.y
            is AgentAction.DoubleTap -> action.x to action.y
            is AgentAction.LongPress -> action.x to action.y
            else -> return null
        }
        return snap.nodes.filter { it.bounds.contains(x, y) }
            .minByOrNull { (it.bounds.right - it.bounds.left).toLong() * (it.bounds.bottom - it.bounds.top) }
    }

    fun fromAction(action: AgentAction, snapshot: UiSnapshot?, postSnapshot: UiSnapshot? = null): TrajectoryStep {
        val node = targetNodeAt(action, snapshot)
        val prePackage = snapshot?.packageName
        val preHash = snapshot?.windowHash
        val postPackage = postSnapshot?.packageName
        val postHash = postSnapshot?.windowHash
        return when (action) {
            is AgentAction.Tap -> TrajectoryStep(
                action = "TAP", anchorText = node?.text ?: node?.contentDescription, viewId = node?.viewId,
                contentDescription = node?.contentDescription, className = node?.className,
                x = action.x, y = action.y, prePackage = prePackage, postPackage = postPackage,
                preWindowHash = preHash, postWindowHash = postHash,
            )
            is AgentAction.DoubleTap -> TrajectoryStep(
                action = "DOUBLE_TAP", anchorText = node?.text ?: node?.contentDescription, viewId = node?.viewId,
                contentDescription = node?.contentDescription, className = node?.className,
                x = action.x, y = action.y, prePackage = prePackage, postPackage = postPackage,
                preWindowHash = preHash, postWindowHash = postHash,
            )
            is AgentAction.LongPress -> TrajectoryStep(
                action = "LONG_PRESS", anchorText = node?.text ?: node?.contentDescription, viewId = node?.viewId,
                contentDescription = node?.contentDescription, className = node?.className,
                x = action.x, y = action.y, prePackage = prePackage, postPackage = postPackage,
                preWindowHash = preHash, postWindowHash = postHash,
            )
            is AgentAction.Swipe -> TrajectoryStep(
                action = "SWIPE", x = action.fromX, y = action.fromY,
                toX = action.toX, toY = action.toY, durationMs = action.durationMs,
                prePackage = prePackage, postPackage = postPackage, preWindowHash = preHash, postWindowHash = postHash,
            )
            is AgentAction.Scroll -> TrajectoryStep(
                action = "SCROLL", textTemplate = action.direction,
                prePackage = prePackage, postPackage = postPackage, preWindowHash = preHash, postWindowHash = postHash,
            )
            is AgentAction.TypeText -> TrajectoryStep(
                action = "TYPE", textTemplate = action.text, prePackage = prePackage, postPackage = postPackage,
                preWindowHash = preHash, postWindowHash = postHash,
            )
            is AgentAction.Key -> TrajectoryStep(
                action = "KEY", textTemplate = action.key, prePackage = prePackage, postPackage = postPackage,
                preWindowHash = preHash, postWindowHash = postHash,
            )
            is AgentAction.OpenApp -> TrajectoryStep(
                action = "OPEN_APP", textTemplate = action.name, prePackage = prePackage, postPackage = postPackage,
                preWindowHash = preHash, postWindowHash = postHash,
            )
            is AgentAction.AppFunction -> TrajectoryStep(
                action = "APP_FUNCTION",
                intentAction = action.functionIdentifier,
                intentData = JSONObject()
                    .put("package", action.targetPackage)
                    .put("args", JSONObject(action.params))
                    .toString(),
                prePackage = prePackage, postPackage = postPackage, preWindowHash = preHash, postWindowHash = postHash,
            )
            is AgentAction.Wait -> TrajectoryStep(
                action = "WAIT", durationMs = action.ms, prePackage = prePackage, postPackage = postPackage,
                preWindowHash = preHash, postWindowHash = postHash,
            )
            is AgentAction.Answer -> TrajectoryStep("ANSWER", prePackage = prePackage)
            is AgentAction.Guide -> TrajectoryStep("GUIDE", prePackage = prePackage)
            is AgentAction.AskUser -> TrajectoryStep("ASK_USER", prePackage = prePackage)
            AgentAction.Done -> TrajectoryStep("DONE", prePackage = prePackage)
        }
    }
}
