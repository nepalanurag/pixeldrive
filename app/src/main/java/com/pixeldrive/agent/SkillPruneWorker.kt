package com.pixeldrive.agent

import android.content.Context
import androidx.work.CoroutineWorker
import androidx.work.ExistingPeriodicWorkPolicy
import androidx.work.PeriodicWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import com.pixeldrive.agent.agent.ModelResidencyManager
import com.pixeldrive.agent.agent.skill.SkillPruner
import com.pixeldrive.agent.agent.skill.SkillStore
import java.util.concurrent.TimeUnit

/** Weekly storage hygiene: dead packages, failing skills and LRU under the 25 MB cap. */
class SkillPruneWorker(appContext: Context, params: WorkerParameters) : CoroutineWorker(appContext, params) {
    override suspend fun doWork(): Result {
        return try {
            val store = SkillStore.get(applicationContext)
            val installed = applicationContext.packageManager.getInstalledApplications(0)
                .map { it.packageName }.toSet()
            val all = store.all()
            // Enforce disk cap first, then run the pure policy.
            val decision = SkillPruner.plan(all, installed, sizeOf = { store.sizeOf(it.skillId) })
            for (id in decision.deleteIds) store.delete(id)
            if (store.totalBytes() > SkillPruner.HARD_CAP_BYTES) {
                for (skill in store.all().sortedBy { it.lastUsedAt }) {
                    if (store.totalBytes() <= SkillPruner.SOFT_LIMIT_BYTES) break
                    store.delete(skill.skillId)
                }
            }
            AgentModels.init(applicationContext as android.app.Application)
            // Also drop heavy idle models when hygiene runs.
            AgentModels.residency.unloadAll()
            Result.success()
        } catch (_: Exception) {
            Result.retry()
        }
    }
}

object SkillPruneScheduler {
    private const val WORK_NAME = "skill-store-prune-weekly"

    fun schedule(context: Context) {
        val request = PeriodicWorkRequestBuilder<SkillPruneWorker>(7, TimeUnit.DAYS).build()
        WorkManager.getInstance(context).enqueueUniquePeriodicWork(
            WORK_NAME, ExistingPeriodicWorkPolicy.KEEP, request
        )
    }
}
