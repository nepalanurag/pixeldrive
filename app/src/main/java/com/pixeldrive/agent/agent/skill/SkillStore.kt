package com.pixeldrive.agent.agent.skill

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import org.json.JSONObject

/**
 * SQLite Skill Store. Hard ceiling is 25 MB total. It stores only compact
 * JSON templates, typed parameter schemas and fp16 embeddings. It never stores
 * screenshots, images, audio files or raw transcripts.
 */
class SkillStore private constructor(context: Context) :
    SQLiteOpenHelper(context.applicationContext, DB_NAME, null, 1), SkillRepository {

    private val appContext = context.applicationContext

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE skills (
                skill_id TEXT PRIMARY KEY,
                canonical_intent TEXT NOT NULL,
                target_package TEXT NOT NULL,
                compiled_version_code INTEGER NOT NULL,
                payload TEXT NOT NULL,
                embedding BLOB NOT NULL,
                bytes INTEGER NOT NULL,
                last_used_at INTEGER NOT NULL
            )
            """.trimIndent()
        )
        db.execSQL("CREATE INDEX idx_skills_package ON skills(target_package)")
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        db.execSQL("DROP TABLE IF EXISTS skills")
        onCreate(db)
    }

    override fun all(): List<Skill> {
        val out = mutableListOf<Skill>()
        readableDatabase.query("skills", arrayOf("payload"), null, null, null, null, "last_used_at DESC").use { c ->
            while (c.moveToNext()) {
                runCatching { SkillCodec.fromJson(JSONObject(c.getString(0))) }.getOrNull()?.let(out::add)
            }
        }
        return out
    }

    override fun findings(packageName: String): List<Skill> {
        val out = mutableListOf<Skill>()
        readableDatabase.query("skills", arrayOf("payload"), "target_package = ?", arrayOf(packageName),
            null, null, "last_used_at DESC").use { c ->
            while (c.moveToNext()) {
                runCatching { SkillCodec.fromJson(JSONObject(c.getString(0))) }.getOrNull()?.let(out::add)
            }
        }
        return out
    }

    override fun save(skill: Skill) {
        enforceQuota(addingBytes = SkillPruner.estimateBytes(skill))
        val values = valuesFor(skill)
        writableDatabase.insertWithOnConflict("skills", null, values, SQLiteDatabase.CONFLICT_REPLACE)
    }

    /** Atomic patch for self-healing: steps k..n and compiled_version_code update together. */
    override fun update(skill: Skill) {
        enforceQuota(addingBytes = 0L)
        writableDatabase.beginTransaction()
        try {
            val values = valuesFor(skill)
            val updated = writableDatabase.update("skills", values, "skill_id = ?", arrayOf(skill.skillId))
            if (updated == 0) writableDatabase.insertOrThrow("skills", null, values)
            writableDatabase.setTransactionSuccessful()
        } finally {
            writableDatabase.endTransaction()
        }
    }

    override fun delete(skillId: String) {
        writableDatabase.delete("skills", "skill_id = ?", arrayOf(skillId))
    }

    override fun totalBytes(): Long {
        readableDatabase.rawQuery("SELECT COALESCE(SUM(bytes), 0) FROM skills", null).use { c ->
            return if (c.moveToFirst()) c.getLong(0) else 0L
        }
    }

    fun sizeOf(skillId: String): Long {
        readableDatabase.rawQuery("SELECT bytes FROM skills WHERE skill_id = ?", arrayOf(skillId)).use { c ->
            return if (c.moveToFirst()) c.getLong(0) else 0L
        }
    }

    /** Runs the pure pruning policy and deletes the chosen rows. */
    fun prune(installedPackages: Set<String>): PruneDecision {
        val decision = SkillPruner.plan(all(), installedPackages, sizeOf = { sizeOf(it.skillId) })
        for (id in decision.deleteIds) delete(id)
        return decision
    }

    /** Verifies no media files ever live in the skill store directory. */
    fun mediaFilesInStore(): List<String> {
        val dir = appContext.getDatabasePath(DB_NAME).parentFile ?: return emptyList()
        return dir.listFiles()?.filter {
            val n = it.name.lowercase()
            n.endsWith(".png") || n.endsWith(".jpg") || n.endsWith(".jpeg") || n.endsWith(".webp") || n.endsWith(".wav")
        }?.map { it.name } ?: emptyList()
    }

    private fun enforceQuota(addingBytes: Long) {
        val current = totalBytes()
        if (current + addingBytes <= SkillPruner.HARD_CAP_BYTES) return
        // Drop lowest-utility LRU entries until under the soft limit.
        for (skill in all().sortedBy { it.lastUsedAt }) {
            if (totalBytes() + addingBytes <= SkillPruner.SOFT_LIMIT_BYTES) break
            delete(skill.skillId)
        }
    }

    private fun valuesFor(skill: Skill): ContentValues {
        val json = SkillCodec.toJson(skill).toString()
        return ContentValues().apply {
            put("skill_id", skill.skillId)
            put("canonical_intent", skill.canonicalIntent.take(256))
            put("target_package", skill.targetPackage.take(200))
            put("compiled_version_code", skill.compiledVersionCode)
            put("payload", json)
            put("embedding", skill.embeddingFp16)
            put("bytes", SkillPruner.estimateBytes(skill))
            put("last_used_at", skill.lastUsedAt)
        }
    }

    companion object {
        private const val DB_NAME = "skills.db"
        @Volatile private var instance: SkillStore? = null

        fun get(context: Context): SkillStore {
            return instance ?: synchronized(this) {
                instance ?: SkillStore(context).also { instance = it }
            }
        }
    }
}
