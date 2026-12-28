package com.pixeldrive.agent.agent

import android.content.ContentValues
import android.content.Context
import android.database.Cursor
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.sqrt

/**
 * Pure-JVM 256-dim Matryoshka (MRL) vector helper for EmbeddingGemma-300M.
 * Truncates full embeddings to [dim], L2-normalizes, and packs/unpacks compact SQLite BLOBs.
 */
object MatryoshkaVector {
    const val DEFAULT_DIM = 256

    fun truncateAndNormalize(vec: FloatArray, dim: Int = DEFAULT_DIM): FloatArray {
        if (vec.isEmpty() || dim <= 0) return FloatArray(0)
        val n = minOf(vec.size, dim)
        var sumSq = 0.0
        for (i in 0 until n) sumSq += vec[i].toDouble() * vec[i].toDouble()
        val norm = sqrt(sumSq).toFloat()
        val out = FloatArray(n)
        if (norm > 1e-8f) {
            for (i in 0 until n) out[i] = vec[i] / norm
        }
        return out
    }

    fun cosine(a: FloatArray, b: FloatArray): Float {
        val n = minOf(a.size, b.size)
        if (n == 0) return 0f
        var dot = 0f
        var na = 0f
        var nb = 0f
        for (i in 0 until n) {
            dot += a[i] * b[i]
            na += a[i] * a[i]
            nb += b[i] * b[i]
        }
        val denom = sqrt(na * nb)
        return if (denom > 1e-8f) (dot / denom).coerceIn(-1f, 1f) else 0f
    }

    fun toBytes(vec: FloatArray): ByteArray {
        val buf = ByteBuffer.allocate(vec.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in vec) buf.putFloat(v)
        return buf.array()
    }

    fun fromBytes(bytes: ByteArray): FloatArray {
        if (bytes.size % 4 != 0) return FloatArray(0)
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        return FloatArray(bytes.size / 4) { buf.getFloat() }
    }
}

/** Parameterized procedural memory entry persisted with FTS5 + 256-dim MRL embedding. */
data class ProceduralTrajectory(
    val id: Long = 0L,
    val packageName: String,
    val appVersion: String,
    val intentTemplate: String,
    val screenSignature: String,
    val steps: List<String>,
    val userSlots: Map<String, String> = emptyMap(),
    val tip: String? = null,
    val embedding: FloatArray = FloatArray(0),
    val successes: Int = 1,
    val failures: Int = 0,
    val updatedAt: Long = System.currentTimeMillis(),
    val chromeHash: String = "",
    val taintedByRecovery: Boolean = false,
) {
    /** True when repeated drift failures demoted this trajectory below automatic replay trust. */
    fun isDrifted(): Boolean = failures >= 2 && failures >= successes

    /** True when this trajectory contains concrete, executable replay steps (not just "Done"). */
    fun hasReplayableSteps(): Boolean = steps.any {
        it.startsWith("tap:") || it.startsWith("type:") || it.startsWith("open_app:")
    }
}

/** Pure-JVM slot substitution + hybrid FTS/lexical + cosine ranker. */
object ProceduralRetriever {
    private val NON_WORD_REGEX = Regex("\\W+")

    fun substituteSlots(template: String, slots: Map<String, String>): String {
        var out = template
        for ((k, v) in slots) {
            out = out.replace("{$k}", v)
        }
        return out
    }

    fun templateize(text: String, slotValue: String, slotName: String): String {
        if (slotValue.isBlank()) return text
        return text.replace(slotValue, "{$slotName}", ignoreCase = true)
    }

    internal fun tokenize(text: String): Set<String> =
        text.lowercase(Locale.ROOT)
            .split(NON_WORD_REGEX)
            .filter { it.length >= 2 }
            .toSet()

    private fun tokenOverlap(queryTokens: Set<String>, candidate: String): Float {
        if (queryTokens.isEmpty()) return 0f
        val c = tokenize(candidate)
        if (c.isEmpty()) return 0f
        var hits = 0
        for (tok in queryTokens) {
            if (tok in c) hits++
        }
        return hits.toFloat() / queryTokens.size.toFloat()
    }

    /**
     * Ranks non-drifted trajectories matching [packageName] using hybrid score:
     * `0.40 * lexical/FTS5 + 0.60 * MRL cosine`. Returns top hit when score >= [minScore].
     */
    fun bestMatch(
        query: String,
        queryEmbedding: FloatArray,
        packageName: String?,
        candidates: List<ProceduralTrajectory>,
        minScore: Float = 0.62f,
    ): ProceduralTrajectory? {
        val qMrl = MatryoshkaVector.truncateAndNormalize(queryEmbedding)
        val qTokens = tokenize(query)
        val hasQEmb = qMrl.isNotEmpty()
        var best: ProceduralTrajectory? = null
        var bestScore = Float.NEGATIVE_INFINITY
        for (traj in candidates) {
            if (traj.isDrifted()) continue
            if (!packageName.isNullOrBlank() && !traj.packageName.equals(packageName, ignoreCase = true)) continue
            val lex = tokenOverlap(qTokens, traj.intentTemplate)
            val score = if (hasQEmb && traj.embedding.isNotEmpty()) {
                val cos = MatryoshkaVector.cosine(qMrl, traj.embedding).coerceAtLeast(0f)
                0.40f * lex + 0.60f * cos
            } else lex
            if (score >= minScore && score > bestScore) {
                bestScore = score
                best = traj
            }
        }
        return best
    }
}

/**
 * Persistent SQLite procedural memory store combining FTS5 text indexing with
 * compact 256-dim L2-normalized Matryoshka BLOBs from EmbeddingGemma-300M.
 */
class ProceduralMemoryStore(context: Context) :
    SQLiteOpenHelper(context, DB_NAME, null, DB_VERSION) {

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS trajectories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                package_name TEXT NOT NULL,
                app_version TEXT NOT NULL,
                intent_template TEXT NOT NULL,
                screen_signature TEXT NOT NULL,
                steps_blob TEXT NOT NULL,
                user_slots TEXT NOT NULL,
                tip TEXT,
                embedding BLOB,
                successes INTEGER NOT NULL DEFAULT 1,
                failures INTEGER NOT NULL DEFAULT 0,
                updated_at INTEGER NOT NULL,
                chrome_hash TEXT NOT NULL DEFAULT ''
            )
            """.trimIndent()
        )
        db.execSQL(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS trajectories_fts USING fts5(
                intent_template, tip, content='trajectories', content_rowid='id'
            )
            """.trimIndent()
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < 2) {
            runCatching {
                db.execSQL("ALTER TABLE trajectories ADD COLUMN chrome_hash TEXT NOT NULL DEFAULT ''")
            }.onFailure {
                db.execSQL("DROP TABLE IF EXISTS trajectories_fts")
                db.execSQL("DROP TABLE IF EXISTS trajectories")
                onCreate(db)
            }
            return
        }
        db.execSQL("DROP TABLE IF EXISTS trajectories_fts")
        db.execSQL("DROP TABLE IF EXISTS trajectories")
        onCreate(db)
    }

    fun save(traj: ProceduralTrajectory): Long {
        if (traj.taintedByRecovery) return -1L
        val mrl = MatryoshkaVector.truncateAndNormalize(traj.embedding)
        val embBytes = if (mrl.isNotEmpty()) MatryoshkaVector.toBytes(mrl) else null
        val stepsBlob = traj.steps.joinToString("\n")
        val userSlots = traj.userSlots.entries.joinToString("||") { "${it.key}=${it.value}" }
        val db = writableDatabase
        db.beginTransaction()
        try {
            // Deduplicate exact repeat saves by incrementing successes on the existing row.
            val existing = db.rawQuery(
                "SELECT id, intent_template, tip, embedding FROM trajectories WHERE package_name = ? AND intent_template = ? AND screen_signature = ? AND chrome_hash = ? AND steps_blob = ? AND user_slots = ? LIMIT 1",
                arrayOf(traj.packageName, traj.intentTemplate, traj.screenSignature, traj.chromeHash, stepsBlob, userSlots),
            ).use { c ->
                if (c.moveToFirst()) {
                    Triple(c.getLong(0), c.getString(1).orEmpty(), c.getString(2)) to !c.isNull(3)
                } else null
            }
            if (existing != null) {
                val (id, oldTemplate, oldTip) = existing.first
                val hadEmb = existing.second
                val newTip = traj.tip ?: oldTip
                val cv = ContentValues().apply {
                    put("updated_at", traj.updatedAt)
                    if (traj.tip != null) put("tip", traj.tip)
                    if (embBytes != null && !hadEmb) put("embedding", embBytes)
                }
                db.update("trajectories", cv, "id = ?", arrayOf(id.toString()))
                db.execSQL("UPDATE trajectories SET successes = successes + 1 WHERE id = ?", arrayOf<Any>(id))
                if (newTip != oldTip) {
                    runCatching {
                        db.execSQL(
                            "INSERT INTO trajectories_fts(trajectories_fts, rowid, intent_template, tip) VALUES ('delete', ?, ?, ?)",
                            arrayOf<Any?>(id, oldTemplate, oldTip.orEmpty()),
                        )
                        db.execSQL(
                            "INSERT INTO trajectories_fts(rowid, intent_template, tip) VALUES (?, ?, ?)",
                            arrayOf<Any?>(id, traj.intentTemplate, newTip.orEmpty()),
                        )
                    }
                }
                db.setTransactionSuccessful()
                return id
            }
            val cv = ContentValues().apply {
                put("package_name", traj.packageName)
                put("app_version", traj.appVersion)
                put("intent_template", traj.intentTemplate)
                put("screen_signature", traj.screenSignature)
                put("steps_blob", stepsBlob)
                put("user_slots", userSlots)
                put("tip", traj.tip)
                put("embedding", embBytes)
                put("successes", traj.successes)
                put("failures", traj.failures)
                put("updated_at", traj.updatedAt)
                put("chrome_hash", traj.chromeHash)
            }
            val id = db.insert("trajectories", null, cv)
            if (id > 0) {
                db.execSQL(
                    "INSERT INTO trajectories_fts(rowid, intent_template, tip) VALUES (?, ?, ?)",
                    arrayOf<Any?>(id, traj.intentTemplate, traj.tip.orEmpty()),
                )
            }
            db.setTransactionSuccessful()
            return id
        } finally {
            db.endTransaction()
        }
    }

    fun recordFailure(id: Long) {
        writableDatabase.execSQL(
            "UPDATE trajectories SET failures = failures + 1, updated_at = ? WHERE id = ?",
            arrayOf<Any>(System.currentTimeMillis(), id),
        )
    }

    fun recordSuccess(id: Long) {
        writableDatabase.execSQL(
            "UPDATE trajectories SET successes = successes + 1, updated_at = ? WHERE id = ?",
            arrayOf<Any>(System.currentTimeMillis(), id),
        )
    }

    fun findBest(query: String, queryEmbedding: FloatArray, packageName: String?): ProceduralTrajectory? {
        val db = readableDatabase
        val ftsMatch = buildFtsMatchQuery(query)
        val ftsList = if (ftsMatch != null) {
            runCatching { queryViaFts(db, ftsMatch, packageName) }.getOrNull()
        } else null
        if (ftsList != null) {
            return ProceduralRetriever.bestMatch(query, queryEmbedding, packageName, ftsList)
        }
        val list = queryFallbackScan(db, packageName)
        return ProceduralRetriever.bestMatch(query, queryEmbedding, packageName, list)
    }

    private fun buildFtsMatchQuery(query: String): String? {
        val tokens = ProceduralRetriever.tokenize(query)
        if (tokens.isEmpty() || tokens.size > MAX_FTS_TOKENS) return null
        val safe = tokens.filter { tok ->
            tok.all { (it in 'a'..'z') || (it in '0'..'9') || it == '_' }
        }
        if (safe.size != tokens.size) return null
        return safe.joinToString(" OR ") { "\"$it\"" }
    }

    private fun queryViaFts(
        db: SQLiteDatabase,
        ftsMatch: String,
        packageName: String?,
    ): List<ProceduralTrajectory> {
        val list = mutableListOf<ProceduralTrajectory>()
        val cursor = if (!packageName.isNullOrBlank()) {
            db.rawQuery(
                """
                SELECT t.id, t.package_name, t.app_version, t.intent_template, t.screen_signature,
                       t.steps_blob, t.user_slots, t.tip, t.embedding, t.successes, t.failures,
                       t.updated_at, t.chrome_hash
                FROM trajectories_fts f
                JOIN trajectories t ON t.id = f.rowid
                WHERE trajectories_fts MATCH ? AND t.package_name = ?
                  AND NOT (t.failures >= 2 AND t.failures >= t.successes)
                ORDER BY bm25(trajectories_fts)
                LIMIT $FTS_CANDIDATE_LIMIT
                """.trimIndent(),
                arrayOf(ftsMatch, packageName),
            )
        } else {
            db.rawQuery(
                """
                SELECT t.id, t.package_name, t.app_version, t.intent_template, t.screen_signature,
                       t.steps_blob, t.user_slots, t.tip, t.embedding, t.successes, t.failures,
                       t.updated_at, t.chrome_hash
                FROM trajectories_fts f
                JOIN trajectories t ON t.id = f.rowid
                WHERE trajectories_fts MATCH ?
                  AND NOT (t.failures >= 2 AND t.failures >= t.successes)
                ORDER BY bm25(trajectories_fts)
                LIMIT $FTS_CANDIDATE_LIMIT
                """.trimIndent(),
                arrayOf(ftsMatch),
            )
        }
        cursor.use { c ->
            while (c.moveToNext()) list.add(readTrajectory(c))
        }
        return list
    }

    private fun queryFallbackScan(db: SQLiteDatabase, packageName: String?): List<ProceduralTrajectory> {
        val list = mutableListOf<ProceduralTrajectory>()
        val cursor = if (!packageName.isNullOrBlank()) {
            db.rawQuery(
                "SELECT id, package_name, app_version, intent_template, screen_signature, steps_blob, user_slots, tip, embedding, successes, failures, updated_at, chrome_hash FROM trajectories WHERE package_name = ? AND NOT (failures >= 2 AND failures >= successes) LIMIT 500",
                arrayOf(packageName),
            )
        } else {
            db.rawQuery(
                "SELECT id, package_name, app_version, intent_template, screen_signature, steps_blob, user_slots, tip, embedding, successes, failures, updated_at, chrome_hash FROM trajectories WHERE NOT (failures >= 2 AND failures >= successes) LIMIT 500",
                null,
            )
        }
        cursor.use { c ->
            while (c.moveToNext()) list.add(readTrajectory(c))
        }
        return list
    }

    private fun readTrajectory(c: Cursor): ProceduralTrajectory {
        val rawSlots = c.getString(6)
        val slots = if (rawSlots.isNullOrBlank()) {
            emptyMap()
        } else {
            rawSlots.split("||").mapNotNull { kv ->
                val idx = kv.indexOf('=')
                if (idx > 0) kv.substring(0, idx) to kv.substring(idx + 1) else null
            }.toMap()
        }
        return ProceduralTrajectory(
            id = c.getLong(0),
            packageName = c.getString(1),
            appVersion = c.getString(2),
            intentTemplate = c.getString(3),
            screenSignature = c.getString(4),
            steps = c.getString(5).lines().filter { it.isNotBlank() },
            userSlots = slots,
            tip = c.getString(7)?.takeIf { it.isNotBlank() },
            embedding = c.getBlob(8)?.let { MatryoshkaVector.fromBytes(it) } ?: FloatArray(0),
            successes = c.getInt(9),
            failures = c.getInt(10),
            updatedAt = c.getLong(11),
            chromeHash = if (c.columnCount > 12) c.getString(12).orEmpty() else "",
        )
    }

    companion object {
        const val DB_NAME = "pixeldrive_procedural.db"
        const val DB_VERSION = 2
        private const val FTS_CANDIDATE_LIMIT = 64
        private const val MAX_FTS_TOKENS = 32
    }
}
