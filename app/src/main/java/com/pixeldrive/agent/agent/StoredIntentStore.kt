package com.pixeldrive.agent.agent

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import org.json.JSONArray
import org.json.JSONObject

/**
 * One user-defined shortcut or deep link matched by the instant fast path.
 * Trigger and aliases are exact normalized phrases; extras are string values
 * encoded as JSON in SQLite.
 */
data class StoredIntent(
    val id: Long = 0L,
    val trigger: String,
    val aliases: List<String> = emptyList(),
    val action: String,
    val dataUri: String? = null,
    val packageName: String? = null,
    val extras: Map<String, String> = emptyMap(),
    val requiresConfirmation: Boolean = false,
)

/** Pure JSON codec for the stored_intents table (testable on the host JVM). */
object StoredIntentCodec {
    fun encodeExtras(extras: Map<String, String>): String {
        val obj = JSONObject()
        for ((key, value) in extras) obj.put(key, value)
        return obj.toString()
    }

    fun decodeExtras(json: String?): Map<String, String> {
        if (json.isNullOrBlank()) return emptyMap()
        return runCatching {
            val obj = JSONObject(json)
            val out = linkedMapOf<String, String>()
            val keys = obj.keys()
            while (keys.hasNext()) {
                val key = keys.next()
                out[key] = obj.optString(key, "")
            }
            out
        }.getOrDefault(emptyMap())
    }

    fun encodeAliases(aliases: List<String>): String {
        val arr = JSONArray()
        aliases.forEach { arr.put(it) }
        return arr.toString()
    }

    fun decodeAliases(json: String?): List<String> {
        if (json.isNullOrBlank()) return emptyList()
        return runCatching {
            val arr = JSONArray(json)
            (0 until arr.length()).mapNotNull { i ->
                arr.optString(i, "").trim().takeIf { it.isNotEmpty() }
            }
        }.getOrDefault(emptyList())
    }
}

/**
 * Local SQLite store for custom instant intents. The table is small and the
 * whole list is cached in RAM so matching stays under a millisecond.
 */
class StoredIntentStore private constructor(context: Context) :
    SQLiteOpenHelper(context.applicationContext, DB_NAME, null, 1) {

    private val appContext = context.applicationContext
    @Volatile private var cached: List<StoredIntent>? = null
    private val lock = Any()

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE stored_intents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trigger_phrase TEXT NOT NULL,
                aliases TEXT NOT NULL DEFAULT '[]',
                intent_action TEXT NOT NULL,
                data_uri TEXT,
                package_name TEXT,
                extras_json TEXT NOT NULL DEFAULT '{}',
                requires_confirmation INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL
            )
            """.trimIndent()
        )
        db.execSQL("CREATE INDEX idx_stored_intents_trigger ON stored_intents(trigger_phrase)")
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        db.execSQL("DROP TABLE IF EXISTS stored_intents")
        onCreate(db)
    }

    /** In-memory snapshot for the fast path; null until loaded off the main thread. */
    fun cached(): List<StoredIntent>? = cached

    /** Validates a stored deep link against the local PhoneIndex in RAM. */
    fun resolveDeepLink(uri: String, expectedPackage: String? = null): DeepLinkMatch? {
        val index = PhoneIndex.get(appContext)
        if (expectedPackage.isNullOrBlank()) return index.resolveDeepLink(uri)
        val match = index.resolveDeepLink(uri, expectedPackage) ?: return null
        return if (match.pattern.scheme in deepLinkSchemesFor(expectedPackage)) match else null
    }

    /** Deep-link schemes discovered for an installed package. */
    fun deepLinkSchemesFor(packageName: String): List<String> =
        PhoneIndex.get(appContext).deepLinkSchemesFor(packageName)

    fun all(): List<StoredIntent> {
        cached?.let { return it }
        return synchronized(lock) {
            cached?.let { return it }
            val out = mutableListOf<StoredIntent>()
            runCatching {
                readableDatabase.query(
                    "stored_intents",
                    arrayOf(
                        "id", "trigger_phrase", "aliases", "intent_action",
                        "data_uri", "package_name", "extras_json", "requires_confirmation",
                    ),
                    null, null, null, null, "id ASC",
                ).use { c ->
                    while (c.moveToNext()) {
                        val trigger = c.getString(c.getColumnIndexOrThrow("trigger_phrase")).trim()
                        val action = c.getString(c.getColumnIndexOrThrow("intent_action")).trim()
                        if (trigger.isEmpty() || action.isEmpty()) continue
                        out.add(
                            StoredIntent(
                                id = c.getLong(c.getColumnIndexOrThrow("id")),
                                trigger = trigger,
                                aliases = StoredIntentCodec.decodeAliases(c.getString(c.getColumnIndexOrThrow("aliases"))),
                                action = action,
                                dataUri = c.getString(c.getColumnIndexOrThrow("data_uri"))?.takeIf { it.isNotBlank() },
                                packageName = c.getString(c.getColumnIndexOrThrow("package_name"))?.takeIf { it.isNotBlank() },
                                extras = StoredIntentCodec.decodeExtras(c.getString(c.getColumnIndexOrThrow("extras_json"))),
                                requiresConfirmation = c.getInt(c.getColumnIndexOrThrow("requires_confirmation")) != 0,
                            )
                        )
                    }
                }
            }
            cached = out
            out
        }
    }

    fun save(intent: StoredIntent): Long {
        val values = ContentValues().apply {
            put("trigger_phrase", intent.trigger.trim())
            put("aliases", StoredIntentCodec.encodeAliases(intent.aliases))
            put("intent_action", intent.action.trim())
            put("data_uri", intent.dataUri)
            put("package_name", intent.packageName)
            put("extras_json", StoredIntentCodec.encodeExtras(intent.extras))
            put("requires_confirmation", if (intent.requiresConfirmation) 1 else 0)
            put("created_at", System.currentTimeMillis())
        }
        val id = synchronized(lock) {
            val result = if (intent.id > 0L) {
                val updated = writableDatabase.update("stored_intents", values, "id = ?", arrayOf(intent.id.toString()))
                if (updated > 0) intent.id else writableDatabase.insertOrThrow("stored_intents", null, values)
            } else {
                writableDatabase.insertOrThrow("stored_intents", null, values)
            }
            cached = null
            result
        }
        return id
    }

    fun delete(id: Long) {
        synchronized(lock) {
            writableDatabase.delete("stored_intents", "id = ?", arrayOf(id.toString()))
            cached = null
        }
    }

    fun clear() {
        synchronized(lock) {
            writableDatabase.delete("stored_intents", null, null)
            cached = null
        }
    }

    internal fun invalidateCache() {
        cached = null
    }

    companion object {
        private const val DB_NAME = "stored_intents.db"
        @Volatile private var instance: StoredIntentStore? = null

        fun get(context: Context): StoredIntentStore =
            instance ?: synchronized(this) {
                instance ?: StoredIntentStore(context).also { instance = it }
            }
    }
}
