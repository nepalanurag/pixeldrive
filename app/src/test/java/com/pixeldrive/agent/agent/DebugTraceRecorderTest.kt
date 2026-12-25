package com.pixeldrive.agent.agent

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.file.Files

class DebugTraceRecorderTest {
    @Test fun writesStructuredJsonlForAllEventTypesAndRedactsSensitiveData() {
        val dir = Files.createTempDirectory("pd-trace-test").toFile()
        try {
            var now = 1_000L
            val writer = TraceLogWriter(dir, maxBytes = 16_384L, clock = { now++ })
            writer.append(
                "wake_hit",
                mapOf("mode" to "WAKE_KWS", "threshold" to 0.10, "score" to 2.6, "wakeWord" to "HEY_PIXEL"),
            )
            writer.append(
                "wake_miss",
                mapOf("peakRms" to 0.0412, "tokens" to listOf("▁HE", "Y"), "mode" to "WAKE_KWS", "threshold" to 0.10, "score" to 2.6),
            )
            writer.append(
                "command_start",
                mapOf("source" to "overlay", "text" to "type password mySecret123", "foregroundPkg" to "com.example.app", "screenTitle" to "Login"),
            )
            writer.append(
                "step",
                mapOf("tier" to "NPU", "stepIndex" to 1, "pick" to "Type(4111 1111 1111 1111)", "method" to "action_click", "ms" to 420L),
            )
            writer.append(
                "confirm_gate",
                mapOf("kind" to "DELETE", "actionLabel" to "Clear chat", "approved" to false, "promptShown" to "Confirm \"Delete\"?"),
            )
            writer.append(
                "command_finish",
                mapOf("ok" to true, "cancelled" to false, "message" to "Done", "badge" to "NPU · 1 step", "elapsedMs" to 900L),
            )

            val lines = writer.currentFile.readLines().map { JSONObject(it) }
            assertEquals(6, lines.size)
            assertEquals("wake_hit", lines[0].getString("event"))
            assertEquals("wake_miss", lines[1].getString("event"))
            assertEquals("▁HE", lines[1].getJSONArray("tokens").getString(0))
            assertEquals("command_start", lines[2].getString("event"))
            assertFalse("raw password must be redacted", lines[2].getString("text").contains("mySecret123"))
            assertTrue(lines[2].getString("text").contains("[REDACTED]"))
            assertFalse("card digits must be redacted", lines[3].getString("pick").contains("4111 1111"))
            assertTrue(lines[3].getString("pick").contains("[REDACTED_CARD]"))
            assertEquals("confirm_gate", lines[4].getString("event"))
            assertEquals(false, lines[4].getBoolean("approved"))
            assertEquals("command_finish", lines[5].getString("event"))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test fun rollsSessionJsonlWhenSizeCapIsExceeded() {
        val dir = Files.createTempDirectory("pd-trace-roll").toFile()
        try {
            val writer = TraceLogWriter(dir, maxBytes = 250L, clock = { 1234L })
            repeat(12) { idx ->
                writer.append(
                    "step",
                    mapOf("tier" to "NPU", "stepIndex" to idx, "pick" to "x".repeat(40)),
                )
            }
            assertTrue("session.jsonl must exist", writer.currentFile.exists())
            assertTrue("session.jsonl.1 backup must exist after rollover", writer.backupFile.exists())
            assertTrue("current file must stay bounded under maxBytes", writer.currentFile.length() <= 250L)
            assertTrue("backup file must stay bounded under maxBytes", writer.backupFile.length() <= 250L)
        } finally {
            dir.deleteRecursively()
        }
    }
}
