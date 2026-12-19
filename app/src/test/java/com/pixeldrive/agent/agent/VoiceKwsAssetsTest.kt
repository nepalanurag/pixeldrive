package com.pixeldrive.agent.agent

import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class VoiceKwsAssetsTest {
    @Test fun keywordsUseTokensPresentInBundledTokensFile() {
        val dir = listOf(
            File("src/main/assets/models/kws"),
            File("app/src/main/assets/models/kws"),
        ).firstOrNull { it.isDirectory } ?: error("KWS assets directory not found")
        val tokens = File(dir, "tokens.txt").readLines()
            .mapNotNull { it.trim().substringBefore(' ').takeIf { t -> t.isNotEmpty() } }
            .toSet()
        val keywords = File(dir, "keywords.txt").readLines()
            .map { it.trim() }
            .filter { it.isNotEmpty() && !it.startsWith("#") }
        assertTrue("keywords.txt must not be empty", keywords.isNotEmpty())
        val labels = keywords.map { line ->
            val parts = line.split('@')
            assertTrue("keyword must contain @label: $line", parts.size == 2)
            val tokenSequence = parts[0].trim().split(Regex("\\s+"))
            assertTrue("keyword has no tokens: $line", tokenSequence.isNotEmpty())
            for (token in tokenSequence) {
                assertTrue("token '$token' missing from tokens.txt in line: $line", token in tokens)
            }
            parts[1].trim()
        }
        for (required in listOf("next", "previous", "like", "pause", "back", "stop")) {
            assertTrue("keyword label '$required' must be present", required in labels)
        }
    }
}
