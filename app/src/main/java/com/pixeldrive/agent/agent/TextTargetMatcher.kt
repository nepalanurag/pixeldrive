package com.pixeldrive.agent.agent

import java.util.Locale

/**
 * Word-boundary-safe deterministic text target matcher.
 *
 * Adapted from fullselfbrowsing/FSB `act/TextTarget.kt` (MIT License):
 * https://github.com/fullselfbrowsing/FSB
 *
 * Prevents substring collisions such as "Follow" matching "Unfollow" or "Install"
 * matching "Uninstall", supports CJK scripts without spaces, ranks exact match >
 * separator-delimited row segment > word-start substring, prefers interactive nodes,
 * and distinguishes unambiguous single hits from ambiguous ties.
 */
object TextTargetMatcher {
    private val dashes = Regex("[\\u2010-\\u2015\\u2212]")
    private val okayWord = Regex("\\bokay\\b", RegexOption.IGNORE_CASE)
    private val spaces = Regex("\\s+")
    private val segmentSplitter = Regex("""[,·|•\n]+""")

    sealed interface MatchResult<out T> {
        data class One<T>(val value: T) : MatchResult<T>
        data class Several<T>(val values: List<T>) : MatchResult<T>
        data object None : MatchResult<Nothing>
    }

    data class Candidate<T>(
        val value: T,
        val label: String,
        val interactive: Boolean = true,
    )

    fun normalize(raw: String): String = raw.lowercase(Locale.ROOT)
        .replace(dashes, "-")
        .replace(okayWord, "ok")
        .replace(spaces, " ")
        .trim()

    fun compact(raw: String): String = normalize(raw).replace("-", "").replace(" ", "")

    fun isCjk(ch: Char): Boolean {
        val code = ch.code
        return code in 0x4E00..0x9FFF || // CJK Unified Ideographs
            code in 0x3400..0x4DBF ||    // CJK Extension A
            code in 0x3040..0x30FF ||    // Hiragana & Katakana
            code in 0xAC00..0xD7AF       // Hangul Syllables
    }

    /**
     * True when [index] inside [haystack] begins a word (or is a CJK character).
     * Ensures "follow" never matches inside "unfollow" and "install" never matches "uninstall".
     */
    fun startsAWord(haystack: String, index: Int): Boolean {
        if (index <= 0) return true
        if (index >= haystack.length) return false
        val ch = haystack[index]
        if (isCjk(ch)) return true
        val prev = haystack[index - 1]
        return !prev.isLetterOrDigit()
    }

    /** True when the character immediately after [endExclusive] ends a word (or is CJK/end-of-string). */
    fun endsAWord(haystack: String, endExclusive: Int): Boolean {
        if (endExclusive >= haystack.length) return true
        if (endExclusive <= 0) return false
        val last = haystack[endExclusive - 1]
        if (isCjk(last)) return true
        val next = haystack[endExclusive]
        return !next.isLetterOrDigit()
    }

    /**
     * Scores how well [label] matches [query] (lower is better; null means no match).
     *  - 0: exact normalized match
     *  - 5: compact match (dash/space insensitive) OR exact match of a comma/dot-separated row segment
     *  - 10..29: word-boundary prefix match at start of label
     *  - 30+: whole-word / word-boundary match later in label
     */
    fun score(label: String, query: String): Int? {
        val l = normalize(label)
        val q = normalize(query)
        if (l.isEmpty() || q.isEmpty()) return null
        if (l == q) return 0

        val lc = compact(label)
        val qc = compact(query)
        if (lc.isNotEmpty() && qc.isNotEmpty() && lc == qc) return 5

        // Exact match against any comma/dot/bullet-delimited segment of a list row (e.g. "Wi-Fi, Connected").
        val segments = segmentSplitter.split(l).map { it.trim() }.filter { it.isNotEmpty() }
        if (segments.size > 1 && segments.any { it == q }) return 5

        val cjk = q.any(::isCjk)
        val minLen = if (cjk) 1 else 3
        if (q.length >= minLen) {
            var searchFrom = 0
            var bestPos = -1
            while (searchFrom <= l.length - q.length) {
                val idx = l.indexOf(q, searchFrom)
                if (idx < 0) break
                if (startsAWord(l, idx) && endsAWord(l, idx + q.length)) {
                    bestPos = idx
                    break
                }
                searchFrom = idx + 1
            }
            if (bestPos >= 0) {
                return if (bestPos == 0) 10 + (l.length - q.length) else 30 + l.length
            }
        }
        // Fuzzy bounded Levenshtein fallback for 1:1 parity with native C++20 text_matcher.cpp.
        if (!cjk && q.length >= 5 && l.length >= 4) {
            val maxDist = if (q.length >= 8) 2 else 1
            val d = boundedLevenshtein(qc, lc, maxDist)
            if (d <= maxDist) return 50 + d * 10 + l.length
        }
        return null
    }

    private fun boundedLevenshtein(a: String, b: String, maxDist: Int): Int {
        if (maxDist < 0) return 0
        val la = a.length
        val lb = b.length
        if (kotlin.math.abs(la - lb) > maxDist) return maxDist + 1
        if (la == 0) return lb
        if (lb == 0) return la
        var prev = IntArray(lb + 1) { it }
        var curr = IntArray(lb + 1)
        for (i in 1..la) {
            curr[0] = i
            var rowMin = i
            val ca = a[i - 1]
            for (j in 1..lb) {
                val cost = if (ca == b[j - 1]) 0 else 1
                val v = minOf(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
                curr[j] = v
                if (v < rowMin) rowMin = v
            }
            if (rowMin > maxDist) return maxDist + 1
            val tmp = prev; prev = curr; curr = tmp
        }
        return if (prev[lb] <= maxDist) prev[lb] else maxDist + 1
    }

    /**
     * Resolves the best matching candidate, preferring interactive nodes over static text
     * and returning [MatchResult.Several] when multiple distinct candidates tie on top score.
     */
    fun <T> resolve(query: String, candidates: List<Candidate<T>>): MatchResult<T> {
        if (query.isBlank() || candidates.isEmpty()) return MatchResult.None
        data class Scored<T>(val candidate: Candidate<T>, val rank: Int)
        val scored = candidates.mapNotNull { c ->
            val s = score(c.label, query) ?: return@mapNotNull null
            val interactiveBias = if (c.interactive) 0 else 50
            Scored(c, s * 100 + interactiveBias)
        }.sortedBy { it.rank }
        if (scored.isEmpty()) return MatchResult.None
        val bestRank = scored.first().rank
        val tied = scored.takeWhile { it.rank == bestRank }.map { it.candidate.value }
        return if (tied.size == 1) MatchResult.One(tied.first()) else MatchResult.Several(tied)
    }
}
