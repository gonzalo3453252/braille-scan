package pe.unmsm.braillescan

import java.text.BreakIterator
import java.util.Locale

internal object SpeechFragments {
    fun split(text: String, locale: Locale): ArrayDeque<String> {
        val result = ArrayDeque<String>()
        val content = text.trim().replace(Regex("\\s+"), " ")
        val sentences = BreakIterator.getSentenceInstance(locale).apply { setText(content) }
        val words = BreakIterator.getWordInstance(locale)
        val chinese = locale.language == "zh"

        // The first fragment determines when the listener hears the first words.
        fun limit() = if (result.isEmpty()) {
            if (chinese) 14 else 44
        } else {
            if (chinese) 36 else 96
        }

        var start = sentences.first()
        for (end in generateSequence { sentences.next().takeUnless { it == BreakIterator.DONE } }) {
            var sentence = content.substring(start, end).trim()
            start = end
            while (sentence.length > limit()) {
                val max = limit()
                words.setText(sentence)
                val natural = words.preceding(max + 1)
                val cut = if (natural >= max / 2) natural
                    else if (Character.isHighSurrogate(sentence[max - 1])) max - 1 else max
                result.addLast(sentence.substring(0, cut).trimEnd())
                sentence = sentence.substring(cut).trimStart()
            }
            if (sentence.isNotEmpty()) result.addLast(sentence)
        }
        return result
    }
}
