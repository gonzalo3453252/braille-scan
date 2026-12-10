package pe.unmsm.braillescan

object BrailleTexto {
    private const val BLANCO = '⠀'
    private const val DESCONOCIDO = '�'
    private val letras = "⠁⠃⠉⠙⠑⠋⠛⠓⠊⠚⠅⠇⠍⠝⠕⠏⠟⠗⠎⠞⠥⠧⠺⠭⠽⠵".zip("abcdefghijklmnopqrstuvwxyz").toMap()
    private val vocalesEs = "⠷⠮⠌⠬⠾⠳⠻".zip("áéíóúüñ").toMap()
    private val comunes = mapOf('⠂' to ',', '⠒' to ':', '⠆' to ';', '⠤' to '-')
    private val signosEs = comunes + mapOf('⠄' to '.', '⠣' to '(', '⠜' to ')')
    private val signosEn = comunes + mapOf('⠲' to '.', '⠦' to '?', '⠖' to '!', '⠄' to '’', '⠴' to '”')
    private val parejasEs = mapOf('⠢' to ('¿' to '?'), '⠖' to ('¡' to '!'), '⠦' to ('«' to '»'))

    fun convertir(cadena: String, idioma: String): String {
        if (idioma != "es" && idioma != "en") return cadena
        val es = idioma == "es"
        val indicadorMayuscula = if (es) '⠨' else '⠠'
        val signos = if (es) signosEs else signosEn
        var mayuscula = false
        var palabraMayuscula = false
        var numeros = false
        var espacioPendiente = false
        val abiertas = mutableSetOf<Char>()

        return buildString {
            fun imprimir(letra: Char, pegada: Boolean = false) {
                if (espacioPendiente && !pegada && isNotEmpty() && last() !in "¿¡«(\n") append(' ')
                espacioPendiente = false
                append(letra)
            }

            var i = 0
            while (i < cadena.length) {
                val celda = cadena[i++]
                val siguiente = cadena.getOrNull(i)
                if (celda == BLANCO || celda.isWhitespace()) {
                    if (celda == '\n' && siguiente == '\n') {
                        if (isNotEmpty() && last() != '\n') append("\n\n")
                        espacioPendiente = false
                    } else espacioPendiente = true
                    mayuscula = false
                    palabraMayuscula = false
                    numeros = false
                    continue
                }
                if (celda == '⠼') {
                    numeros = true
                    continue
                }
                if (celda == indicadorMayuscula) {
                    palabraMayuscula = palabraMayuscula || mayuscula
                    mayuscula = true
                    numeros = false
                    continue
                }
                val letra = letras[celda] ?: if (es) vocalesEs[celda] else null
                if (numeros && letra != null && letra in 'a'..'j') {
                    imprimir("1234567890"[letra - 'a'])
                    continue
                }
                val signo = signos[celda]
                if (numeros && (signo == '.' || signo == ',') && letras[siguiente]?.let { it in 'a'..'j' } == true) {
                    imprimir(signo, pegada = true)
                    continue
                }
                numeros = false
                if (letra != null) {
                    imprimir(if (mayuscula || palabraMayuscula) letra.uppercaseChar() else letra)
                } else {
                    val pareja = if (es) parejasEs[celda] else null
                    if (pareja != null) {
                        val trasBlanco = espacioPendiente || isEmpty()
                        val seguidoDeTexto = siguiente != null && siguiente != BLANCO && !siguiente.isWhitespace()
                        val trasApertura = lastOrNull()?.let { it in "¿¡«(" } == true
                        val abrir = celda !in abiertas && seguidoDeTexto && (trasBlanco || trasApertura)
                        if (abrir) abiertas.add(celda) else abiertas.remove(celda)
                        imprimir(if (abrir) pareja.first else pareja.second, pegada = !abrir)
                    } else if (!es && celda == '⠐' && siguiente in listOf('⠣', '⠜')) {
                        i++
                        imprimir(if (siguiente == '⠣') '(' else ')', pegada = siguiente == '⠜')
                    } else {
                        imprimir(signo ?: DESCONOCIDO, pegada = signo != null && signo in ",.;:!?»)’”")
                    }
                    palabraMayuscula = false
                }
                mayuscula = false
            }
        }.trim()
    }
}
