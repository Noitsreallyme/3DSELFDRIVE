// Minimal org.json stand-in so Motion.kt compiles and runs on a desktop JVM (parity test only).
package org.json
class JSONArray(val l: List<Any?>) { fun length() = l.size; fun getJSONArray(i: Int) = l[i] as JSONArray; fun getJSONObject(i: Int) = l[i] as JSONObject; fun getDouble(i: Int) = (l[i] as Number).toDouble() }
class JSONObject(val m: Map<String, Any?>) {
    constructor(s: String) : this((P(s).v() as JSONObject).m)
    fun getJSONArray(k: String) = m[k] as JSONArray
    fun optDouble(k: String, d: Double) = (m[k] as? Number)?.toDouble() ?: d
    fun getDouble(k: String) = (m[k] as Number).toDouble()
    fun getInt(k: String) = (m[k] as Number).toInt()
    fun getString(k: String) = m[k] as String
    fun has(k: String) = m.containsKey(k)
}
class P(val s: String) { var i = 0
    fun ws() { while (i < s.length && s[i].isWhitespace()) i++ }
    fun v(): Any? { ws(); return when (s[i]) {
        '{' -> { i++; val m = LinkedHashMap<String, Any?>(); ws(); if (s[i] == '}') { i++; return JSONObject(m) }
            while (true) { ws(); val k = v() as String; ws(); i++; m[k] = v(); ws(); if (s[i++] == '}') break }; JSONObject(m) }
        '[' -> { i++; val l = ArrayList<Any?>(); ws(); if (s[i] == ']') { i++; return JSONArray(l) }
            while (true) { l.add(v()); ws(); if (s[i++] == ']') break }; JSONArray(l) }
        '"' -> { i++; val b = StringBuilder(); while (s[i] != '"') { b.append(s[i]); i++ }; i++; b.toString() }
        else -> { val st = i; while (i < s.length && (s[i].isDigit() || s[i] in "+-.eE")) i++
            if (st == i) { val w = listOf("true","false","null").first { s.startsWith(it, i) }; i += w.length; return if (w == "null") null else w == "true" }
            s.substring(st, i).toDouble() } } }
}
