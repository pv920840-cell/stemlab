package com.venus.stemlab

import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

/**
 * Checks GitHub for a newer Stem Lab and downloads it.
 *
 * Same shape as the updater in Accessible Studio so the two apps behave the same way: the latest
 * release of the repo is asked for, a version.json asset inside it is preferred, and the APK link
 * comes from that same release. Every failure returns a sentence meant to be spoken, never a log.
 */
object UpdateChecker {

    const val OWNER = "pv920840-cell"
    const val REPO = "stemlab"

    data class Release(
        val versionName: String,
        val versionCode: Int,
        val apkUrl: String,
        val notes: String
    )

    sealed class Outcome {
        data class Newer(val release: Release) : Outcome()
        data class Current(val versionName: String) : Outcome()
        data class Failed(val spoken: String) : Outcome()
    }

    private fun open(url: String): HttpURLConnection {
        val connection = URL(url).openConnection() as HttpURLConnection
        connection.connectTimeout = 20000
        connection.readTimeout = 30000
        connection.setRequestProperty("User-Agent", "StemLab")
        connection.setRequestProperty("Accept", "application/vnd.github+json")
        return connection
    }

    private fun text(url: String): String {
        val connection = open(url)
        try {
            val code = connection.responseCode
            if (code != 200) throw IllegalStateException("GitHub answered $code")
            return connection.inputStream.bufferedReader().use { it.readText() }
        } finally {
            connection.disconnect()
        }
    }

    fun check(currentCode: Int): Outcome {
        return try {
            val latest = JSONObject(text("https://api.github.com/repos/$OWNER/$REPO/releases/latest"))
            val tag = latest.optString("tag_name").trim()
            val notes = latest.optString("body").trim()
            val assets = latest.optJSONArray("assets")

            var versionName = tag.removePrefix("v").removePrefix("V")
            var versionCode = 0
            var apkUrl = ""

            if (assets != null) {
                for (i in 0 until assets.length()) {
                    val asset = assets.optJSONObject(i) ?: continue
                    val name = asset.optString("name")
                    val url = asset.optString("browser_download_url")
                    if (name.equals("version.json", ignoreCase = true) && url.isNotBlank()) {
                        val meta = JSONObject(text(url))
                        versionName = meta.optString("versionName", versionName).trim()
                        versionCode = meta.optInt("versionCode", 0)
                        apkUrl = meta.optString("apkUrl", "").trim()
                    } else if (name.endsWith(".apk", ignoreCase = true) && url.isNotBlank() && apkUrl.isBlank()) {
                        apkUrl = url
                    }
                }
            }

            if (apkUrl.isBlank()) {
                return Outcome.Failed("The latest release has no APK to download. Nothing to do.")
            }
            if (versionCode <= 0) {
                // No version.json in the release: fall back to the number in the file name, v1.2 style.
                versionCode = versionName.replace(".", "").toIntOrNull() ?: 0
            }
            if (versionCode <= currentCode) {
                Outcome.Current(versionName)
            } else {
                Outcome.Newer(Release(versionName, versionCode, apkUrl, notes))
            }
        } catch (t: Throwable) {
            Outcome.Failed("Could not check for updates. ${t.message ?: t::class.java.simpleName}")
        }
    }

    /** Downloads the APK into the app's own files, reporting progress in percent. */
    fun download(release: Release, target: File, onPercent: (Int) -> Unit): String {
        return try {
            target.parentFile?.mkdirs()
            val connection = open(release.apkUrl)
            connection.instanceFollowRedirects = true
            val total = connection.contentLengthLong
            connection.inputStream.use { input ->
                target.outputStream().use { output ->
                    val buffer = ByteArray(64 * 1024)
                    var written = 0L
                    var last = -1
                    while (true) {
                        val read = input.read(buffer)
                        if (read <= 0) break
                        output.write(buffer, 0, read)
                        written += read
                        if (total > 0) {
                            val percent = ((written * 100) / total).toInt().coerceIn(0, 100)
                            if (percent != last) {
                                last = percent
                                onPercent(percent)
                            }
                        }
                    }
                }
            }
            connection.disconnect()
            if (target.length() < 1024) {
                target.delete()
                "The download came back empty. Try again."
            } else {
                "Version ${release.versionName} is downloaded and ready to install."
            }
        } catch (t: Throwable) {
            try {
                target.delete()
            } catch (_: Throwable) {
            }
            "The download failed. ${t.message ?: t::class.java.simpleName}"
        }
    }
}
