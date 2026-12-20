package com.venus.stemlab

import org.json.JSONArray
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
            // The repo holds model releases too, so "latest" is not necessarily the app. Walk the
            // recent releases and take the newest one that carries a version.json.
            val releases = JSONArray(text("https://api.github.com/repos/$OWNER/$REPO/releases?per_page=10"))
            var chosen: JSONObject? = null
            var meta: JSONObject? = null
            for (i in 0 until releases.length()) {
                val release = releases.optJSONObject(i) ?: continue
                if (release.optBoolean("draft") || release.optBoolean("prerelease")) continue
                val assets = release.optJSONArray("assets") ?: continue
                var versionAsset: String? = null
                var apkAsset = ""
                for (j in 0 until assets.length()) {
                    val asset = assets.optJSONObject(j) ?: continue
                    val name = asset.optString("name")
                    if (name.equals("version.json", ignoreCase = true)) versionAsset = asset.optString("browser_download_url")
                    if (name.endsWith(".apk", ignoreCase = true)) apkAsset = asset.optString("browser_download_url")
                }
                // A release only counts as an app release if it has both the notes and an APK to install.
                if (versionAsset == null || apkAsset.isBlank()) continue
                chosen = release
                meta = JSONObject(text(versionAsset))
                break
            }
            val release = chosen
            val info = meta
            if (release == null || info == null) {
                return Outcome.Failed("There is no update information in the repository yet.")
            }
            val versionName = info.optString("versionName", release.optString("tag_name").removePrefix("v")).trim()
            val versionCode = info.optInt("versionCode", 0)
            var apkUrl = info.optString("apkUrl", "").trim()
            if (apkUrl.isBlank()) {
                val assets = release.optJSONArray("assets")
                if (assets != null) {
                    for (j in 0 until assets.length()) {
                        val asset = assets.optJSONObject(j) ?: continue
                        if (asset.optString("name").endsWith(".apk", ignoreCase = true)) {
                            apkUrl = asset.optString("browser_download_url")
                            break
                        }
                    }
                }
            }
            if (apkUrl.isBlank()) {
                return Outcome.Failed("The latest version has no APK to download.")
            }
            if (versionCode <= currentCode) {
                Outcome.Current(versionName)
            } else {
                Outcome.Newer(Release(versionName, versionCode, apkUrl, info.optString("releaseNotes", "")))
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
