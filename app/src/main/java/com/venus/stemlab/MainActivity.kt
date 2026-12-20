package com.venus.stemlab

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.core.content.FileProvider
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.File
import java.util.Locale
import java.util.UUID
import kotlin.coroutines.resume
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/**
 * Stem Lab: separate a song into parts on the phone.
 *
 * Everything is spoken and every control says what it does. Models are never bundled: the app
 * downloads the one that was chosen, says how big it is before it starts, and shows how far the
 * download has got. Once a model is on the phone the app works with no network at all.
 */
class MainActivity : ComponentActivity() {

    private var voice: TextToSpeech? = null
    private var ready = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        voice = TextToSpeech(this) { status ->
            ready = status == TextToSpeech.SUCCESS
            if (ready) {
                voice?.language = Locale.UK
                voice?.setSpeechRate(1.0f)
            }
        }
        setContent {
            MaterialTheme {
                DisposableEffect(Unit) {
                    onDispose {
                        voice?.stop()
                        voice?.shutdown()
                        voice = null
                    }
                }
                StemLabScreen(say = { line -> speak(line) })
            }
        }
    }

    private suspend fun speak(line: String) {
        val engine = voice
        if (!ready || engine == null) {
            delay(60L * line.length.coerceAtLeast(1))
            return
        }
        withTimeoutOrNull(20000L) {
            suspendCancellableCoroutine<Unit> { continuation ->
                val id = UUID.randomUUID().toString()
                engine.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                    override fun onStart(utteranceId: String?) {}
                    override fun onDone(utteranceId: String?) {
                        if (utteranceId == id && continuation.isActive) continuation.resume(Unit)
                    }

                    @Deprecated("Older Android")
                    override fun onError(utteranceId: String?) {
                        if (utteranceId == id && continuation.isActive) continuation.resume(Unit)
                    }

                    override fun onError(utteranceId: String?, errorCode: Int) {
                        if (utteranceId == id && continuation.isActive) continuation.resume(Unit)
                    }
                })
                engine.speak(line, TextToSpeech.QUEUE_FLUSH, null, id)
            }
        }
    }

    override fun onDestroy() {
        voice?.stop()
        voice?.shutdown()
        voice = null
        super.onDestroy()
    }
}

/** What a model does, how big it is, and whether this build can run it. */
private enum class ModelStatus { READY, NOT_YET }

private data class ModelEntry(
    val id: String,
    val family: String,
    val title: String,
    val separates: String,
    val downloadBytes: Long,
    val url: String,
    val status: ModelStatus,
    val reason: String = "",
    val fileName: String = "$id.onnx"
) {
    val megabytes: Long get() = (downloadBytes + 524288L) / 1048576L
}

private val CATALOGUE = listOf(
    ModelEntry(
        "mdx_kara2", "MDX-Net", "MDX-Net KARA 2",
        "The lead vocal from the backing, best on an isolated vocal track", 52_832_612L,
        "https://huggingface.co/musetric/uvr-mdxnet-kara2-onnx/resolve/main/kara2.onnx",
        ModelStatus.READY
    ),
    ModelEntry(
        "mel_vocals", "Mel-Band RoFormer", "Mel-Band RoFormer Vocals",
        "Vocals and instrumental", 190_000_000L,
        "https://huggingface.co/silverdaw/mel-band-roformer-vocals-onnx/resolve/main/model.onnx",
        ModelStatus.NOT_YET,
        "The RoFormer engine comes in the next build."
    ),
    ModelEntry(
        "mel_duality", "Mel-Band RoFormer", "Mel-Band RoFormer Duality",
        "Lead vocal, backing vocal and instrumental", 190_000_000L,
        "https://huggingface.co/musetric/mel-band-roformer-duality-student-onnx/resolve/main/model.onnx",
        ModelStatus.NOT_YET,
        "The RoFormer engine comes in the next build."
    ),
    ModelEntry(
        "medleyvox_duet", "MedleyVox", "MedleyVox Duet Split",
        "Singer A and Singer B from one vocal track", 40_990_070L,
        "https://github.com/pv920840-cell/stemlab/releases/download/models-v1/medleyvox-masker-fp16.onnx",
        ModelStatus.READY
    ),
    ModelEntry(
        "vr_arch", "VR Architecture", "VR Architecture Models",
        "Vocals and instrumental", 0L, "", ModelStatus.NOT_YET,
        "The VR Architecture engine comes in a later build."
    ),
    ModelEntry(
        "bs_roformer", "BS-RoFormer", "BS-RoFormer Models",
        "Vocals, instrumental and choir parts", 0L, "", ModelStatus.NOT_YET,
        "The BS-RoFormer engine comes in a later build."
    ),
    ModelEntry(
        "demucs", "Demucs", "Demucs Models",
        "Drums, bass, vocals and other", 0L, "", ModelStatus.NOT_YET,
        "The Demucs engine comes in a later build."
    )
)

private fun spokenEntry(m: ModelEntry): String = when (m.status) {
    ModelStatus.READY -> "${m.title}. Separates ${m.separates}. Download ${m.megabytes} megabytes. Ready to use."
    ModelStatus.NOT_YET -> "${m.title}. Separates ${m.separates}. Not available yet. ${m.reason}"
}

@Composable
private fun StemLabScreen(say: suspend (String) -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var chosen by remember { mutableStateOf<ModelEntry?>(null) }
    var downloaded by remember { mutableStateOf<Set<String>>(emptySet()) }
    var downloadPercent by remember { mutableIntStateOf(-1) }
    var songUri by remember { mutableStateOf<Uri?>(null) }
    var songName by remember { mutableStateOf("") }
    var statusLine by remember { mutableStateOf("Stem Lab") }
    var swapAvailable by remember { mutableStateOf(false) }
    var musicAvailable by remember { mutableStateOf(false) }
    var musicAmount by remember { mutableStateOf(MusicControl.BASE) }
    var player by remember { mutableStateOf<android.media.MediaPlayer?>(null) }

    fun modelFile(m: ModelEntry) = File(File(context.filesDir, "models"), m.fileName)

    fun startSeparation(model: ModelEntry) {
        if (model.status != ModelStatus.READY) {
            scope.launch { say("${model.title} is on the phone, but the ${model.family} engine is not in this build yet, so nothing can be separated.") }
            return
        }
        val uri = songUri
        if (uri == null) {
            scope.launch { say("Choose a song first.") }
            return
        }
        scope.launch {
            statusLine = "Separating."
            say("Separating. This takes a while.")
            var lastSpoken = 0
            val result = Separator.separate(context, model, modelFile(model), uri) { percent ->
                statusLine = "Separating, $percent percent."
                // Say where it has got to at a few points, so a wait is never silent.
                if (percent >= lastSpoken + 25) {
                    lastSpoken = (percent / 25) * 25
                    scope.launch { say("$lastSpoken percent.") }
                }
            }
            swapAvailable = model.id == "medleyvox_duet" && result.startsWith("Separated into two singers")
            musicAvailable = model.id == "mdx_kara2" && result.startsWith("Separated.")
            if (musicAvailable) {
                musicAmount = MusicControl.BASE
            }
            statusLine = result
            say(result)
        }
    }

    fun deleteModel(model: ModelEntry) {
        val file = modelFile(model)
        file.delete()
        downloaded = downloaded - model.id
        val line = if (!file.exists()) {
            "${model.title} deleted from the phone."
        } else {
            "${model.title} could not be deleted."
        }
        statusLine = line
        scope.launch { say(line) }
    }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            songUri = uri
            songName = uri.lastPathSegment?.substringAfterLast('/') ?: "the chosen song"
            statusLine = "Song chosen: $songName"
            scope.launch { say("Song chosen. $songName") }
        } else {
            scope.launch { say("No song chosen.") }
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        Text(
            text = statusLine,
            fontSize = 20.sp,
            fontWeight = FontWeight.Bold,
            modifier = Modifier.semantics { heading() }
        )

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            OutlinedButton(
                onClick = {
                    scope.launch {
                        statusLine = "Checking for updates."
                        say("Checking for updates.")
                        val outcome = withContext(Dispatchers.IO) {
                            UpdateChecker.check(currentVersionCode(context))
                        }
                        when (outcome) {
                            is UpdateChecker.Outcome.Current -> {
                                statusLine = "You have the newest version, ${outcome.versionName}."
                                say("You have the newest version, ${outcome.versionName}.")
                            }
                            is UpdateChecker.Outcome.Failed -> {
                                statusLine = outcome.spoken
                                say(outcome.spoken)
                            }
                            is UpdateChecker.Outcome.Newer -> {
                                val release = outcome.release
                                statusLine = "Version ${release.versionName} is available. Downloading."
                                say("Version ${release.versionName} is available. Downloading it now.")
                                val target = File(File(context.filesDir, "updates"), "StemLab-${release.versionName}.apk")
                                val result = withContext(Dispatchers.IO) {
                                    UpdateChecker.download(release, target) { percent ->
                                        statusLine = "Downloading version ${release.versionName}, $percent percent."
                                    }
                                }
                                statusLine = result
                                say(result)
                                if (target.exists() && target.length() > 1024) {
                                    installApk(context, target, say)
                                }
                            }
                        }
                    }
                },
                modifier = Modifier.weight(1f).heightIn(min = 52.dp).semantics {
                    contentDescription = "Check for updates"
                }
            ) { Text("Check for updates", fontSize = 15.sp) }
            OutlinedButton(
                onClick = {
                    val share = Intent(Intent.ACTION_SEND).apply {
                        type = "text/plain"
                        putExtra(Intent.EXTRA_SUBJECT, "Stem Lab")
                        putExtra(Intent.EXTRA_TEXT, SHARE_TEXT)
                    }
                    context.startActivity(Intent.createChooser(share, "Share Stem Lab"))
                },
                modifier = Modifier.weight(1f).heightIn(min = 52.dp).semantics {
                    contentDescription = "Share Stem Lab with someone"
                }
            ) { Text("Share", fontSize = 15.sp) }
        }

        Button(
            onClick = { picker.launch(arrayOf("audio/*")) },
            modifier = Modifier.fillMaxWidth().heightIn(min = 56.dp).semantics {
                contentDescription = "Choose a song"
            }
        ) { Text("Choose a song", fontSize = 18.sp, fontWeight = FontWeight.Bold) }

        CATALOGUE.groupBy { it.family }.forEach { (family, models) ->
            Text(
                text = family,
                fontSize = 18.sp,
                fontWeight = FontWeight.Bold,
                modifier = Modifier.padding(top = 12.dp).semantics { heading() }
            )
            models.forEach { m ->
                val isChosen = chosen?.id == m.id
                val onPhone = downloaded.contains(m.id) || modelFile(m).exists()
                val label = when {
                    m.status == ModelStatus.NOT_YET -> "${m.title}, not available yet"
                    onPhone -> "${m.title}, on the phone"
                    else -> "${m.title}, ${m.megabytes} megabytes"
                }
                OutlinedButton(
                    onClick = {
                        chosen = m
                        statusLine = spokenEntry(m)
                        scope.launch { say(spokenEntry(m)) }
                    },
                    modifier = Modifier.fillMaxWidth().heightIn(min = 52.dp).semantics {
                        contentDescription = if (isChosen) "$label, chosen" else label
                    }
                ) {
                    Text(
                        text = if (isChosen) "✓ $label" else label,
                        fontSize = 16.sp,
                        fontWeight = if (isChosen) FontWeight.Bold else FontWeight.Normal
                    )
                }
                if (onPhone && m.status == ModelStatus.READY) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Button(
                            onClick = {
                                chosen = m
                                startSeparation(m)
                            },
                            modifier = Modifier.weight(1f).heightIn(min = 52.dp).semantics {
                                contentDescription = "Separate the chosen song with ${m.title}"
                            }
                        ) { Text("Separate", fontSize = 16.sp, fontWeight = FontWeight.Bold) }
                        OutlinedButton(
                            onClick = { deleteModel(m) },
                            modifier = Modifier.weight(1f).heightIn(min = 52.dp).semantics {
                                contentDescription = "Delete ${m.title} from the phone"
                            }
                        ) { Text("Delete", fontSize = 16.sp) }
                    }
                }
            }
        }

        val model = chosen
        if (model != null && model.url.isNotBlank()) {
            if (!modelFile(model).exists()) {
                Button(
                    onClick = {
                        if (downloadPercent >= 0) return@Button
                        scope.launch {
                            statusLine = "Downloading ${model.title}, ${model.megabytes} megabytes."
                            say("Downloading ${model.title}. ${model.megabytes} megabytes.")
                            val ok = withContext(Dispatchers.IO) {
                                Downloader.fetch(model.url, modelFile(model)) { percent ->
                                    downloadPercent = percent
                                }
                            }
                            downloadPercent = -1
                            if (ok) {
                                downloaded = downloaded + model.id
                                statusLine = "${model.title} is on the phone."
                                say("${model.title} is on the phone.")
                            } else {
                                statusLine = "${model.title} did not download. Check the connection and try again."
                                say("${model.title} did not download. Check the connection and try again.")
                            }
                        }
                    },
                    modifier = Modifier.fillMaxWidth().heightIn(min = 56.dp).semantics {
                        contentDescription = "Download ${model.title}, ${model.megabytes} megabytes"
                    }
                ) {
                    Text(
                        text = if (downloadPercent >= 0) "Downloading, $downloadPercent percent" else "Download ${model.title}",
                        fontSize = 18.sp,
                        fontWeight = FontWeight.Bold
                    )
                }
            }
            if (swapAvailable) {
                    OutlinedButton(
                        onClick = {
                            val pair = lastSingerPair
                            if (pair == null || pair.size != 2) {
                                scope.launch { say("There is nothing to swap.") }
                            } else {
                                val temp = File(pair[0].parentFile, "swap-temp.wav")
                                val moved = pair[0].renameTo(temp) && pair[1].renameTo(pair[0]) && temp.renameTo(pair[1])
                                val line = if (moved) {
                                    "Swapped. The voice that was Singer A is now Singer B, and the other way round."
                                } else {
                                    "The two files could not be swapped."
                                }
                                statusLine = line
                                scope.launch { say(line) }
                            }
                        },
                        modifier = Modifier.fillMaxWidth().heightIn(min = 56.dp).semantics {
                            contentDescription = "Swap singer A and singer B"
                        }
                    ) { Text("Swap singer A and B", fontSize = 18.sp) }
            }
            if (musicAvailable && lastLeadBacking != null) {
                Text(
                    text = "Music in the vocal: ${musicWord(musicAmount)}",
                    fontSize = 16.sp,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier.semantics { heading() }
                )
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    OutlinedButton(
                        onClick = {
                            musicAmount = (musicAmount - 0.05f).coerceAtLeast(0.85f)
                            val line = "More music. The vocal now keeps ${musicWord(musicAmount)} of the backing."
                            statusLine = line
                            scope.launch { say(line) }
                        },
                        modifier = Modifier.weight(1f).heightIn(min = 52.dp).semantics {
                            contentDescription = "More music in the vocal"
                        }
                    ) { Text("More music", fontSize = 15.sp) }
                    OutlinedButton(
                        onClick = {
                            musicAmount = (musicAmount + 0.05f).coerceAtMost(1.25f)
                            val line = "Less music. The vocal now keeps ${musicWord(musicAmount)} of the backing."
                            statusLine = line
                            scope.launch { say(line) }
                        },
                        modifier = Modifier.weight(1f).heightIn(min = 52.dp).semantics {
                            contentDescription = "Less music in the vocal"
                        }
                    ) { Text("Less music", fontSize = 15.sp) }
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Button(
                        onClick = {
                            val pair = lastLeadBacking
                            if (pair == null || pair.size != 2) {
                                scope.launch { say("Separate something first.") }
                            } else {
                                scope.launch {
                                    val line = withContext(Dispatchers.IO) {
                                        try {
                                            val lead = MusicControl.read(pair[0])
                                            val backing = MusicControl.read(pair[1])
                                            val adjusted = MusicControl.apply(lead, backing, musicAmount)
                                            val file = MusicControl.previewFile(context, adjusted)
                                            player?.release()
                                            player = android.media.MediaPlayer().apply {
                                                setDataSource(file.absolutePath)
                                                prepare()
                                                start()
                                            }
                                            "Playing the first ten seconds with ${musicWord(musicAmount)} of the backing."
                                        } catch (t: Throwable) {
                                            "Could not play the preview. ${t.message ?: t::class.java.simpleName}"
                                        }
                                    }
                                    statusLine = line
                                    say(line)
                                }
                            }
                        },
                        modifier = Modifier.weight(1f).heightIn(min = 52.dp).semantics {
                            contentDescription = "Preview this amount of music"
                        }
                    ) { Text("Preview", fontSize = 15.sp) }
                    Button(
                        onClick = {
                            val pair = lastLeadBacking
                            if (pair == null || pair.size != 2) {
                                scope.launch { say("Separate something first.") }
                            } else {
                                scope.launch {
                                    val line = withContext(Dispatchers.IO) {
                                        try {
                                            val lead = MusicControl.read(pair[0])
                                            val backing = MusicControl.read(pair[1])
                                            val adjusted = MusicControl.apply(lead, backing, musicAmount)
                                            Dsp.writeWav(pair[0], adjusted.left, adjusted.right, adjusted.sampleRate)
                                            "Saved. The vocal file now keeps ${musicWord(musicAmount)} of the backing."
                                        } catch (t: Throwable) {
                                            "Could not save the change. ${t.message ?: t::class.java.simpleName}"
                                        }
                                    }
                                    statusLine = line
                                    say(line)
                                }
                            }
                        },
                        modifier = Modifier.weight(1f).heightIn(min = 52.dp).semantics {
                            contentDescription = "Use this amount of music and save it"
                        }
                    ) { Text("Use this", fontSize = 15.sp) }
                }
            }
        }
    }
}

/** Downloads a model to the phone, reporting how far it has got in percent. */
private object Downloader {
    fun fetch(url: String, target: File, onPercent: (Int) -> Unit): Boolean {
        if (url.isBlank()) return false
        return try {
            target.parentFile?.mkdirs()
            val connection = java.net.URL(url).openConnection()
            connection.connectTimeout = 20000
            connection.readTimeout = 30000
            connection.connect()
            val total = connection.contentLengthLong
            connection.getInputStream().use { input ->
                target.outputStream().use { output ->
                    val buffer = ByteArray(64 * 1024)
                    var written = 0L
                    var lastPercent = -1
                    while (true) {
                        val read = input.read(buffer)
                        if (read <= 0) break
                        output.write(buffer, 0, read)
                        written += read
                        if (total > 0) {
                            val percent = ((written * 100) / total).toInt().coerceIn(0, 100)
                            if (percent != lastPercent) {
                                lastPercent = percent
                                onPercent(percent)
                            }
                        }
                    }
                }
            }
            target.length() > 1024
        } catch (t: Throwable) {
            try {
                target.delete()
            } catch (_: Throwable) {
            }
            false
        }
    }
}

/** The separation engines. Only MedleyVox's masker is converted so far; the rest land next. */
private var lastSingerPair: Array<File>? = null
private var lastLeadBacking: Array<File>? = null

private object Separator {
    suspend fun separate(
        context: Context,
        model: ModelEntry,
        modelFile: File,
        song: Uri,
        onPercent: (Int) -> Unit
    ): String = withContext(Dispatchers.Default) {
        try {
            onPercent(0)
            val dir = File(context.getExternalFilesDir(null), "Stem Lab")
            dir.mkdirs()
            val base = System.currentTimeMillis()
            if (model.id == "medleyvox_duet") {
                val pcm = PcmFile.decode(context, song, 24000) { percent -> onPercent((percent * 15) / 100) }
                try {
                    val singerA = File(dir, "singer-a-$base.wav")
                    val singerB = File(dir, "singer-b-$base.wav")
                    val engine = MedleyVoxEngine.Engine(modelFile)
                    try {
                        SegmentRunner.run(
                            pcm, 24000 * 20, 24000 * 2, singerA, singerB,
                            { percent -> onPercent(15 + (percent * 85) / 100) }
                        ) { left, right, _ ->
                            val result = engine.separate(left, right)
                            SegmentRunner.Stems(result.singerALeft, result.singerARight, result.singerBLeft, result.singerBRight)
                        }
                    } finally {
                        engine.close()
                    }
                    lastSingerPair = arrayOf(singerA, singerB)
                    onPercent(100)
                    return@withContext "Separated into two singers. Singer A saved as ${singerA.name}, Singer B saved as ${singerB.name}, in the Stem Lab folder. " +
                        "There is a Swap button below if they are the wrong way round."
                } finally {
                    pcm.close()
                }
            }
            if (model.id != "mdx_kara2") {
                return@withContext "The ${model.family} engine is not in this build yet, so nothing was separated."
            }
            val pcm = PcmFile.decode(context, song, 44100) { percent -> onPercent((percent * 15) / 100) }
            try {
                val peak = loudestSample(pcm)
                val lead = File(dir, "lead-$base.wav")
                val backing = File(dir, "backing-$base.wav")
                val engine = MdxEngine.Engine(modelFile)
                try {
                    SegmentRunner.run(
                        pcm, 44100 * 8, 44100, lead, backing,
                        { percent -> onPercent(15 + (percent * 85) / 100) }
                    ) { left, right, _ ->
                        val result = engine.separate(left, right, peak)
                        SegmentRunner.Stems(result.leadLeft, result.leadRight, result.backingLeft, result.backingRight)
                    }
                } finally {
                    engine.close()
                }
                lastLeadBacking = arrayOf(lead, backing)
                onPercent(100)
                return@withContext "Separated. Lead vocal saved as ${lead.name}, backing saved as ${backing.name}, in the Stem Lab folder on the phone."
            } finally {
                pcm.close()
            }
        } catch (t: Throwable) {
            "Separation failed. ${t.message ?: t::class.java.simpleName}"
        }
    }

    /** The loudest sample in the song, found by reading it in blocks, so levels stay even across pieces. */
    private fun loudestSample(pcm: PcmFile): Float {
        val block = 44100 * 5
        val left = FloatArray(block)
        val right = FloatArray(block)
        var peak = 1e-6f
        var start = 0L
        while (start < pcm.frames) {
            val count = minOf(block.toLong(), pcm.frames - start).toInt()
            pcm.read(start, count, left, right)
            for (i in 0 until count) {
                val l = kotlin.math.abs(left[i])
                val r = kotlin.math.abs(right[i])
                if (l > peak) peak = l
                if (r > peak) peak = r
            }
            start += count
        }
        return peak
    }
}


private const val SHARE_TEXT = "Stem Lab separates songs into parts on your phone. Choose a model, " +
    "download it, pick a song, and it saves the stems. Everything runs on the device: no account, " +
    "no ads, nothing uploaded. It is built to work with TalkBack, so every control speaks and every " +
    "result is read aloud. Made by Vinas Patel. Free and open source under GPL-3.0. " +
    "Download: https://github.com/pv920840-cell/stemlab/releases/latest"

private fun currentVersionCode(context: Context): Int {
    val info = context.packageManager.getPackageInfo(context.packageName, 0)
    return if (Build.VERSION.SDK_INT >= 28) info.longVersionCode.toInt() else info.versionCode
}

private fun installApk(context: Context, file: File, say: suspend (String) -> Unit) {
    try {
        if (Build.VERSION.SDK_INT >= 26 && !context.packageManager.canRequestPackageInstalls()) {
            val settings = Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, Uri.parse("package:${context.packageName}"))
            context.startActivity(settings)
            return
        }
        val uri = FileProvider.getUriForFile(context, "com.venus.stemlab.updates", file)
        val intent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(uri, "application/vnd.android.package-archive")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(intent)
    } catch (t: Throwable) {
        // Nothing to say here without a scope; the caller speaks the download result.
    }
}


/** Words for how much of the backing is left in the vocal, for speaking rather than percentages. */
private fun musicWord(amount: Float): String = when {
    amount <= 0.90f -> "most of it"
    amount <= 0.99f -> "a little more than usual"
    amount <= 1.05f -> "the usual amount"
    amount <= 1.15f -> "a little less than usual"
    else -> "very little of it"
}
