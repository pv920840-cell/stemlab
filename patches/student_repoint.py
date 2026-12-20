"""Repoint the large AI model at its public Apache-2.0 page, check its hashes, fix the credit note."""
import pathlib
import sys

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
mgr = root / "app/src/main/java/com/example/audio/RoformerModelManager.kt"
cred = root / "app/src/main/java/com/example/ui/components/CreditsCatalog.kt"

OLD_CONST = '''    // AI-MODEL-STUDENT-V1
    const val PINNED_MODEL_TAG = "model-kara2-fp32norms"
    const val PINNED_MODEL_LABEL = "kara2 student, fp32 norms"
    const val PINNED_MODEL_TOTAL_BYTES = 241705218L
    const val PINNED_MODEL_BASE_URL =
        "https://github.com/pv920840-cell/Accessible-studio/releases/download/model-kara2-fp32norms/"
    const val PINNED_MODEL_SOURCE_URL =
        "https://github.com/pv920840-cell/Accessible-studio/releases/tag/model-kara2-fp32norms"
    private val PINNED_MODEL_FILES = listOf(
        "duality_kara2_student_core_t1100_fp32norms.onnx" to 5588902L,
        "duality_kara2_student_core_t1100_fp32norms.onnx.data" to 236116316L
    )'''

NEW_CONST = '''    // AI-MODEL-STUDENT-V2
    // The model comes from its own published page, not from a copy of ours: musetric's
    // Mel-Band RoFormer Duality and KARA 2 student, Apache-2.0, distilled from UVR MDX-Net
    // KARA 2. Both files must sit in the same folder because the second holds the weights.
    const val PINNED_MODEL_TAG = "student-public-apache2"
    const val PINNED_MODEL_LABEL = "kara2 student, public Apache-2.0"
    const val PINNED_MODEL_TOTAL_BYTES = 241630603L
    const val PINNED_MODEL_BASE_URL =
        "https://huggingface.co/musetric/mel-band-roformer-duality-kara2-student-onnx/resolve/main/"
    const val PINNED_MODEL_SOURCE_URL =
        "https://huggingface.co/musetric/mel-band-roformer-duality-kara2-student-onnx"
    private val PINNED_MODEL_FILES = listOf(
        "duality_kara2_student_core_t1100.onnx" to 6230015L,
        "duality_kara2_student_core_t1100.onnx.data" to 235400588L
    )
    /** Published SHA-256 for each file, so a short or altered download cannot pass as the model. */
    private val PINNED_MODEL_HASHES = mapOf(
        "duality_kara2_student_core_t1100.onnx" to
            "86a884e0225233a7d77f88e60d9a7e2febdb0d386d19ddc9476fcf51ed858228",
        "duality_kara2_student_core_t1100.onnx.data" to
            "176673d2446d8578976dd1a17ebca5fa0651dd23446967ff44fad5bf22c45d5c"
    )'''

OLD_VERIFY = '''                val actualLen = finalFile.length()
                if (actualLen <= 0L || (expectedSize > 0L && actualLen != expectedSize)) {
                    throw IOException("Downloaded file ${spec.fileName} failed size verification.")
                }'''

NEW_VERIFY = OLD_VERIFY + '''
                // The published checksum is the only proof that what arrived is the model and not a
                // truncated or substituted file. Size alone cannot tell the difference.
                val expectedHash = PINNED_MODEL_HASHES[spec.fileName]
                if (expectedHash != null && !sha256Hex(finalFile).equals(expectedHash, ignoreCase = true)) {
                    finalFile.delete()
                    throw IOException("Downloaded file ${spec.fileName} did not match its published checksum.")
                }'''

HELPER_ANCHOR = '    private const val DOWNLOAD_BUFFER_BYTES = 64 * 1024'
HELPER = '''    /** SHA-256 of a file, lowercase hex, used to check the published model files. */
    private fun sha256Hex(file: java.io.File): String {
        val digest = java.security.MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(DOWNLOAD_BUFFER_BYTES)
            while (true) {
                val read = input.read(buffer)
                if (read <= 0) break
                digest.update(buffer, 0, read)
            }
        }
        val out = StringBuilder(64)
        for (b in digest.digest()) out.append("%02x".format(b))
        return out.toString()
    }

''' + HELPER_ANCHOR

OLD_CREDIT = '''            note = "Distilled from Aname's Mel-Band Roformer Duality, then exported to ONNX with fp32 norms for this app, which changes the original files.",'''
NEW_CREDIT = '''            note = "Musetric's own Apache-2.0 ONNX export, distilled from Aname's Mel-Band Roformer Duality, and its lead and backing split distilled from UVR MDX-Net KARA 2 by Anjok07 and contributors.",'''


def swap(path, old, new, label):
    text = path.read_text(encoding="utf-8")
    if new in text:
        print("already applied:", label)
        return
    if old not in text:
        raise SystemExit("cannot find " + label + " in " + path.name + " - stopping so nothing half-applies")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("applied:", label)


swap(mgr, OLD_CONST, NEW_CONST, "model source and hashes")
swap(mgr, OLD_VERIFY, NEW_VERIFY, "checksum check")
swap(mgr, HELPER_ANCHOR, HELPER, "checksum helper")
swap(cred, OLD_CREDIT, NEW_CREDIT, "credit note")
print("done")
