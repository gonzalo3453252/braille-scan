package pe.unmsm.braillescan;

import android.app.Activity;
import android.app.Instrumentation;
import android.os.Bundle;
import android.os.ParcelFileDescriptor;
import android.util.Base64;
import android.util.Log;

import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorCompletionService;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;
import kotlin.Unit;

public final class OcrBenchmark extends Instrumentation {
    private int workers = 2;
    private int limit = 110;
    private boolean russian;

    @Override public void onCreate(Bundle arguments) {
        super.onCreate(arguments);
        if (arguments != null && arguments.getString("procesos") != null) {
            workers = Math.max(1, Math.min(8, Integer.parseInt(arguments.getString("procesos"))));
        }
        if (arguments != null && arguments.getString("limite") != null) {
            limit = Math.max(1, Math.min(110, Integer.parseInt(arguments.getString("limite"))));
        }
        russian = arguments != null && "ru".equals(arguments.getString("idioma"));
        System.setProperty("braille.trace", String.valueOf(arguments != null && "1".equals(arguments.getString("traza"))));
        start();
    }

    @Override public void onStart() {
        try {
            if (russian) {
                finish(Activity.RESULT_OK, checkRussian());
                return;
            }
            File directory = Files.createTempDirectory(getTargetContext().getCacheDir().toPath(), "ocr-18-").toFile();
            try {
                List<File> inputs = extract(directory).subList(0, limit);
                ExecutorService pool = Executors.newFixedThreadPool(workers,
                        task -> new Thread(null, task, "BrailleScan prueba OCR", 32L * 1024 * 1024));
                try {
                    ExecutorCompletionService<JSONObject> complete = new ExecutorCompletionService<>(pool);
                    for (File input : inputs) {
                        complete.submit(() -> recognize(input));
                    }
                    for (int i = 0; i < inputs.size(); ++i) {
                        JSONObject row = complete.take().get();
                        String payload = Base64.encodeToString(row.toString().getBytes(StandardCharsets.UTF_8), Base64.NO_WRAP);
                        Bundle status = new Bundle();
                        status.putString("row", payload);
                        sendStatus(1, status);
                    }
                } finally {
                    pool.shutdownNow();
                }
                Bundle result = new Bundle();
                result.putInt("imagenes", inputs.size());
                finish(Activity.RESULT_OK, result);
            } finally {
                File[] files = directory.listFiles();
                if (files != null) for (File file : files) file.delete();
                directory.delete();
            }
        } catch (Exception error) {
            Bundle result = new Bundle();
            result.putString("error", Log.getStackTraceString(error));
            finish(Activity.RESULT_CANCELED, result);
        }
    }

    private Bundle checkRussian() throws Exception {
        AtomicReference<OfflineLanguages> engine = new AtomicReference<>();
        AtomicReference<String> output = new AtomicReference<>();
        CountDownLatch translated = new CountDownLatch(1);
        runOnMainSync(() -> {
            engine.set(new OfflineLanguages(getTargetContext()));
            engine.get().translate("es", "ru", "Hola. Esta página está escrita en braille.", text -> {
                output.set(text);
                translated.countDown();
                return Unit.INSTANCE;
            });
        });
        try {
            if (!translated.await(130, TimeUnit.SECONDS) || output.get() == null
                    || !output.get().matches("(?s).*[А-Яа-яЁё].*")) {
                throw new IOException("No se obtuvo una traducción rusa con el motor local");
            }
        } finally {
            runOnMainSync(() -> engine.get().close());
        }
        CountDownLatch voiced = new CountDownLatch(1);
        AtomicReference<Boolean> success = new AtomicReference<>(false);
        File audio = File.createTempFile("ruso-", ".wav", getTargetContext().getCacheDir());
        BundledSpeech speech = new BundledSpeech(getTargetContext());
        try {
            speech.generate("ru", output.get(), 1f, audio, () -> false, ok -> {
                success.set(ok);
                voiced.countDown();
                return Unit.INSTANCE;
            });
            if (!voiced.await(90, TimeUnit.SECONDS) || !success.get() || audio.length() < 1000) {
                throw new IOException("El sintetizador local ruso no generó audio");
            }
            byte[] wav = Files.readAllBytes(audio.toPath());
            String signature = new String(wav, 0, 4, StandardCharsets.US_ASCII);
            if (!"RIFF".equals(signature)) throw new IOException("Formato de audio inesperado");
            Bundle result = new Bundle();
            result.putString("traduccion_es_ru", output.get());
            result.putInt("bytes_de_audio_ruso", wav.length);
            return result;
        } finally {
            speech.close();
            audio.delete();
        }
    }

    private JSONObject recognize(File input) throws Exception {
        byte[] bytes = Files.readAllBytes(input.toPath());
        String name = input.getName();
        String group = name.substring(0, name.indexOf('_'));
        String expected = name.substring(name.indexOf('_') + 1, name.indexOf('.'));
        StringBuilder digest = new StringBuilder();
        for (byte value : MessageDigest.getInstance("SHA-256").digest(bytes)) {
            digest.append(String.format("%02x", value & 255));
        }
        if (!expected.contentEquals(digest)) throw new IOException("La foto no coincide con el manifiesto");
        String profile = group.equals("real") ? "ambos" : "general";
        JSONObject result = new NativeOcr(getTargetContext(), 2).request(profile, input);
        if (!expected.equals(result.getString("sha256"))) throw new IOException("La foto procesada es distinta");
        return result.put("grupo", group);
    }

    private List<File> extract(File directory) throws IOException {
        List<File> real = new ArrayList<>();
        List<File> synthetic = new ArrayList<>();
        ParcelFileDescriptor descriptor = getUiAutomation().executeShellCommand(
            "cat /data/local/tmp/braillescan_18_prueba.zip");
        try (ZipInputStream archive = new ZipInputStream(new ParcelFileDescriptor.AutoCloseInputStream(descriptor))) {
            byte[] buffer = new byte[32768];
            for (ZipEntry entry; (entry = archive.getNextEntry()) != null;) {
                String name = entry.getName();
                if (!name.matches("(real|sintetica)_[0-9a-f]{64}\\.[a-zA-Z0-9]+")) {
                    throw new IOException("Nombre inesperado en el conjunto");
                }
                File file = new File(directory, name);
                try (FileOutputStream stream = new FileOutputStream(file)) {
                    for (int size; (size = archive.read(buffer)) >= 0;) stream.write(buffer, 0, size);
                }
                (name.startsWith("real") ? real : synthetic).add(file);
                archive.closeEntry();
            }
        }
        if (real.size() != 50 || synthetic.size() != 60) throw new IOException("Conjunto incompleto");
        List<File> ordered = new ArrayList<>();
        for (int i = 0; i < synthetic.size(); ++i) {
            if (i < real.size()) ordered.add(real.get(i));
            ordered.add(synthetic.get(i));
        }
        return ordered;
    }
}
