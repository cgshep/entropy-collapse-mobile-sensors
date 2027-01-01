package gl.cs.context.app;

import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.net.Uri;
import android.os.Build;
import android.os.Environment;
import android.provider.MediaStore;
import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.OutputStreamWriter;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;
import java.util.zip.GZIPOutputStream;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

/** The files of one recording: events.jsonl and one compressed table per sensor. */
final class Recording {
    final File dir;
    private final Writer events;
    private final Map<String, Writer> tables = new HashMap<>();
    private boolean closed;

    Recording(File dir) throws IOException {
        this.dir = dir;
        if (!dir.mkdirs()) throw new IOException("cannot create " + dir);
        events = new OutputStreamWriter(new FileOutputStream(new File(dir, "events.jsonl")), StandardCharsets.UTF_8);
    }

    synchronized void event(String json) {
        if (closed) return;
        try {
            events.write(json + "\n");
            events.flush();
        } catch (IOException e) {
            closed = true;                                         // the storage is full or gone; the screen shows it
        }
    }

    synchronized void row(String table, String row) {
        if (closed) return;
        try {
            Writer w = tables.get(table);
            if (w == null) {
                OutputStream f = new FileOutputStream(new File(dir, table + ".csv.gz"));
                w = new OutputStreamWriter(new BufferedOutputStream(new GZIPOutputStream(f, 1 << 15, true), 1 << 15), StandardCharsets.US_ASCII);
                tables.put(table, w);
            }
            w.write(row);
        } catch (IOException e) {
            closed = true;
        }
    }

    /** makes what was written so far readable even if the phone dies */
    synchronized void flush() {
        if (closed) return;
        try {
            for (Writer w : tables.values()) w.flush();
        } catch (IOException e) {
            closed = true;
        }
    }

    synchronized boolean failed() {
        return closed;
    }

    synchronized void close() throws IOException {
        closed = true;
        events.close();
        for (Writer w : tables.values()) w.close();
    }

    long bytes() {
        long n = 0;
        File[] f = dir.listFiles();
        if (f != null) for (File x : f) n += x.length();
        return n;
    }

    /** copies the recording as one zip file to the phone's Download folder */
    Uri export(Context c) throws IOException {
        String name = dir.getName() + ".zip";
        if (Build.VERSION.SDK_INT >= 29) {
            ContentResolver r = c.getContentResolver();
            ContentValues v = new ContentValues();
            v.put(MediaStore.MediaColumns.DISPLAY_NAME, name);
            v.put(MediaStore.MediaColumns.MIME_TYPE, "application/zip");
            v.put(MediaStore.MediaColumns.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/ContextTest");
            Uri u = r.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, v);
            if (u == null) throw new IOException("no Download folder");
            try (OutputStream o = r.openOutputStream(u)) {
                zip(o);
            }
            return u;
        }
        File d = new File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), "ContextTest");
        if (!d.isDirectory() && !d.mkdirs()) throw new IOException("cannot create " + d);
        try (OutputStream o = new FileOutputStream(new File(d, name))) {
            zip(o);
        }
        return null;
    }

    private void zip(OutputStream o) throws IOException {
        byte[] b = new byte[1 << 16];
        try (ZipOutputStream z = new ZipOutputStream(new BufferedOutputStream(o))) {
            File[] files = dir.listFiles();
            if (files == null) throw new IOException("nothing recorded");
            for (File f : files) {
                z.putNextEntry(new ZipEntry(dir.getName() + "/" + f.getName()));
                try (InputStream in = new FileInputStream(f)) {
                    for (int n; (n = in.read(b)) > 0; ) z.write(b, 0, n);
                }
                z.closeEntry();
            }
        }
    }
}
