package gl.cs.context;

import java.io.File;
import java.io.FileOutputStream;
import java.io.PrintWriter;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.util.Random;
import java.util.zip.GZIPOutputStream;

/**
 * Two Nodes walk with one person of the RealWorld dataset and pair over TCP, as the two phones will:
 *   java gl.cs.context.Replay REPLAY_DIR OUT_DIR PERSON POSITION_A POSITION_B [PORT]
 * B's clock runs 1234.5 s ahead. With -Drate=100 the 50 Hz recordings are interpolated to the rate of the app, and the
 * raw acceleration is written as well, so that analyse.py can recompute the bits. Writes the log of each phone in the form in which the app writes it.
 */
public final class Replay {
    static float[][] read(File f) throws Exception {
        ByteBuffer b = ByteBuffer.wrap(Files.readAllBytes(f.toPath()));
        float[][] a = new float[b.getInt()][3];
        for (float[] x : a) for (int k = 0; k < 3; k++) x[k] = b.getFloat();
        return a;
    }

    public static void main(String[] a) throws Exception {
        String person = a[2];
        int port = a.length > 5 ? Integer.parseInt(a[5]) : 21_000;
        long ahead = 1_234_500_000_000L;
        long[] now = {0};
        float[][][] x = {read(new File(a[0], person + "_" + a[3] + ".bin")), read(new File(a[0], person + "_" + a[4] + ".bin"))};
        Node[] node = new Node[2];
        PrintWriter[] out = new PrintWriter[2];
        File[] dir = new File[2];
        for (int i = 0; i < 2; i++) {
            File d = dir[i] = new File(a[1], "P" + person + "_" + a[3 + i] + "_" + (i == 0 ? "A" : "B") + "_walk");
            d.mkdirs();
            PrintWriter w = out[i] = new PrintWriter(new File(d, "events.jsonl"), "UTF-8");
            long shift = i * ahead;
            w.println("{\"event\":\"start\",\"phone\":\"" + (i == 0 ? "A" : "B") + "\",\"person\":\"P" + person + "\",\"placement\":\"" + a[3 + i] + "\",\"mode\":\"walk\",\"t\":" + shift + "}");
            node[i] = new Node(i == 0 ? "A" : "B", person + a[3 + i], () -> now[0] + shift, s -> {
                synchronized (w) {
                    w.println(s);
                }
            }, port + 10 * i, true);
            node[i].start();
        }
        node[0].peer("127.0.0.1", port + 10);
        node[1].peer("127.0.0.1", port);
        Random r = new Random(0);
        int up = Integer.getInteger("rate", Gait.FS) / Gait.FS;
        PrintWriter[] raw = new PrintWriter[2];
        for (int k = 0; k < 2 && up > 1; k++)
            raw[k] = new PrintWriter(new GZIPOutputStream(new FileOutputStream(new File(dir[k], "acc.csv.gz"))));
        int n = Math.min(x[0].length, x[1].length);
        for (int i = 0; i < (n - 1) * up; i++) {
            now[0] = i * Node.STEP / up + r.nextInt(1000);
            float w = i % up / (float) up;
            for (int k = 0; k < 2; k++) {
                float[] a0 = x[k][i / up], a1 = x[k][i / up + 1], v = new float[3];
                for (int j = 0; j < 3; j++) v[j] = (1 - w) * a0[j] + w * a1[j];
                node[k].onAcceleration(now[0] + k * ahead, v[0], v[1], v[2]);
                if (raw[k] != null) raw[k].println(now[0] + k * ahead + "," + v[0] + "," + v[1] + "," + v[2]);
            }
            if (i % (up * Gait.FS) == 0) for (Node d : node) d.drain();
        }
        for (PrintWriter w : raw) if (w != null) w.close();
        for (Node d : node) d.drain();
        Thread.sleep(200);
        for (int i = 0; i < 2; i++) {
            node[i].stop();
            synchronized (out[i]) {
                out[i].close();
            }
            int[] c = node[i].counts(Scheme.GAIT);
            System.out.println(person + " " + a[3 + i] + ": " + c[0] + " sessions, peer accepted " + c[2] + "/" + c[1] + ", guess accepted " + c[3] + ", not walking " + c[4]);
        }
    }
}
