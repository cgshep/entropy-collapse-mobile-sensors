package gl.cs.context;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.PipedInputStream;
import java.io.PipedOutputStream;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.Random;

/** java gl.cs.context.Check REPLAY_DIR: the port against bandana.py, and the pairing against its acceptance rule. */
public final class Check {
    static void require(boolean ok, String what) {
        if (!ok) throw new AssertionError(what);
    }

    public static void main(String[] a) throws Exception {
        reedSolomon();
        pairing();
        held();
        fingerprints(new File(a[0]));
    }

    static void reedSolomon() {
        Random r = new Random(1);
        int[][] size = {{32, 8}, {60, 6}, {128, 25}};
        for (int[] s : size)
            for (int e = 0; e <= s[1] + 3; e++)
                for (int rep = 0; rep < (s[0] > 100 ? 3 : 20); rep++) {
                    long[] m = new long[s[0] - 2 * s[1]];
                    for (int i = 0; i < m.length; i++) m[i] = r.nextInt((int) Pairing.P);
                    long[] c = Pairing.encode(m, s[0]);
                    for (int i : pick(r, s[0], e)) c[i] = (c[i] + 1 + r.nextInt((int) Pairing.P - 1)) % Pairing.P;
                    require(Arrays.equals(m, Pairing.decode(c, m.length, s[1])) == (e <= s[1]), "decode " + Arrays.toString(s) + " with " + e);
                }
        System.out.println("Reed-Solomon: corrects up to t errors and no more");
    }

    static int[] pick(Random r, int n, int k) {
        int[] p = Scheme.all(n);
        for (int i = 0; i < k; i++) {
            int j = i + r.nextInt(n - i), v = p[i];
            p[i] = p[j];
            p[j] = v;
        }
        return Arrays.copyOf(p, k);
    }

    static void pairing() throws Exception {
        Random r = new Random(2);
        for (int[] s : new int[][] {{32, 8}, {60, 6}})
            for (int e : new int[] {0, 1, s[1] - 1, s[1], s[1] + 1, s[1] + 4, s[0]}) {
                byte[] x = new byte[s[0]], y;
                for (int i = 0; i < x.length; i++) x[i] = (byte) r.nextInt(2);
                y = x.clone();
                for (int i : pick(r, s[0], e)) y[i] ^= 1;
                byte[][] k = run(x, y, s[1]);
                require((k[0] != null) == (e <= s[1]), e + " errors of " + s[1]);
                require(k[0] == null ? k[1] == null : Arrays.equals(k[0], k[1]), "keys differ");
            }
        long t = System.nanoTime();
        for (int i = 0; i < 20; i++) run(new byte[32], new byte[32], 8);
        System.out.println("Pairing: both sides hold one key exactly when at most t bits differ; 32 bits take " + (System.nanoTime() - t) / 20_000_000 + " ms here");
    }

    static byte[][] run(byte[] x, byte[] y, int t) throws Exception {
        PipedInputStream a = new PipedInputStream(1 << 16), b = new PipedInputStream(1 << 16);
        DataOutputStream toB = new DataOutputStream(new PipedOutputStream(b)), toA = new DataOutputStream(new PipedOutputStream(a));
        byte[][] k = new byte[2][];
        Throwable[] bad = new Throwable[1];
        Thread w = new Thread(() -> {
            try {
                k[1] = Pairing.responder(new DataInputStream(b), toA, y, t, new byte[] {7});
            } catch (Throwable e) {
                bad[0] = e;
            }
        });
        w.start();
        k[0] = Pairing.victim(new DataInputStream(a), toB, x, t, new byte[] {7});
        w.join();
        if (bad[0] != null) throw new AssertionError(bad[0]);
        return k;
    }

    static void held() {
        Samples s = new Samples(100, 1);
        s.add(0, 100);
        s.add(30, 200);
        s.add(40, 50);
        require(s.held(0, 40) == (30 * 100 + 10 * 200) / 40.0 && s.held(50, 90) == 50 && Double.isNaN(s.held(-5, 5)), "held");
        Samples l = new Samples(1000, 1);
        long sec = Node.SECOND;
        l.add(0, 300);
        for (int i = 10; i < 40; i += 10) l.add(i * 5 * sec, i % 20 == 0 ? 300 : 500);     // changes at the start of snapshots 10, 20 and 30
        byte[] f = Light.fingerprint(l, 0, 5 * sec, 60);
        for (int i = 0; i < 60; i++) require(f[i] == (i == 9 || i == 19 || i == 29 ? 1 : 0), "light bit " + i);
        System.out.println("Light: bits are set exactly where the level changes");
    }

    static void fingerprints(File dir) throws Exception {
        int files = 0, bits = 0, wrong = 0, cuts = 0, moved = 0;
        File[] all = dir.listFiles((d, n) -> n.endsWith(".bin"));
        Arrays.sort(all);
        for (File f : all) {
            ByteBuffer b = ByteBuffer.wrap(Files.readAllBytes(f.toPath()));
            int n = b.getInt();
            double[][] acc = new double[3][n];
            for (int i = 0; i < n; i++) for (int k = 0; k < 3; k++) acc[k][i] = b.getFloat();
            int m = b.getInt();
            int[] c = new int[m];
            for (int i = 0; i < m; i++) c[i] = b.getInt();
            double[] v = Gait.vertical(acc), at = new double[m];
            int cycle = Gait.cycle(v, 0, 60 * Gait.FS), x = Gait.argmin(v, 0, cycle);
            for (int i = 0; i < m; i++) {
                cuts++;
                if (x != c[i]) moved++;
                at[i] = c[i];
                int s = x + (int) (0.8 * cycle);
                x = i + 1 < m ? Gait.argmin(v, s, Math.min(v.length, x + (int) (1.2 * cycle) + 1)) : x;
            }
            byte[] own = Gait.fingerprint(v, at, new double[4 * (m - 1)]);
            for (byte o : own) {
                bits++;
                if (o != b.get()) wrong++;
            }
            files++;
        }
        System.out.println("Gait: " + files + " recordings, " + moved + " of " + cuts + " cycle boundaries and " + wrong + " of " + bits + " bits differ from bandana.py");
        require(files > 0 && moved == 0 && wrong == 0, "the port differs from bandana.py");
    }
}
