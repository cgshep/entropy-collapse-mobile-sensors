package gl.cs.context;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * One device. It derives a fingerprint from its own sensors whenever a session is complete, and offers to pair to
 * (1) the other phone, which answers with what its own sensors recorded, and (2) the attacker, which answers with the
 * fixed guess. Both run the same protocol over TCP. It also answers the other phone's offers.
 */
public final class Node {
    public static final int PORT = 27800;                          // the attacker listens on the next port
    static final long SECOND = 1_000_000_000L, STEP = SECOND / Gait.FS, MARGIN = (long) (Gait.MARGIN * SECOND);
    /** Below these, the wearer is not walking and the phone does not pair. See select_guess.py for the choice. */
    static final double MIN_MOTION = 0.5, MIN_RHYTHM = 0.3;
    private static final int SHORTEST = 10;

    private final String id, run;
    private final Clock clock;
    private final Log log;
    private final int port;
    private final boolean gait;
    private final Samples acc = new Samples(24_000, 3), lux = new Samples(200_000, 1);
    private final ExecutorService worker = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "sessions");
        t.setDaemon(true);
        return t;
    });
    private ServerSocket genuine, attacker;
    private volatile String peer, attackHost;
    private volatile int peerPort;
    private volatile long offset = Long.MIN_VALUE;                 // the peer's clock minus ours
    private long lastTick = Long.MIN_VALUE, lastSync = Long.MIN_VALUE;
    private long from = Long.MIN_VALUE;                            // gait: end of the last session, or start of the search
    private int window = SHORTEST;                                 // gait: seconds searched after `from`
    private boolean running;                                       // gait: `from` is a cycle boundary
    private final long[] lightFrom = new long[Scheme.values().length];
    private final int[][] count = new int[Scheme.values().length][6];

    /** gait: derive gait sessions from acceleration; otherwise sessions come from light */
    public Node(String id, String run, Clock clock, Log log, int port, boolean gait) {
        this.id = id;
        this.run = run;
        this.clock = clock;
        this.log = log;
        this.port = port;
        this.gait = gait;
        java.util.Arrays.fill(lightFrom, Long.MIN_VALUE);
    }

    public void start() throws IOException {
        genuine = new ServerSocket(port);
        attacker = new ServerSocket(port + 1);
        Attacker.serve(genuine, "responder", clock, this::string, log);
        Attacker.serve(attacker, "attacker", clock, Attacker::guess, log);   // shares no state with this object
    }

    public void stop() {
        worker.shutdownNow();
        try {
            if (genuine != null) genuine.close();
            if (attacker != null) attacker.close();
        } catch (IOException e) {
            log.line("{\"event\":\"error\",\"where\":\"stop\",\"what\":\"" + clean(e) + "\"}");
        }
    }

    /** the other phone; its attacker listens on the next port */
    public void peer(String host, int port) {
        if (host != null && host.equals(peer) && port == peerPort) return;
        peerPort = port;
        peer = host;
        offset = Long.MIN_VALUE;
        lastSync = Long.MIN_VALUE;
    }

    /** an attacker on a third device, e.g. a laptop running Attacker; null for the one beside the peer */
    public void attacker(String host) {
        attackHost = host;
    }

    public void onAcceleration(long t, float x, float y, float z) {
        acc.add(t, x, y, z);
        if (gait) tick(t);
    }

    public void onLight(long t, float value) {
        lux.add(t, value);
    }

    /** Call about once a second with the sensors' clock; acceleration calls it by itself. */
    public void tick(long t) {
        if (lastTick != Long.MIN_VALUE && t - lastTick < SECOND) return;
        lastTick = t;
        worker.execute(() -> {
            try {
                if (peer != null && (lastSync == Long.MIN_VALUE || t - lastSync > 10 * SECOND)) sync(t);
                if (gait) gait();
                else {
                    light(Scheme.LIGHT_120S, t);
                    light(Scheme.LIGHT_5S, t);
                }
            } catch (RuntimeException e) {
                log.line("{\"event\":\"error\",\"where\":\"session\",\"what\":\"" + clean(e) + "\"}");
            }
        });
    }

    /** waits until all work queued so far is done */
    void drain() throws Exception {
        Future<?> f = worker.submit(() -> {});
        f.get();
    }

    // ---- sessions ----

    /** Looks for 12 cycles in the 10 s after `from`, then in 11 s, and so on. A session thus depends on the recording alone
     *  and not on when this runs, e.g. after a slow network has held up the previous pairing. */
    private void gait() {
        if (acc.last() == Long.MIN_VALUE) return;
        if (from == Long.MIN_VALUE) from = acc.first() + MARGIN + STEP;
        long start = from - MARGIN;
        if (acc.last() < from + window * SECOND + MARGIN) return;
        int lead = (int) (MARGIN / STEP), end = lead + window * Gait.FS, found = 0;
        double[][] a = acc.resample(start, STEP, end + lead);
        if (a == null || acc.longestGap(start, from + window * SECOND + MARGIN) > SECOND / 4) {
            restart(acc.last());
            return;
        }
        double[] v = Gait.vertical(a);
        int cycle = Gait.cycle(v, lead, end);
        int[] c = new int[Gait.CYCLES + 1];
        c[0] = running ? lead : Gait.argmin(v, lead, lead + cycle);
        while (found < Gait.CYCLES && (c[found + 1] = Gait.next(v, c[found], cycle, end)) >= 0) found++;
        if (found < Gait.CYCLES) {                                 // never beyond 23 s, as a cycle lasts at most 1.5 s
            window++;
            return;
        }
        window = SHORTEST;
        long[] times = new long[c.length];
        for (int i = 0; i < c.length; i++) times[i] = start + c[i] * STEP;
        double[] r = Gait.rhythm(v, c[0], c[Gait.CYCLES], cycle);
        if (r[0] < MIN_MOTION || r[1] < MIN_RHYTHM) {
            count[0][4]++;
            log.line(String.format(Locale.ROOT, "{\"event\":\"still\",\"from\":%d,\"to\":%d,\"motion\":%.3f,\"rhythm\":%.3f}", times[0], times[Gait.CYCLES], r[0], r[1]));
            running = false;
            from = times[Gait.CYCLES];
            return;
        }
        double[] reliability = new double[Gait.BITS];
        byte[] bits = gaitAt(times, reliability);
        running = true;
        from = times[Gait.CYCLES];
        if (bits != null)
            session(Scheme.GAIT, bits, Gait.kept(reliability, Gait.KEEP), times, String.format(Locale.ROOT, ",\"motion\":%.3f,\"rhythm\":%.3f", r[0], r[1]));
    }

    private void restart(long now) {
        log.line("{\"event\":\"restart\",\"t\":" + now + ",\"why\":\"gap in the acceleration\"}");
        running = false;
        window = SHORTEST;
        from = now + MARGIN + STEP;
    }

    /** the fingerprint of the gait cycles between the given times, or null if they were not recorded */
    private byte[] gaitAt(long[] times, double[] reliability) {
        long start = times[0] - MARGIN + STEP;
        int n = (int) ((times[times.length - 1] + MARGIN - 2 * STEP - start) / STEP);
        double[][] a = acc.resample(start, STEP, n);
        if (a == null) return null;
        double[] c = new double[times.length];
        for (int i = 0; i < c.length; i++) c[i] = (times[i] - start) / (double) STEP;
        return Gait.fingerprint(Gait.vertical(a), c, reliability);
    }

    private void light(Scheme s, long now) {
        int i = s.ordinal();
        if (lux.last() == Long.MIN_VALUE) return;
        if (lightFrom[i] == Long.MIN_VALUE) lightFrom[i] = Math.max(lux.first(), now - 5 * SECOND);
        long from = lightFrom[i], length = (Light.BITS + 1) * s.snapshot;
        if (now < from + length + 2 * SECOND) return;              // the peer needs its last readings too
        lightFrom[i] = from + Light.BITS * s.snapshot;             // the last snapshot begins the next session
        byte[] bits = Light.fingerprint(lux, from, s.snapshot, Light.BITS);
        if (bits != null) session(s, bits, Scheme.all(Light.BITS), new long[] {from}, "");
    }

    /** the responder's string for the other phone's offer: what this phone recorded at the same time */
    private byte[] string(Offer o) {
        try {
            if (o.scheme == Scheme.GAIT) {
                byte[] b = null;
                for (int i = 0; i < 20 && b == null; i++) {
                    if (i > 0) Thread.sleep(250);                  // our sensor may lag behind the peer's
                    b = gaitAt(o.times, new double[Gait.BITS]);
                }
                return b == null ? null : Scheme.pick(b, o.kept);
            }
            byte[] b = Light.fingerprint(lux, o.times[0], o.scheme.snapshot, Light.BITS);
            return b == null ? null : Scheme.pick(b, o.kept);
        } catch (InterruptedException e) {
            return null;
        }
    }

    private void session(Scheme s, byte[] bits, int[] kept, long[] times, String extra) {
        int[] n = count[s.ordinal()];
        String name = id + "-" + run + "-" + s + "-" + n[0]++;
        StringBuilder k = new StringBuilder(), t = new StringBuilder();
        for (int i : kept) k.append(k.length() == 0 ? "" : ",").append(i);
        for (long x : times) t.append(t.length() == 0 ? "" : ",").append(x);
        log.line("{\"event\":\"session\",\"session\":\"" + name + "\",\"scheme\":\"" + s + "\",\"times\":[" + t + "],\"bits\":\"" + Scheme.text(bits)
                + "\",\"kept\":[" + k + "]" + extra + "}");
        byte[] mine = Scheme.pick(bits, kept);
        String host = peer;
        long o = offset;
        if (host != null && o != Long.MIN_VALUE) {
            long[] theirs = times.clone();
            for (int i = 0; i < theirs.length; i++) theirs[i] += o;
            Boolean ok = attempt(new Offer(name, s, kept, theirs), mine, "peer", host, peerPort);
            if (ok != null) {
                n[1]++;
                if (ok) n[2]++;
            }
        }
        String e = attackHost != null ? attackHost : host;
        int p = attackHost == null && host != null ? peerPort + 1 : attackHost != null ? PORT + 1 : port + 1;
        Offer blank = new Offer(name, s, kept, new long[times.length]);      // the attacker needs no times
        Boolean ok = e == null ? null : attempt(blank, mine, "guess", e, p);
        if (ok == null) ok = attempt(blank, mine, "guess", "127.0.0.1", port + 1);      // no network: the local attacker
        if (ok != null) {
            n[5]++;
            if (ok) n[3]++;
        }
    }

    /** One run of the protocol as the victim. True if it ended with a shared key, null if it could not be run. */
    private Boolean attempt(Offer o, byte[] mine, String against, String host, int port) {
        long began = System.nanoTime();
        try (Socket s = new Socket()) {
            s.connect(new InetSocketAddress(host, port), 2_000);
            s.setSoTimeout(20_000);
            s.setTcpNoDelay(true);
            DataInputStream in = new DataInputStream(new BufferedInputStream(s.getInputStream()));
            DataOutputStream out = new DataOutputStream(new BufferedOutputStream(s.getOutputStream()));
            o.write(out);
            byte[] key = null;
            boolean ready = in.readBoolean();
            if (ready) key = Pairing.victim(in, out, mine, o.scheme.tolerance, o.context());
            log.line("{\"event\":\"attempt\",\"session\":\"" + o.id + "\",\"scheme\":\"" + o.scheme + "\",\"against\":\"" + against + "\",\"host\":\"" + host
                    + "\",\"answered\":" + ready + ",\"accepted\":" + (key != null) + ",\"key\":" + label(key) + ",\"ms\":" + (System.nanoTime() - began) / 1_000_000 + "}");
            return ready ? key != null : null;
        } catch (IOException | RuntimeException e) {
            log.line("{\"event\":\"error\",\"where\":\"" + against + " " + host + "\",\"session\":\"" + o.id + "\",\"what\":\"" + clean(e) + "\"}");
            return null;
        }
    }

    /** estimates the peer's clock from the fastest of ten round trips */
    private void sync(long t) {
        lastSync = t;
        try (Socket s = new Socket()) {
            s.connect(new InetSocketAddress(peer, peerPort), 2_000);
            s.setSoTimeout(2_000);
            s.setTcpNoDelay(true);
            DataInputStream in = new DataInputStream(s.getInputStream());
            long best = Long.MAX_VALUE, o = 0;
            for (int i = 0; i < 10; i++) {
                long a = clock.now();
                s.getOutputStream().write('P');
                long theirs = in.readLong(), b = clock.now();
                if (b - a < best) {
                    best = b - a;
                    o = theirs - a - (b - a) / 2;
                }
            }
            offset = o;
            log.line("{\"event\":\"sync\",\"t\":" + clock.now() + ",\"peer\":\"" + peer + "\",\"offset\":" + o + ",\"round_trip\":" + best + "}");
        } catch (IOException | RuntimeException e) {
            log.line("{\"event\":\"error\",\"where\":\"sync " + peer + "\",\"what\":\"" + clean(e) + "\"}");
        }
    }

    // ---- status ----

    /** sessions, pairings run with the peer, pairings accepted, guesses accepted, windows without walking, guesses tried */
    public int[] counts(Scheme s) {
        return count[s.ordinal()].clone();
    }

    public boolean synced() {
        return peer != null && offset != Long.MIN_VALUE;
    }

    static String label(byte[] key) {                              // enough to see that both sides hold the same key
        if (key == null) return "null";
        byte[] h = Pairing.sha(key);
        return String.format("\"%02x%02x%02x%02x\"", h[0], h[1], h[2], h[3]);
    }

    static String clean(Throwable e) {
        return (e.getClass().getSimpleName() + " " + e.getMessage()).replaceAll("[^A-Za-z0-9 .:/_()-]", " ");
    }
}
