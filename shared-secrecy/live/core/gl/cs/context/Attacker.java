package gl.cs.context;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.net.ServerSocket;
import java.net.Socket;

/**
 * The blind attacker. It answers every offer with the same string and has no access to any sensor: this class uses
 * nothing but the network and the constants in Guesses. It runs inside the app, or on any computer with
 *   java -cp core.jar:bcprov.jar gl.cs.context.Attacker [PORT]
 */
public final class Attacker {
    interface Responder {
        /** the string for this offer, or null if there is none */
        byte[] string(Offer o);
    }

    private Attacker() {}

    static byte[] guess(Offer o) {
        return Scheme.pick(Scheme.bits(o.scheme.guess()), o.kept);
    }

    /** Answers one connection: a request for the time ('P') any number of times, or one offer ('S'). */
    static void answer(Socket s, String role, Clock clock, Responder r, Log log) throws IOException {
        s.setTcpNoDelay(true);
        s.setSoTimeout(30_000);
        DataInputStream in = new DataInputStream(new BufferedInputStream(s.getInputStream()));
        DataOutputStream out = new DataOutputStream(new BufferedOutputStream(s.getOutputStream()));
        int c;
        while ((c = in.read()) == 'P') {
            out.writeLong(clock.now());
            out.flush();
        }
        if (c != 'S') return;
        Offer o = Offer.read(in);
        byte[] bits = r.string(o);
        out.writeBoolean(bits != null);
        out.flush();
        if (bits == null) return;
        byte[] key = Pairing.responder(in, out, bits, o.scheme.tolerance, o.context());
        log.line("{\"event\":\"" + role + "\",\"session\":\"" + o.id + "\",\"scheme\":\"" + o.scheme + "\",\"submitted\":\"" + Scheme.text(bits)
                + "\",\"accepted\":" + (key != null) + ",\"key\":" + Node.label(key) + "}");
    }

    static Thread serve(ServerSocket server, String role, Clock clock, Responder r, Log log) {
        Thread t = new Thread(() -> {
            while (!server.isClosed())
                try {
                    Socket s = server.accept();
                    Thread w = new Thread(() -> {
                        try (Socket x = s) {
                            answer(x, role, clock, r, log);
                        } catch (IOException | RuntimeException e) {
                            log.line("{\"event\":\"error\",\"where\":\"" + role + "\",\"what\":\"" + Node.clean(e) + "\"}");
                        }
                    }, role + "-connection");
                    w.setDaemon(true);
                    w.start();
                } catch (IOException e) {
                    if (!server.isClosed()) log.line("{\"event\":\"error\",\"where\":\"" + role + " listener\",\"what\":\"" + Node.clean(e) + "\"}");
                }
        }, role);
        t.setDaemon(true);
        t.start();
        return t;
    }

    public static void main(String[] a) throws Exception {
        int port = a.length > 0 ? Integer.parseInt(a[0]) : Node.PORT + 1;
        System.out.println("gait guess " + Scheme.GAIT.guess() + "\nlight guess " + Scheme.LIGHT_120S.guess() + "\nlistening on port " + port);
        serve(new ServerSocket(port), "attacker", System::nanoTime, Attacker::guess, System.out::println).join();
    }
}
