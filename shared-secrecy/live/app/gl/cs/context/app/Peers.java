package gl.cs.context.app;

import java.io.IOException;
import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.InterfaceAddress;
import java.net.NetworkInterface;
import java.nio.charset.StandardCharsets;
import java.util.Collections;
import java.util.HashSet;
import java.util.Set;
import java.util.UUID;

/** Finds the other phone on the same Wi-Fi or hotspot by broadcasting a short datagram every three seconds. */
final class Peers {
    static final int PORT = 27802;

    interface Found {
        void peer(String address, String name);
    }

    private final String me = UUID.randomUUID().toString(), name;
    private final Found found;
    private DatagramSocket socket;

    Peers(String name, Found found) {
        this.name = name;
        this.found = found;
    }

    void start() throws IOException {
        DatagramSocket s = new DatagramSocket(null);
        s.setReuseAddress(true);
        s.setBroadcast(true);
        s.bind(new InetSocketAddress(PORT));
        socket = s;
        thread("peer-listener", () -> {
            byte[] b = new byte[200];
            while (!s.isClosed())
                try {
                    DatagramPacket p = new DatagramPacket(b, b.length);
                    s.receive(p);
                    String[] f = new String(b, 0, p.getLength(), StandardCharsets.UTF_8).split("\\|");
                    if (f.length == 3 && f[0].equals("CTX1") && !f[1].equals(me)) found.peer(p.getAddress().getHostAddress(), f[2].replaceAll("[^A-Za-z0-9 _-]", ""));
                } catch (IOException e) {
                    pause();
                }
        });
        thread("peer-beacon", () -> {
            byte[] b = ("CTX1|" + me + "|" + name).getBytes(StandardCharsets.UTF_8);
            while (!s.isClosed()) {
                for (InetAddress a : targets())
                    try {
                        s.send(new DatagramPacket(b, b.length, a, PORT));
                    } catch (IOException e) {
                        // no network on this interface at the moment; the next round tries again
                    }
                pause();
            }
        });
    }

    void stop() {
        if (socket != null) socket.close();
    }

    private static Set<InetAddress> targets() {
        Set<InetAddress> out = new HashSet<>();
        try {
            out.add(InetAddress.getByName("255.255.255.255"));
            for (NetworkInterface n : Collections.list(NetworkInterface.getNetworkInterfaces()))
                if (n.isUp() && !n.isLoopback())
                    for (InterfaceAddress a : n.getInterfaceAddresses()) if (a.getBroadcast() != null) out.add(a.getBroadcast());
        } catch (IOException | RuntimeException e) {
            // keep what was found
        }
        return out;
    }

    private static void pause() {
        try {
            Thread.sleep(3000);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    private static void thread(String name, Runnable r) {
        Thread t = new Thread(r, name);
        t.setDaemon(true);
        t.start();
    }
}
