package gl.cs.context;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;

/** What a device announces when it wants to pair: nothing in it is secret, and the attacker receives the same. */
final class Offer {
    final String id;
    final Scheme scheme;
    final int[] kept;                                              // positions of the bits in use
    final long[] times;                                            // gait: cycle boundaries; light: start. Responder's clock

    Offer(String id, Scheme scheme, int[] kept, long[] times) {
        this.id = id;
        this.scheme = scheme;
        this.kept = kept;
        this.times = times;
    }

    void write(DataOutputStream out) throws IOException {
        out.writeByte('S');
        out.writeUTF(id);
        out.writeByte(scheme.ordinal());
        out.writeShort(kept.length);
        for (int k : kept) out.writeShort(k);
        out.writeShort(times.length);
        for (long t : times) out.writeLong(t);
        out.flush();
    }

    static Offer read(DataInputStream in) throws IOException {     // the leading 'S' has been read
        String id = in.readUTF();
        int s = in.readByte();
        if (s < 0 || s >= Scheme.values().length) throw new IOException("unknown scheme");
        Scheme scheme = Scheme.values()[s];
        int[] kept = new int[in.readShort()];
        if (kept.length != scheme.keep) throw new IOException("bad length");
        for (int i = 0; i < kept.length; i++) {
            kept[i] = in.readShort();
            if (kept[i] < 0 || kept[i] >= scheme.length || i > 0 && kept[i] <= kept[i - 1]) throw new IOException("bad position");
        }
        int n = in.readShort();
        if (n != (scheme == Scheme.GAIT ? Gait.CYCLES + 1 : 1)) throw new IOException("bad times");
        long[] times = new long[n];
        for (int i = 0; i < n; i++) times[i] = in.readLong();
        return new Offer(id, scheme, kept, times);
    }

    /** binds the key to this session and its public parameters, but not to the clock of either side */
    byte[] context() {
        ByteBuffer k = ByteBuffer.allocate(4 * kept.length);
        for (int i : kept) k.putInt(i);
        return Pairing.sha(id.getBytes(java.nio.charset.StandardCharsets.UTF_8), scheme.name().getBytes(java.nio.charset.StandardCharsets.UTF_8), k.array());
    }
}
