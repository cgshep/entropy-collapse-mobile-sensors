package gl.cs.context;

/** Receives one JSON object per event. */
public interface Log {
    void line(String json);
}
