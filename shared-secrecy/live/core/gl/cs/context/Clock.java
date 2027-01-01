package gl.cs.context;

/** The clock that the sensor timestamps use, in nanoseconds. */
public interface Clock {
    long now();
}
