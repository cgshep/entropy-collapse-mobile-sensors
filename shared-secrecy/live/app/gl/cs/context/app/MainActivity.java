package gl.cs.context.app;

import android.Manifest;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.provider.Settings;
import android.view.View;
import android.view.WindowInsets;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;
import java.util.ArrayList;
import java.util.List;

public final class MainActivity extends Activity {
    private static final String[] MODES = {"Walk: gait", "Desk: light", "Drive: record only"}, MODE_KEYS = {CaptureService.WALK, CaptureService.DESK, CaptureService.DRIVE};
    private static final String[] PLACES = {"trouser-pocket", "chest-pocket", "waist", "upper-arm", "hand", "bag", "desk", "window-sill", "car"};

    private final Handler handler = new Handler(Looper.getMainLooper());
    private final Runnable refresh = new Runnable() {
        @Override
        public void run() {
            show();
            handler.postDelayed(this, 1000);
        }
    };
    private LinearLayout page;
    EditText person, peer, attacker;
    Spinner mode, place;
    CheckBox noise;
    Button start, share, battery;
    TextView status;

    @Override
    protected void onCreate(Bundle b) {
        super.onCreate(b);
        float dp = getResources().getDisplayMetrics().density;
        page = new LinearLayout(this);
        page.setOrientation(LinearLayout.VERTICAL);
        int pad = (int) (16 * dp);
        page.setPadding(pad, pad, pad, pad);
        ScrollView scroll = new ScrollView(this);
        scroll.addView(page);
        scroll.setOnApplyWindowInsetsListener((v, in) -> {        // newer phones draw behind the system bars
            v.setPadding(in.getSystemWindowInsetLeft(), in.getSystemWindowInsetTop(), in.getSystemWindowInsetRight(), in.getSystemWindowInsetBottom());
            return in;
        });
        setContentView(scroll);

        mode = spinner("What to test", MODES);
        person = field("Person (a code, not a name)", "P01");
        place = spinner("Where this phone is", PLACES);
        peer = field("Other phone's IP address (empty: found automatically)", "");
        attacker = field("Laptop attacker's IP address (empty: the other phone attacks)", "");
        noise = new CheckBox(this);
        noise.setText("Log the noise level (one number a second, no sound is kept)");
        page.addView(noise);
        start = button("Start", v -> toggle());
        battery = button("Let the app run with the screen off", v -> battery());
        share = button("Share the last recording", v -> share());
        status = new TextView(this);
        status.setTextIsSelectable(true);
        status.setPadding(0, pad, 0, pad);
        page.addView(status);

        SharedPreferences p = getPreferences(MODE_PRIVATE);
        person.setText(p.getString("person", "P01"));
        mode.setSelection(p.getInt("mode", 0));
        place.setSelection(p.getInt("place", 0));
        noise.setChecked(p.getBoolean("noise", false));
    }

    private void label(String text) {
        TextView t = new TextView(this);
        t.setText(text);
        page.addView(t);
    }

    private EditText field(String label, String value) {
        label(label);
        EditText e = new EditText(this);
        e.setSingleLine();
        e.setText(value);
        e.setContentDescription(label);
        page.addView(e);
        return e;
    }

    private Spinner spinner(String label, String[] items) {
        label(label);
        Spinner s = new Spinner(this);
        s.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, items));
        s.setContentDescription(label);
        page.addView(s);
        return s;
    }

    private Button button(String text, View.OnClickListener l) {
        Button b = new Button(this);
        b.setText(text);
        b.setOnClickListener(l);
        page.addView(b);
        return b;
    }

    @Override
    protected void onResume() {
        super.onResume();
        refresh.run();
    }

    @Override
    protected void onPause() {
        handler.removeCallbacks(refresh);
        super.onPause();
    }

    private void toggle() {
        if (CaptureService.current != null) {
            startService(new Intent(this, CaptureService.class).setAction(CaptureService.STOP));
            return;
        }
        List<String> ask = new ArrayList<>();
        if (noise.isChecked() && checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) ask.add(Manifest.permission.RECORD_AUDIO);
        if (Build.VERSION.SDK_INT < 29 && checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE) != PackageManager.PERMISSION_GRANTED)
            ask.add(Manifest.permission.WRITE_EXTERNAL_STORAGE);
        if (ask.isEmpty()) begin();
        else requestPermissions(ask.toArray(new String[0]), 1);
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] names, int[] granted) {
        for (int i = 0; i < names.length; i++)
            if (names[i].equals(Manifest.permission.RECORD_AUDIO) && granted[i] != PackageManager.PERMISSION_GRANTED) noise.setChecked(false);
        if (names.length > 0) begin();
    }

    private void begin() {
        getPreferences(MODE_PRIVATE).edit().putString("person", person.getText().toString()).putInt("mode", mode.getSelectedItemPosition())
                .putInt("place", place.getSelectedItemPosition()).putBoolean("noise", noise.isChecked()).apply();
        CaptureService.lastResult = "";
        startForegroundService(new Intent(this, CaptureService.class)
                .putExtra(CaptureService.MODE, MODE_KEYS[mode.getSelectedItemPosition()])
                .putExtra(CaptureService.PERSON, person.getText().toString())
                .putExtra(CaptureService.PLACE, PLACES[place.getSelectedItemPosition()])
                .putExtra(CaptureService.PEER, peer.getText().toString())
                .putExtra(CaptureService.ATTACKER, attacker.getText().toString())
                .putExtra(CaptureService.NOISE, noise.isChecked()));
    }

    private void battery() {
        try {
            startActivity(new Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:" + getPackageName())));
        } catch (ActivityNotFoundException e) {
            status.setText("Open Settings, Apps, Context test, Battery, and choose No restrictions.");
        }
    }

    private void share() {
        Uri u = CaptureService.lastExport;
        if (u != null)
            startActivity(Intent.createChooser(new Intent(Intent.ACTION_SEND).setType("application/zip").putExtra(Intent.EXTRA_STREAM, u)
                    .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), null));
    }

    void show() {
        CaptureService s = CaptureService.current;
        start.setText(s == null ? "Start" : "Stop and save");
        for (View v : new View[] {mode, person, place, peer, attacker, noise}) v.setEnabled(s == null);
        share.setVisibility(s == null && CaptureService.lastExport != null ? View.VISIBLE : View.GONE);
        battery.setVisibility(getSystemService(PowerManager.class).isIgnoringBatteryOptimizations(getPackageName()) ? View.GONE : View.VISIBLE);
        status.setText(s == null ? CaptureService.lastResult : s.status());
    }
}
