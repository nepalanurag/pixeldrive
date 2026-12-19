package com.pixeldrive.agent.system;

/** Five logarithmic speech bands from the most recent mono PCM, for display only. */
final class VoiceSpectrum {
    static final int BANDS = 5;
    private static final double LOW = 200, HIGH = 5000, FLOOR_DB = -62, RANGE_DB = 38;
    final int rate;
    private final int size;
    private final double[] samples, re, im, window, cos, sin;
    private int at, sinceBands;

    VoiceSpectrum(int rate) {
        this.rate = rate;
        // Keep the analysis window close to 30 ms at the negotiated sample rate.
        size = Integer.highestOneBit(rate / 24);
        samples = new double[size];
        re = new double[size];
        im = new double[size];
        window = new double[size];
        cos = new double[size / 2];
        sin = new double[size / 2];
        for (int i = 0; i < size; i++) window[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (size - 1));
        for (int i = 0; i < size / 2; i++) {
            cos[i] = Math.cos(-2 * Math.PI * i / size);
            sin[i] = Math.sin(-2 * Math.PI * i / size);
        }
    }

    /** Little-endian PCM16. Emit at most 25 updates per second of captured audio. */
    double[] add(byte[] pcm) {
        for (int i = 0; i + 1 < pcm.length; i += 2) {
            samples[at] = (short) ((pcm[i] & 255) | (pcm[i + 1] << 8)) / 32768.0;
            at = (at + 1) % size;
            sinceBands++;
        }
        if (sinceBands < rate / 25) return null;
        sinceBands = 0;
        double peak = 0;
        for (int i = 0; i < size; i++) {
            double value = samples[(at + i) % size];
            peak = Math.max(peak, Math.abs(value));
            re[i] = value * window[i];
            im[i] = 0;
        }
        double[] bands = new double[BANDS];
        // Suppress the noise floor, and lift high frequencies as speech falls off with pitch.
        double gain = Math.min(1, (peak * 32768 - 150) / 600);
        if (gain <= 0) return bands;
        fft();
        for (int band = 0; band < BANDS; band++) {
            int first = firstBin(band), end = firstBin(band + 1);
            double strongest = 0;
            for (int bin = first; bin < end; bin++)
                strongest = Math.max(strongest, re[bin] * re[bin] + im[bin] * im[bin]);
            double tilt = 3 * Math.log(Math.sqrt(edge(band) * edge(band + 1)) / LOW) / Math.log(2);
            double db = 10 * Math.log10(strongest / (size * size / 16.0) + 1e-12) + tilt;
            bands[band] = gain * Math.max(0, Math.min(1, (db - FLOOR_DB) / RANGE_DB));
        }
        return bands;
    }

    private double edge(int band) { return LOW * Math.pow(HIGH / LOW, (double) band / BANDS); }
    private int firstBin(int band) { return (int) Math.round(edge(band) * size / rate); }

    private void fft() {
        for (int i = 1, j = 0; i < size; i++) {
            int bit = size >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) { double t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
        }
        for (int span = 2; span <= size; span <<= 1) {
            int step = size / span;
            for (int start = 0; start < size; start += span) for (int k = 0; k < span / 2; k++) {
                double wr = cos[k * step], wi = sin[k * step];
                int a = start + k, b = a + span / 2;
                double xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
            }
        }
    }
}
