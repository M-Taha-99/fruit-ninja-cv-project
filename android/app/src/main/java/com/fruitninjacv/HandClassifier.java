package com.fruitninjacv;

/** Converts MediaPipe's normalized landmarks into stable game gestures. */
final class HandClassifier {
    private boolean pointing;
    private boolean palm;
    private int pointMisses;
    private int palmMisses;
    private int palmFrames;

    synchronized GameEngine.Hand classify(float[][] landmarks) {
        if (landmarks == null || landmarks.length < 21) {
            reset();
            return null;
        }
        int[] bases = {5, 9, 13, 17};
        float[] reach = new float[4];
        for (int i = 0; i < bases.length; i++) {
            int base = bases[i];
            float length = 0;
            for (int joint = base; joint < base + 3; joint++) {
                length += distance(landmarks[joint], landmarks[joint + 1]);
            }
            reach[i] = length == 0 ? 0 : distance(landmarks[base], landmarks[base + 3]) / length;
        }

        // Lower entry thresholds compensate for partial finger occlusion on phone cameras.
        boolean indexOpen = reach[0] >= (pointing ? .72f : .78f);
        int otherOpen = 0;
        for (int i = 1; i < 4; i++) if (reach[i] >= .86f) otherOpen++;
        boolean pointCandidate = indexOpen && otherOpen <= 1;
        // An open palm needs four clearly extended fingers for several frames.
        // The earlier .76 threshold treated a partly curled pointing hand as a palm.
        boolean palmCandidate = reach[0] >= .86f && reach[1] >= .86f
                && reach[2] >= .86f && reach[3] >= .86f;
        palmFrames = palmCandidate ? palmFrames + 1 : 0;

        if (pointCandidate) { pointing = true; pointMisses = 0; }
        else if (++pointMisses >= 2 || palmFrames >= 3) pointing = false;
        if (palmFrames >= 3) { palm = true; palmMisses = 0; }
        else if (++palmMisses >= 2 || pointCandidate) palm = false;

        return new GameEngine.Hand((1 - landmarks[8][0]) * GameEngine.W,
                landmarks[8][1] * GameEngine.H, palm, pointing && !palm);
    }

    synchronized void reset() { pointing = false; palm = false; pointMisses = 0; palmMisses = 0; palmFrames = 0; }

    private static float distance(float[] a, float[] b) {
        // MediaPipe z is normalized to image width, matching the desktop tracker.
        float dx = (a[0] - b[0]) * GameEngine.W;
        float dy = (a[1] - b[1]) * GameEngine.H;
        float dz = (a[2] - b[2]) * GameEngine.W;
        return (float) Math.sqrt(dx * dx + dy * dy + dz * dz);
    }
}
