import android.media.AudioAttributes;
import android.media.AudioFormat;
import android.media.AudioTrack;
import android.os.SystemClock;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Paths;

public final class ParadeePlayback {
    public static void main(String[] args) {
        try {
            play(args[0]);
            System.exit(0);
        } catch (Exception error) {
            error.printStackTrace(System.err);
            System.exit(1);
        }
    }

    private static void play(String path) throws Exception {
        byte[] wav = Files.readAllBytes(Paths.get(path));
        ByteBuffer header = ByteBuffer.wrap(wav).order(ByteOrder.LITTLE_ENDIAN);
        if (wav.length < 46 || header.getInt(0) != 0x46464952 || header.getInt(8) != 0x45564157
                || header.getInt(36) != 0x61746164 || header.getShort(20) != 1 || header.getShort(22) != 1
                || header.getShort(34) != 16 || header.getInt(40) != wav.length - 44 || (wav.length & 1) != 0) {
            throw new IllegalArgumentException("Expected Paradee mono PCM WAV");
        }
        int sampleRate = header.getInt(24);
        int bytes = wav.length - 44;
        AudioTrack track = new AudioTrack.Builder()
                .setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
                .setAudioFormat(new AudioFormat.Builder().setSampleRate(sampleRate)
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
                .setBufferSizeInBytes(bytes).setTransferMode(AudioTrack.MODE_STATIC).build();
        try {
            if (track.write(wav, 44, bytes) != bytes) throw new IllegalStateException("Incomplete AudioTrack write");
            track.play();
            int frames = bytes / 2;
            long deadline = SystemClock.elapsedRealtime() + frames * 1000L / sampleRate + 3000;
            while (track.getPlaybackHeadPosition() < frames) {
                if (SystemClock.elapsedRealtime() > deadline) throw new IllegalStateException("AudioTrack stalled");
                SystemClock.sleep(20);
            }
        } finally {
            track.release();
        }
    }
}
