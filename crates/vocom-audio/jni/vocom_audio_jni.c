/*
 * JNI C bridge for the Vocom Android audio host.
 *
 * Implements the measured HeadlessVoice contract (PROVEN_CONTRACT.md):
 *   - AudioRecord 44100 Hz, CHANNEL_IN_MONO, PCM_16BIT; minBuf 3584, use 7056;
 *     20 ms frames (882 samples); capture is NEVER stopped for playback.
 *   - AudioTrack MODE_STREAM; write() only QUEUES PCM - completion is
 *     durMs + 250 ms. Barge-in = pause() + flush() immediately.
 *   - STREAM_MUSIC set to max at init (AudioManager.getStreamMaxVolume).
 *   - Optional platform AEC: AcousticEchoCanceler + NoiseSuppressor on the
 *     capture audio session, each guarded by isAvailable().
 *
 * Every entry point attaches the calling thread to the JVM (Rust calls may
 * arrive on the pipeline actor thread, not the Java thread that created us).
 */

#include "vocom_audio_jni.h"

#include <android/log.h>
#include <jni.h>
#include <stdlib.h>
#include <string.h>

#define LOG_TAG "vocom-audio"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

/* android.media.AudioFormat / AudioManager / AudioTrack constants */
#define AUDIO_SOURCE_MIC 1
#define CHANNEL_IN_MONO 16
#define CHANNEL_OUT_MONO 4
#define ENCODING_PCM_16BIT 2
#define STREAM_MUSIC 3
#define MODE_STREAM 1
#define FLAG_NONE 0

struct vocom_audio_handle {
    JavaVM *vm;
    jobject context;       /* global ref */
    jobject record;        /* global ref, AudioRecord */
    jobject track;         /* global ref, AudioTrack */
    jobject aec;           /* global ref, AcousticEchoCanceler (optional) */
    jobject ns;            /* global ref, NoiseSuppressor (optional) */
    jshortArray read_buf;  /* global ref */
    jshortArray write_buf; /* global ref */
    int32_t rate;
    int32_t frame_samples;
    int32_t read_buf_frames;
    int32_t write_buf_frames;
    int64_t written_samples;
    int started;
    int track_playing;
};

typedef struct {
    jclass record_cls;
    jclass track_cls;
    jclass manager_cls;
    jclass context_cls;
    jclass aec_cls;
    jclass ns_cls;
    jmethodID record_ctor;
    jmethodID record_get_min;
    jmethodID record_start;
    jmethodID record_read;
    jmethodID record_stop;
    jmethodID record_release;
    jmethodID record_session;
    jmethodID track_ctor;
    jmethodID track_get_min;
    jmethodID track_write;
    jmethodID track_play;
    jmethodID track_pause;
    jmethodID track_flush;
    jmethodID track_stop;
    jmethodID track_release;
    jmethodID manager_max_vol;
    jmethodID manager_set_vol;
    jmethodID get_service;
    jmethodID aec_create;
    jmethodID aec_available;
    jmethodID ns_create;
    jmethodID ns_available;
    int ready;
} jni_cache;

static jni_cache g_cache;

static void clear_ex(JNIEnv *env, const char *where) {
    if ((*env)->ExceptionCheck(env)) {
        LOGE("JNI exception in %s", where);
        (*env)->ExceptionClear(env);
    }
}

static JNIEnv *attach(JavaVM *vm, int *attached) {
    JNIEnv *env = NULL;
    *attached = 0;
    if ((*vm)->GetEnv(vm, (void **)&env, JNI_VERSION_1_6) == JNI_OK) {
        return env;
    }
    if ((*vm)->AttachCurrentThread(vm, (void **)&env, NULL) == JNI_OK) {
        *attached = 1;
        return env;
    }
    LOGE("AttachCurrentThread failed");
    return NULL;
}

static void detach(JavaVM *vm, int attached) {
    if (attached) {
        (*vm)->DetachCurrentThread(vm);
    }
}

static jclass global_class(JNIEnv *env, const char *name) {
    jclass local = (*env)->FindClass(env, name);
    if (local == NULL) {
        clear_ex(env, "FindClass");
        LOGE("class not found: %s", name);
        return NULL;
    }
    jclass global = (jclass)(*env)->NewGlobalRef(env, local);
    (*env)->DeleteLocalRef(env, local);
    return global;
}

static int init_cache(JNIEnv *env) {
    if (g_cache.ready) {
        return 0;
    }
    jni_cache c;
    memset(&c, 0, sizeof(c));

    c.record_cls = global_class(env, "android/media/AudioRecord");
    c.track_cls = global_class(env, "android/media/AudioTrack");
    c.manager_cls = global_class(env, "android/media/AudioManager");
    c.aec_cls = global_class(env, "android/media/audiofx/AcousticEchoCanceler");
    c.ns_cls = global_class(env, "android/media/audiofx/NoiseSuppressor");
    if (!c.record_cls || !c.track_cls || !c.manager_cls || !c.aec_cls || !c.ns_cls) {
        goto fail;
    }

    c.record_ctor = (*env)->GetMethodID(env, c.record_cls, "<init>", "(IIIII)V");
    c.record_get_min = (*env)->GetStaticMethodID(env, c.record_cls, "getMinBufferSize", "(III)I");
    c.record_start = (*env)->GetMethodID(env, c.record_cls, "startRecording", "()V");
    c.record_read = (*env)->GetMethodID(env, c.record_cls, "read", "([SII)I");
    c.record_stop = (*env)->GetMethodID(env, c.record_cls, "stop", "()V");
    c.record_release = (*env)->GetMethodID(env, c.record_cls, "release", "()V");
    c.record_session = (*env)->GetMethodID(env, c.record_cls, "getAudioSessionId", "()I");

    c.track_ctor = (*env)->GetMethodID(env, c.track_cls, "<init>", "(IIIIII)V");
    c.track_get_min = (*env)->GetStaticMethodID(env, c.track_cls, "getMinBufferSize", "(III)I");
    c.track_write = (*env)->GetMethodID(env, c.track_cls, "write", "([SII)I");
    c.track_play = (*env)->GetMethodID(env, c.track_cls, "play", "()V");
    c.track_pause = (*env)->GetMethodID(env, c.track_cls, "pause", "()V");
    c.track_flush = (*env)->GetMethodID(env, c.track_cls, "flush", "()V");
    c.track_stop = (*env)->GetMethodID(env, c.track_cls, "stop", "()V");
    c.track_release = (*env)->GetMethodID(env, c.track_cls, "release", "()V");

    /* Context.getSystemService lives on android/content/Context. */
    c.context_cls = global_class(env, "android/content/Context");
    if (c.context_cls != NULL) {
        c.get_service = (*env)->GetMethodID(
            env, c.context_cls, "getSystemService", "(Ljava/lang/String;)Ljava/lang/Object;");
    }
    c.manager_max_vol = (*env)->GetMethodID(env, c.manager_cls, "getStreamMaxVolume", "(I)I");
    c.manager_set_vol = (*env)->GetMethodID(env, c.manager_cls, "setStreamVolume", "(III)V");

    c.aec_create = (*env)->GetStaticMethodID(
        env, c.aec_cls, "create", "(I)Landroid/media/audiofx/AcousticEchoCanceler;");
    c.aec_available = (*env)->GetStaticMethodID(env, c.aec_cls, "isAvailable", "()Z");
    c.ns_create = (*env)->GetStaticMethodID(
        env, c.ns_cls, "create", "(I)Landroid/media/audiofx/NoiseSuppressor;");
    c.ns_available = (*env)->GetStaticMethodID(env, c.ns_cls, "isAvailable", "()Z");

    if (!c.context_cls ||
        !c.record_ctor || !c.record_get_min || !c.record_start || !c.record_read ||
        !c.record_stop || !c.record_release || !c.record_session ||
        !c.track_ctor || !c.track_get_min || !c.track_write || !c.track_play ||
        !c.track_pause || !c.track_flush || !c.track_stop || !c.track_release ||
        !c.get_service || !c.manager_max_vol || !c.manager_set_vol ||
        !c.aec_create || !c.aec_available || !c.ns_create || !c.ns_available) {
        LOGE("missing AudioRecord/AudioTrack JNI method");
        goto fail;
    }
    clear_ex(env, "init_cache");
    g_cache = c;
    g_cache.ready = 1;
    return 0;

fail:
    clear_ex(env, "init_cache");
    if (c.record_cls) (*env)->DeleteGlobalRef(env, c.record_cls);
    if (c.track_cls) (*env)->DeleteGlobalRef(env, c.track_cls);
    if (c.manager_cls) (*env)->DeleteGlobalRef(env, c.manager_cls);
    if (c.context_cls) (*env)->DeleteGlobalRef(env, c.context_cls);
    if (c.aec_cls) (*env)->DeleteGlobalRef(env, c.aec_cls);
    if (c.ns_cls) (*env)->DeleteGlobalRef(env, c.ns_cls);
    return -1;
}

/* STREAM_MUSIC to max at init. Best-effort when no Context is supplied. */
static void set_music_volume_max(JNIEnv *env, jobject context) {
    if (context == NULL) {
        return;
    }
    jstring name = (*env)->NewStringUTF(env, "audio");
    if (name == NULL) {
        clear_ex(env, "NewStringUTF");
        return;
    }
    jobject manager = (*env)->CallObjectMethod(env, context, g_cache.get_service, name);
    (*env)->DeleteLocalRef(env, name);
    if (manager == NULL || (*env)->ExceptionCheck(env)) {
        clear_ex(env, "getSystemService(audio)");
        return;
    }
    jint max = (*env)->CallIntMethod(env, manager, g_cache.manager_max_vol, STREAM_MUSIC);
    if (!(*env)->ExceptionCheck(env)) {
        (*env)->CallVoidMethod(env, manager, g_cache.manager_set_vol, STREAM_MUSIC, max, FLAG_NONE);
    }
    clear_ex(env, "setStreamVolume");
    (*env)->DeleteLocalRef(env, manager);
}

static void attach_effect(JNIEnv *env, jclass cls, jmethodID available, jmethodID create,
                          int32_t session, jobject *slot, const char *name) {
    if (!(*env)->CallStaticBooleanMethod(env, cls, available)) {
        clear_ex(env, name);
        return; /* not available on this device; P1 gate tolerates this */
    }
    jobject effect = (*env)->CallStaticObjectMethod(env, cls, create, session);
    if (effect == NULL || (*env)->ExceptionCheck(env)) {
        clear_ex(env, name);
        LOGE("%s.create failed", name);
        return;
    }
    *slot = (*env)->NewGlobalRef(env, effect);
    (*env)->DeleteLocalRef(env, effect);
}

int vocom_audio_init(JavaVM *vm, jobject context, int32_t sample_rate, int32_t frame_ms,
                     int32_t platform_aec, vocom_audio_handle **out) {
    *out = NULL;
    if (vm == NULL || sample_rate <= 0 || frame_ms <= 0) {
        return -1;
    }
    int attached = 0;
    JNIEnv *env = attach(vm, &attached);
    if (env == NULL) {
        return -1;
    }
    if (init_cache(env) != 0) {
        detach(vm, attached);
        return -1;
    }

    vocom_audio_handle *h = (vocom_audio_handle *)calloc(1, sizeof(*h));
    if (h == NULL) {
        detach(vm, attached);
        return -1;
    }
    h->vm = vm;
    h->rate = sample_rate;
    h->frame_samples = (int32_t)((int64_t)sample_rate * frame_ms / 1000);
    if (context != NULL) {
        h->context = (*env)->NewGlobalRef(env, context);
    }

    set_music_volume_max(env, context);

    /* AudioRecord: minBuf 3584, use 7056 (proven), never smaller than 2*min. */
    jint rec_min = (*env)->CallStaticIntMethod(
        env, g_cache.record_cls, g_cache.record_get_min,
        sample_rate, CHANNEL_IN_MONO, ENCODING_PCM_16BIT);
    if ((*env)->ExceptionCheck(env)) {
        clear_ex(env, "AudioRecord.getMinBufferSize");
        rec_min = 3584;
    }
    jint rec_bytes = 7056;
    if (rec_min > 0 && rec_min * 2 > rec_bytes) {
        rec_bytes = rec_min * 2;
    }
    h->read_buf_frames = rec_bytes / 2;

    jobject rec = (*env)->NewObject(
        env, g_cache.record_cls, g_cache.record_ctor, AUDIO_SOURCE_MIC, sample_rate,
        CHANNEL_IN_MONO, ENCODING_PCM_16BIT, rec_bytes);
    if (rec == NULL || (*env)->ExceptionCheck(env)) {
        clear_ex(env, "new AudioRecord");
        goto fail;
    }
    h->record = (*env)->NewGlobalRef(env, rec);
    (*env)->DeleteLocalRef(env, rec);
    jshortArray rb = (*env)->NewShortArray(env, h->read_buf_frames);
    if (rb == NULL || (*env)->ExceptionCheck(env)) {
        clear_ex(env, "NewShortArray(read)");
        goto fail;
    }
    h->read_buf = (jshortArray)(*env)->NewGlobalRef(env, rb);
    (*env)->DeleteLocalRef(env, rb);

    /* AudioTrack: MODE_STREAM, stream type STREAM_MUSIC. */
    jint trk_min = (*env)->CallStaticIntMethod(
        env, g_cache.track_cls, g_cache.track_get_min,
        sample_rate, CHANNEL_OUT_MONO, ENCODING_PCM_16BIT);
    if ((*env)->ExceptionCheck(env) || trk_min <= 0) {
        clear_ex(env, "AudioTrack.getMinBufferSize");
        trk_min = sample_rate / 5; /* ~200 ms */
    }
    jobject track = (*env)->NewObject(
        env, g_cache.track_cls, g_cache.track_ctor, STREAM_MUSIC, sample_rate,
        CHANNEL_OUT_MONO, ENCODING_PCM_16BIT, trk_min, MODE_STREAM);
    if (track == NULL || (*env)->ExceptionCheck(env)) {
        clear_ex(env, "new AudioTrack");
        goto fail;
    }
    h->track = (*env)->NewGlobalRef(env, track);
    (*env)->DeleteLocalRef(env, track);
    h->write_buf_frames = trk_min / 2;
    jshortArray wb = (*env)->NewShortArray(env, h->write_buf_frames);
    if (wb == NULL || (*env)->ExceptionCheck(env)) {
        clear_ex(env, "NewShortArray(write)");
        goto fail;
    }
    h->write_buf = (jshortArray)(*env)->NewGlobalRef(env, wb);
    (*env)->DeleteLocalRef(env, wb);

    /* Optional platform HW AEC + NS on the capture audio session. */
    if (platform_aec) {
        jint session = (*env)->CallIntMethod(env, h->record, g_cache.record_session);
        if (!(*env)->ExceptionCheck(env) && session >= 0) {
            attach_effect(env, g_cache.aec_cls, g_cache.aec_available, g_cache.aec_create,
                          session, &h->aec, "AcousticEchoCanceler");
            attach_effect(env, g_cache.ns_cls, g_cache.ns_available, g_cache.ns_create,
                          session, &h->ns, "NoiseSuppressor");
        }
        clear_ex(env, "getAudioSessionId");
    }

    *out = h;
    detach(vm, attached);
    return 0;

fail:
    if (h->ns) (*env)->DeleteGlobalRef(env, h->ns);
    if (h->aec) (*env)->DeleteGlobalRef(env, h->aec);
    if (h->write_buf) (*env)->DeleteGlobalRef(env, h->write_buf);
    if (h->read_buf) (*env)->DeleteGlobalRef(env, h->read_buf);
    if (h->track) (*env)->DeleteGlobalRef(env, h->track);
    if (h->record) (*env)->DeleteGlobalRef(env, h->record);
    if (h->context) (*env)->DeleteGlobalRef(env, h->context);
    free(h);
    detach(vm, attached);
    return -1;
}

int vocom_audio_start(vocom_audio_handle *h) {
    if (h == NULL) return -1;
    int attached = 0;
    JNIEnv *env = attach(h->vm, &attached);
    if (env == NULL) return -1;
    /* Only capture is started here. Playback starts lazily on first write. */
    (*env)->CallVoidMethod(env, h->record, g_cache.record_start);
    int failed = (*env)->ExceptionCheck(env);
    clear_ex(env, "AudioRecord.startRecording");
    if (!failed) {
        h->started = 1;
    }
    detach(h->vm, attached);
    return failed ? -1 : 0;
}

int vocom_audio_read_frame(vocom_audio_handle *h, int16_t *out, int32_t count) {
    if (h == NULL || out == NULL || count <= 0 || !h->started) return -1;
    int attached = 0;
    JNIEnv *env = attach(h->vm, &attached);
    if (env == NULL) return -1;

    int total = 0;
    int empty_reads = 0;
    while (total < count) {
        int want = count - total;
        if (want > h->read_buf_frames) {
            want = h->read_buf_frames;
        }
        jint n = (*env)->CallIntMethod(env, h->record, g_cache.record_read, h->read_buf, 0, want);
        if ((*env)->ExceptionCheck(env)) {
            clear_ex(env, "AudioRecord.read");
            total = -1;
            break;
        }
        if (n < 0) { /* ERROR_INVALID_OPERATION / ERROR_BAD_VALUE */
            LOGE("AudioRecord.read returned %d", (int)n);
            total = -1;
            break;
        }
        if (n == 0) {
            if (++empty_reads > 8) { /* ~160 ms at 20 ms/frame */
                break;
            }
            continue;
        }
        empty_reads = 0;
        (*env)->GetShortArrayRegion(env, h->read_buf, 0, n, out + total);
        total += (int)n;
    }
    detach(h->vm, attached);
    return total;
}

int vocom_audio_write(vocom_audio_handle *h, const int16_t *pcm, int32_t samples) {
    if (h == NULL || pcm == NULL || samples < 0) return -1;
    if (samples == 0) return 0;
    int attached = 0;
    JNIEnv *env = attach(h->vm, &attached);
    if (env == NULL) return -1;

    if (!h->track_playing) {
        (*env)->CallVoidMethod(env, h->track, g_cache.track_play);
        clear_ex(env, "AudioTrack.play");
        h->track_playing = 1;
    }

    int total = 0;
    while (total < samples) {
        int chunk = samples - total;
        if (chunk > h->write_buf_frames) {
            chunk = h->write_buf_frames;
        }
        (*env)->SetShortArrayRegion(env, h->write_buf, 0, chunk, pcm + total);
        if ((*env)->ExceptionCheck(env)) {
            clear_ex(env, "SetShortArrayRegion");
            total = -1;
            break;
        }
        jint n = (*env)->CallIntMethod(env, h->track, g_cache.track_write, h->write_buf, 0, chunk);
        if ((*env)->ExceptionCheck(env)) {
            clear_ex(env, "AudioTrack.write");
            total = -1;
            break;
        }
        if (n <= 0) { /* ERROR_WOULD_BLOCK or full queue: queue is finite */
            if (n < 0) {
                LOGE("AudioTrack.write returned %d", (int)n);
                total = -1;
            }
            break;
        }
        total += (int)n;
    }
    if (total > 0) {
        h->written_samples += total;
    }
    detach(h->vm, attached);
    return total;
}

int vocom_audio_play(vocom_audio_handle *h) {
    if (h == NULL) return -1;
    int attached = 0;
    JNIEnv *env = attach(h->vm, &attached);
    if (env == NULL) return -1;
    (*env)->CallVoidMethod(env, h->track, g_cache.track_play);
    int failed = (*env)->ExceptionCheck(env);
    clear_ex(env, "AudioTrack.play");
    if (!failed) h->track_playing = 1;
    detach(h->vm, attached);
    return failed ? -1 : 0;
}

int vocom_audio_pause(vocom_audio_handle *h) {
    if (h == NULL) return -1;
    int attached = 0;
    JNIEnv *env = attach(h->vm, &attached);
    if (env == NULL) return -1;
    (*env)->CallVoidMethod(env, h->track, g_cache.track_pause);
    int failed = (*env)->ExceptionCheck(env);
    clear_ex(env, "AudioTrack.pause");
    if (!failed) h->track_playing = 0;
    detach(h->vm, attached);
    return failed ? -1 : 0;
}

int vocom_audio_flush(vocom_audio_handle *h) {
    if (h == NULL) return -1;
    int attached = 0;
    JNIEnv *env = attach(h->vm, &attached);
    if (env == NULL) return -1;
    /* Mechanical barge-in stop: pause then flush, in one bridge call. */
    (*env)->CallVoidMethod(env, h->track, g_cache.track_pause);
    clear_ex(env, "AudioTrack.pause(flush)");
    (*env)->CallVoidMethod(env, h->track, g_cache.track_flush);
    int failed = (*env)->ExceptionCheck(env);
    clear_ex(env, "AudioTrack.flush");
    h->track_playing = 0;
    /* written_samples intentionally preserved: played-text truncation clock. */
    detach(h->vm, attached);
    return failed ? -1 : 0;
}

int64_t vocom_audio_position_ms(vocom_audio_handle *h) {
    if (h == NULL || h->rate <= 0) return 0;
    return (h->written_samples * 1000) / h->rate;
}

int vocom_audio_stop(vocom_audio_handle *h) {
    if (h == NULL) return -1;
    int attached = 0;
    JNIEnv *env = attach(h->vm, &attached);
    if (env == NULL) return -1;
    /* Capture is stopped only on explicit host stop, never during playback. */
    (*env)->CallVoidMethod(env, h->record, g_cache.record_stop);
    clear_ex(env, "AudioRecord.stop");
    (*env)->CallVoidMethod(env, h->track, g_cache.track_stop);
    int failed = (*env)->ExceptionCheck(env);
    clear_ex(env, "AudioTrack.stop");
    h->started = 0;
    h->track_playing = 0;
    detach(h->vm, attached);
    return failed ? -1 : 0;
}

void vocom_audio_destroy(vocom_audio_handle *h) {
    if (h == NULL) return;
    int attached = 0;
    JNIEnv *env = attach(h->vm, &attached);
    if (env != NULL) {
        if (h->ns) (*env)->DeleteGlobalRef(env, h->ns);
        if (h->aec) (*env)->DeleteGlobalRef(env, h->aec);
        if (h->write_buf) (*env)->DeleteGlobalRef(env, h->write_buf);
        if (h->read_buf) (*env)->DeleteGlobalRef(env, h->read_buf);
        if (h->track) {
            (*env)->CallVoidMethod(env, h->track, g_cache.track_release);
            clear_ex(env, "AudioTrack.release");
            (*env)->DeleteGlobalRef(env, h->track);
        }
        if (h->record) {
            (*env)->CallVoidMethod(env, h->record, g_cache.record_release);
            clear_ex(env, "AudioRecord.release");
            (*env)->DeleteGlobalRef(env, h->record);
        }
        if (h->context) (*env)->DeleteGlobalRef(env, h->context);
        detach(h->vm, attached);
    }
    free(h);
}
