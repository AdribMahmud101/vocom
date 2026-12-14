#ifndef VOCOM_AUDIO_JNI_H
#define VOCOM_AUDIO_JNI_H

#include <jni.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vocom_audio_handle vocom_audio_handle;

/*
 * Initialize AudioRecord/AudioTrack and (optionally) platform HW AEC.
 * `vm` is the process JavaVM*, `context` an optional jobject used for
 * AudioManager STREAM_MUSIC initialization (NULL is allowed in headless
 * app_process services). Returns 0 and fills *out on success.
 */
int vocom_audio_init(JavaVM *vm, jobject context, int32_t sample_rate,
                     int32_t frame_ms, int32_t platform_aec,
                     vocom_audio_handle **out);

int vocom_audio_start(vocom_audio_handle *h);

/* Blocking read of exactly `count` i16 samples; returns samples read or <0. */
int vocom_audio_read_frame(vocom_audio_handle *h, int16_t *out, int32_t count);

/* Queue `samples` i16 samples (write only queues); returns count or <0. */
int vocom_audio_write(vocom_audio_handle *h, const int16_t *pcm, int32_t samples);

int vocom_audio_play(vocom_audio_handle *h);
int vocom_audio_pause(vocom_audio_handle *h);
/* Mechanical barge-in stop: AudioTrack.pause() + flush() immediately. */
int vocom_audio_flush(vocom_audio_handle *h);
/* Playback clock (ms), estimated from samples accepted by write(). */
int64_t vocom_audio_position_ms(vocom_audio_handle *h);
int vocom_audio_stop(vocom_audio_handle *h);
void vocom_audio_destroy(vocom_audio_handle *h);

#ifdef __cplusplus
}
#endif

#endif /* VOCOM_AUDIO_JNI_H */
