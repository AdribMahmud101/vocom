package com.vocom.client

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.os.Bundle
import android.text.InputType
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import io.livekit.android.LiveKit
import io.livekit.android.room.Room
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

class VoiceActivity : Activity() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var room: Room? = null
    private var connection: Job? = null
    private lateinit var url: EditText
    private lateinit var token: EditText
    private lateinit var status: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val inset = (24 * resources.displayMetrics.density).toInt()
            setPadding(inset, inset * 2, inset, inset)
        }
        url = EditText(this).apply {
            hint = "LiveKit URL"
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI
        }
        token = EditText(this).apply {
            hint = "Participant token"
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
            isSaveEnabled = false
        }
        status = TextView(this).apply { text = "Disconnected" }
        layout.addView(url)
        layout.addView(token)
        layout.addView(Button(this).apply {
            text = "Connect"
            setOnClickListener {
                if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                    connect()
                } else {
                    requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), 1)
                }
            }
        })
        layout.addView(Button(this).apply {
            text = "Disconnect"
            setOnClickListener { disconnect() }
        })
        layout.addView(status)
        setContentView(layout)
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<String>, results: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, results)
        if (requestCode == 1) {
            if (results.firstOrNull() == PackageManager.PERMISSION_GRANTED) connect()
            else status.text = "Microphone permission required"
        }
    }

    private fun connect() {
        if (room != null) return
        val endpoint = url.text.toString().trim()
        val credential = token.text.toString().trim()
        if (!endpoint.startsWith("wss://") || credential.isEmpty()) {
            status.text = "Enter a wss:// URL and participant token"
            return
        }
        status.text = "Connecting…"
        connection = scope.launch {
            val active = LiveKit.create(applicationContext)
            room = active
            try {
                active.connect(endpoint, credential)
                check(active.localParticipant.setMicrophoneEnabled(true))
                status.text = "Connected · microphone on"
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (_: Exception) {
                if (room === active) {
                    room = null
                    active.release()
                    status.text = "Connection or microphone failed"
                }
            }
        }
    }

    private fun disconnect() {
        connection?.cancel()
        connection = null
        room?.let {
            it.disconnect()
            it.release()
        }
        room = null
        status.text = "Disconnected"
    }

    override fun onStop() {
        disconnect()
        super.onStop()
    }

    override fun onDestroy() {
        scope.cancel()
        super.onDestroy()
    }
}
