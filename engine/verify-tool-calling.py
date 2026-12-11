#!/usr/bin/env python3
"""Verify 100% engine-level GBNF tool-calling accuracy against llama-server --jinja."""
import json
import sys
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18088/v1/chat/completions"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "set_light",
            "description": "Turn a room light on or off.",
            "parameters": {
                "type": "object",
                "properties": {
                    "room": {"type": "string", "enum": ["bedroom", "kitchen", "living_room", "office"]},
                    "action": {"type": "string", "enum": ["on", "off"]},
                },
                "required": ["room", "action"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_alarm",
            "description": "Set an alarm for a specific 24-hour time.",
            "parameters": {
                "type": "object",
                "properties": {
                    "hour": {"type": "integer", "minimum": 0, "maximum": 23},
                    "minute": {"type": "integer", "minimum": 0, "maximum": 59},
                    "label": {"type": "string"},
                },
                "required": ["hour", "minute"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                },
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    },
]


def post(payload):
    t0 = time.perf_counter()
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read())
    ms = (time.perf_counter() - t0) * 1000
    return ms, body["choices"][0]["message"], body.get("timings", {})


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def main():
    passed = 0
    total = 5

    ms, msg, tm = post({
        "messages": [{"role": "user", "content": "Turn off the bedroom light."}],
        "tools": TOOLS, "tool_choice": "auto", "temperature": 0.0, "max_tokens": 96,
    })
    tc = msg["tool_calls"][0]["function"]
    args = json.loads(tc["arguments"])
    check(tc["name"] == "set_light" and args == {"room": "bedroom", "action": "off"}, f"T1 failed: {tc}")
    print(f"PASS [1/{total}] auto->set_light ({ms:.0f} ms, {tm.get('predicted_per_second', 0):.1f} t/s)")
    passed += 1

    ms, msg, tm = post({
        "messages": [{"role": "user", "content": "Set an alarm for 7:30 AM labeled gym."}],
        "tools": TOOLS, "tool_choice": "auto", "temperature": 0.0, "max_tokens": 96,
    })
    tc = msg["tool_calls"][0]["function"]
    args = json.loads(tc["arguments"])
    check(tc["name"] == "set_alarm" and args["hour"] == 7 and args["minute"] == 30, f"T2 failed: {tc}")
    print(f"PASS [2/{total}] auto->set_alarm ({ms:.0f} ms, {tm.get('predicted_per_second', 0):.1f} t/s)")
    passed += 1

    ms, msg, tm = post({
        "messages": [{"role": "user", "content": "Hi, how are you today?"}],
        "tools": TOOLS, "tool_choice": "auto", "temperature": 0.0, "max_tokens": 64,
    })
    check(not msg.get("tool_calls") and len(msg.get("content", "").strip()) > 0, f"T3 failed: {msg}")
    print(f"PASS [3/{total}] auto->chat lazy trigger dormant ({ms:.0f} ms, {tm.get('predicted_per_second', 0):.1f} t/s)")
    passed += 1

    ms, msg, tm = post({
        "messages": [{"role": "user", "content": "What is the weather in Dhaka?"}],
        "tools": TOOLS, "tool_choice": "required", "temperature": 0.0, "max_tokens": 96,
    })
    tc = msg["tool_calls"][0]["function"]
    args = json.loads(tc["arguments"])
    check(tc["name"] == "get_weather" and args["city"].lower() == "dhaka", f"T4 failed: {tc}")
    print(f"PASS [4/{total}] required->get_weather ({ms:.0f} ms, {tm.get('predicted_per_second', 0):.1f} t/s)")
    passed += 1

    ms, msg, tm = post({
        "messages": [
            {"role": "system", "content": "Route the user request. Return spoken_ack and route."},
            {"role": "user", "content": "Turn on the office light please."},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "system1_route",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "route": {"type": "string", "enum": ["chat", "tool", "deep_think"]},
                        "spoken_ack": {"type": "string"},
                        "tool_name": {"type": "string", "enum": ["none", "set_light", "set_alarm", "get_weather"]},
                    },
                    "required": ["route", "spoken_ack", "tool_name"],
                    "additionalProperties": False,
                },
            },
        },
        "temperature": 0.0, "max_tokens": 96,
    })
    obj = json.loads(msg["content"])
    check(obj["route"] == "tool" and obj["tool_name"] == "set_light" and obj["spoken_ack"], f"T5 failed: {obj}")
    print(f"PASS [5/{total}] system1 json_schema ({ms:.0f} ms, {tm.get('predicted_per_second', 0):.1f} t/s)")
    passed += 1

    print(f"\nALL {passed}/{total} ENGINE GBNF TOOL-CALLING TESTS PASSED (100%)")


if __name__ == "__main__":
    main()
