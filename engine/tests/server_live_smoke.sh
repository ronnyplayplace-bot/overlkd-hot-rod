#!/bin/sh
set -eu

backend=${1:---vulkan}
case "$backend" in
    --vulkan) ;;
    *)
        echo "usage: $0 [--vulkan] [--ssd-streaming]" >&2
        exit 2
        ;;
esac
streaming=${2:-}
case "$streaming" in
    ""|--ssd-streaming) ;;
    *)
        echo "usage: $0 [--vulkan] [--ssd-streaming]" >&2
        exit 2
        ;;
esac
stream_args=
if [ "$streaming" = "--ssd-streaming" ]; then
    stream_args="--ssd-streaming --ssd-streaming-cache-experts ${P36_TEST_STREAM_CACHE_EXPERTS:-512}"
fi
model=${P36_TEST_MODEL:-gguf/Qwen3.6-35B-A3B-AntirezExperts-IQ2XXS-gateup-Q2K-down-Q8rest.gguf}
model_id=${P36_TEST_MODEL_ID:-qwen3.6-35b-a3b}
vision_args=
if [ -n "${P36_TEST_MMPROJ:-}" ]; then
    vision_args="--vision $P36_TEST_MMPROJ"
fi
wait_secs=${P36_TEST_SERVER_WAIT:-120}
case "$wait_secs" in
    ''|*[!0-9]*|0)
        echo "P36_TEST_SERVER_WAIT must be a positive integer" >&2
        exit 2
        ;;
esac
extra_args=${P36_TEST_SERVER_ARGS:-}
port=${P36_TEST_SERVER_PORT:-$((18000 + $$ % 1000))}
port2=$((port + 1))
base=http://127.0.0.1:$port
base2=http://127.0.0.1:$port2
tmp=$(mktemp -d /tmp/p36-server-live.XXXXXX)
pid=
pid2=

cleanup() {
    for p in "$pid2" "$pid"; do
        if [ -n "$p" ]; then
            kill "$p" 2>/dev/null || true
            wait "$p" 2>/dev/null || true
        fi
    done
    rm -rf "$tmp"
}
trap cleanup EXIT INT TERM

wait_ready() {
    url=$1
    p=$2
    log=$3
    out=$4
    for _ in $(seq 1 "$wait_secs"); do
        if curl -fsS --max-time 1 "$url/v1/models" >"$out"; then
            return 0
        fi
        if ! kill -0 "$p" 2>/dev/null; then
            echo "p36-server exited before becoming ready" >&2
            cat "$log" >&2
            return 1
        fi
        sleep 1
    done
    echo "p36-server did not become ready after ${wait_secs}s; last log:" >&2
    cat "$log" >&2
    return 1
}

# stream_args is either empty or two validated CLI options. The cache value is
# validated again by p36-server.
./p36-server -m "$model" "$backend" $stream_args $vision_args --ctx 4096 --tokens 8 \
    --host 127.0.0.1 --port "$port" --cors --metrics $extra_args >"$tmp/server.log" 2>&1 &
pid=$!
wait_ready "$base" "$pid" "$tmp/server.log" "$tmp/models.json" || {
    echo "p36 server did not become ready" >&2
    exit 1
}

grep -qF "$model_id" "$tmp/models.json"
curl -fsS --max-time 5 -D "$tmp/cors.headers" -o /dev/null \
    -X OPTIONS "$base/v1/responses"
grep -qi '^Access-Control-Allow-Origin: \*' "$tmp/cors.headers"
grep -qi '^Access-Control-Allow-Methods: GET, POST, OPTIONS' "$tmp/cors.headers"
grep -qi '^Access-Control-Allow-Headers: \*' "$tmp/cors.headers"

curl -fsS --max-time 5 -D "$tmp/metrics.headers" -o "$tmp/metrics.txt" "$base/metrics"
grep -qi '^Content-Type: text/plain; version=0.0.4' "$tmp/metrics.headers"
grep -qi '^Process-Start-Time-Unix: [0-9]' "$tmp/metrics.headers"
for metric in \
    prompt_tokens_total prompt_tokens_cached_total prompt_seconds_total \
    tokens_predicted_total tokens_predicted_seconds_total n_decode_total \
    n_tokens_max spec_decode_num_draft_tokens_total \
    spec_decode_num_accepted_tokens_total spec_decode_num_drafts_total \
    prompt_tokens_seconds predicted_tokens_seconds requests_processing \
    requests_deferred n_busy_slots_per_decode
do
    grep -q "llamacpp:$metric" "$tmp/metrics.txt"
done

curl -fsS --max-time 5 "$base/slots" >"$tmp/slots.json"
curl -fsS --max-time 5 "$base/props" >"$tmp/props.json"
python3 - "$tmp/slots.json" "$tmp/props.json" <<'PY'
import json
import sys
slots = json.load(open(sys.argv[1], encoding="utf-8"))
props = json.load(open(sys.argv[2], encoding="utf-8"))
assert isinstance(slots, list), type(slots)
assert props["total_slots"] == len(slots), (props["total_slots"], len(slots))
for slot in slots:
    assert "id" in slot and "n_ctx" in slot and "is_processing" in slot
    assert "prompt" not in slot and "generated" not in slot
PY
curl -fsS --max-time 5 "$base/slots?fail_on_no_slot=1" >/dev/null

curl -fsS --max-time 120 "$base/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$model_id\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply OK.\"}],\"max_tokens\":1,\"think\":false,\"stream\":false}" \
    >"$tmp/chat.json"
grep -q '"object":"chat.completion"' "$tmp/chat.json"

curl -fsS --max-time 120 "$base/v1/responses" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$model_id\",\"input\":\"Reply OK.\",\"max_output_tokens\":1,\"think\":false,\"stream\":true}" \
    >"$tmp/responses.sse"
grep -q '^event: response.created' "$tmp/responses.sse"
# A one-token budget can be exhausted before EOS, which ends the stream with
# response.incomplete (reason max_output_tokens) instead of response.completed.
# Which one a model reaches depends on whether it stops on its own within the
# budget, so both terminal events are valid here.
if grep -q '^event: response.completed' "$tmp/responses.sse"; then
    :
elif grep -q '^event: response.incomplete' "$tmp/responses.sse"; then
    grep -q '"reason":"max_output_tokens"' "$tmp/responses.sse"
else
    echo "responses stream ended without a terminal event" >&2
    cat "$tmp/responses.sse" >&2
    exit 1
fi

# Capture a deterministic answer from the metrics-enabled server before
# releasing its model, so the no-metrics comparison does not need two resident
# copies of the model.
deterministic="{\"model\":\"$model_id\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word OK.\"}],\"max_tokens\":8,\"temperature\":0,\"seed\":1234,\"think\":false,\"stream\":false,\"cache_prompt\":false}"
curl -fsS --max-time 120 "$base/v1/chat/completions" \
    -H 'Content-Type: application/json' -d "$deterministic" >"$tmp/chat_metrics.json"

kill "$pid" 2>/dev/null || true
wait "$pid" 2>/dev/null || true
pid=

# A second server without telemetry checks the 501 contract and provides the
# deterministic no-metrics comparison target.
./p36-server -m "$model" "$backend" $stream_args $vision_args --ctx 4096 --tokens 8 \
    --host 127.0.0.1 --port "$port2" --no-slots $extra_args >"$tmp/server2.log" 2>&1 &
pid2=$!
wait_ready "$base2" "$pid2" "$tmp/server2.log" "$tmp/models2.json" || {
    echo "p36 server (disabled telemetry) did not become ready" >&2
    exit 1
}

code=$(curl -sS --max-time 5 -o "$tmp/metrics501.json" -w '%{http_code}' "$base2/metrics")
[ "$code" = 501 ]
grep -q '"type":"not_supported_error"' "$tmp/metrics501.json"
grep -q '"code":501' "$tmp/metrics501.json"
code=$(curl -sS --max-time 5 -o "$tmp/slots501.json" -w '%{http_code}' "$base2/slots")
[ "$code" = 501 ]
grep -q '"type":"not_supported_error"' "$tmp/slots501.json"
grep -q '"code":501' "$tmp/slots501.json"

curl -fsS --max-time 120 "$base2/v1/chat/completions" \
    -H 'Content-Type: application/json' -d "$deterministic" >"$tmp/chat_plain.json"
python3 - "$tmp/chat_metrics.json" "$tmp/chat_plain.json" <<'PY'
import json
import sys
a = json.load(open(sys.argv[1], encoding="utf-8"))
b = json.load(open(sys.argv[2], encoding="utf-8"))
ca = a["choices"][0]
cb = b["choices"][0]
assert ca["message"]["content"] == cb["message"]["content"], (ca, cb)
assert ca["finish_reason"] == cb["finish_reason"], (ca, cb)
for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
    assert a["usage"][key] == b["usage"][key], (key, a["usage"], b["usage"])
PY

echo "live server smoke: ok"
