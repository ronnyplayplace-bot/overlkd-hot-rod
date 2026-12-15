# server module

The HTTP server: request parsing for both the Anthropic and the OpenAI shapes,
SSE streaming, tool schemas and tool memory, trace events, and the on-disk KV
cache. It owns the wire format; model work is handed to the core module.

The manifest is `p36_server.c` (at the repository root). The fragments
are included in order into one translation unit; **do not reorder them**, the
order is the program declaration order and several fragments use declarations
made in earlier ones.

| fragment | lines | begins with |
|---|---:|---|
| `server_00_stop_signal_handler.inc` | 1205 | `stop_signal_handler` |
| `server_01_request_free.inc` | 1097 | `request_free` |
| `server_02_parse_anthropic_image_source.inc` | 988 | `parse_anthropic_image_source` |
| `server_03_render_qwen_chat_prompt_text.inc` | 749 | `render_qwen_chat_prompt_text` |
| `server_04_parse_chat_request.inc` | 636 | `parse_chat_request` |
| `server_05_parse_anthropic_request.inc` | 504 | `parse_anthropic_request` |
| `server_06_json_escape.inc` | 612 | `json_escape` |
| `server_07_context_length_error_param.inc` | 531 | `context_length_error_param` |
| `server_08_qwen_tool_decode_tracker_upd.inc` | 564 | `qwen_tool_decode_tracker_update` |
| `server_09_final_response.inc` | 498 | `final_response` |
| `server_10_anthropic_sse_stream_update.inc` | 611 | `anthropic_sse_stream_update` |
| `server_11_tool_memory_link_head.inc` | 539 | `tool_memory_link_head` |
| `server_12_kv_cache_text_sha.inc` | 598 | `kv_cache_text_sha` |
| `server_13_kv_cache_open.inc` | 1046 | `kv_cache_sweep_orphans` |
| `server_14_telemetry.inc` | 574 | `telemetry_create` |
| `server_15_trace_event.inc` | 1098 | `trace_event` |
| `server_16_generate_job.inc` | 1206 | `server_default_thinking_budget` |
| `server_17_read_http_request.inc` | 1273 | `recv_with_deadline` |
| `server_18_parse_options.inc` | 5538 | `parse_options` |

Total: 19 fragments, 19867 lines.
