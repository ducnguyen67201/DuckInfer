# Streaming benchmark driver

`duckinfer-bench` replays a JSON workload one request at a time against a local DuckInfer or vLLM server. It reads DuckInfer WebSocket `/generate` or vLLM Server-Sent Events from `/v1/completions`. [Benchmark issue](https://github.com/ducnguyen67201/DuckInfer/issues/36)

Build the driver and save the following example as `workload.json`.

```sh
cmake --build build --target duckinfer_bench
```

```json
{
  "model": "Qwen/Qwen2.5-0.5B-Instruct",
  "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
  "max_output_tokens": 128,
  "warmup_requests": 1,
  "timeout_ms": 30000,
  "prompts": ["One, two, three, four,", "Explain how rainbows form."]
}
```

Start the servers separately and use the same workload file for both.

```sh
./build/duckinfer-bench duckinfer 8080 workload.json > duckinfer-results.json
./build/duckinfer-bench vllm 8000 workload.json > vllm-results.json
```

The report includes p50 and p95 first visible text, time to completion, and gaps between visible text chunks. Client timing begins before opening the connection for each request. Warmup requests are excluded. Each measured failure appears in the report and causes a nonzero exit status.

The vLLM adapter sends the output cap and requests server-reported token counts. The DuckInfer WebSocket currently supports fixed-reply transport checks. Its report uses nulls for token counts and the requested output cap. Real-token comparisons depend on [model execution](https://github.com/ducnguyen67201/DuckInfer/issues/14) and [streaming](https://github.com/ducnguyen67201/DuckInfer/issues/15). Verify the servers' checkpoint revisions and runtime settings before comparing results. [Benchmark design](/docs/architecture/README.md)

The driver was smoke-tested on Apple Silicon with DuckInfer's fixed WebSocket reply and vLLM-Metal 0.34.0 streaming from the pinned BF16 checkpoint.
