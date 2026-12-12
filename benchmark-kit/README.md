# HOT ROD benchmark kit

[Follow OVERLKD Studio on Steam](https://store.steampowered.com/publisher/overlkd)

This kit contains the six aggregate rows behind the HOT ROD Development Preview’s short-code decode comparison. Copy the CSV and run the tool with Python 3.10+.

```sh
python summarize.py runs.csv
```

Expected adaptive figures: 102.53 and 102.47 tokens/s, with an 8.60% pooled gain versus fixed width 3. Each row gives the experimental arm, measurement order, output tokens, verification steps, width-four steps, full-logit rows checked in the validation pass, and measured decode tokens/s. The tool sums inferred decode times (output tokens divided by reported rate) within each arm and divides the total output tokens by total inferred decode time. It uses the two published rates per arm and rejects incomplete or structurally inconsistent groups. Precision is bounded by the source rates rounded to five decimal places.

## Measurement protocol

Physical AMD BC-250, CachyOS, Vulkan, Qwen4-35B-A3B GSQ-RCO Q2_K_XL–derived setup, Q8 keys and Q4 values, 128-token prefill batch, greedy temperature zero, EOS excluded, lookup disabled. An open HTML/JavaScript prefix occupied 1,024 of 8,192 reserved slots. Two runs per arm were mirrored in the order fixed 3, fixed 4, adaptive, adaptive, fixed 4, fixed 3. Each started with the same restored prefix and generated 128 tokens. The timed interval covers generation after restore. Loading, prefill, restoration and independent logit checks are outside that interval. Separate validation passes replayed the chosen widths and checked the full output and SHA-256 digests of all 128 target logit rows against serial decoding. Each row had 248,320 entries. Minimum reported host-available memory across the trial was 1,563 MiB.

This data and analysis tool support arithmetic verification. They provide no independent rerun of the GPU experiment. Exact engine build, model files and raw experiment inputs are outside this preview. The table covers one short greedy workload. Full-context throughput, end-to-end delay, output quality, sampling and reasoning behavior require their own tests.

## Fork20 context sweep

[fork20-context.csv](fork20-context.csv) holds the three timed rates, median, window count, mean milliseconds per window in the median-rate run and sampled memory floor for each of five C prefixes and one repeated-passage control. [View the chart](fork20-context.svg). This separate LAB experiment used the Fork20 runtime with lookup-only speculation, Q4_0 K/V and 131,072 reserved slots. Each run generated 256 tokens in greedy mode with EOS suppressed, excluding restore time. The median for the 130,432-token C prefix was 68.37 tokens/s across three runs. Its earlier two-run trial reached 77.19 and 77.09 tokens/s at the same 87 windows. Data rows cover different prefix content and lengths. Run the summarizer with `runs.csv` for the separate short adaptive-width benchmark.

## License

The Studio-authored Python files in this kit are licensed under [Apache-2.0](LICENSE). Data and documentation retain separate terms.
