# HOT ROD TraceCheck

[Follow OVERLKD Studio on Steam](https://store.steampowered.com/publisher/overlkd)

Does your speculative decoder produce the same tokens as a serial run while silently changing the scores for the next token? TraceCheck compares token IDs and the exact binary32 scores after each committed window. Run it locally with Python 3.10+ and its standard library.

```sh
python -B test_tracecheck.py
python -B tracecheck.py serial.bin candidate.bin --vocab 248320 --count 128
```

The example dimensions are illustrative. Bring two instrumented runs with identical model, quantization, tokenizer, prefix, vocabulary order, cache format and deterministic decoding policy. Capture the target model's unmasked scores for the next token after committing the indicated tokens. Collect traces outside timed benchmarks. Do not share trace files. IDs can reveal private text.

## Export contract

Write records consecutively without headers, padding, length trailers or prompt tokens. Integers are unsigned 32-bit little endian. Each score vector consists of exactly `--vocab` finite IEEE 754 binary32 little-endian values.

| File | One record |
| --- | --- |
| Serial | One generated token ID followed by its score vector |
| Candidate | Accepted count from 1 to 256, that many generated token IDs in order, then one score vector after the last accepted token |

For example, the following creates a complete two-token pair with three vocabulary entries. Use an empty working directory.

```python
import struct
with open("serial.bin", "xb") as f:
    f.write(struct.pack("<I3f", 1, 1., 1., 2.))
    f.write(struct.pack("<I3f", 2, 0., 1., 2.))
with open("candidate.bin", "xb") as f:
    f.write(struct.pack("<III3f", 2, 1, 2, 0., 1., 2.))
```

Run `python -B tracecheck.py serial.bin candidate.bin --vocab 3 --count 2`. The result checks two IDs and one three-value row. The terminal prints only counters, a status or a one-based failing position. Exit 0 means the supplied comparison passed. Exit 1 means a difference was detected. Exit 2 means invalid input. A mismatch stops the comparison immediately.

A window-end pass leaves intermediate logits unchecked. To validate every position, export one candidate record per accepted token using the corresponding target row from the actual speculative run. Signed zero differences count. Small numeric changes can be benign, and exact agreement on one trace cannot establish general model quality. TraceCheck does not run inference or measure throughput.

## License

The Studio-authored Python files in this kit are licensed under [Apache-2.0](LICENSE). Data and documentation retain separate terms.
