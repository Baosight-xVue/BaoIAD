# PatchCore ONNX export

Standard export is the default. For the Amazon WR50 encoder, exact mode uses a custom ATen convolution on Linux x86-64 with two CPU threads, FP32 and a static 1×3×224×224 input. The host computes embeddings, FAISS neighbors, scores and maps.

Use the same checkpoint, index and author source for both paths. Set CFG and CKPT to the configuration and checkpoint. CAPTURE lists a normal training image for export. INPUTS lists the images to check. Set ORT_INCLUDE to the matching ONNX Runtime C API headers and use a compatible C++ compiler.

```bash
python -m pip install -e ".[export-onnx,faiss-cpu]"
base=(--method patchcore --config "$CFG" --checkpoint "$CKPT" --device cpu --threads 2)
graph=(--format onnx --component encoder --sample-manifest "$CAPTURE")
python -m baoiad export "${base[@]}" --format torch --output native
python -m baoiad export "${base[@]}" "${graph[@]}" --output standard

# Use the header directory for the installed ONNX Runtime version.
export BAOIAD_PATCHCORE_OP="$PWD/author_conv.so"
python -m baoiad.deploy.build_patchcore_op --include "$ORT_INCLUDE" --output "$BAOIAD_PATCHCORE_OP"
python -m baoiad export "${base[@]}" "${graph[@]}" --onnx-mode exact --output exact
for mode in exact standard; do
  python -m baoiad val --reference native --model "$mode" --source-manifest "$INPUTS" \
    --device cpu --threads 2 --batch-size 1 --atol 1e-6 --rtol 1e-5 --output "$mode.json"
done
```

Exact mode rewrites 43 batch normalization operations, uses AuthorConvB1 for 38 convolutions and leaves five as standard convolutions. It disables graph optimization. Only load a trusted extension with the recorded digest. Re-export if rebuilding changes that digest. A generic ONNX runner cannot execute this graph alone.

Check encoder calls, field-level bitwise comparisons and maximum absolute errors after any change in hardware, software or input. Exact validation returns exit code 2 for a missing encoder call or a mismatch. Standard validation uses the configured tolerances.
