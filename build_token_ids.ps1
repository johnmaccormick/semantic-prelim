$ErrorActionPreference = "Stop"

& python (Join-Path $PSScriptRoot "create_data.py") --stream-byte-target 1024
if ($LASTEXITCODE -ne 0) {
    throw "Failed to create the training stream (exit code $LASTEXITCODE)."
}

& python (Join-Path $PSScriptRoot "tokenization\train_tokenizer.py") --tokenizer-type simple_words
if ($LASTEXITCODE -ne 0) {
    throw "Failed to train the tokenizer (exit code $LASTEXITCODE)."
}

& python (Join-Path $PSScriptRoot "tokenization\encode_stream_ids.py") --tokenizer-type simple_words
if ($LASTEXITCODE -ne 0) {
    throw "Failed to encode the training stream (exit code $LASTEXITCODE)."
}
