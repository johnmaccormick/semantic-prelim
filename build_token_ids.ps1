param(
    [string]$ExperimentDir = (Join-Path $PSScriptRoot "data\default-expt")
)

$ErrorActionPreference = "Stop"

& python (Join-Path $PSScriptRoot "create_data.py") --experiment-dir $ExperimentDir --stream-byte-target 1024
if ($LASTEXITCODE -ne 0) {
    throw "Failed to create the training stream (exit code $LASTEXITCODE)."
}

& python (Join-Path $PSScriptRoot "train_tokenizer.py") --experiment-dir $ExperimentDir
if ($LASTEXITCODE -ne 0) {
    throw "Failed to train the tokenizer (exit code $LASTEXITCODE)."
}

& python (Join-Path $PSScriptRoot "encode_stream_ids.py") --experiment-dir $ExperimentDir
if ($LASTEXITCODE -ne 0) {
    throw "Failed to encode the training stream (exit code $LASTEXITCODE)."
}
