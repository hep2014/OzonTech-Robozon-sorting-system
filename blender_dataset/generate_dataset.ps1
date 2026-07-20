param(
    [Parameter(Mandatory=$true)]
    [string]$BlenderPath,
    [string]$Model,
    [string]$ModelsDir = "../models",
    [string]$OutputDir = "output/dataset",
    [string]$Config = "configs/dataset_config.json",
    [int]$ImagesPerModel = 1,
    [int]$Seed = 42,
    [string]$ClassifierResults,
    [switch]$ContinueOnError
)

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$arguments = @(
    "scenes/sorting_scene.blend",
    "--background",
    "--python",
    "scripts/generate_dataset.py",
    "--",
    "--output-dir",
    $OutputDir,
    "--config",
    $Config,
    "--images-per-model",
    "$ImagesPerModel",
    "--seed",
    "$Seed"
)

Push-Location $ProjectRoot
try {
    if ($Model) {
        $arguments += @("--model", $Model)
    } else {
        $arguments += @("--models-dir", $ModelsDir)
    }

    if ($ClassifierResults) {
        $arguments += @("--classifier-results", $ClassifierResults)
    }

    if ($ContinueOnError) {
        $arguments += "--continue-on-error"
    }

    & $BlenderPath @arguments
    $ExitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}

exit $ExitCode
