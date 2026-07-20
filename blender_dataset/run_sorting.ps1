param(
    [Parameter(Mandatory=$true)]
    [string]$BlenderPath,
    [Parameter(Mandatory=$true)]
    [string]$Model,
    [string]$ResultJson,
    [string]$OutputDir = "output/run",
    [string]$Config = "configs/dataset_config.json",
    [switch]$Render,
    [switch]$SaveDepth,
    [switch]$SaveMask,
    [switch]$Strict,
    [int]$FrameEnd = 0,
    [ValidateSet("none", "mp4")]
    [string]$VideoFormat = "none"
)

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$arguments = @(
    "scenes/sorting_scene.blend",
    "--background",
    "--python",
    "scripts/run_sorting_scene.py",
    "--",
    "--model",
    $Model,
    "--output-dir",
    $OutputDir,
    "--config",
    $Config,
    "--animate",
    "--video-format",
    $VideoFormat
)

Push-Location $ProjectRoot
try {
    if ($ResultJson) {
        $arguments += @("--result-json", $ResultJson)
    }

    if ($Render) {
        $arguments += "--render"
    }

    if ($SaveDepth) {
        $arguments += "--save-depth"
    }

    if ($SaveMask) {
        $arguments += "--save-mask"
    }

    if ($Strict) {
        $arguments += "--strict"
    }

    if ($FrameEnd -gt 0) {
        $arguments += @("--frame-end", "$FrameEnd")
    }

    & $BlenderPath @arguments
    $ExitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}

exit $ExitCode
