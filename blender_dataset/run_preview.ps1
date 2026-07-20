param(
    [Parameter(Mandatory=$true)]
    [string]$BlenderPath,
    [Parameter(Mandatory=$true)]
    [string]$Model,
    [string]$OutputDir = "output/preview",
    [string]$Config = "configs/dataset_config.json"
)

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $ProjectRoot
try {
    & $BlenderPath "scenes/sorting_scene.blend" --background --python "scripts/run_sorting_scene.py" -- --model $Model --output-dir $OutputDir --config $Config --preview
    $ExitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}

exit $ExitCode
