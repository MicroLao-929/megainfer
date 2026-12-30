param(
    [Parameter(Mandatory=$true)][string]$RunRoot,
    [ValidateSet("preflight","status","run","resume","pause","interrupt","stop","watch","bootstrap")][string]$Action="status",
    [Parameter(Mandatory=$true)][string]$Python
)
$ErrorActionPreference='Stop'
$resolved=(Resolve-Path -LiteralPath $RunRoot).Path
$driver=Join-Path $PSScriptRoot "controller.py"
if ($Action -in @('run','resume','watch','bootstrap')){
    $stamp=Get-Date -Format 'yyyyMMdd-HHmmss'
    $argsList=@('-B','-u',('"{0}"' -f $driver),('"{0}"' -f $resolved),$Action)
    $p=Start-Process -FilePath $Python -WindowStyle Hidden -WorkingDirectory $resolved -ArgumentList $argsList -PassThru -RedirectStandardOutput (Join-Path $resolved "ctl-$stamp.log") -RedirectStandardError (Join-Path $resolved "ctl-$stamp.err")
    Write-Output "Controller launcher PID $($p.Id), verify heartbeat and state before treating it as running."
} else {
    & $Python -B $driver $resolved $Action
    if($LASTEXITCODE -ne 0){throw "controller exit $LASTEXITCODE"}
}
