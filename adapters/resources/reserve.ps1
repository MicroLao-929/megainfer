param([string]$Client,[string]$Intent,[string]$Project)
$ErrorActionPreference='Stop'
$o=Get-Content -LiteralPath $Intent -Raw -Encoding utf8|ConvertFrom-Json
$a=[string[]]$o.request.argv
& $Client -Project $Project -Arch A5 -Reserve -TaskKey $o.request.key -ExpectedMinutes $o.request.minutes -StopAt ([DateTimeOffset]$o.stop) -RetryOnConflict -Run $a
exit $LASTEXITCODE
