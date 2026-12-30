param([string]$Client,[string]$Intent,[string]$Project)
$ErrorActionPreference='Stop'
$o=Get-Content -LiteralPath $Intent -Raw -Encoding utf8|ConvertFrom-Json
$a=[string[]]$o.request.argv
$where = @{}
if ($o.request.only) {
    $where["Only"] = [System.Net.IPAddress]::Parse($o.request.only).ToString()
}
if ($o.request.exclude) {
    $where["Exclude"] = [string[]]@([System.Net.IPAddress]::Parse($o.request.exclude).ToString())
}
if ($o.request.lane) {
    $end = [DateTimeOffset]$o.stop
    $where["LatestStart"] = $end.AddMinutes(-[double]$o.request.minutes)
}
& $Client @where -Project $Project -Arch A5 -Reserve -TaskKey $o.request.key -ExpectedMinutes $o.request.minutes -StopAt ([DateTimeOffset]$o.stop) -RetryOnConflict -Run $a
exit $LASTEXITCODE
