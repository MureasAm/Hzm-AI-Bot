# Windows PowerShell 5.1. Dispatch in order without waiting for model loading.
param([switch]$RssOnly)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$tts = 'D:\Huizeman-AI-Voice-Cloning\GPT-SoVITS-V5-Turbo'
$ttsPython = 'D:\Huizeman-AI-Voice-Cloning\GPT-SoVITS_V4\GPT-SoVITS_V4_250424\env\python.exe'
$rssDir = Join-Path (Split-Path -Parent $root) 'rsshub-local'
$botPort = 8080
$rssBase = 'http://127.0.0.1:1200'
$config = Join-Path $root '.env.prod'
if (Test-Path -LiteralPath $config) {
    foreach ($line in [IO.File]::ReadLines($config)) {
        if ($line -match '^\s*PORT\s*=\s*["'']?(\d+)') { $botPort = [int]$Matches[1] }
        if ($line -match '^\s*RSSHUB_BASE_URL\s*=\s*["'']?([^"''\s#]+)') { $rssBase = $Matches[1] }
    }
}
if ($env:RSSHUB_BASE_URL) { $rssBase = $env:RSSHUB_BASE_URL }

$ports = [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port
function Start-LocalRssHub {
    if ($ports -contains 1200) { Write-Host 'Port 1200 already in use. Skipping RSSHub.'; return }
    $node = Join-Path $rssDir 'runtime\package\bin\node.exe'
    if (Get-CimInstance Win32_Process -Filter "Name='node.exe'" -Property ExecutablePath,CommandLine -ErrorAction SilentlyContinue |
            Where-Object { $_.ExecutablePath -eq $node -and $_.CommandLine -match 'dist[/\\]index\.mjs' }) {
        Write-Host 'RSSHub already starting.'
        return
    }
    if (!(Test-Path -LiteralPath $node) -or !(Test-Path -LiteralPath "$rssDir\dist\index.mjs")) { throw 'RSSHub build missing.' }
    $env:NODE_ENV='production'
    $env:LISTEN_INADDR_ANY='false'
    $env:CACHE_EXPIRE='90'
    $env:CACHE_TYPE='memory'
    $env:WEIBO_COOKIES=''
    Start-Process $node -WorkingDirectory $rssDir -ArgumentList '--max-http-header-size=32768 dist/index.mjs' -WindowStyle Hidden -RedirectStandardOutput "$rssDir\rss.log" -RedirectStandardError "$rssDir\rss.err"
}

if ($RssOnly) { Start-LocalRssHub; return }

# Avoid a second Python process while models are still loading.
$python = @()
if ($ports -notcontains 9880 -or $ports -notcontains $botPort) {
    $python = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -Property CommandLine -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty CommandLine)
}

$bot = Join-Path $root 'bot.py'
if ($ports -contains $botPort -or $python -match [regex]::Escape($bot)) {
    Write-Host "[1/3] Bot already starting or port $botPort in use. Skipping."
} else {
    Write-Host '[1/3] Starting Hazel bot...'
    Start-Process $env:ComSpec -WorkingDirectory $root -ArgumentList "/d /k title Hazel bot & python ""$bot"""
}

try {
    if ($rssBase -match '^http://(localhost|127\.0\.0\.1):1200/?$') {
        Write-Host '[2/3] Checking local RSSHub...'
        Start-LocalRssHub
    } else {
        Write-Host '[2/3] Using configured RSSHub instance.'
    }
} catch {
    Write-Warning "RSSHub could not start. Check $rssDir. $_ Continuing with platform fallbacks."
}

if ($ports -contains 9880 -or ($python -match 'api_v2\.py.*tts_turbo\.yaml')) {
    Write-Host '[3/3] TTS already starting or port 9880 in use. Skipping.'
} elseif (!(Test-Path -LiteralPath $ttsPython) -or !(Test-Path -LiteralPath "$tts\api_v2.py") -or
          !(Test-Path -LiteralPath "$tts\GPT_SoVITS\configs\tts_turbo.yaml")) {
    throw "Missing GPT-SoVITS runtime or configuration. Check $ttsPython and $tts."
} else {
    Write-Host '[3/3] Loading GPT-SoVITS V5 Turbo in its own window...'
    $env:G2PW = '1'
    Start-Process $env:ComSpec -WorkingDirectory $tts -ArgumentList "/d /k title GPT-SoVITS V5 Turbo & ""$ttsPython"" -X utf8 api_v2.py -c GPT_SoVITS/configs/tts_turbo.yaml"
}
