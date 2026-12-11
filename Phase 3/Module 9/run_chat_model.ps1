$ErrorActionPreference = "Stop"
$ScriptDir = $PSScriptRoot
$EnvFile = Join-Path $ScriptDir ".env"

if (-not (Test-Path $EnvFile)) {
    Write-Error @"
.env belum ada. Salin .env.example menjadi .env, lalu isi OPENAI_API_KEY dan ANTHROPIC_API_KEY.
Jangan memasukkan API key ke source code atau git.
"@
    exit 1
}

foreach ($line in Get-Content $EnvFile) {
    if ($line -match '^\s*([^#][^=]*)=(.*)$') {
        [Environment]::SetEnvironmentVariable(
            $line.Substring(0, $line.IndexOf("=")).Trim(),
            $line.Substring($line.IndexOf("=") + 1).Trim().Trim('"'),
            "Process"
        )
    }
}

$missing = @(
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY"
) | Where-Object {
    $value = [Environment]::GetEnvironmentVariable($_, "Process")
    [string]::IsNullOrWhiteSpace($value)
}

if ($missing.Count -gt 0) {
    Write-Error "Environment variable belum lengkap: $($missing -join ', ')"
    exit 1
}

$anthropicKey = [Environment]::GetEnvironmentVariable("ANTHROPIC_API_KEY", "Process")
if ($anthropicKey.StartsWith("sk-or-v1")) {
    Write-Host "Mendeteksi OpenRouter key. Anthropic client akan diarahkan ke OpenRouter tanpa mengubah source code."
}
elseif (-not $anthropicKey.StartsWith("sk-ant-")) {
    Write-Error "ANTHROPIC_API_KEY tampaknya bukan Anthropic API key atau OpenRouter key yang valid."
    exit 1
}

python -m pip install -r (Join-Path $ScriptDir "requirements.txt")
python (Join-Path $ScriptDir "run_chat_model.py")
