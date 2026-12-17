param([string]$Log="run",[int]$Jobs=2,[int]$Start=0,[int]$End=50,[string]$Arms="ambos",[switch]$Install)
$ErrorActionPreference='Stop'
$w=$PSScriptRoot
if (-not $env:ANDROID_USER_HOME) {throw "Defina ANDROID_USER_HOME para el emulador"}
$env:ADB_VENDOR_KEYS="$env:ANDROID_USER_HOME/adbkey"
$env:ANDROID_ADB_SERVER_PORT='5038'
$sdk=$env:ANDROID_HOME
$adb="$sdk/platform-tools/adb.exe"
$em="$sdk/emulator/emulator.exe"
$dev=@('-P','5038','-s','emulator-5580')
$env:ANDROID_AVD_HOME="$env:ANDROID_USER_HOME/avd"
$env:ANDROID_SDK_HOME=$env:ANDROID_USER_HOME
$env:ANDROID_EMULATOR_HOME=$env:ANDROID_USER_HOME
$env:ANDROID_HOME=$sdk
if (!$env:JAVA_HOME) {throw "Defina JAVA_HOME"}

if (($Log -notmatch '^[a-z0-9_-]+$') -or (Test-Path -LiteralPath "$w/$Log.log")){throw "Elija otro nombre de registro"}
$net=& $adb @dev shell 'settings get global airplane_mode_on; settings get global wifi_on;settings get global mobile_data'
if (($net -join '') -ne '100' -or (& $adb @dev reverse --list) -match '\S') { throw "Comprobar aislamiento local: $net" }
if($Install){& $adb @dev install --no-incremental -r -t "$w/suite/ablation.apk";if ($LASTEXITCODE) {throw 'Falló la instalación'}}
& $adb @dev shell am instrument -w -r -e jobs $Jobs -e from $Start -e until $End -e arms $Arms pe.unmsm.braillescan.ensayoexterno/.Test19 | ForEach-Object {
 [IO.File]::AppendAllText("$w/$Log.log", "$_`n", [Text.UTF8Encoding]::new($false))
 if($_ -like '*row=*'){ $null } elseif($_ -notlike '*start=*'){Write-Output $_}
}
if((Get-Content -LiteralPath "$w/$Log.log" -Tail 1) -ne 'INSTRUMENTATION_CODE: -1') {throw "No se completó la instrumentación"}
